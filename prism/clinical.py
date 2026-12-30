"""Clinical and demographic baseline logistic models (MoCA strictly excluded).

Supports fold-internal clinical baselines, fold-internal stacked models fitted on per-fold
inner-OOF (``loso``) PRISM-CI scores, and frozen dev-to-holdout refits on outer-CV OOF scores.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FORBIDDEN_PREDICTORS: frozenset[str] = frozenset({"moca", "moca_total"})


def load_clinical_config(path: str) -> dict:
    """Load a clinical baseline configuration YAML."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_clinical_table(ccfg: dict, subjects: list[str] | np.ndarray) -> pd.DataFrame:
    """Read mapped clinical columns indexed by participant ID in exact cohort order."""
    src = pd.read_csv(ccfg["source"], dtype={ccfg["id_column"]: str})
    col_map = {k: v for k, v in ccfg["columns"].items() if v is not None}
    table = src.set_index(ccfg["id_column"])[list(col_map.values())].rename(
        columns={v: k for k, v in col_map.items()}
    )
    subj_list = [str(s) for s in subjects]
    missing = len(set(subj_list) - set(table.index))
    dups = int(table.index.duplicated().sum())
    if missing or dups:
        raise ValueError(
            f"Clinical table validation failed: {missing} missing IDs, {dups} duplicate IDs."
        )
    return table.loc[subj_list]


def select_clinical_features(table: pd.DataFrame, ccfg: dict, arm: str) -> pd.DataFrame:
    """Extract predictor columns for a clinical arm; raises if MoCA is listed as a predictor."""
    names = list(ccfg["features"][arm])
    bad = FORBIDDEN_PREDICTORS & set(names)
    if bad:
        raise AssertionError(f"Outcome variable(s) {sorted(bad)} cannot be used as predictors.")
    unknown = [n for n in names if n not in table.columns]
    if unknown:
        raise KeyError(f"Clinical arm {arm!r}: columns missing from table: {unknown}.")
    return table[names].astype(float)


def _fit_predict_lr(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_te: pd.DataFrame,
    categorical: set[str],
    c: float = 1.0,
) -> np.ndarray:
    fill = {
        col: (float(X_tr[col].mode().iloc[0]) if col in categorical else float(X_tr[col].mean()))
        for col in X_tr.columns
    }
    tr_filled = X_tr.fillna(fill).to_numpy(dtype=float)
    te_filled = X_te.fillna(fill).to_numpy(dtype=float)
    sc = StandardScaler()
    Z_tr = sc.fit_transform(tr_filled)
    Z_te = sc.transform(te_filled)
    lr = LogisticRegression(C=c, max_iter=1000)
    lr.fit(Z_tr, np.asarray(y_tr, dtype=int))
    return lr.predict_proba(Z_te)[:, 1].astype(float)


def load_stage3_fold_scores(
    run_dir: str | Path,
    n_folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load per-fold Stage 3 inner-OOF (``loso``) and outer-CV (``heldout``) score tables.

    Reads ``<run_dir>/stage3/fold<k>/scores.csv`` for ``k in range(n_folds)`` and returns
    ``(train_oof_df, heldout_oof_df)``, each with columns ``["fold", "subject", "y", "score"]``.
    """
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}.")
    base = Path(run_dir) / "stage3"
    required = {"subject", "y", "split", "score"}
    train_parts: list[pd.DataFrame] = []
    heldout_parts: list[pd.DataFrame] = []

    for fold_id in range(n_folds):
        scores_path = base / f"fold{fold_id}" / "scores.csv"
        if not scores_path.exists():
            raise FileNotFoundError(f"Missing Stage 3 scores file for fold {fold_id}: {scores_path}")
        raw = pd.read_csv(scores_path, dtype={"subject": str})
        missing = required - set(raw.columns)
        if missing:
            raise ValueError(
                f"Stage 3 scores file for fold {fold_id} is missing columns: {sorted(missing)}."
            )
        loso_df = raw.loc[raw["split"] == "loso", ["subject", "y", "score"]].copy()
        ho_df = raw.loc[raw["split"] == "heldout", ["subject", "y", "score"]].copy()
        if loso_df.empty:
            raise ValueError(f"Stage 3 scores file for fold {fold_id} has an empty 'loso' split.")
        if ho_df.empty:
            raise ValueError(f"Stage 3 scores file for fold {fold_id} has an empty 'heldout' split.")

        for part in (loso_df, ho_df):
            part["fold"] = int(fold_id)
            part["subject"] = part["subject"].astype(str)
            part["y"] = part["y"].astype(int)
            part["score"] = part["score"].astype(float)

        train_parts.append(loso_df[["fold", "subject", "y", "score"]])
        heldout_parts.append(ho_df[["fold", "subject", "y", "score"]])

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(heldout_parts, ignore_index=True),
    )


def fit_clinical_arm(
    X: pd.DataFrame,
    ref_oof: pd.DataFrame,
    prism_scores: pd.DataFrame | None = None,
    prism_train_scores: pd.DataFrame | None = None,
    categorical: set[str] | None = None,
    c: float = 1.0,
) -> pd.DataFrame:
    """Fit a fold-internal L2 logistic baseline (optionally stacked with PRISM-CI scores).

    `ref_oof` requires columns: subject, fold, y. When `prism_scores` (evaluation-fold outer-CV
    scores with columns subject, fold, score) is supplied, `prism_train_scores` (per-fold inner-OOF
    training scores with columns subject, fold, score, e.g., from ``load_stage3_fold_scores()``)
    must also be supplied to avoid cross-fold leakage from the evaluation fold. Note that Stage 2
    selection uses each outer training fold's inner-OOF scores, so training features may reflect
    mild within-training-fold selection optimism while keeping the outer evaluation fold strictly
    isolated.
    """
    cat = set() if categorical is None else set(categorical)
    bad = FORBIDDEN_PREDICTORS & set(X.columns)
    if bad:
        raise AssertionError(f"Outcome variable(s) {sorted(bad)} cannot be used as predictors.")

    df = ref_oof[["subject", "fold", "y"]].copy().reset_index(drop=True)
    df["subject"] = df["subject"].astype(str)
    X_aligned = X.copy()
    X_aligned.index = X_aligned.index.astype(str)

    oof = np.empty(len(df), dtype=float)
    folds = df["fold"].to_numpy()

    if prism_scores is None:
        X_full = X_aligned.loc[df["subject"]].reset_index(drop=True)
        y_all = df["y"].to_numpy(dtype=int)
        for fold_id in np.unique(folds):
            tr_mask = folds != fold_id
            te_mask = folds == fold_id
            oof[te_mask] = _fit_predict_lr(
                X_full.loc[tr_mask], y_all[tr_mask], X_full.loc[te_mask], cat, c=c
            )
        return df.assign(score=oof)

    if prism_train_scores is None:
        raise ValueError(
            "Fitting augmented clinical models from pooled outer-CV OOF predictions introduces "
            "cross-fold leakage from the evaluation fold. Supply per-fold inner-OOF training "
            "scores via `prism_train_scores` (e.g., from `load_stage3_fold_scores()`)."
        )

    ps = prism_scores[["subject", "fold", "score"]].copy()
    ps["subject"] = ps["subject"].astype(str)
    pt = prism_train_scores[["subject", "fold", "score"]].copy()
    pt["subject"] = pt["subject"].astype(str)

    for fold_id in np.unique(folds):
        tr_mask = folds != fold_id
        te_mask = folds == fold_id

        tr_df = df.loc[tr_mask, ["subject", "y"]].reset_index(drop=True)
        tr_merged = tr_df.merge(
            pt.loc[pt["fold"] == fold_id, ["subject", "score"]],
            on="subject",
            how="left",
            validate="one_to_one",
        )
        if tr_merged["score"].isna().any():
            raise ValueError(
                f"Missing PRISM-CI inner-OOF training scores for fold {fold_id}."
            )
        X_tr = (
            X_aligned.loc[tr_df["subject"]]
            .reset_index(drop=True)
            .assign(prism_score=tr_merged["score"].to_numpy(dtype=float))
        )

        te_df = df.loc[te_mask, ["subject", "y"]].reset_index(drop=True)
        te_merged = te_df.merge(
            ps.loc[ps["fold"] == fold_id, ["subject", "score"]],
            on="subject",
            how="left",
            validate="one_to_one",
        )
        if te_merged["score"].isna().any():
            raise ValueError(
                f"Missing PRISM-CI evaluation scores for fold {fold_id}."
            )
        X_te = (
            X_aligned.loc[te_df["subject"]]
            .reset_index(drop=True)
            .assign(prism_score=te_merged["score"].to_numpy(dtype=float))
        )

        oof[te_mask] = _fit_predict_lr(
            X_tr, tr_df["y"].to_numpy(dtype=int), X_te, cat, c=c
        )

    return df.assign(score=oof)


def fit_clinical_holdout(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    X_holdout: pd.DataFrame,
    prism_dev_oof: np.ndarray | None = None,
    prism_holdout: np.ndarray | None = None,
    categorical: set[str] | None = None,
    c: float = 1.0,
) -> np.ndarray:
    """Fit an L2 logistic clinical model on dev and predict on an external hold-out cohort.

    Optionally augments both cohorts with PRISM-CI scores (outer-CV OOF on dev and frozen-refit
    scores on hold-out). Both `prism_dev_oof` and `prism_holdout` must be supplied together.
    """
    cat = set() if categorical is None else set(categorical)
    for name, frame in (("X_dev", X_dev), ("X_holdout", X_holdout)):
        bad = FORBIDDEN_PREDICTORS & set(frame.columns)
        if bad:
            raise AssertionError(
                f"Outcome variable(s) {sorted(bad)} cannot be used as predictors in {name}."
            )

    if (prism_dev_oof is None) != (prism_holdout is None):
        raise ValueError(
            "Provide either both `prism_dev_oof` and `prism_holdout`, or neither."
        )

    X_tr = X_dev.reset_index(drop=True).copy()
    X_te = X_holdout.reset_index(drop=True).copy()

    if prism_dev_oof is not None and prism_holdout is not None:
        dev_scores = np.asarray(prism_dev_oof, dtype=float)
        ho_scores = np.asarray(prism_holdout, dtype=float)
        if dev_scores.ndim != 1 or len(dev_scores) != len(X_tr):
            raise ValueError(
                f"Expected prism_dev_oof of length {len(X_tr)}, got shape {dev_scores.shape}."
            )
        if ho_scores.ndim != 1 or len(ho_scores) != len(X_te):
            raise ValueError(
                f"Expected prism_holdout of length {len(X_te)}, got shape {ho_scores.shape}."
            )
        X_tr = X_tr.assign(prism_score=dev_scores)
        X_te = X_te.assign(prism_score=ho_scores)

    return _fit_predict_lr(X_tr, np.asarray(y_dev, dtype=int), X_te, cat, c=c)
