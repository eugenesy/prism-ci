"""Clinical and demographic baseline logistic models (fold-internal, MoCA strictly excluded)."""
from __future__ import annotations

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


def fit_clinical_arm(
    X: pd.DataFrame,
    ref_oof: pd.DataFrame,
    prism_scores: pd.DataFrame | None = None,
    categorical: set[str] | None = None,
    c: float = 1.0,
) -> pd.DataFrame:
    """Fit a fold-internal L2 logistic baseline (optionally augmented with PRISM-CI scores).

    `ref_oof` requires columns: subject, fold, y. If `prism_scores` is supplied, it must contain
    subject, fold, score (out-of-fold score per participant).
    """
    cat = set() if categorical is None else set(categorical)
    bad = FORBIDDEN_PREDICTORS & set(X.columns)
    if bad:
        raise AssertionError(f"Outcome variable(s) {sorted(bad)} cannot be used as predictors.")

    df = ref_oof[["subject", "fold", "y"]].copy().reset_index(drop=True)
    if prism_scores is not None:
        merged = df.merge(
            prism_scores[["subject", "fold", "score"]],
            on=["subject", "fold"],
            how="left",
            validate="one_to_one",
        )
        if merged["score"].isna().any():
            raise ValueError("Missing PRISM-CI scores when fitting augmented clinical model.")
        X_full = X.loc[merged["subject"]].reset_index(drop=True).assign(prism_score=merged["score"].to_numpy())
        df = merged[["subject", "fold", "y"]]
    else:
        X_full = X.loc[df["subject"]].reset_index(drop=True)

    oof = np.empty(len(df), dtype=float)
    folds = df["fold"].to_numpy()
    y_all = df["y"].to_numpy(dtype=int)
    for fold_id in np.unique(folds):
        tr_mask = folds != fold_id
        te_mask = folds == fold_id
        oof[te_mask] = _fit_predict_lr(
            X_full.loc[tr_mask], y_all[tr_mask], X_full.loc[te_mask], cat, c=c
        )
    return df.assign(score=oof)
