"""Stage 1: branch-specific fold-internal preprocessing, inner OOF, and held-out prediction.

Branch specifications (16 probability streams per recall phase for full A+V+H):
  - Branch A (audio, 240-d): mean impute -> Pearson |r| >= 0.1, p <= 0.05 (fallback all)
    -> StandardScaler (non-trees) -> 7 models (LR C=1.0) under inner LOSO CV.
  - Branch V (video, 768-d): median impute -> zero-variance drop -> RobustScaler clipped
    to [-5, 5] (non-trees) -> 7 models (LR C=0.05) under inner stratified 10-fold CV.
  - Branch H (foundation embeddings, separate non-concatenated streams: whisper 1280-d and
    avhubert 2048-d): median impute -> zero-variance drop -> row-wise L2 norm -> StandardScaler
    -> L2 LogisticRegression (C=0.05, max_iter=2000) under inner stratified 10-fold CV.
"""
from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import stats as st
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import Normalizer, RobustScaler, StandardScaler

from prism.classifiers import TREE_MODELS, make_model
from prism.data import load_phase, resolve_streams
from prism.splits import load_fold

PEARSON_MIN_R: float = 0.1
PEARSON_MAX_P: float = 0.05
ROBUST_CLIP: float = 5.0


def _impute_mean(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.isfinite(X_tr).all() and np.isfinite(X_te).all():
        return X_tr, X_te
    col_means = np.zeros(X_tr.shape[1], dtype=X_tr.dtype)
    for j in range(X_tr.shape[1]):
        valid = X_tr[:, j]
        ok = np.isfinite(valid)
        col_means[j] = float(valid[ok].mean()) if ok.any() else 0.0
    return (
        np.where(~np.isfinite(X_tr), col_means, X_tr),
        np.where(~np.isfinite(X_te), col_means, X_te),
    )


def _impute_median(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.isfinite(X_tr).all() and np.isfinite(X_te).all():
        return X_tr, X_te
    col_meds = np.zeros(X_tr.shape[1], dtype=X_tr.dtype)
    for j in range(X_tr.shape[1]):
        valid = X_tr[:, j]
        ok = np.isfinite(valid)
        col_meds[j] = float(np.median(valid[ok])) if ok.any() else 0.0
    return (
        np.where(~np.isfinite(X_tr), col_meds, X_tr),
        np.where(~np.isfinite(X_te), col_meds, X_te),
    )


def _pearson_mask(
    X: np.ndarray,
    y: np.ndarray,
    threshold: float = PEARSON_MIN_R,
    p_value: float = PEARSON_MAX_P,
) -> np.ndarray:
    n_samples, n_cols = X.shape
    df = n_samples - 2
    if df <= 0:
        return np.ones(n_cols, dtype=bool)
    Xc = X - X.mean(axis=0)
    yc = y.astype(float) - float(y.mean())
    x_norm = np.sqrt((Xc**2).sum(axis=0))
    y_norm = float(np.sqrt((yc**2).sum()))
    denom = x_norm * y_norm
    r = np.zeros(n_cols, dtype=float)
    valid = denom > 0.0
    if valid.any():
        r[valid] = (Xc[:, valid].T @ yc) / denom[valid]
    r_clip = np.clip(r, -1.0 + 1e-15, 1.0 - 1e-15)
    t_stat = np.abs(r_clip * np.sqrt(df / (1.0 - r_clip**2)))
    p = st.t.sf(t_stat, df=df) * 2.0
    mask = valid & (np.abs(r) >= threshold) & (p <= p_value)
    return mask if mask.any() else np.ones(n_cols, dtype=bool)


def _nonzero_var_mask(X: np.ndarray) -> np.ndarray:
    stds = X.std(axis=0)
    mask = stds > 0.0
    return mask if mask.any() else np.ones(X.shape[1], dtype=bool)


def preprocess_fold(
    branch: str,
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply branch-specific fold-internal preprocessing without touching test statistics."""
    X_tr = np.asarray(X_tr)
    if not np.issubdtype(X_tr.dtype, np.floating):
        X_tr = X_tr.astype(np.float64)
    X_te = np.asarray(X_te, dtype=X_tr.dtype)
    y_tr = np.asarray(y_tr, dtype=int)

    if branch == "A":
        X_tr, X_te = _impute_mean(X_tr, X_te)
        mask = _pearson_mask(X_tr, y_tr)
        X_tr, X_te = X_tr[:, mask], X_te[:, mask]
        if model_name not in TREE_MODELS:
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_tr)
            X_te = sc.transform(X_te)
        return X_tr, X_te

    if branch == "V":
        X_tr, X_te = _impute_median(X_tr, X_te)
        mask = _nonzero_var_mask(X_tr)
        X_tr, X_te = X_tr[:, mask], X_te[:, mask]
        if model_name not in TREE_MODELS:
            rs = RobustScaler()
            X_tr = np.clip(rs.fit_transform(X_tr), -ROBUST_CLIP, ROBUST_CLIP)
            X_te = np.clip(rs.transform(X_te), -ROBUST_CLIP, ROBUST_CLIP)
        return X_tr, X_te

    if branch == "H":
        X_tr, X_te = _impute_median(X_tr, X_te)
        mask = _nonzero_var_mask(X_tr)
        X_tr, X_te = X_tr[:, mask], X_te[:, mask]
        l2 = Normalizer(norm="l2")
        X_tr = l2.transform(X_tr)
        X_te = l2.transform(X_te)
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_te = sc.transform(X_te)
        return X_tr, X_te

    raise ValueError(f"Unknown branch {branch!r}.")


def fit_predict_stream(
    branch: str,
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Fit preprocessing + Stage 1 classifier strictly on (X_tr, y_tr), predict X_te."""
    Xt, Xv = preprocess_fold(branch, model_name, X_tr, y_tr, X_te)
    est = make_model(model_name, branch=branch, seed=seed)
    est.fit(Xt, y_tr)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names.*",
            category=UserWarning,
        )
        probs = est.predict_proba(Xv)[:, 1]
    return probs.astype(float)


def _inner_oof_loso(
    branch: str,
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    n_jobs: int,
) -> np.ndarray:
    n = len(y)

    def _one(idx: int) -> float:
        keep = np.arange(n) != idx
        return float(fit_predict_stream(branch, model_name, X[keep], y[keep], X[idx : idx + 1], seed)[0])

    if n_jobs <= 1:
        return np.array([_one(i) for i in range(n)], dtype=float)
    return np.array(
        Parallel(n_jobs=n_jobs, backend="loky")(delayed(_one)(i) for i in range(n)),
        dtype=float,
    )


def _inner_oof_kfold(
    branch: str,
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    n_folds: int = 10,
) -> np.ndarray:
    counts = np.bincount(np.asarray(y, dtype=int), minlength=2)
    splits = min(n_folds, int(counts.min()))
    if splits < 2:
        raise ValueError(f"Cannot run stratified inner CV with class counts {counts.tolist()}.")
    skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    oof = np.empty(len(y), dtype=float)
    for tr_idx, va_idx in skf.split(X, y):
        oof[va_idx] = fit_predict_stream(branch, model_name, X[tr_idx], y[tr_idx], X[va_idx], seed)
    return oof


def check_class_counts(y_tr: np.ndarray, y_ho: np.ndarray, context: str) -> None:
    """Validate minimum class counts for inner CV training and held-out AUROC evaluation."""
    n_tr = np.bincount(np.asarray(y_tr, dtype=int), minlength=2)
    if n_tr.min() < 2:
        raise ValueError(f"{context}: training set needs >= 2 per class, got {n_tr.tolist()}.")
    n_ho = np.bincount(np.asarray(y_ho, dtype=int), minlength=2)
    if n_ho.min() < 1:
        raise ValueError(f"{context}: held-out set needs >= 1 per class, got {n_ho.tolist()}.")


def _fit_phase_streams(
    X_tr_map: dict[str, np.ndarray],
    y_tr_fit: np.ndarray,
    X_ho_map: dict[str, np.ndarray],
    cfg: dict,
) -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], np.ndarray]]:
    seed = int(cfg["seed"])
    n_jobs = int(cfg["n_jobs"])
    inner_audio = cfg.get("inner_cv_audio", "loso")
    inner_folds = int(cfg.get("inner_cv_folds", 10))
    stream_specs = resolve_streams(cfg["branches"])

    preds: dict[tuple[str, str], np.ndarray] = {}
    preds_ho: dict[tuple[str, str], np.ndarray] = {}

    for stream_name, branch_group, _ in stream_specs:
        Xtr = X_tr_map[stream_name]
        Xho = X_ho_map[stream_name]
        if branch_group == "H":
            key = (f"{stream_name}_lr", "H")
            preds[key] = _inner_oof_kfold(
                "H", "logistic_regression", Xtr, y_tr_fit, seed, n_folds=inner_folds
            )
            preds_ho[key] = fit_predict_stream("H", "logistic_regression", Xtr, y_tr_fit, Xho, seed)
        else:
            for model_name in cfg["models"]:
                key = (model_name, branch_group)
                if branch_group == "A" and inner_audio == "loso":
                    preds[key] = _inner_oof_loso("A", model_name, Xtr, y_tr_fit, seed, n_jobs)
                else:
                    preds[key] = _inner_oof_kfold(
                        branch_group, model_name, Xtr, y_tr_fit, seed, n_folds=inner_folds
                    )
                preds_ho[key] = fit_predict_stream(branch_group, model_name, Xtr, y_tr_fit, Xho, seed)

    return preds, preds_ho


def run_stage1_fold(cfg: dict, phase: str, k: int, write: bool = True) -> dict:
    """Run Stage 1 on outer CV fold k for one recall phase."""
    tr_ids, ho_ids = load_fold(cfg, k)
    X_all, y_all, subjects = load_phase(cfg, phase)
    pos = {str(s): i for i, s in enumerate(subjects.tolist())}

    missing_tr = len(set(tr_ids.tolist()) - set(pos))
    missing_ho = len(set(ho_ids.tolist()) - set(pos))
    if missing_tr or missing_ho:
        raise ValueError(
            f"Fold {k} phase {phase}: {missing_tr} train and {missing_ho} held-out IDs missing from NPZ."
        )

    tr_idx = np.array([pos[s] for s in tr_ids.tolist()], dtype=int)
    ho_idx = np.array([pos[s] for s in ho_ids.tolist()], dtype=int)
    check_class_counts(y_all[tr_idx], y_all[ho_idx], f"fold {k} {phase}")

    y_tr_true = y_all[tr_idx]
    y_ho_true = y_all[ho_idx]
    y_tr_fit = y_tr_true.copy()
    if cfg.get("permute_labels") is not None:
        rng = np.random.default_rng([int(cfg["permute_labels"]), int(k)])
        y_tr_fit = rng.permutation(y_tr_true)

    X_tr_map = {s: arr[tr_idx] for s, arr in X_all.items()}
    X_ho_map = {s: arr[ho_idx] for s, arr in X_all.items()}
    preds, preds_ho = _fit_phase_streams(X_tr_map, y_tr_fit, X_ho_map, cfg)

    cache = {
        "subjects": np.asarray(tr_ids, dtype=str),
        "y": y_tr_fit,
        "preds": preds,
        "heldout_subjects": np.asarray(ho_ids, dtype=str),
        "y_heldout": y_ho_true,
        "preds_heldout": preds_ho,
        "meta": {
            "phase": phase,
            "branches": list(cfg["branches"]),
            "models": list(cfg["models"]),
            "n_streams": len(preds),
        },
    }

    if write:
        out = Path(cfg["run_root"]) / cfg["run_tag"] / "stage1" / f"fold{k}"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"prob_cache_{phase}.pkl").write_bytes(pickle.dumps(cache))
    return cache


def run_stage1_refit(
    cfg: dict,
    phase: str,
    holdout_npz_pattern: str,
    write: bool = True,
) -> dict:
    """Refit Stage 1 on the full development cohort and score an external hold-out NPZ once."""
    X_dev, y_dev, subj_dev = load_phase(cfg, phase)
    X_ho, y_ho, subj_ho = load_phase(cfg, phase, npz_pattern_override=holdout_npz_pattern)

    overlap = set(subj_dev.tolist()) & set(subj_ho.tolist())
    if overlap:
        raise ValueError(
            f"Phase {phase}: external hold-out shares {len(overlap)} participant IDs with development."
        )
    check_class_counts(y_dev, y_ho, f"refit {phase}")

    y_fit = y_dev.copy()
    if cfg.get("permute_labels") is not None:
        order = np.argsort(subj_dev)
        rng = np.random.default_rng([int(cfg["permute_labels"]), 999])
        y_fit = np.empty_like(y_dev)
        y_fit[order] = rng.permutation(y_dev[order])

    preds, preds_ho = _fit_phase_streams(X_dev, y_fit, X_ho, cfg)
    cache = {
        "subjects": np.asarray(subj_dev, dtype=str),
        "y": y_fit,
        "preds": preds,
        "heldout_subjects": np.asarray(subj_ho, dtype=str),
        "y_heldout": y_ho,
        "preds_heldout": preds_ho,
        "meta": {
            "phase": phase,
            "branches": list(cfg["branches"]),
            "models": list(cfg["models"]),
            "n_streams": len(preds),
            "refit": True,
        },
    }

    if write:
        out = Path(cfg["run_root"]) / cfg["run_tag"] / "stage1" / "refit"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"prob_cache_{phase}.pkl").write_bytes(pickle.dumps(cache))
    return cache
