"""Statistical inference utilities: rank normalization, stratified bootstrap, Holm, and nested LRT."""
from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
from joblib import Parallel, delayed
from scipy import stats as st
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score


def within_fold_rank(scores: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Scale scores within each fold to fractional ranks in (0, 1] (ties share average rank)."""
    s = np.asarray(scores, dtype=float)
    f = np.asarray(folds)
    if s.shape != f.shape:
        raise ValueError("scores and folds must have the same shape.")
    out = np.empty_like(s, dtype=float)
    for fold_id in np.unique(f):
        mask = f == fold_id
        out[mask] = st.rankdata(s[mask], method="average") / float(mask.sum())
    return out


def _stratified_boot_indices(
    y: np.ndarray,
    folds: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    parts = []
    if folds is None:
        for cls in (0, 1):
            cell = np.flatnonzero(y == cls)
            if cell.size > 0:
                parts.append(rng.choice(cell, size=cell.size, replace=True))
    else:
        for fold_id in np.unique(folds):
            for cls in (0, 1):
                cell = np.flatnonzero((folds == fold_id) & (y == cls))
                if cell.size > 0:
                    parts.append(rng.choice(cell, size=cell.size, replace=True))
    return np.concatenate(parts)


def stratified_bootstrap_auroc_ci(
    y: np.ndarray,
    scores: np.ndarray,
    folds: np.ndarray | None = None,
    n_boot: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute AUROC and fold-by-class stratified bootstrap confidence interval."""
    y_arr = np.asarray(y, dtype=int)
    s_arr = np.asarray(scores, dtype=float)
    f_arr = None if folds is None else np.asarray(folds)
    if not set(np.unique(y_arr).tolist()) <= {0, 1}:
        raise ValueError("Labels y must be binary 0/1.")

    point = float(roc_auc_score(y_arr, s_arr))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = _stratified_boot_indices(y_arr, f_arr, rng)
        if np.unique(y_arr[idx]).size < 2:
            continue
        draws.append(float(roc_auc_score(y_arr[idx], s_arr[idx])))
    if not draws:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(draws, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return point, float(lo), float(hi)


def paired_bootstrap_auroc(
    y: np.ndarray,
    s1: np.ndarray,
    s2: np.ndarray,
    folds: np.ndarray | None = None,
    n_boot: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired stratified bootstrap difference AUROC(s1) - AUROC(s2) with (r+1)/(B+1) p-value."""
    y_arr = np.asarray(y, dtype=int)
    a = np.asarray(s1, dtype=float)
    b = np.asarray(s2, dtype=float)
    f_arr = None if folds is None else np.asarray(folds)
    if not set(np.unique(y_arr).tolist()) <= {0, 1}:
        raise ValueError("Labels y must be binary 0/1.")

    diff_obs = float(roc_auc_score(y_arr, a) - roc_auc_score(y_arr, b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = _stratified_boot_indices(y_arr, f_arr, rng)
        if np.unique(y_arr[idx]).size < 2:
            continue
        diffs.append(float(roc_auc_score(y_arr[idx], a[idx]) - roc_auc_score(y_arr[idx], b[idx])))
    arr = np.asarray(diffs, dtype=float)
    if arr.size == 0:
        return {"diff": diff_obs, "lo": float("nan"), "hi": float("nan"), "p": float("nan")}
    lo, hi = np.percentile(arr, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    n_valid = arr.size
    p_two = min(
        1.0,
        2.0
        * min(
            (int((arr <= 0.0).sum()) + 1) / (n_valid + 1),
            (int((arr >= 0.0).sum()) + 1) / (n_valid + 1),
        ),
    )
    return {"diff": diff_obs, "lo": float(lo), "hi": float(hi), "p": float(p_two)}


def holm_bonferroni(pvals: Sequence[float] | dict[str, float]):
    """Holm-Bonferroni step-down multiplicity adjustment for sequences or dicts."""
    if isinstance(pvals, dict):
        items = sorted(pvals.items(), key=lambda kv: float(kv[1]))
        out: dict[str, float] = {}
        running_max = 0.0
        m = len(items)
        for rank, (key, p) in enumerate(items):
            val = min(1.0, (m - rank) * float(p))
            running_max = max(running_max, val)
            out[key] = running_max
        return out

    arr = [float(p) for p in pvals]
    m = len(arr)
    if m == 0:
        return []
    order = np.argsort(arr)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * arr[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def logit_llf(
    X: np.ndarray,
    y: np.ndarray,
    warn_on_fail: bool = True,
) -> tuple[float, np.ndarray]:
    """Fit unpenalized logistic regression via BFGS; return (log_likelihood, coefs)."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=float)
    X_dm = np.column_stack([np.ones(len(y_arr), dtype=float), X_arr])

    def nll(w: np.ndarray) -> float:
        z = X_dm @ w
        pos = z >= 0.0
        z_pos = np.where(pos, z, 0.0)
        z_neg = np.where(pos, 0.0, z)
        loss = np.where(
            pos,
            np.logaddexp(0.0, -z_pos) + (1.0 - y_arr) * z_pos,
            np.logaddexp(0.0, z_neg) - y_arr * z_neg,
        )
        return float(np.sum(loss))

    def grad(w: np.ndarray) -> np.ndarray:
        z = X_dm @ w
        return X_dm.T @ (expit(z) - y_arr)

    res = minimize(nll, np.zeros(X_dm.shape[1], dtype=float), jac=grad, method="BFGS")
    if warn_on_fail and not res.success:
        warnings.warn(
            f"Unpenalized logistic fit did not fully converge (status={res.status}: {res.message}).",
            RuntimeWarning,
            stacklevel=2,
        )
    return -float(res.fun), res.x


def _pboot_chunk(
    X0: np.ndarray,
    X1: np.ndarray,
    p0: np.ndarray,
    obs: float,
    draw_seeds: list[np.random.SeedSequence],
) -> tuple[int, int]:
    ge = 0
    valid = 0
    n = len(p0)
    for ss in draw_seeds:
        rng = np.random.default_rng(ss)
        yb = (rng.random(n) < p0).astype(float)
        n_pos = int(yb.sum())
        if n_pos == 0 or n_pos == n:
            continue
        ll0, _ = logit_llf(X0, yb, warn_on_fail=False)
        ll1, _ = logit_llf(X1, yb, warn_on_fail=False)
        valid += 1
        if max(0.0, 2.0 * (ll1 - ll0)) >= obs - 1e-12:
            ge += 1
    return ge, valid


def param_boot_lrt(
    X_null: np.ndarray,
    x_add: np.ndarray,
    y: np.ndarray,
    n_boot: int = 5000,
    seed: int = 0,
    n_jobs: int = 1,
) -> dict[str, float]:
    """1-df nested logistic LRT with finite-sample parametric bootstrap calibration.

    Test statistic: Delta D = max(0, 2 * (ll_full - ll_null)).
    Calibrated p-value uses valid non-degenerate bootstrap draws: (r + 1) / (n_valid + 1).
    """
    X0 = np.asarray(X_null, dtype=float)
    if X0.ndim == 1:
        X0 = X0[:, None]
    x_new = np.asarray(x_add, dtype=float).reshape(-1, 1)
    y_arr = np.asarray(y, dtype=float)

    if X0.shape[0] != y_arr.size or x_new.shape[0] != y_arr.size:
        raise ValueError("X_null, x_add, and y must share the same number of rows.")
    if not set(np.unique(y_arr).tolist()) <= {0.0, 1.0} or np.unique(y_arr).size < 2:
        raise ValueError("y must contain both binary classes 0 and 1.")

    ll0, w0 = logit_llf(X0, y_arr, warn_on_fail=True)
    X1 = np.column_stack([X0, x_new])
    ll1, _ = logit_llf(X1, y_arr, warn_on_fail=True)
    obs = max(0.0, 2.0 * (ll1 - ll0))
    p_chi2 = float(st.chi2.sf(obs, df=1))

    z0 = np.clip(np.column_stack([np.ones(len(y_arr), dtype=float), X0]) @ w0, -30.0, 30.0)
    p0 = expit(z0)

    if n_boot <= 0:
        return {"ddev": float(obs), "p_chi2": p_chi2, "p_pboot": float("nan"), "n_valid": 0.0}

    draw_seeds = [np.random.SeedSequence([int(seed), int(k)]) for k in range(n_boot)]
    workers = max(1, min(int(n_jobs), n_boot))
    if workers == 1:
        ge_total, valid_total = _pboot_chunk(X0, X1, p0, obs, draw_seeds)
    else:
        chunks = [draw_seeds[i::workers] for i in range(workers)]
        results = Parallel(n_jobs=workers, backend="loky")(
            delayed(_pboot_chunk)(X0, X1, p0, obs, ch) for ch in chunks
        )
        ge_total = sum(r[0] for r in results)
        valid_total = sum(r[1] for r in results)

    p_pboot = (ge_total + 1) / (valid_total + 1) if valid_total > 0 else float("nan")
    return {
        "ddev": float(obs),
        "p_chi2": p_chi2,
        "p_pboot": float(p_pboot),
        "n_valid": float(valid_total),
    }
