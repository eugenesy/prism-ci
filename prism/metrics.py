"""Operating-point thresholds, Clopper-Pearson and bootstrap CIs, Platt scaling, and calibration."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_curve

from prism.stats import _stratified_boot_indices


def _finite_roc(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=int)
    s_arr = np.asarray(score, dtype=float)
    fpr, tpr, thr = roc_curve(y_arr, s_arr)
    finite = np.isfinite(thr)
    if not finite.any():
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([float(np.max(s_arr)), float(np.min(s_arr))])
    return fpr[finite], tpr[finite], thr[finite]


def threshold_at_sensitivity(y: np.ndarray, score: np.ndarray, target: float = 0.8) -> float:
    """Select the finite threshold achieving sensitivity >= target with maximum specificity."""
    fpr, tpr, thr = _finite_roc(y, score)
    ok = tpr >= target
    if not ok.any():
        return float(np.min(np.asarray(score, dtype=float)))
    return float(thr[ok][np.argmax(1.0 - fpr[ok])])


def threshold_at_specificity(y: np.ndarray, score: np.ndarray, target: float = 0.8) -> float:
    """Select the finite threshold achieving specificity >= target with maximum sensitivity."""
    fpr, tpr, thr = _finite_roc(y, score)
    ok = (1.0 - fpr) >= target
    if not ok.any():
        return float(np.max(np.asarray(score, dtype=float)))
    return float(thr[ok][np.argmax(tpr[ok])])


def threshold_youden(y: np.ndarray, score: np.ndarray) -> float:
    """Select the finite threshold maximizing Youden's J statistic (sensitivity + specificity - 1)."""
    fpr, tpr, thr = _finite_roc(y, score)
    return float(thr[int(np.argmax(tpr - fpr))])


def clopper_pearson_ci(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson confidence interval for a binomial proportion x/n."""
    if n <= 0:
        return (float("nan"), float("nan"))
    if x < 0 or x > n:
        raise ValueError(f"Expected 0 <= x <= n, got x={x}, n={n}.")
    lo = 0.0 if x == 0 else float(beta.ppf(alpha / 2.0, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1.0 - alpha / 2.0, x + 1, n - x))
    return (lo, hi)


def stratified_bootstrap_operating_point_ci(
    y: np.ndarray,
    pred: np.ndarray,
    folds: np.ndarray | None = None,
    n_boot: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, tuple[float, float]]:
    """Stratified bootstrap percentile CIs for operating-point metrics with exact boundary fallback.

    Computes percentile CIs for ``sensitivity``, ``specificity``, and ``balanced_accuracy`` over
    stratified bootstrap draws. When observed sensitivity or specificity lies on the ``0.0`` or
    ``1.0`` boundary, returns the exact Clopper-Pearson interval instead.
    """
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(pred, dtype=int)
    f_arr = None if folds is None else np.asarray(folds)

    tp = int(((p_arr == 1) & (y_arr == 1)).sum())
    fn = int(((p_arr == 0) & (y_arr == 1)).sum())
    tn = int(((p_arr == 0) & (y_arr == 0)).sum())
    fp = int(((p_arr == 1) & (y_arr == 0)).sum())
    n_pos = tp + fn
    n_neg = tn + fp
    sens = tp / n_pos if n_pos > 0 else float("nan")
    spec = tn / n_neg if n_neg > 0 else float("nan")

    sens_draws: list[float] = []
    spec_draws: list[float] = []
    bal_draws: list[float] = []
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        for _ in range(n_boot):
            idx = _stratified_boot_indices(y_arr, f_arr, rng)
            yb = y_arr[idx]
            pb = p_arr[idx]
            tp_b = int(((pb == 1) & (yb == 1)).sum())
            fn_b = int(((pb == 0) & (yb == 1)).sum())
            tn_b = int(((pb == 0) & (yb == 0)).sum())
            fp_b = int(((pb == 1) & (yb == 0)).sum())
            pos_b = tp_b + fn_b
            neg_b = tn_b + fp_b
            s_b = tp_b / pos_b if pos_b > 0 else None
            sp_b = tn_b / neg_b if neg_b > 0 else None
            if s_b is not None:
                sens_draws.append(s_b)
            if sp_b is not None:
                spec_draws.append(sp_b)
            if s_b is not None and sp_b is not None:
                bal_draws.append(0.5 * (s_b + sp_b))

    pcts = [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]

    def _pct_ci(draws: list[float]) -> tuple[float, float]:
        if not draws:
            return (float("nan"), float("nan"))
        lo, hi = np.percentile(draws, pcts)
        return (float(lo), float(hi))

    if n_pos == 0:
        sens_ci = (float("nan"), float("nan"))
    elif sens == 0.0 or sens == 1.0:
        sens_ci = clopper_pearson_ci(tp, n_pos, alpha)
    else:
        sens_ci = _pct_ci(sens_draws)

    if n_neg == 0:
        spec_ci = (float("nan"), float("nan"))
    elif spec == 0.0 or spec == 1.0:
        spec_ci = clopper_pearson_ci(tn, n_neg, alpha)
    else:
        spec_ci = _pct_ci(spec_draws)

    return {
        "sensitivity": sens_ci,
        "specificity": spec_ci,
        "balanced_accuracy": _pct_ci(bal_draws),
    }


def operating_point_metrics(
    y: np.ndarray,
    score: np.ndarray,
    threshold: float,
    ci_method: str = "clopper_pearson",
    folds: np.ndarray | None = None,
    n_boot: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Compute binary screening metrics and confidence intervals at a threshold.

    Uses ``ci_method="clopper_pearson"`` as the fast default. The manuscript reports
    ``ci_method="bootstrap"`` (10,000 stratified bootstrap draws for non-boundary proportions with
    exact Clopper-Pearson fallback at ``0``/``1`` boundaries), which also returns
    ``balanced_accuracy_ci``.
    """
    if ci_method not in {"clopper_pearson", "bootstrap"}:
        raise ValueError(
            f"Unsupported ci_method {ci_method!r}; expected 'clopper_pearson' or 'bootstrap'."
        )

    y_arr = np.asarray(y, dtype=int)
    pred = (np.asarray(score, dtype=float) >= float(threshold)).astype(int)

    tp = int(((pred == 1) & (y_arr == 1)).sum())
    fn = int(((pred == 0) & (y_arr == 1)).sum())
    tn = int(((pred == 0) & (y_arr == 0)).sum())
    fp = int(((pred == 1) & (y_arr == 0)).sum())

    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
    bal_acc = 0.5 * (sens + spec) if np.isfinite(sens) and np.isfinite(spec) else float("nan")
    f1_imp = float(f1_score(y_arr, pred, pos_label=1, zero_division=0))
    macro_f1 = float(f1_score(y_arr, pred, average="macro", zero_division=0))

    if ci_method == "bootstrap":
        cis = stratified_bootstrap_operating_point_ci(
            y_arr, pred, folds=folds, n_boot=n_boot, seed=seed, alpha=alpha
        )
        out = {
            "threshold": float(threshold),
            "sensitivity": float(sens),
            "sensitivity_ci": cis["sensitivity"],
            "specificity": float(spec),
            "specificity_ci": cis["specificity"],
            "ppv": float(ppv),
            "npv": float(npv),
            "balanced_accuracy": float(bal_acc),
            "balanced_accuracy_ci": cis["balanced_accuracy"],
            "f1_impaired": f1_imp,
            "macro_f1": macro_f1,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }
        return out

    return {
        "threshold": float(threshold),
        "sensitivity": float(sens),
        "sensitivity_ci": clopper_pearson_ci(tp, tp + fn, alpha),
        "specificity": float(spec),
        "specificity_ci": clopper_pearson_ci(tn, tn + fp, alpha),
        "ppv": float(ppv),
        "npv": float(npv),
        "balanced_accuracy": float(bal_acc),
        "f1_impaired": f1_imp,
        "macro_f1": macro_f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def bayes_ppv_npv(sens: float, spec: float, prevalence: float) -> tuple[float, float]:
    """Compute Bayes-adjusted PPV and NPV at an assumed target prevalence."""
    prev = float(prevalence)
    if not (0.0 < prev < 1.0):
        raise ValueError(f"prevalence must lie in (0, 1), got {prevalence}.")
    p_pos = sens * prev + (1.0 - spec) * (1.0 - prev)
    p_neg = (1.0 - sens) * prev + spec * (1.0 - prev)
    ppv = (sens * prev) / p_pos if p_pos > 0.0 else float("nan")
    npv = (spec * (1.0 - prev)) / p_neg if p_neg > 0.0 else float("nan")
    return (float(ppv), float(npv))


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


def fit_platt(y_train: np.ndarray, score_train: np.ndarray) -> LogisticRegression:
    """Fit Platt recalibration via logistic regression (C=1e6, lbfgs) on clipped logits."""
    lp = _logit(score_train)[:, None]
    y_arr = np.asarray(y_train, dtype=int)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(lp, y_arr)
    return model


def apply_platt(model: LogisticRegression, scores: np.ndarray) -> np.ndarray:
    """Transform probabilities or scores with a fitted Platt recalibration model."""
    return model.predict_proba(_logit(scores)[:, None])[:, 1]


def prevalence_reweight(y: np.ndarray, target_prev: float) -> np.ndarray:
    """Compute prevalence-ratio importance weights summing to len(y).

    Maps observed prevalence p_obs to target_prev using w_1 = target_prev / p_obs and
    w_0 = (1 - target_prev) / (1 - p_obs).
    """
    y_arr = np.asarray(y, dtype=int)
    p_obs = float(y_arr.mean())
    if p_obs <= 0.0 or p_obs >= 1.0:
        raise ValueError("Both classes must be present to compute prevalence-ratio weights.")
    if not (0.0 < target_prev < 1.0):
        raise ValueError(f"target_prev must lie in (0, 1), got {target_prev}.")
    w1 = target_prev / p_obs
    w0 = (1.0 - target_prev) / (1.0 - p_obs)
    return np.where(y_arr == 1, w1, w0).astype(float)


def calibration_metrics(
    y: np.ndarray,
    probs: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute Brier score, logistic calibration slope/intercept, and CITL (with damped Newton)."""
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    w = np.ones_like(y_arr) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if w.shape != y_arr.shape:
        raise ValueError("sample_weight must have the same shape as y.")

    lp = np.log(p_arr / (1.0 - p_arr))
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(lp[:, None], y_arr.astype(int), sample_weight=w)

    # Calibration-in-the-large: intercept with logit(p) fixed as offset (slope = 1).
    a = 0.0
    for _ in range(100):
        q = expit(np.clip(lp + a, -30.0, 30.0))
        grad = float(np.sum(w * (y_arr - q)))
        hess = float(np.sum(w * q * (1.0 - q)))
        if hess < 1e-12:
            break
        step = float(np.clip(grad / hess, -5.0, 5.0))
        a += step
        if abs(step) < 1e-10:
            break

    brier = float(brier_score_loss(y_arr.astype(int), p_arr, sample_weight=w))
    return {
        "brier": brier,
        "slope": float(lr.coef_[0, 0]),
        "intercept": float(lr.intercept_[0]),
        "citl": float(a),
    }
