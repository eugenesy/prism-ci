"""Operating-point thresholds, exact Clopper-Pearson CIs, Platt scaling, and calibration."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_curve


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


def operating_point_metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """Compute binary screening metrics and exact Clopper-Pearson 95% CIs at a threshold."""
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

    return {
        "threshold": float(threshold),
        "sensitivity": float(sens),
        "sensitivity_ci": clopper_pearson_ci(tp, tp + fn),
        "specificity": float(spec),
        "specificity_ci": clopper_pearson_ci(tn, tn + fp),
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
