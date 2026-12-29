"""Stage 3: fixed equal-weight arithmetic mean across recall phases (zero searched parameters)."""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from prism.metrics import operating_point_metrics, threshold_at_sensitivity, threshold_at_specificity


def phase_average(phase_scores: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Average winning per-phase probabilities equally across all configured recall phases."""
    phases = list(dict.fromkeys(phase_scores["phase"].tolist()))
    grouped = phase_scores.groupby(["split", "subject"], sort=False)
    if not ((grouped["phase"].nunique() == len(phases)).all() and (grouped.size() == len(phases)).all()):
        raise ValueError("Every participant must have exactly one score per recall phase.")
    if not (grouped["y"].nunique() == 1).all():
        raise ValueError("Participant labels differ across recall phases.")

    averaged = grouped.agg(y=("y", "first"), score=("score", "mean")).reset_index()
    averaged["phase"] = "phaseavg"
    averaged = averaged[["subject", "y", "phase", "split", "score"]]

    lo = averaged[averaged["split"] == "loso"]
    ho = averaged[averaged["split"] == "heldout"]
    tau_sens80 = threshold_at_sensitivity(lo["y"].to_numpy(), lo["score"].to_numpy(), 0.8)
    tau_spec80 = threshold_at_specificity(lo["y"].to_numpy(), lo["score"].to_numpy(), 0.8)

    m_sens80 = operating_point_metrics(ho["y"].to_numpy(), ho["score"].to_numpy(), tau_sens80)
    m_spec80 = operating_point_metrics(ho["y"].to_numpy(), ho["score"].to_numpy(), tau_spec80)
    row = {
        "phases": ";".join(phases),
        "n_phases": len(phases),
        "loso_auroc": float(roc_auc_score(lo["y"], lo["score"])),
        "held_auroc": float(roc_auc_score(ho["y"], ho["score"])),
        "sens80_threshold": tau_sens80,
        "sens80_held_spec": m_sens80["specificity"],
        "spec80_threshold": tau_spec80,
        "spec80_held_sens": m_spec80["sensitivity"],
        "held_macro_f1": float(
            f1_score(ho["y"], (ho["score"] >= 0.5).astype(int), average="macro", zero_division=0)
        ),
    }
    return row, averaged
