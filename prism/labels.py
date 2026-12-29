"""Alternative MoCA outcome definitions for reference-standard sensitivity analyses."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml


def load_labels_config(path: str | Path) -> dict:
    """Load a MoCA label configuration YAML."""
    p = Path(path)
    if not p.is_file():
        repo_rel = Path(__file__).resolve().parents[1] / p
        if repo_rel.is_file():
            p = repo_rel
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def make_labels(
    table: pd.DataFrame,
    cutoff: int = 26,
    operator: str = "<",
    edu_rule: tuple[int, int] | None = None,
    exclude_below: int | None = None,
    moca_col: str = "moca",
    edu_col: str = "education",
) -> pd.Series:
    """Construct binary impairment labels (1 = impaired) from MoCA scores.

    Args:
        table: DataFrame indexed by participant ID.
        cutoff: Threshold value (e.g., 26 with operator '<', or 24 with '<=').
        operator: '<' or '<='.
        edu_rule: Optional (max_years, bonus_points) adding bonus_points if education <= max_years.
        exclude_below: Optional minimum MoCA score; rows strictly below are dropped.
    """
    t = table.copy()
    if exclude_below is not None:
        t = t[t[moca_col] >= exclude_below]

    needed = [moca_col] + ([edu_col] if edu_rule is not None else [])
    missing = int(t[needed].isna().any(axis=1).sum())
    if missing > 0:
        raise ValueError(f"{missing} participants have missing values in {needed}.")

    score = t[moca_col].astype(float)
    if edu_rule is not None:
        max_years, bonus = edu_rule
        score = score + (t[edu_col].astype(float) <= float(max_years)).astype(float) * float(bonus)

    if operator == "<":
        return (score < float(cutoff)).astype(int)
    if operator == "<=":
        return (score <= float(cutoff)).astype(int)
    raise ValueError(f"Unsupported operator {operator!r}; expected '<' or '<='.")


def arm_rule(lcfg: dict, arm: str) -> dict:
    """Validate and resolve one named label arm from labels_moca.yaml."""
    arms = lcfg.get("arms", {})
    if arm not in arms:
        raise KeyError(f"Unknown label arm {arm!r}. Available: {sorted(arms)}")
    spec = arms[arm]
    op = spec.get("operator", "<")
    if op not in ("<", "<="):
        raise ValueError(f"Label arm {arm!r}: invalid operator {op!r}.")
    edu_rule = None
    if spec.get("education_adjust", False):
        r = lcfg["education_rule"]
        edu_rule = (int(r["max_years"]), int(r["points"]))
    return {
        "cutoff": int(spec["cutoff"]),
        "operator": op,
        "edu_rule": edu_rule,
        "exclude_below": int(spec["exclude_below"]) if spec.get("exclude_below") is not None else None,
    }


def arm_labels(lcfg: dict, arm: str, subjects) -> pd.Series:
    """Compute binary labels for `subjects` using the configured MoCA sensitivity arm."""
    src = pd.read_csv(lcfg["source"], dtype={lcfg["id_column"]: str})
    cols = lcfg["columns"]
    t = src.set_index(lcfg["id_column"])
    subj_list = [str(s) for s in subjects]
    missing = len(set(subj_list) - set(t.index))
    if missing > 0:
        raise ValueError(f"Label source is missing {missing} requested participant IDs.")
    rule = arm_rule(lcfg, arm)
    data = {"moca": t.loc[subj_list, cols["moca"]].to_numpy(dtype=float)}
    if rule["edu_rule"] is not None:
        data["education"] = t.loc[subj_list, cols["education"]].to_numpy(dtype=float)
    sub = pd.DataFrame(data, index=subj_list)
    return make_labels(
        sub,
        cutoff=rule["cutoff"],
        operator=rule["operator"],
        edu_rule=rule["edu_rule"],
        exclude_below=rule["exclude_below"],
    )
