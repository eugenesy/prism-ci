"""Training-free probability combiners and deterministic configuration ranking."""
from __future__ import annotations

import re
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.stats import rankdata

EPS: float = 1e-9
CombinerFn = Callable[[np.ndarray], np.ndarray]


def _clip(P: np.ndarray) -> np.ndarray:
    return np.clip(P, EPS, 1.0 - EPS)


def _borda(P: np.ndarray) -> np.ndarray:
    """Average rank per stream (ties share mid-rank), scaled to [0, 1], then averaged."""
    P = np.asarray(P, dtype=float)
    if P.ndim != 2:
        raise ValueError(f"Expected 2-D array (n_streams, n_subjects), got shape {P.shape}.")
    n_subjects = P.shape[1]
    if n_subjects <= 1:
        return np.full(n_subjects, 0.5, dtype=float)
    ranks = (rankdata(P, method="average", axis=1) - 1.0) / (n_subjects - 1.0)
    return ranks.mean(axis=0)


RULES: dict[str, CombinerFn] = {
    "F-mean": lambda P: np.asarray(P, dtype=float).mean(axis=0),
    "F-gmean": lambda P: np.exp(np.log(_clip(np.asarray(P, dtype=float))).mean(axis=0)),
    "F-hmean": lambda P: (
        np.asarray(P, dtype=float).shape[0]
        / np.sum(1.0 / _clip(np.asarray(P, dtype=float)), axis=0)
    ),
    "F-median": lambda P: np.median(np.asarray(P, dtype=float), axis=0),
    "F-max": lambda P: np.asarray(P, dtype=float).max(axis=0),
    "F-powmean2": lambda P: np.sqrt((np.asarray(P, dtype=float) ** 2).mean(axis=0)),
    "F-borda": _borda,
    "F-vote": lambda P: (np.asarray(P, dtype=float) >= 0.5).astype(float).mean(axis=0),
    "F-min": lambda P: np.asarray(P, dtype=float).min(axis=0),
}

RULE_ORDER: tuple[str, ...] = tuple(RULES.keys())


def borda_heldout(H: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Map held-out scores onto each stream's training out-of-fold Borda rank scale.

    Uses strictly training out-of-fold scores (`ref`) so held-out subjects never affect
    each other. Scores below the training minimum map to 0.0 and above the maximum to 1.0.
    Tied reference values are collapsed to their shared average rank before interpolation.
    """
    H = np.asarray(H, dtype=float)
    ref = np.asarray(ref, dtype=float)
    if H.ndim != 2 or ref.ndim != 2:
        raise ValueError("H and ref must both be 2-D arrays of shape (n_streams, n_subjects).")
    if H.shape[0] != ref.shape[0]:
        raise ValueError(f"Stream count mismatch: H has {H.shape[0]}, ref has {ref.shape[0]}.")
    if not (np.isfinite(H).all() and np.isfinite(ref).all()):
        raise ValueError("borda_heldout received non-finite values in H or ref.")

    if ref.shape[1] <= 1:
        return np.full(H.shape[1], 0.5, dtype=float)

    n_train = ref.shape[1]
    mapped = []
    for h_row, r_row in zip(H, ref):
        s_sorted = np.sort(r_row)
        f_sorted = (rankdata(s_sorted, method="average") - 1.0) / (n_train - 1.0)
        s_unique, first_idx = np.unique(s_sorted, return_index=True)
        f_unique = f_sorted[first_idx]
        if s_unique.size == 1:
            mapped.append(np.full(h_row.shape, 0.5, dtype=float))
        else:
            mapped.append(np.interp(h_row, s_unique, f_unique, left=0.0, right=1.0))
    return np.stack(mapped, axis=0).mean(axis=0)


def fuse_heldout(name: str, H: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Apply a training-free combiner to held-out probabilities (`ref` used for F-borda)."""
    if name not in RULES:
        raise ValueError(f"Unknown fusion rule {name!r}; expected one of {list(RULE_ORDER)}.")
    if name == "F-borda":
        return borda_heldout(H, ref)
    return RULES[name](np.asarray(H, dtype=float))


def dedupe(subsets: Iterable[tuple[str, list[int]]]) -> list[tuple[str, list[int]]]:
    """Drop subsets whose index set duplicates an earlier subset, preserving order."""
    seen: set[frozenset[int]] = set()
    out: list[tuple[str, list[int]]] = []
    for label, idx in subsets:
        key = frozenset(idx)
        if key not in seen:
            seen.add(key)
            out.append((label, list(idx)))
    return out


def rules_for(k: int, rules: dict[str, CombinerFn] = RULES) -> dict[str, CombinerFn]:
    """Return applicable combiners for a K-stream subset.

    For K == 1 only F-mean is evaluated. For K == 2, F-median equals F-mean identically
    and is omitted to avoid redundant evaluations.
    """
    if k < 1:
        raise ValueError(f"Subset size must be >= 1, got {k}.")
    if k == 1:
        return {"F-mean": rules["F-mean"]}
    if k == 2:
        return {name: fn for name, fn in rules.items() if name != "F-median"}
    return dict(rules)


def _sel_order(label: str) -> int:
    match_stage = re.match(r"S(\d+)", label)
    match_top = re.search(r"top(\d+)", label)
    s_num = int(match_stage.group(1)) if match_stage else 99
    k_num = int(match_top.group(1)) if match_top else 999
    return s_num * 1000 + k_num


def rank_configs(
    df: pd.DataFrame,
    auc_col: str,
    k_col: str,
    rule_col: str,
    sel_col: str,
) -> pd.DataFrame:
    """Deterministic ranking: AUROC desc, fewer streams, rule order, selection order."""
    keys = pd.DataFrame(
        {
            "a": -df[auc_col].astype(float),
            "n": df[k_col].astype(int),
            "r": df[rule_col].map(RULE_ORDER.index),
            "s": df[sel_col].map(_sel_order),
        },
        index=df.index,
    )
    order = keys.sort_values(["a", "n", "r", "s"], kind="mergesort").index
    return df.loc[order].reset_index(drop=True)
