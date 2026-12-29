"""Stratified participant-level cross-validation split utilities (pickle-free NPZ)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold


def make_folds(
    subjects: np.ndarray | list[str],
    y: np.ndarray | list[int],
    n_folds: int = 10,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create stratified K-fold participant splits returning (train_ids, heldout_ids)."""
    subj_arr = np.asarray(subjects, dtype=str)
    y_arr = np.asarray(y, dtype=int)
    if subj_arr.ndim != 1 or subj_arr.shape != y_arr.shape:
        raise ValueError("subjects and y must be matching 1-D arrays.")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [(subj_arr[tr_idx], subj_arr[ho_idx]) for tr_idx, ho_idx in skf.split(subj_arr, y_arr)]


def save_folds(
    folds: list[tuple[np.ndarray, np.ndarray]],
    out_dir: str | Path,
    pattern: str = "fold_{fold}.npz",
) -> list[Path]:
    """Save splits as fixed-width Unicode NPZ files compatible with allow_pickle=False."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for k, (tr_ids, ho_ids) in enumerate(folds):
        p = dest / pattern.format(fold=k)
        np.savez(
            p,
            train_ids=np.asarray(tr_ids, dtype=str),
            heldout_ids=np.asarray(ho_ids, dtype=str),
        )
        paths.append(p)
    return paths


def load_fold(cfg: dict, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Load fold k participant IDs with allow_pickle=False and verify disjointness."""
    path = Path(cfg["data_root"]) / cfg["splits_pattern"].format(fold=k)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing split file for fold {k}: {path}. See data/README.md for expected format."
        )
    with np.load(path, allow_pickle=False) as d:
        tr = np.asarray(d["train_ids"], dtype=str)
        ho = np.asarray(d["heldout_ids"], dtype=str)
    if set(tr.tolist()) & set(ho.tolist()):
        raise ValueError(f"Fold {k} contains overlapping train and held-out participant IDs.")
    return tr, ho
