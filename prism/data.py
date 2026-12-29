"""NPZ dataset loading for PRISM-CI branches (A, V, H) with strict schema validation."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from prism.labels import arm_labels, load_labels_config

BRANCH_STREAMS: dict[str, tuple[tuple[str, str], ...]] = {
    "A": (("audio", "X_audio"),),
    "V": (("video", "X_video"),),
    "H": (("whisper", "X_whisper"), ("avhubert", "X_avhubert")),
}

STREAM_META: dict[str, tuple[str, str]] = {
    "audio": ("A", "X_audio"),
    "video": ("V", "X_video"),
    "whisper": ("H", "X_whisper"),
    "avhubert": ("H", "X_avhubert"),
}


def resolve_streams(branches: list[str] | tuple[str, ...]) -> list[tuple[str, str, str]]:
    """Expand branch specs ('A', 'V', 'H') or stream names into (stream, branch, npz_key)."""
    if not branches:
        raise ValueError("Config 'branches' must be non-empty.")
    resolved: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for item in branches:
        if item in BRANCH_STREAMS:
            for stream_name, npz_key in BRANCH_STREAMS[item]:
                if stream_name not in seen:
                    seen.add(stream_name)
                    resolved.append((stream_name, item, npz_key))
        elif item in STREAM_META:
            branch_group, npz_key = STREAM_META[item]
            if item not in seen:
                seen.add(item)
                resolved.append((item, branch_group, npz_key))
        else:
            raise ValueError(
                f"Unknown branch or stream {item!r}. Expected a subset of "
                "['A', 'V', 'H'] or ['audio', 'video', 'whisper', 'avhubert']. "
                "See data/README.md for the expected input schema."
            )
    return resolved


def load_phase(
    cfg: dict,
    phase: str,
    npz_pattern_override: str | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Load one recall phase NPZ using allow_pickle=False.

    Returns (X_by_stream, y, subjects) where y is 1-D binary int in {0, 1} and subjects
    is a 1-D string array with unique participant identifiers.
    """
    pattern = npz_pattern_override if npz_pattern_override is not None else cfg["npz_pattern"]
    path = Path(cfg["data_root"]) / pattern.format(phase=phase)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing phase NPZ for {phase!r}: {path}. See data/README.md for required layout."
        )

    with np.load(path, allow_pickle=False) as d:
        available = set(d.files)
        for req in ("subjects", "y"):
            if req not in available:
                raise ValueError(
                    f"{path}: missing required key {req!r}. Available keys: {sorted(available)}. "
                    "See data/README.md."
                )

        subjects = np.asarray(d["subjects"], dtype=str)
        if subjects.ndim != 1 or subjects.size == 0:
            raise ValueError(f"{path}: 'subjects' must be a non-empty 1-D string array.")
        if len(set(subjects.tolist())) != len(subjects):
            raise ValueError(f"{path}: duplicate participant IDs found in 'subjects'.")

        y_raw = np.asarray(d["y"])
        if y_raw.shape != subjects.shape:
            raise ValueError(
                f"{path}: 'y' shape {y_raw.shape} does not match 'subjects' shape {subjects.shape}."
            )

        stream_specs = resolve_streams(cfg["branches"])
        X: dict[str, np.ndarray] = {}
        for stream_name, _, npz_key in stream_specs:
            if npz_key not in available:
                raise ValueError(
                    f"{path}: missing feature key {npz_key!r} required for stream {stream_name!r}. "
                    f"Available keys: {sorted(available)}. See data/README.md."
                )
            arr = np.asarray(d[npz_key])
            if not np.issubdtype(arr.dtype, np.floating):
                arr = arr.astype(np.float64)
            if arr.ndim != 2 or arr.shape[0] != subjects.size:
                raise ValueError(
                    f"{path}: {npz_key!r} must have shape ({subjects.size}, D), got {arr.shape}."
                )
            X[stream_name] = arr

    lab = cfg.get("labels", {"source": "npz"})
    if lab["source"] == "moca":
        y_series = arm_labels(load_labels_config(lab["config"]), lab["arm"], subjects)
        pos = {str(s): i for i, s in enumerate(subjects.tolist())}
        keep_idx = np.array([pos[str(s)] for s in y_series.index.tolist()], dtype=int)
        subjects = subjects[keep_idx]
        X = {name: arr[keep_idx] for name, arr in X.items()}
        y = y_series.to_numpy(dtype=int)
    else:
        y = y_raw.astype(int)

    uniq = set(np.unique(y).tolist())
    if not uniq <= {0, 1}:
        raise ValueError(f"{path}: labels must be binary {{0, 1}}, got {sorted(uniq)}.")
    return X, y, subjects
