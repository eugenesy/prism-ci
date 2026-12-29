"""YAML configuration loading and input-consistency checks."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from prism.data import resolve_streams
from prism.fusion import RULES
from prism.labels import arm_rule, load_labels_config

REQUIRED_KEYS: tuple[str, ...] = (
    "data_root",
    "run_root",
    "run_tag",
    "phases",
    "branches",
    "models",
    "npz_pattern",
    "splits_pattern",
    "labels",
    "n_jobs",
    "seed",
)


def load_config(path: str | Path) -> dict:
    """Load and validate a PRISM-CI YAML configuration."""
    p = Path(path)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{p}: configuration must be a YAML mapping.")
    for key in REQUIRED_KEYS:
        if key not in cfg:
            raise KeyError(f"{p}: missing required configuration key {key!r}.")

    resolve_streams(cfg["branches"])
    if not cfg["phases"]:
        raise ValueError(f"{p}: 'phases' must be non-empty.")

    lab = cfg["labels"]
    if lab != {"source": "npz"}:
        if not (
            isinstance(lab, dict)
            and lab.get("source") == "moca"
            and set(lab) == {"source", "config", "arm"}
        ):
            raise ValueError(
                f"{p}: 'labels' must be {{source: npz}} or {{source: moca, config, arm}}."
            )
        arm_rule(load_labels_config(lab["config"]), lab["arm"])

    if not isinstance(cfg["seed"], int) or isinstance(cfg["seed"], bool):
        raise ValueError(f"{p}: 'seed' must be an integer.")
    if not isinstance(cfg["n_jobs"], int) or cfg["n_jobs"] < 1:
        raise ValueError(f"{p}: 'n_jobs' must be a positive integer.")

    s2 = cfg.get("stage2", {})
    if not isinstance(s2, dict) or not (set(s2) <= {"strategy", "rule"}):
        raise ValueError(f"{p}: invalid 'stage2' keys: {sorted(s2) if isinstance(s2, dict) else s2!r}.")
    if s2.get("strategy", "search") not in ("search", "all", "top1"):
        raise ValueError(f"{p}: invalid stage2.strategy {s2.get('strategy')!r}.")
    if s2.get("rule", "search") not in ("search", *RULES):
        raise ValueError(f"{p}: invalid stage2.rule {s2.get('rule')!r}.")

    s3 = cfg.get("stage3", {})
    if not isinstance(s3, dict) or not (set(s3) <= {"mode", "top_k", "stack_c"}):
        raise ValueError(f"{p}: invalid 'stage3' keys.")
    if s3.get("mode", "phaseavg") not in ("phaseavg", "adaptive_search", "logistic_stack"):
        raise ValueError(f"{p}: invalid stage3.mode {s3.get('mode')!r}.")

    if "permute_labels" in cfg:
        if not isinstance(cfg["permute_labels"], int) or isinstance(cfg["permute_labels"], bool):
            raise ValueError(f"{p}: 'permute_labels' must be an integer seed.")
        if "stage1_from" in cfg:
            raise ValueError(f"{p}: 'permute_labels' cannot be combined with 'stage1_from'.")

    if "inner_cv_audio" in cfg and cfg["inner_cv_audio"] not in ("loso", "kfold", "kfold10"):
        raise ValueError(f"{p}: 'inner_cv_audio' must be 'loso', 'kfold', or 'kfold10'.")
    if "inner_cv_folds" in cfg:
        val = cfg["inner_cv_folds"]
        if not isinstance(val, int) or isinstance(val, bool) or val < 2:
            raise ValueError(f"{p}: 'inner_cv_folds' must be an integer >= 2.")

    return cfg


def stage1_configs(run_dir: str | Path, label: str = "*") -> list[dict]:
    """Read Stage 1 provenance configurations from a run directory."""
    return [
        json.loads(f.read_text(encoding="utf-8"))["config"]
        for f in sorted(Path(run_dir).glob(f"provenance_{label}_stages1*.json"))
    ]


def input_path(cfg: dict, key: str) -> Path:
    """Resolve `npz_pattern` or `splits_pattern` relative to `data_root`."""
    return (Path(cfg["data_root"]) / cfg[key]).resolve()


def assert_same_inputs(cfg: dict, other: dict, context: str) -> None:
    """Ensure a Stage 1 cache donor matches the target config's data, splits, seed, and inner CV."""
    if cfg.get("permute_labels") != other.get("permute_labels"):
        raise ValueError(
            f"{context}: permute_labels mismatch "
            f"({other.get('permute_labels')!r} vs {cfg.get('permute_labels')!r})."
        )
    if cfg.get("labels") != other.get("labels"):
        raise ValueError(
            f"{context}: labels mismatch ({other.get('labels')!r} vs {cfg.get('labels')!r})."
        )
    for key in ("seed", "inner_cv_audio", "inner_cv_folds"):
        default = 10 if key == "inner_cv_folds" else ("loso" if key == "inner_cv_audio" else None)
        if cfg.get(key, default) != other.get(key, default):
            raise ValueError(
                f"{context}: {key} mismatch ({other.get(key, default)!r} vs {cfg.get(key, default)!r})."
            )
    for key in ("npz_pattern", "splits_pattern"):
        a, b = input_path(cfg, key), input_path(other, key)
        if a != b:
            raise ValueError(f"{context}: {key} mismatch ({b} vs {a}).")
