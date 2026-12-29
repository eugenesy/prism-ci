"""CLI entry point for the PRISM-CI cross-phase multimodal ensemble pipeline.

Examples:
    python -m prism.run --config configs/prism_ci.yaml --fold 0
    python -m prism.run --config configs/prism_ci.yaml --all-folds
    python -m prism.run --config configs/prism_ci.yaml --all-folds --holdout-npz "{phase}_holdout.npz"
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import numpy as np
import pandas as pd

from prism.ablations import adaptive_cross_phase_search, logistic_stack_fold
from prism.config import assert_same_inputs, load_config, stage1_configs
from prism.data import resolve_streams
from prism.metrics import (
    apply_platt,
    calibration_metrics,
    fit_platt,
    operating_point_metrics,
    prevalence_reweight,
    threshold_at_sensitivity,
    threshold_at_specificity,
    threshold_youden,
)
from prism.phase_average import phase_average
from prism.stage1 import run_stage1_fold, run_stage1_refit
from prism.stage2 import score_phase_winner, sweep_phase, write_stage2
from prism.stats import stratified_bootstrap_auroc_ci, within_fold_rank

TRACKED_PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "lightgbm", "xgboost", "joblib")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def write_provenance(
    cfg: dict,
    label: str,
    stages: list[int],
    repo_dir: Path | None = None,
) -> Path:
    """Write execution provenance JSON; gracefully records None if outside a git checkout."""
    target = Path(__file__).resolve().parents[1] if repo_dir is None else Path(repo_dir)
    git_sha: str | None = None
    git_dirty: bool | None = None
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=target,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=target,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        git_sha = sha or None
        git_dirty = bool(status)
    except (FileNotFoundError, subprocess.CalledProcessError, OSError):
        git_sha = None
        git_dirty = None

    pkg_versions = {}
    for pkg in TRACKED_PACKAGES:
        try:
            pkg_versions[pkg] = version(pkg)
        except Exception:
            pkg_versions[pkg] = None

    out = Path(cfg["run_root"]) / cfg["run_tag"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"provenance_{label}_stages{''.join(map(str, stages))}.json"
    path.write_text(
        json.dumps(
            {
                "run_tag": cfg["run_tag"],
                "split": label,
                "stages": list(stages),
                "git_sha": git_sha,
                "git_dirty": git_dirty,
                "python": platform.python_version(),
                "packages": pkg_versions,
                "threads": {v: os.environ.get(v) for v in THREAD_VARS},
                "config": cfg,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def load_caches(cfg: dict, label: str) -> dict[str, dict]:
    """Load Stage 1 caches (optionally from `stage1_from`) restricted to configured branches."""
    donor_tag = cfg.get("stage1_from", cfg["run_tag"])
    cache_dir = Path(cfg["run_root"]) / donor_tag / "stage1" / label
    if cfg.get("stage1_from"):
        for src_cfg in stage1_configs(cache_dir.parents[1], label):
            assert_same_inputs(cfg, src_cfg, f"stage1_from={donor_tag} {label}")

    keep_streams = resolve_streams(cfg["branches"])
    keep_keys: set[tuple[str, str]] = set()
    for stream_name, branch_group, _ in keep_streams:
        if branch_group == "H":
            keep_keys.add((f"{stream_name}_lr", "H"))
        else:
            for model_name in cfg["models"]:
                keep_keys.add((model_name, branch_group))

    caches: dict[str, dict] = {}
    for phase in cfg["phases"]:
        path = cache_dir / f"prob_cache_{phase}.pkl"
        if not path.is_file():
            raise FileNotFoundError(f"Missing Stage 1 cache: {path}")
        cache = pickle.loads(path.read_bytes())
        missing = keep_keys - set(cache["preds"].keys())
        if missing:
            raise ValueError(f"{path}: missing required streams {sorted(missing)}.")
        filtered = dict(cache)
        filtered["preds"] = {k: v for k, v in cache["preds"].items() if k in keep_keys}
        filtered["preds_heldout"] = {k: v for k, v in cache["preds_heldout"].items() if k in keep_keys}
        caches[phase] = filtered
    return caches


def run_stages23(
    cfg: dict,
    label: str,
    caches: dict[str, dict],
    stages: list[int],
    write: bool = True,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Run Stage 2 within-phase sweep and Stage 3 cross-phase fusion on one split."""
    s2_cfg = cfg.get("stage2", {})
    s3_cfg = cfg.get("stage3", {})
    s3_mode = s3_cfg.get("mode", "phaseavg")

    tables: dict[str, pd.DataFrame] = {}
    winners: list[dict] = []
    phase_score_parts: list[pd.DataFrame] = []

    for phase in cfg["phases"]:
        table = sweep_phase(
            caches[phase],
            strategy=s2_cfg.get("strategy", "search"),
            rule=s2_cfg.get("rule", "search"),
        )
        tables[phase] = table
        if write and 2 in stages:
            write_stage2(cfg, phase, label, table)
        meta, df_phase = score_phase_winner(caches[phase], table)
        winners.append(meta)
        phase_score_parts.append(df_phase)

    selected_df = pd.DataFrame(winners)
    all_phase_scores = pd.concat(phase_score_parts, ignore_index=True)

    if s3_mode == "adaptive_search":
        summary, fused_scores = adaptive_cross_phase_search(
            caches, tables, top_k=int(s3_cfg.get("top_k", 3))
        )
    elif s3_mode == "logistic_stack":
        phase_cols = list(cfg["phases"])
        grouped = all_phase_scores.groupby(["split", "subject"], sort=False)
        if not ((grouped["phase"].nunique() == len(phase_cols)).all() and (grouped.size() == len(phase_cols)).all()):
            raise ValueError("Every participant must have exactly one score per recall phase.")
        if not (grouped["y"].nunique() == 1).all():
            raise ValueError("Participant labels differ across recall phases.")
        lo_wide = (
            all_phase_scores[all_phase_scores["split"] == "loso"]
            .pivot(index=["subject", "y"], columns="phase", values="score")
            .reset_index()
        )
        ho_wide = (
            all_phase_scores[all_phase_scores["split"] == "heldout"]
            .pivot(index=["subject", "y"], columns="phase", values="score")
            .reset_index()
        )
        s_ho, s_lo = logistic_stack_fold(
            lo_wide[phase_cols].to_numpy(),
            lo_wide["y"].to_numpy(),
            ho_wide[phase_cols].to_numpy(),
            c=float(s3_cfg.get("stack_c", 1.0)),
            inner=True,
        )
        fused_scores = pd.concat(
            [
                lo_wide[["subject", "y"]].assign(phase="logistic_stack", split="loso", score=s_lo),
                ho_wide[["subject", "y"]].assign(phase="logistic_stack", split="heldout", score=s_ho),
            ],
            ignore_index=True,
        )
        summary = {"mode": "logistic_stack", "n_phases": len(phase_cols)}
    else:
        summary, fused_scores = phase_average(all_phase_scores)

    if write and 3 in stages:
        out = Path(cfg["run_root"]) / cfg["run_tag"] / "stage3" / label
        out.mkdir(parents=True, exist_ok=True)
        selected_df.to_csv(out / "selected_configs.csv", index=False)
        fused_scores.to_csv(out / "scores.csv", index=False)
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary, selected_df, fused_scores


def aggregate_cv_run(cfg: dict, n_folds: int, n_boot: int = 10000, seed: int = 0) -> dict:
    """Aggregate completed CV folds into OOF predictions, selected configs, thresholds, and metrics."""
    run_dir = Path(cfg["run_root"]) / cfg["run_tag"]
    oof_parts = []
    sel_parts = []
    thr_by_fold = {"sens80": [], "spec80": [], "youden": []}

    for k in range(n_folds):
        s3_dir = run_dir / "stage3" / f"fold{k}"
        scores = pd.read_csv(s3_dir / "scores.csv", dtype={"subject": str})
        sel = pd.read_csv(s3_dir / "selected_configs.csv")
        sel.insert(0, "fold", k)
        sel_parts.append(sel)

        lo = scores[scores["split"] == "loso"]
        ho = scores[scores["split"] == "heldout"].copy()
        ho.insert(1, "fold", k)
        platt_model = fit_platt(lo["y"].to_numpy(), lo["score"].to_numpy())
        ho["score_platt"] = apply_platt(platt_model, ho["score"].to_numpy())
        oof_parts.append(ho[["subject", "fold", "y", "score", "score_platt"]])

        thr_by_fold["sens80"].append(threshold_at_sensitivity(lo["y"].to_numpy(), lo["score"].to_numpy(), 0.8))
        thr_by_fold["spec80"].append(threshold_at_specificity(lo["y"].to_numpy(), lo["score"].to_numpy(), 0.8))
        thr_by_fold["youden"].append(threshold_youden(lo["y"].to_numpy(), lo["score"].to_numpy()))

    oof_df = pd.concat(oof_parts, ignore_index=True).rename(columns={"score": "score_raw"})
    oof_df["score_rank"] = within_fold_rank(oof_df["score_raw"].to_numpy(), oof_df["fold"].to_numpy())
    # Apply each fold's strictly training-derived threshold to that fold's held-out rows only.
    for op_name in ("sens80", "spec80", "youden"):
        thr_map = {k: float(thr_by_fold[op_name][k]) for k in range(n_folds)}
        oof_df[f"pred_{op_name}"] = (
            oof_df["score_raw"] >= oof_df["fold"].map(thr_map)
        ).astype(int)
    oof_df = oof_df[["subject", "fold", "y", "score_raw", "score_rank", "score_platt", "pred_sens80", "pred_spec80", "pred_youden"]]

    sel_df = pd.concat(sel_parts, ignore_index=True)

    y_all = oof_df["y"].to_numpy(dtype=int)
    f_all = oof_df["fold"].to_numpy(dtype=int)
    auc_rank, rank_lo, rank_hi = stratified_bootstrap_auroc_ci(
        y_all, oof_df["score_rank"].to_numpy(), folds=f_all, n_boot=n_boot, seed=seed
    )
    auc_raw, raw_lo, raw_hi = stratified_bootstrap_auroc_ci(
        y_all, oof_df["score_raw"].to_numpy(), folds=f_all, n_boot=n_boot, seed=seed
    )

    def _fold_local_op(op_name: str) -> dict:
        pred = oof_df[f"pred_{op_name}"].to_numpy(dtype=int)
        metrics = operating_point_metrics(y_all, pred.astype(float), 0.5)
        metrics["threshold"] = float(np.mean(thr_by_fold[op_name]))
        metrics["threshold_median"] = float(np.median(thr_by_fold[op_name]))
        metrics["threshold_summary"] = "mean_across_folds_descriptive"
        return metrics

    thresholds = {
        "sens80": float(np.mean(thr_by_fold["sens80"])),
        "spec80": float(np.mean(thr_by_fold["spec80"])),
        "youden": float(np.mean(thr_by_fold["youden"])),
        "mean": {k: float(np.mean(v)) for k, v in thr_by_fold.items()},
        "median": {k: float(np.median(v)) for k, v in thr_by_fold.items()},
        "fixed05": 0.5,
        "platt05": 0.5,
        "per_fold": thr_by_fold,
        "note": (
            "Pooled CV operating points apply each fold's own training-derived threshold; "
            "top-level values report the fold mean, with both mean and median provided."
        ),
    }
    summary = {
        "n_participants": int(len(oof_df)),
        "n_impaired": int(y_all.sum()),
        "prevalence": float(y_all.mean()),
        "auroc_rank": {"point": auc_rank, "ci_lo": rank_lo, "ci_hi": rank_hi},
        "auroc_raw": {"point": auc_raw, "ci_lo": raw_lo, "ci_hi": raw_hi},
        "operating_points": {
            "sens80": _fold_local_op("sens80"),
            "spec80": _fold_local_op("spec80"),
            "youden": _fold_local_op("youden"),
            "fixed05": operating_point_metrics(y_all, oof_df["score_raw"].to_numpy(), 0.5),
            "platt05": operating_point_metrics(y_all, oof_df["score_platt"].to_numpy(), 0.5),
        },
        "calibration_raw": calibration_metrics(y_all, oof_df["score_raw"].to_numpy()),
        "calibration_platt": calibration_metrics(y_all, oof_df["score_platt"].to_numpy()),
    }

    oof_df.to_csv(run_dir / "oof_predictions.csv", index=False)
    sel_df.to_csv(run_dir / "selected_configs.csv", index=False)
    (run_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    (run_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluate_holdout_refit(
    cfg: dict,
    holdout_npz_pattern: str,
    dev_oof_df: pd.DataFrame | None = None,
    n_boot: int = 10000,
    seed: int = 0,
    stages: list[int] | tuple[int, ...] = (1, 2, 3),
) -> dict:
    """Refit on full development cohort and evaluate frozen on an external hold-out cohort."""
    stage_list = list(stages)
    write_provenance(cfg, "refit", stage_list)
    if 1 in stage_list:
        caches = {p: run_stage1_refit(cfg, p, holdout_npz_pattern, write=True) for p in cfg["phases"]}
    else:
        caches = load_caches(cfg, "refit")
    _, sel_df, scores_df = run_stages23(cfg, "refit", caches, [2, 3], write=True)

    lo = scores_df[scores_df["split"] == "loso"]
    ho = scores_df[scores_df["split"] == "heldout"].copy()
    # Fit both Platt scaling and operating thresholds on pooled outer-CV OOF when available
    # (avoiding Stage 2 selection optimism in refit inner OOF); fall back to `lo` otherwise.
    ref_y = lo["y"].to_numpy(dtype=int) if dev_oof_df is None else dev_oof_df["y"].to_numpy(dtype=int)
    ref_s = (
        lo["score"].to_numpy(dtype=float)
        if dev_oof_df is None
        else dev_oof_df["score_raw"].to_numpy(dtype=float)
    )
    platt_model = fit_platt(ref_y, ref_s)
    ho["score_platt"] = apply_platt(platt_model, ho["score"].to_numpy())
    tau_sens80 = threshold_at_sensitivity(ref_y, ref_s, 0.8)
    tau_spec80 = threshold_at_specificity(ref_y, ref_s, 0.8)
    tau_youden = threshold_youden(ref_y, ref_s)

    y_ho = ho["y"].to_numpy(dtype=int)
    s_ho = ho["score"].to_numpy(dtype=float)
    p_ho = ho["score_platt"].to_numpy(dtype=float)
    auc_ho, lo_ci, hi_ci = stratified_bootstrap_auroc_ci(y_ho, s_ho, folds=None, n_boot=n_boot, seed=seed)

    dev_prev = float(ref_y.mean())
    w_rew = prevalence_reweight(y_ho, dev_prev)
    summary = {
        "n_participants": int(len(ho)),
        "n_impaired": int(y_ho.sum()),
        "prevalence": float(y_ho.mean()),
        "auroc_raw": {"point": auc_ho, "ci_lo": lo_ci, "ci_hi": hi_ci},
        "operating_points": {
            "sens80": operating_point_metrics(y_ho, s_ho, tau_sens80),
            "spec80": operating_point_metrics(y_ho, s_ho, tau_spec80),
            "youden": operating_point_metrics(y_ho, s_ho, tau_youden),
            "fixed05": operating_point_metrics(y_ho, s_ho, 0.5),
            "platt05": operating_point_metrics(y_ho, p_ho, 0.5),
        },
        "calibration_raw": calibration_metrics(y_ho, s_ho),
        "calibration_platt": calibration_metrics(y_ho, p_ho),
        "calibration_reweighted_raw": calibration_metrics(y_ho, s_ho, sample_weight=w_rew),
        "calibration_reweighted_platt": calibration_metrics(y_ho, p_ho, sample_weight=w_rew),
        "target_prevalence": dev_prev,
    }

    run_dir = Path(cfg["run_root"]) / cfg["run_tag"]
    ho[["subject", "y", "score", "score_platt"]].rename(columns={"score": "score_raw"}).to_csv(
        run_dir / "holdout_predictions.csv", index=False
    )
    sel_df.to_csv(run_dir / "holdout_selected_configs.csv", index=False)
    (run_dir / "holdout_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the PRISM-CI multimodal ensemble pipeline.")
    parser.add_argument("--config", required=True, help="Path to YAML configuration.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fold", type=int, help="Single outer CV fold index.")
    group.add_argument("--all-folds", action="store_true", help="Run all outer CV folds and aggregate.")
    parser.add_argument("--n-folds", type=int, default=10, help="Number of outer CV folds (--all-folds).")
    parser.add_argument("--stages", default="1,2,3", help="Comma-separated stages to execute.")
    parser.add_argument("--holdout-npz", default=None, help="Optional external hold-out NPZ pattern.")
    parser.add_argument("--n-boot", type=int, default=10000, help="Bootstrap draws for summary CIs.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    stages = [int(x.strip()) for x in args.stages.split(",") if x.strip()]
    if 1 in stages and "stage1_from" in cfg:
        raise ValueError("Cannot execute Stage 1 when 'stage1_from' is configured.")

    if args.fold is not None:
        label = f"fold{args.fold}"
        write_provenance(cfg, label, stages)
        if 1 in stages:
            caches = {p: run_stage1_fold(cfg, p, args.fold, write=True) for p in cfg["phases"]}
        else:
            caches = load_caches(cfg, label)
        if 2 in stages or 3 in stages:
            run_stages23(cfg, label, caches, stages, write=True)
        return

    for k in range(args.n_folds):
        label = f"fold{k}"
        write_provenance(cfg, label, stages)
        if 1 in stages:
            caches = {p: run_stage1_fold(cfg, p, k, write=True) for p in cfg["phases"]}
        else:
            caches = load_caches(cfg, label)
        if 2 in stages or 3 in stages:
            run_stages23(cfg, label, caches, stages, write=True)

    if 3 in stages:
        dev_summary = aggregate_cv_run(cfg, n_folds=args.n_folds, n_boot=args.n_boot, seed=0)
        print(
            f"Dev CV complete: rank AUROC={dev_summary['auroc_rank']['point']:.3f} "
            f"[{dev_summary['auroc_rank']['ci_lo']:.3f}, {dev_summary['auroc_rank']['ci_hi']:.3f}]"
        )
    if args.holdout_npz and 3 in stages:
        oof_df = pd.read_csv(Path(cfg["run_root"]) / cfg["run_tag"] / "oof_predictions.csv", dtype={"subject": str})
        ho_summary = evaluate_holdout_refit(
            cfg, args.holdout_npz, dev_oof_df=oof_df, n_boot=args.n_boot, seed=0, stages=stages
        )
        print(
            f"Hold-out complete: raw AUROC={ho_summary['auroc_raw']['point']:.3f} "
            f"[{ho_summary['auroc_raw']['ci_lo']:.3f}, {ho_summary['auroc_raw']['ci_hi']:.3f}]"
        )


if __name__ == "__main__":
    main()
