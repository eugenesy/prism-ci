"""Fast CPU end-to-end smoke test of PRISM-CI on purely random synthetic data (zero PHI).

Demonstrates:
  - Exact paper feature dimensions: A (240-d), V (768-d), H (1280-d + 2048-d)
  - Four recall phases (IFR, SDFR, LDFR, LDCR)
  - Stage 1 (16 streams/phase), Stage 2 (S1-S4 x 9 combiners), Stage 3 (equal 4-phase mean)
  - Fold aggregation, Platt calibration, sens-80 / spec-80 operating points
  - Frozen refit onto a synthetic hold-out cohort with prevalence-ratio reweighting
  - Parametric-bootstrap bidirectional nested logistic LRT

Usage:
    python scripts/run_synthetic_demo.py
    python scripts/run_synthetic_demo.py --out-dir /tmp/prism_ci_demo
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from prism.classifiers import ALL_MODELS  # noqa: E402
from prism.clinical import fit_clinical_arm, load_stage3_fold_scores  # noqa: E402
from prism.run import aggregate_cv_run, evaluate_holdout_refit, run_stage1_fold, run_stages23  # noqa: E402
from prism.splits import make_folds, save_folds  # noqa: E402


def _load_lrt_module():
    lrt_path = Path(__file__).resolve().parent / "lrt_evaluation.py"
    spec = importlib.util.spec_from_file_location("prism_ci_lrt_evaluation", lrt_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_lrt_mod = _load_lrt_module()
run_lrt_table = _lrt_mod.run_lrt_table
zscore = _lrt_mod.zscore


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))

PHASES = ("IFR", "SDFR", "LDFR", "LDCR")
FEATURE_DIMS = {"X_audio": 240, "X_video": 768, "X_whisper": 1280, "X_avhubert": 2048}


def _make_synthetic_cohort(
    out_dir: Path,
    prefix: str,
    n_pos: int,
    n_neg: int,
    seed: int,
    signal_scale: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_pos + n_neg
    y = np.array([1] * n_pos + [0] * n_neg, dtype=int)
    perm = rng.permutation(n)
    y = y[perm]
    subjects = np.array([f"{prefix}_{i:03d}" for i in range(n)], dtype=str)

    # Shared latent factor adds mild random signal across phases without any real patient data.
    latent = (y * 2.0 - 1.0) * signal_scale + rng.normal(0.0, 0.8, size=n)
    for phase_idx, phase in enumerate(PHASES):
        p_rng = np.random.default_rng(seed * 100 + phase_idx + 1)
        arrays: dict[str, np.ndarray] = {"subjects": subjects, "y": y}
        for key, dim in FEATURE_DIMS.items():
            X = p_rng.normal(0.0, 1.0, size=(n, dim)).astype(np.float32)
            # Inject signal into a small random subset of coordinates.
            n_sig = min(24, dim)
            weights = p_rng.uniform(0.3, 0.8, size=(1, n_sig)).astype(np.float32)
            X[:, :n_sig] += (latent[:, None] * weights).astype(np.float32)
            arrays[key] = X
        np.savez(out_dir / f"{prefix}_{phase}.npz", **arrays)
    return subjects, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PRISM-CI on purely random synthetic data.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (temp dir if omitted).")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full-fidelity demo (N_dev=36, N_hold=30, 3 folds, exact Branch A LOSO + 10-fold inner CV).",
    )
    parser.add_argument("--n-dev", type=int, default=None, help="Total synthetic development participants.")
    parser.add_argument("--n-hold", type=int, default=None, help="Total synthetic hold-out participants.")
    parser.add_argument("--n-folds", type=int, default=None, help="Number of outer CV folds.")
    parser.add_argument("--n-boot", type=int, default=200, help="Bootstrap draws for demo CIs and LRT.")
    args = parser.parse_args()

    # Keep quickstart output clean on tiny synthetic arrays without altering model settings.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    n_dev = args.n_dev if args.n_dev is not None else (36 if args.full else 24)
    n_hold = args.n_hold if args.n_hold is not None else (30 if args.full else 20)
    n_folds = args.n_folds if args.n_folds is not None else (3 if args.full else 2)
    inner_cv_audio = "loso" if args.full else "kfold"
    inner_cv_folds = 10 if args.full else 2

    t0 = time.perf_counter()
    print("=== PRISM-CI SYNTHETIC DATA DEMO (RANDOMLY GENERATED, NON-CLINICAL) ===")
    print("All features, labels, and identifiers below are synthetic random arrays for smoke testing.")
    if args.full:
        print("Full-fidelity mode: exact Branch A LOSO and 10-fold inner CV (V/H).\n")
    else:
        print(
            "Quickstart mode (2-fold inner CV for fast CPU verification); "
            "pass --full for exact Branch A LOSO + 10-fold inner CV.\n"
        )

    if args.out_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="prism_ci_demo_")
        work_dir = Path(tmp_ctx.name)
    else:
        tmp_ctx = None
        work_dir = args.out_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)

    try:
        feat_dir = work_dir / "synthetic_features"
        split_dir = work_dir / "synthetic_splits"
        run_root = work_dir / "runs"
        feat_dir.mkdir(parents=True, exist_ok=True)

        dev_pos = n_dev // 2
        dev_neg = n_dev - dev_pos
        hold_pos = max(4, n_hold // 5)
        hold_neg = n_hold - hold_pos

        subjects_dev, y_dev = _make_synthetic_cohort(feat_dir, "DEV", dev_pos, dev_neg, seed=42)
        _make_synthetic_cohort(feat_dir, "HOLD", hold_pos, hold_neg, seed=142)

        folds = make_folds(subjects_dev, y_dev, n_folds=n_folds, seed=42)
        save_folds(folds, split_dir, pattern="fold_{fold}.npz")

        cfg = {
            "data_root": str(work_dir),
            "run_root": str(run_root),
            "run_tag": "synthetic_demo",
            "phases": list(PHASES),
            "branches": ["A", "V", "H"],
            "models": list(ALL_MODELS),
            "npz_pattern": "synthetic_features/DEV_{phase}.npz",
            "splits_pattern": "synthetic_splits/fold_{fold}.npz",
            "labels": {"source": "npz"},
            "n_jobs": 1,
            "seed": 42,
            "inner_cv_audio": inner_cv_audio,
            "inner_cv_folds": inner_cv_folds,
            "stage2": {"strategy": "search", "rule": "search"},
            "stage3": {"mode": "phaseavg"},
        }

        eval_counts: list[int] = []
        for k in range(n_folds):
            caches = {p: run_stage1_fold(cfg, p, k, write=True) for p in PHASES}
            assert all(c["meta"]["n_streams"] == 16 for c in caches.values())
            _, sel_df, _ = run_stages23(cfg, f"fold{k}", caches, [2, 3], write=True)
            eval_counts.extend(sel_df["n_configs_evaluated"].tolist())

        dev_summary = aggregate_cv_run(cfg, n_folds=n_folds, n_boot=args.n_boot, seed=0)
        run_dir = run_root / "synthetic_demo"
        oof_df = pd.read_csv(run_dir / "oof_predictions.csv", dtype={"subject": str})
        ho_summary = evaluate_holdout_refit(
            cfg,
            holdout_npz_pattern="synthetic_features/HOLD_{phase}.npz",
            dev_oof_df=oof_df,
            n_boot=args.n_boot,
            seed=0,
        )

        # Synthetic comparator score for LRT smoke check.
        rng = np.random.default_rng(7)
        lrt_df = oof_df[["subject", "y", "score_rank"]].rename(columns={"score_rank": "prism_ci"})
        lrt_df["synthetic_comparator"] = 0.25 * (lrt_df["y"] * 2 - 1) + rng.normal(0.0, 1.0, len(lrt_df))
        lrt_out = run_lrt_table(
            lrt_df,
            label_col="y",
            primary_col="prism_ci",
            comparators=["synthetic_comparator"],
            standardize=True,
            n_boot=args.n_boot,
            seed=0,
            n_jobs=1,
        )
        lrt_out.to_csv(run_dir / "lrt_summary.csv", index=False)

        # Synthetic Table IV(b) clinical stacking + baseline-logit LRT smoke check (m=3 manual, m=2 ASR).
        prism_tr_scores, prism_ho_scores = load_stage3_fold_scores(run_dir, n_folds=n_folds)
        ref_oof = oof_df[["subject", "fold", "y"]].copy()
        y_sig = ref_oof["y"].to_numpy(dtype=float) * 2.0 - 1.0
        subj_idx = ref_oof["subject"].astype(str).tolist()
        X_demo = pd.DataFrame(
            {"age_years": 70.0 + 3.0 * y_sig + rng.normal(0.0, 5.0, len(ref_oof))},
            index=subj_idx,
        )
        X_scores = pd.DataFrame(
            {"recall_score": 0.4 * y_sig + rng.normal(0.0, 1.0, len(ref_oof))},
            index=subj_idx,
        )
        X_asr = pd.DataFrame(
            {"asr_hits": 0.3 * y_sig + rng.normal(0.0, 1.0, len(ref_oof))},
            index=subj_idx,
        )
        stacked_demo = fit_clinical_arm(
            X_demo,
            ref_oof,
            prism_scores=prism_ho_scores,
            prism_train_scores=prism_tr_scores,
        )
        clin_lrt_df = ref_oof[["subject", "y"]].copy()
        clin_lrt_df["prism_ci"] = zscore(oof_df["score_rank"].to_numpy(dtype=float))
        for col_name, X_base in (
            ("demo_logit", X_demo),
            ("scores_logit", X_scores),
            ("both_logit", pd.concat([X_demo, X_scores], axis=1)),
            ("asr_recall_logit", X_asr),
            ("asr_demo_logit", pd.concat([X_asr, X_demo], axis=1)),
        ):
            base_oof = fit_clinical_arm(X_base, ref_oof)
            clin_lrt_df[col_name] = _logit(base_oof["score"].to_numpy(dtype=float))

        lrt_manual = run_lrt_table(
            clin_lrt_df,
            label_col="y",
            primary_col="prism_ci",
            comparators=["demo_logit", "scores_logit", "both_logit"],
            standardize=False,
            one_way=False,
            n_boot=args.n_boot,
            seed=0,
            n_jobs=1,
        )
        lrt_asr = run_lrt_table(
            clin_lrt_df,
            label_col="y",
            primary_col="prism_ci",
            comparators=["asr_recall_logit", "asr_demo_logit"],
            standardize=False,
            one_way=False,
            n_boot=args.n_boot,
            seed=0,
            n_jobs=1,
        )
        lrt_manual.to_csv(run_dir / "lrt_clinical_manual_summary.csv", index=False)
        lrt_asr.to_csv(run_dir / "lrt_clinical_asr_summary.csv", index=False)

        elapsed = time.perf_counter() - t0
        print(f"Phases: {', '.join(PHASES)} | Streams/phase: 16 (7A + 7V + 2H)")
        print(
            f"Stage 2 configs evaluated per phase-fold: min={min(eval_counts)}, max={max(eval_counts)} "
            "(deduplicated S1-S4 x 9 combiners)"
        )
        print(
            f"Synthetic Dev CV ({n_dev} samples, {n_folds} folds): "
            f"rank AUROC={dev_summary['auroc_rank']['point']:.3f} "
            f"[{dev_summary['auroc_rank']['ci_lo']:.3f}, {dev_summary['auroc_rank']['ci_hi']:.3f}] | "
            f"raw AUROC={dev_summary['auroc_raw']['point']:.3f} | "
            f"Platt Brier={dev_summary['calibration_platt']['brier']:.3f}"
        )
        print(
            f"Synthetic Hold-Out ({n_hold} samples, prev={ho_summary['prevalence']:.1%}): "
            f"raw AUROC={ho_summary['auroc_raw']['point']:.3f} "
            f"[{ho_summary['auroc_raw']['ci_lo']:.3f}, {ho_summary['auroc_raw']['ci_hi']:.3f}] | "
            f"CITL raw={ho_summary['calibration_raw']['citl']:+.2f} -> "
            f"reweighted={ho_summary['calibration_reweighted_raw']['citl']:+.2f}"
        )
        row = lrt_out.iloc[0]
        print(
            f"Synthetic Nested LRT (B={args.n_boot}): "
            f"fwd dDev={row['fwd_ddev']:.2f} (p={row['fwd_p_pboot']:.4f}), "
            f"rev dDev={row['rev_ddev']:.2f} (p={row['rev_p_pboot']:.4f})"
        )
        print(
            f"Synthetic Table IV(b) Clinical LRT (B={args.n_boot}): "
            f"stacked_demo_n={len(stacked_demo)} | "
            f"manual m=3 p_Holm={[round(float(x), 4) for x in lrt_manual['fwd_p_holm']]} | "
            f"ASR m=2 p_Holm={[round(float(x), 4) for x in lrt_asr['fwd_p_holm']]}"
        )
        print(f"Artifacts written to: {run_dir}")
        print(f"Completed in {elapsed:.2f} s.")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
