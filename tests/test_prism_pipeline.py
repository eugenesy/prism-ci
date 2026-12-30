"""Core unit, leakage-isolation, calibration, config, and feature-extraction tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer, RobustScaler, StandardScaler

from extract.audio_features import FEATURE_KEYS, SR, build_phase_table, phase_features
from prism.ablations import adaptive_cross_phase_search, logistic_stack_fold
from prism.classifiers import ALL_MODELS, make_model
from prism.clinical import (
    fit_clinical_arm,
    fit_clinical_holdout,
    load_stage3_fold_scores,
    select_clinical_features,
)
from prism.config import load_config
from prism.fusion import RULES, borda_heldout, rules_for
from prism.labels import arm_rule, load_labels_config, make_labels
from prism.metrics import (
    apply_platt,
    bayes_ppv_npv,
    calibration_metrics,
    clopper_pearson_ci,
    fit_platt,
    operating_point_metrics,
    prevalence_reweight,
    threshold_at_sensitivity,
    threshold_at_specificity,
    threshold_youden,
)
from prism.run import run_stage1_fold, run_stages23, write_provenance
from prism.splits import make_folds, save_folds
from prism.stage1 import preprocess_fold
from prism.stage2 import sweep_phase

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASES = ("IFR", "SDFR", "LDFR", "LDCR")


def _write_synthetic_dataset(
    root: Path,
    n_subjects: int = 16,
    dims: tuple[int, int, int, int] = (24, 32, 48, 64),
    n_folds: int = 2,
    seed: int = 11,
) -> dict:
    rng = np.random.default_rng(seed)
    feat_dir = root / "features"
    split_dir = root / "splits"
    feat_dir.mkdir(parents=True, exist_ok=True)
    subjects = np.array([f"SUB_{i:03d}" for i in range(n_subjects)], dtype=str)
    y = np.array([1 if i % 2 == 0 else 0 for i in range(n_subjects)], dtype=int)
    latent = (y * 2.0 - 1.0) * 0.7 + rng.normal(0.0, 0.7, size=n_subjects)

    for p_idx, phase in enumerate(PHASES):
        prng = np.random.default_rng(seed * 100 + p_idx)
        arrays = {"subjects": subjects, "y": y}
        for key, dim in zip(("X_audio", "X_video", "X_whisper", "X_avhubert"), dims):
            X = prng.normal(0.0, 1.0, size=(n_subjects, dim))
            X[:, :4] += latent[:, None] * 0.8
            arrays[key] = X
        np.savez(feat_dir / f"{phase}.npz", **arrays)

    folds = make_folds(subjects, y, n_folds=n_folds, seed=42)
    save_folds(folds, split_dir, pattern="fold_{fold}.npz")
    return {
        "data_root": str(root),
        "run_root": str(root / "runs"),
        "run_tag": "unit_test",
        "phases": list(PHASES),
        "branches": ["A", "V", "H"],
        "models": list(ALL_MODELS),
        "npz_pattern": "features/{phase}.npz",
        "splits_pattern": "splits/fold_{fold}.npz",
        "labels": {"source": "npz"},
        "n_jobs": 1,
        "seed": 42,
        "stage2": {"strategy": "search", "rule": "search"},
        "stage3": {"mode": "phaseavg"},
    }


def test_zero_leakage(tmp_path: Path) -> None:
    """Perturbing held-out features and flipping held-out labels must not change train artifacts."""
    cfg_a = _write_synthetic_dataset(tmp_path / "run_a")
    cfg_b = _write_synthetic_dataset(tmp_path / "run_b")

    # Identify fold 0 held-out subjects and drastically corrupt their features and labels in run_b.
    with np.load(tmp_path / "run_b" / "splits" / "fold_0.npz", allow_pickle=False) as sp:
        ho_set = set(np.asarray(sp["heldout_ids"], dtype=str).tolist())
    for phase in PHASES:
        path = tmp_path / "run_b" / "features" / f"{phase}.npz"
        with np.load(path, allow_pickle=False) as d:
            data = {k: d[k].copy() for k in d.files}
        mask = np.array([s in ho_set for s in data["subjects"].tolist()], dtype=bool)
        for key in ("X_audio", "X_video", "X_whisper", "X_avhubert"):
            data[key][mask] = data[key][mask] * 1000.0 + 500.0
        data["y"][mask] = 1 - data["y"][mask]
        np.savez(path, **data)

    caches_a = {p: run_stage1_fold(cfg_a, p, 0, write=False) for p in PHASES}
    caches_b = {p: run_stage1_fold(cfg_b, p, 0, write=False) for p in PHASES}

    for phase in PHASES:
        for stream_key in caches_a[phase]["preds"]:
            np.testing.assert_array_equal(
                caches_a[phase]["preds"][stream_key],
                caches_b[phase]["preds"][stream_key],
            )

    sum_a, sel_a, sc_a = run_stages23(cfg_a, "fold0", caches_a, [2, 3], write=False)
    sum_b, sel_b, sc_b = run_stages23(cfg_b, "fold0", caches_b, [2, 3], write=False)
    pd.testing.assert_frame_equal(sel_a, sel_b)
    assert sum_a["sens80_threshold"] == sum_b["sens80_threshold"]
    assert sum_a["spec80_threshold"] == sum_b["spec80_threshold"]
    lo_a = sc_a[sc_a["split"] == "loso"]["score"].to_numpy()
    lo_b = sc_b[sc_b["split"] == "loso"]["score"].to_numpy()
    np.testing.assert_array_equal(lo_a, lo_b)


def test_stage1_branches_and_16_streams(tmp_path: Path) -> None:
    cfg = _write_synthetic_dataset(tmp_path)
    cache = run_stage1_fold(cfg, "IFR", 0, write=False)
    assert cache["meta"]["n_streams"] == 16
    assert sum(1 for _, b in cache["preds"] if b == "A") == 7
    assert sum(1 for _, b in cache["preds"] if b == "V") == 7
    assert sum(1 for _, b in cache["preds"] if b == "H") == 2

    lr_a = make_model("logistic_regression", branch="A", seed=42)
    lr_v = make_model("logistic_regression", branch="V", seed=42)
    lr_h = make_model("logistic_regression", branch="H", seed=42)
    assert isinstance(lr_a, LogisticRegression) and lr_a.C == 1.0
    assert lr_v.C == 0.05 and lr_v.max_iter == 2000
    assert lr_h.C == 0.05 and lr_h.max_iter == 2000

    # Branch V uses RobustScaler clipped to [-5, 5] with zero-variance drop.
    rng = np.random.default_rng(0)
    X_tr = rng.normal(0.0, 1.0, size=(20, 6))
    X_tr[:, 0] = 3.0  # constant column must be dropped
    X_tr[0, 1] = 100.0  # outlier must be clipped after RobustScaler
    X_tr[1, 2] = np.nan
    X_te = rng.normal(0.0, 1.0, size=(5, 6))
    X_te[0, 1] = -200.0
    y_tr = np.array([0, 1] * 10)
    Xt, Xv = preprocess_fold("V", "logistic_regression", X_tr, y_tr, X_te)
    assert Xt.shape == (20, 5) and Xv.shape == (5, 5)
    assert np.isfinite(Xt).all() and np.isfinite(Xv).all()
    assert Xt.max() <= 5.0 and Xt.min() >= -5.0
    assert Xv.max() <= 5.0 and Xv.min() >= -5.0
    # Verify matches manual RobustScaler + clip
    col_meds = np.nanmedian(X_tr[:, 1:], axis=0)
    filled_tr = np.where(np.isnan(X_tr[:, 1:]), col_meds, X_tr[:, 1:])
    rs = RobustScaler().fit(filled_tr)
    np.testing.assert_allclose(Xt, np.clip(rs.transform(filled_tr), -5.0, 5.0))

    # Branch H applies row-wise L2 normalization followed by StandardScaler.
    Xh_tr, Xh_te = preprocess_fold("H", "logistic_regression", X_tr, y_tr, X_te)
    l2 = Normalizer(norm="l2")
    sc = StandardScaler().fit(l2.transform(filled_tr))
    np.testing.assert_allclose(Xh_tr, sc.transform(l2.transform(filled_tr)))
    assert Xh_tr.shape == (20, 5) and Xh_te.shape == (5, 5)


def test_stage2_subsets_and_9_combiners(tmp_path: Path) -> None:
    assert len(RULES) == 9
    assert list(rules_for(1).keys()) == ["F-mean"]
    assert "F-median" not in rules_for(2)
    assert len(rules_for(2)) == 8
    assert len(rules_for(3)) == 9

    cfg = _write_synthetic_dataset(tmp_path)
    cache = run_stage1_fold(cfg, "IFR", 0, write=False)
    table = sweep_phase(cache, strategy="search", rule="search")
    assert 63 <= len(table) <= 72
    assert set(table["Fusion"].unique()) <= set(RULES.keys())

    # Tie-handling and clamping in borda_heldout
    ref = np.array([[0.2, 0.2, 0.5, 0.8]])
    H = np.array([[0.0, 0.2, 0.5, 1.0]])
    mapped = borda_heldout(H, ref)
    np.testing.assert_allclose(mapped, [0.0, 0.5 / 3.0, 2.0 / 3.0, 1.0])

    # Non-finite input raises explicitly
    with pytest.raises(ValueError, match="non-finite"):
        borda_heldout(np.array([[np.nan, 0.5]]), ref)


def test_pluggable_single_branch_and_single_phase(tmp_path: Path) -> None:
    cfg_h = _write_synthetic_dataset(tmp_path / "h_only")
    cfg_h["branches"] = ["H"]
    cfg_h["phases"] = ["LDCR"]
    cache_h = run_stage1_fold(cfg_h, "LDCR", 0, write=False)
    assert cache_h["meta"]["n_streams"] == 2
    _, sel_h, sc_h = run_stages23(cfg_h, "fold0", {"LDCR": cache_h}, [2, 3], write=False)
    assert len(sel_h) == 1
    assert np.isfinite(sc_h["score"].to_numpy()).all()

    cfg_a = _write_synthetic_dataset(tmp_path / "a_only")
    cfg_a["branches"] = ["A"]
    cfg_a["phases"] = ["IFR"]
    cache_a = run_stage1_fold(cfg_a, "IFR", 0, write=False)
    assert cache_a["meta"]["n_streams"] == 7
    _, sel_a, _ = run_stages23(cfg_a, "fold0", {"IFR": cache_a}, [2, 3], write=False)
    assert sel_a.iloc[0]["phase"] == "IFR"


def test_ablations_adaptive_and_stack(tmp_path: Path) -> None:
    cfg = _write_synthetic_dataset(tmp_path)
    caches = {p: run_stage1_fold(cfg, p, 0, write=False) for p in PHASES}
    tables = {p: sweep_phase(caches[p]) for p in PHASES}
    summary, df_adapt = adaptive_cross_phase_search(caches, tables, top_k=3)
    assert summary["mode"] == "adaptive_search"
    assert 0.0 <= summary["held_auroc"] <= 1.0
    assert df_adapt["score"].between(0.0, 1.0).all()

    rng = np.random.default_rng(3)
    X_tr = rng.uniform(0.0, 1.0, size=(16, 4))
    y_tr = np.array([0, 1] * 8)
    X_ho = rng.uniform(0.0, 1.0, size=(6, 4))
    s_ho, s_lo = logistic_stack_fold(X_tr, y_tr, X_ho, c=1.0, inner=True)
    assert s_ho.shape == (6,) and s_lo is not None and s_lo.shape == (16,)
    assert np.all((s_ho >= 0.0) & (s_ho <= 1.0))


def test_metrics_calibration_and_reweighting() -> None:
    # Exact Clopper-Pearson boundary cases
    assert clopper_pearson_ci(0, 25)[0] == 0.0
    assert np.isclose(clopper_pearson_ci(0, 25)[1], 1.0 - 0.025 ** (1.0 / 25.0))
    assert np.isclose(clopper_pearson_ci(25, 25)[0], 0.025 ** (1.0 / 25.0))
    assert clopper_pearson_ci(25, 25)[1] == 1.0
    lo_mid, hi_mid = clopper_pearson_ci(10, 20)
    assert np.isclose(lo_mid, float(beta.ppf(0.025, 10, 11)))
    assert np.isclose(hi_mid, float(beta.ppf(0.975, 11, 10)))
    assert np.isnan(clopper_pearson_ci(0, 0)[0])

    # Thresholds are always finite
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.35, 0.45, 0.55, 0.65, 0.8, 0.9])
    for fn in (threshold_at_sensitivity, threshold_at_specificity):
        assert np.isfinite(fn(y, s, 0.8))
    assert np.isfinite(threshold_youden(y, s))

    op = operating_point_metrics(y, s, 0.5)
    assert op["sensitivity"] == 1.0 and op["specificity"] == 1.0
    assert op["sensitivity_ci"][1] == 1.0

    ppv, npv = bayes_ppv_npv(0.8, 0.6, 0.10)
    assert 0.0 < ppv < npv < 1.0

    platt = fit_platt(y, s)
    p = apply_platt(platt, s)
    cal = calibration_metrics(y, p)
    assert 0.0 <= cal["brier"] <= 1.0
    assert np.isfinite(cal["slope"]) and np.isfinite(cal["citl"])

    # Extreme probabilities do not overflow CITL Newton solver
    cal_ext = calibration_metrics(np.array([0, 1]), np.array([1e-6, 1.0 - 1e-6]))
    assert np.isfinite(cal_ext["citl"])

    # Prevalence-ratio importance weights preserve cohort sum
    y_ho = np.array([1] * 25 + [0] * 182)
    w = prevalence_reweight(y_ho, target_prev=129.0 / 276.0)
    assert np.isclose(w.sum(), float(len(y_ho)))
    assert np.isclose(w[y_ho == 1][0], (129.0 / 276.0) / (25.0 / 207.0))


def test_audio_features_240d(tmp_path: Path) -> None:
    assert len(FEATURE_KEYS) == 240
    t = np.linspace(0.0, 2.0, 2 * SR, endpoint=False)
    speech_like = (0.3 * np.sin(2.0 * np.pi * 220.0 * t) + 0.05 * np.random.default_rng(0).normal(size=t.size)).astype(
        np.float32
    )
    wav_dir = tmp_path / "S01"
    wav_dir.mkdir()
    wav_speech = wav_dir / "S01_IFR.wav"
    sf.write(str(wav_speech), speech_like, SR)

    qc: dict = {}
    feats = phase_features(wav_speech, qc=qc)
    assert tuple(feats.keys()) == FEATURE_KEYS
    assert all(np.isfinite(v) for v in feats.values())
    assert qc["no_participant_speech"] is False

    wav_silent = tmp_path / "S02" / "S02_IFR.wav"
    wav_silent.parent.mkdir()
    sf.write(str(wav_silent), np.zeros(SR, dtype=np.float32), SR)
    qc_s: dict = {}
    feats_s = phase_features(wav_silent, qc=qc_s)
    assert len(feats_s) == 240 and all(np.isfinite(v) for v in feats_s.values())
    assert qc_s["no_participant_speech"] is True

    # Corrupt file records exception class name only (no filesystem paths leaked)
    wav_bad = tmp_path / "S03" / "S03_IFR.wav"
    wav_bad.parent.mkdir()
    wav_bad.write_bytes(b"not a valid wav")
    df = build_phase_table(tmp_path, ["S01", "S02", "S03", "S04"], "IFR", n_jobs=1)
    assert df.shape == (4, 242)
    assert df.loc["S03", "extract_status"] != ""
    assert "/" not in df.loc["S03", "extract_status"]
    assert df.loc["S04", "extract_status"] == "missing_or_empty_wav"


def test_all_19_configs_valid() -> None:
    cfg_files = sorted((REPO_ROOT / "configs").rglob("*.yaml"))
    assert len(cfg_files) == 19
    pipeline_cfgs = [p for p in cfg_files if p.name not in ("clinical.yaml", "labels_moca.yaml")]
    assert len(pipeline_cfgs) == 17
    for p in pipeline_cfgs:
        cfg = load_config(p)
        assert cfg["n_jobs"] == 1
        assert set(cfg["phases"]) <= set(PHASES)


def test_labels_and_clinical_guards() -> None:
    lcfg = load_labels_config(REPO_ROOT / "configs" / "labels_moca.yaml")
    assert set(lcfg["arms"].keys()) == {
        "primary_lt26",
        "cutoff_le24",
        "cutoff_le23",
        "cutoff_le22",
        "excl_lt22",
        "edu_adj_lt26",
    }
    table = pd.DataFrame(
        {"moca": [20.0, 22.0, 24.0, 25.0, 26.0, 28.0], "education": [9.0, 12.0, 16.0, 10.0, 16.0, 16.0]},
        index=[f"P{i}" for i in range(6)],
    )
    assert make_labels(table, **arm_rule(lcfg, "primary_lt26")).tolist() == [1, 1, 1, 1, 0, 0]
    assert make_labels(table, **arm_rule(lcfg, "cutoff_le24")).tolist() == [1, 1, 1, 0, 0, 0]
    assert make_labels(table, **arm_rule(lcfg, "cutoff_le23")).tolist() == [1, 1, 0, 0, 0, 0]
    assert make_labels(table, **arm_rule(lcfg, "cutoff_le22")).tolist() == [1, 1, 0, 0, 0, 0]
    excl = make_labels(table, **arm_rule(lcfg, "excl_lt22"))
    assert "P0" not in excl.index and len(excl) == 5
    edu = make_labels(table, **arm_rule(lcfg, "edu_adj_lt26"))
    assert edu.loc["P3"] == 0  # MoCA 25 + 1 (<= 12 y edu) == 26 -> unimpaired

    # MoCA must raise AssertionError if requested as a clinical predictor
    ccfg_bad = {"features": {"leak": ["age_years", "moca_total"]}}
    with pytest.raises(AssertionError, match="Outcome variable"):
        select_clinical_features(pd.DataFrame({"age_years": [70.0], "moca_total": [25.0]}), ccfg_bad, "leak")

    # Smoke test clinical baseline fit
    rng = np.random.default_rng(5)
    subjs = [f"C{i}" for i in range(20)]
    X_clin = pd.DataFrame({"age_years": rng.normal(72, 6, 20), "sex_male": rng.integers(0, 2, 20)}, index=subjs)
    ref_oof = pd.DataFrame(
        {"subject": subjs, "fold": [i % 2 for i in range(20)], "y": [(i // 2) % 2 for i in range(20)]}
    )
    out = fit_clinical_arm(X_clin, ref_oof, categorical={"sex_male"})
    assert len(out) == 20 and out["score"].between(0.0, 1.0).all()


def test_non_git_provenance(tmp_path: Path) -> None:
    import json

    fake_repo = tmp_path / "not_a_git_repo"
    fake_repo.mkdir()
    cfg = {
        "run_root": str(tmp_path / "runs"),
        "run_tag": "nogit_test",
        "phases": ["IFR"],
        "branches": ["H"],
        "models": ["logistic_regression"],
        "n_jobs": 1,
        "seed": 42,
    }
    prov_path = write_provenance(cfg, "fold0", [1, 2, 3], repo_dir=fake_repo)
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    assert prov["git_sha"] is None
    assert prov["git_dirty"] is None


def test_load_phase_excl_lt22_aligns_features(tmp_path: Path) -> None:
    """`excl_lt22` must filter subjects, feature matrices, and labels together."""
    import yaml
    from prism.data import load_phase

    feat_dir = tmp_path / "features"
    feat_dir.mkdir(parents=True)
    subjects = np.array(["P0", "P1", "P2", "P3"], dtype=str)
    X_audio = np.arange(16, dtype=float).reshape(4, 4)
    y_dummy = np.array([1, 0, 0, 0], dtype=int)
    np.savez(feat_dir / "IFR.npz", subjects=subjects, y=y_dummy, X_audio=X_audio)

    meta_csv = tmp_path / "clinical.csv"
    pd.DataFrame(
        {"subject_id": ["P0", "P1", "P2", "P3"], "moca_total": [19.0, 22.0, 25.0, 27.0]}
    ).to_csv(meta_csv, index=False)
    lcfg_path = tmp_path / "labels.yaml"
    lcfg_path.write_text(
        yaml.safe_dump(
            {
                "source": str(meta_csv),
                "id_column": "subject_id",
                "columns": {"moca": "moca_total"},
                "arms": {
                    "excl_lt22": {
                        "cutoff": 26,
                        "operator": "<",
                        "education_adjust": False,
                        "exclude_below": 22,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = {
        "data_root": str(tmp_path),
        "npz_pattern": "features/{phase}.npz",
        "branches": ["A"],
        "labels": {"source": "moca", "config": str(lcfg_path), "arm": "excl_lt22"},
    }
    X_out, y_out, s_out = load_phase(cfg, "IFR")
    assert s_out.tolist() == ["P1", "P2", "P3"]
    assert y_out.tolist() == [1, 1, 0]
    np.testing.assert_array_equal(X_out["audio"], X_audio[1:])


def test_aggregate_cv_uses_fold_local_thresholds(tmp_path: Path) -> None:
    """Pooled CV operating points must apply fold k's own training threshold to fold k."""
    from prism.run import aggregate_cv_run

    run_dir = tmp_path / "runs" / "thr_test"
    for k, (lo_scores, ho_score) in enumerate(
        [
            ([0.1, 0.2, 0.3, 0.4], 0.35),  # fold 0 sens80 thr = 0.3 -> ho 0.35 predicts 1
            ([0.6, 0.7, 0.8, 0.9], 0.65),  # fold 1 sens80 thr = 0.8 -> ho 0.65 predicts 0
        ]
    ):
        s3 = run_dir / "stage3" / f"fold{k}"
        s3.mkdir(parents=True)
        pd.DataFrame(
            [
                {"subject": f"T{k}_0", "y": 0, "phase": "phaseavg", "split": "loso", "score": lo_scores[0]},
                {"subject": f"T{k}_1", "y": 0, "phase": "phaseavg", "split": "loso", "score": lo_scores[1]},
                {"subject": f"T{k}_2", "y": 1, "phase": "phaseavg", "split": "loso", "score": lo_scores[2]},
                {"subject": f"T{k}_3", "y": 1, "phase": "phaseavg", "split": "loso", "score": lo_scores[3]},
                {"subject": f"H{k}_0", "y": 0, "phase": "phaseavg", "split": "heldout", "score": ho_score},
                {"subject": f"H{k}_1", "y": 1, "phase": "phaseavg", "split": "heldout", "score": ho_score},
            ]
        ).to_csv(s3 / "scores.csv", index=False)
        pd.DataFrame([{"phase": "IFR", "selection": "S1", "fusion": "F-mean", "k_streams": 3}]).to_csv(
            s3 / "selected_configs.csv", index=False
        )

    cfg = {"run_root": str(tmp_path / "runs"), "run_tag": "thr_test"}
    aggregate_cv_run(cfg, n_folds=2, n_boot=50, seed=0)
    oof = pd.read_csv(run_dir / "oof_predictions.csv")
    # Median threshold across folds is 0.55 (which would flip fold 1 to 1 and fold 0 to 0!).
    # Fold-local thresholds give fold 0 -> 1, fold 1 -> 0.
    assert oof.loc[oof["fold"] == 0, "pred_sens80"].tolist() == [1, 1]
    assert oof.loc[oof["fold"] == 1, "pred_sens80"].tolist() == [0, 0]

    import json

    thr = json.loads((run_dir / "thresholds.json").read_text(encoding="utf-8"))
    assert np.isclose(thr["sens80"], 0.55)
    assert np.isclose(thr["mean"]["sens80"], 0.55)
    assert np.isclose(thr["median"]["sens80"], 0.55)


def test_imputer_handles_inf() -> None:
    rng = np.random.default_rng(0)
    X_tr = rng.normal(0.0, 1.0, size=(12, 4))
    X_tr[0, 0] = np.inf
    X_tr[1, 1] = -np.inf
    X_te = rng.normal(0.0, 1.0, size=(4, 4))
    X_te[0, 2] = np.inf
    y_tr = np.array([0, 1] * 6)
    for branch in ("A", "V", "H"):
        Xt, Xv = preprocess_fold(branch, "logistic_regression", X_tr, y_tr, X_te)
        assert np.isfinite(Xt).all() and np.isfinite(Xv).all()


def test_permute_labels_hides_true_train_labels_from_stage2(tmp_path: Path) -> None:
    """`permute_labels` must store permuted labels in cache['y'] while keeping held-out labels true."""
    from prism.data import load_phase
    from prism.splits import load_fold

    cfg = _write_synthetic_dataset(tmp_path, n_subjects=24, dims=(12, 16, 20, 24), n_folds=2, seed=9)
    cfg["permute_labels"] = 42
    cfg["inner_cv_audio"] = "kfold"
    cfg["inner_cv_folds"] = 2

    tr_ids, ho_ids = load_fold(cfg, 0)
    _, y_all, subj_all = load_phase(cfg, "IFR")
    pos = {str(s): i for i, s in enumerate(subj_all.tolist())}
    y_tr_true = y_all[[pos[s] for s in tr_ids.tolist()]]
    y_ho_true = y_all[[pos[s] for s in ho_ids.tolist()]]

    cache = run_stage1_fold(cfg, "IFR", 0, write=False)
    expected_perm = np.random.default_rng([42, 0]).permutation(y_tr_true)
    np.testing.assert_array_equal(cache["y"], expected_perm)
    assert not np.array_equal(cache["y"], y_tr_true)
    np.testing.assert_array_equal(cache["y_heldout"], y_ho_true)


def test_clinical_stacking_fold_isolation_and_holdout(tmp_path: Path) -> None:
    """Augmented clinical fits require per-fold inner-OOF scores and stay strictly fold-isolated."""
    rng = np.random.default_rng(7)
    n_folds = 2
    subjs = [f"S{i}" for i in range(20)]
    y = np.array([(i // 2) % 2 for i in range(20)], dtype=int)
    folds = np.array([i % n_folds for i in range(20)], dtype=int)
    X_clin = pd.DataFrame(
        {"age_years": rng.normal(72.0, 5.0, len(subjs)), "sex_male": rng.integers(0, 2, len(subjs))},
        index=subjs,
    )
    ref_oof = pd.DataFrame({"subject": subjs, "fold": folds, "y": y})

    # Write synthetic Stage 3 scores for round-trip loading.
    run_dir = tmp_path / "stage3_run"
    for fold_id in range(n_folds):
        s3 = run_dir / "stage3" / f"fold{fold_id}"
        s3.mkdir(parents=True)
        rows = []
        for s, y_i, f_i in zip(subjs, y, folds):
            split = "heldout" if f_i == fold_id else "loso"
            score = float(np.clip(0.2 + 0.6 * y_i + rng.normal(0.0, 0.08), 0.01, 0.99))
            rows.append({"subject": s, "y": int(y_i), "phase": "phaseavg", "split": split, "score": score})
        pd.DataFrame(rows).to_csv(s3 / "scores.csv", index=False)

    train_oof, heldout_oof = load_stage3_fold_scores(run_dir, n_folds=n_folds)
    for df_out in (train_oof, heldout_oof):
        assert list(df_out.columns) == ["fold", "subject", "y", "score"]
        assert pd.api.types.is_string_dtype(df_out["subject"])
        assert pd.api.types.is_integer_dtype(df_out["fold"])
        assert pd.api.types.is_integer_dtype(df_out["y"])
        assert pd.api.types.is_float_dtype(df_out["score"])
    assert len(train_oof) == 20 and len(heldout_oof) == 20

    # Passing pooled prism_scores without prism_train_scores must raise ValueError.
    with pytest.raises(ValueError, match="cross-fold leakage"):
        fit_clinical_arm(X_clin, ref_oof, prism_scores=heldout_oof, categorical={"sex_male"})

    base = fit_clinical_arm(
        X_clin,
        ref_oof,
        prism_scores=heldout_oof,
        prism_train_scores=train_oof,
        categorical={"sex_male"},
    )
    assert len(base) == 20 and base["score"].between(0.0, 1.0).all()

    # Modifying fold 0's test prism_scores changes fold 0 only, never fold 1.
    heldout_mod = heldout_oof.copy()
    mask_ho0 = heldout_mod["fold"] == 0
    heldout_mod.loc[mask_ho0, "score"] = 1.0 - heldout_mod.loc[mask_ho0, "score"]
    after_ho0 = fit_clinical_arm(
        X_clin,
        ref_oof,
        prism_scores=heldout_mod,
        prism_train_scores=train_oof,
        categorical={"sex_male"},
    )
    np.testing.assert_array_equal(
        base.loc[base["fold"] == 1, "score"].to_numpy(),
        after_ho0.loc[after_ho0["fold"] == 1, "score"].to_numpy(),
    )
    assert not np.allclose(
        base.loc[base["fold"] == 0, "score"].to_numpy(),
        after_ho0.loc[after_ho0["fold"] == 0, "score"].to_numpy(),
    )

    # Modifying fold 1's prism_train_scores changes fold 1 only, never fold 0.
    train_mod1 = train_oof.copy()
    mask_tr1 = train_mod1["fold"] == 1
    train_mod1.loc[mask_tr1, "score"] = 1.0 - train_mod1.loc[mask_tr1, "score"]
    after_tr1 = fit_clinical_arm(
        X_clin,
        ref_oof,
        prism_scores=heldout_oof,
        prism_train_scores=train_mod1,
        categorical={"sex_male"},
    )
    np.testing.assert_array_equal(
        base.loc[base["fold"] == 0, "score"].to_numpy(),
        after_tr1.loc[after_tr1["fold"] == 0, "score"].to_numpy(),
    )
    assert not np.allclose(
        base.loc[base["fold"] == 1, "score"].to_numpy(),
        after_tr1.loc[after_tr1["fold"] == 1, "score"].to_numpy(),
    )

    # Hold-out helper with and without PRISM scores, plus mismatch guard.
    X_ho = pd.DataFrame(
        {"age_years": rng.normal(73.0, 5.0, 6), "sex_male": rng.integers(0, 2, 6)},
        index=[f"H{i}" for i in range(6)],
    )
    p_clin = fit_clinical_holdout(X_clin, y, X_ho, categorical={"sex_male"})
    assert p_clin.shape == (6,) and np.all((p_clin >= 0.0) & (p_clin <= 1.0))

    p_aug = fit_clinical_holdout(
        X_clin,
        y,
        X_ho,
        prism_dev_oof=heldout_oof.sort_values("subject")["score"].to_numpy(),
        prism_holdout=rng.uniform(0.1, 0.9, 6),
        categorical={"sex_male"},
    )
    assert p_aug.shape == (6,) and np.all((p_aug >= 0.0) & (p_aug <= 1.0))

    with pytest.raises(ValueError, match="both"):
        fit_clinical_holdout(X_clin, y, X_ho, prism_dev_oof=np.full(len(X_clin), 0.5))
    with pytest.raises(ValueError, match="both"):
        fit_clinical_holdout(X_clin, y, X_ho, prism_holdout=np.full(len(X_ho), 0.5))


def test_operating_point_bootstrap_ci_and_boundaries() -> None:
    """Bootstrap operating-point CIs handle non-boundary metrics and exact 0/1 fallbacks."""
    y = np.array([0] * 10 + [1] * 10)
    scores_mid = np.array(
        [0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.55, 0.6, 0.7]
        + [0.3, 0.4, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
    )
    folds = np.array([i % 2 for i in range(20)])
    op = operating_point_metrics(
        y, scores_mid, threshold=0.5, ci_method="bootstrap", folds=folds, n_boot=200, seed=0
    )
    assert 0.0 < op["sensitivity"] < 1.0 and 0.0 < op["specificity"] < 1.0
    assert op["sensitivity_ci"][0] <= op["sensitivity"] <= op["sensitivity_ci"][1]
    assert op["specificity_ci"][0] <= op["specificity"] <= op["specificity_ci"][1]
    assert "balanced_accuracy_ci" in op
    assert op["balanced_accuracy_ci"][0] <= op["balanced_accuracy"] <= op["balanced_accuracy_ci"][1]

    # Sensitivity == 1.0 falls back to exact Clopper-Pearson CI.
    op_one = operating_point_metrics(y, np.full_like(y, 0.9, dtype=float), threshold=0.5, ci_method="bootstrap", n_boot=200)
    assert op_one["sensitivity"] == 1.0
    assert op_one["sensitivity_ci"] == clopper_pearson_ci(10, 10)

    # Sensitivity == 0.0 falls back to exact Clopper-Pearson CI.
    op_zero = operating_point_metrics(y, np.full_like(y, 0.1, dtype=float), threshold=0.5, ci_method="bootstrap", n_boot=200)
    assert op_zero["sensitivity"] == 0.0
    assert op_zero["sensitivity_ci"] == clopper_pearson_ci(0, 10)

    with pytest.raises(ValueError, match="Unsupported ci_method"):
        operating_point_metrics(y, scores_mid, threshold=0.5, ci_method="unknown")
