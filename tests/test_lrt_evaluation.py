"""Tests for parametric-bootstrap nested logistic LRT evaluation."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from prism.stats import holm_bonferroni, logit_llf, param_boot_lrt

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_holm_bonferroni_sequence_and_dict() -> None:
    adj_list = holm_bonferroni([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(adj_list, [0.04, 0.09, 0.09, 0.2])
    adj_dict = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.2})
    assert np.isclose(adj_dict["a"], 0.04)
    assert np.isclose(adj_dict["b"], 0.09)
    assert np.isclose(adj_dict["d"], 0.2)


def test_param_boot_lrt_signal_vs_noise() -> None:
    rng = np.random.default_rng(123)
    n = 160
    s_base = rng.normal(size=n)
    s_signal = rng.normal(size=n)
    logits = 0.5 * s_base + 1.4 * s_signal
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logits))).astype(int)
    s_noise = rng.normal(size=n)

    res_sig = param_boot_lrt(s_base, s_signal, y, n_boot=200, seed=0, n_jobs=1)
    res_noi = param_boot_lrt(s_base, s_noise, y, n_boot=200, seed=0, n_jobs=1)

    assert res_sig["ddev"] > 10.0
    assert res_sig["p_pboot"] < 0.02
    assert res_sig["n_valid"] == 200.0
    assert res_noi["p_pboot"] > 0.05

    # Exact determinism for fixed seed
    res_rep = param_boot_lrt(s_base, s_signal, y, n_boot=200, seed=0, n_jobs=1)
    assert res_rep == res_sig


def test_param_boot_lrt_valid_draw_guard() -> None:
    # Extreme null separation yields degenerate single-class bootstrap draws; verify p uses n_valid.
    X0 = np.array([-20.0] * 10 + [20.0] * 10)
    x_add = np.linspace(-1.0, 1.0, 20)
    y = np.array([0] * 10 + [1] * 10)
    ll0, _ = logit_llf(X0, y, warn_on_fail=False)
    assert np.isfinite(ll0)
    res = param_boot_lrt(X0, x_add, y, n_boot=50, seed=0, n_jobs=1)
    assert res["n_valid"] >= 0.0
    if res["n_valid"] > 0:
        assert 0.0 < res["p_pboot"] <= 1.0
    else:
        assert np.isnan(res["p_pboot"])


def test_lrt_cli_roundtrip_and_null_cols(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 120
    age = rng.normal(0.0, 1.0, n)
    edu = rng.normal(0.0, 1.0, n)
    prism = rng.normal(0.0, 1.0, n)
    comp = rng.normal(0.0, 1.0, n)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-(0.4 * age + 1.2 * prism)))).astype(int)
    in_csv = tmp_path / "scores.csv"
    pd.DataFrame({"y": y, "prism_ci": prism, "comp_a": comp, "age": age, "edu": edu}).to_csv(
        in_csv, index=False
    )

    out_bi = tmp_path / "lrt_bi.csv"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "lrt_evaluation.py"),
            "--input",
            str(in_csv),
            "--comparators",
            "comp_a",
            "--standardize",
            "--n-boot",
            "100",
            "--seed",
            "0",
            "--output",
            str(out_bi),
        ],
        check=True,
    )
    df_bi = pd.read_csv(out_bi)
    assert {"comparator", "fwd_ddev", "fwd_p_pboot", "fwd_p_holm", "rev_p_pboot"} <= set(df_bi.columns)
    assert df_bi.loc[0, "fwd_p_pboot"] < 0.05

    out_null = tmp_path / "lrt_null.csv"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "lrt_evaluation.py"),
            "--input",
            str(in_csv),
            "--null-cols",
            "age",
            "edu",
            "--standardize",
            "--n-boot",
            "100",
            "--seed",
            "0",
            "--output",
            str(out_null),
        ],
        check=True,
    )
    df_null = pd.read_csv(out_null)
    assert len(df_null) == 1 and df_null.loc[0, "fwd_p_pboot"] < 0.05
