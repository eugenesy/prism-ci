"""Bidirectional and nested 1-df logistic likelihood-ratio tests (LRT).

Evaluates whether adding one score vector (`x_add`) improves logistic model fit over a
null predictor matrix (`X_null`):
  - Null model: logit P(Y = 1) = beta_0 + X_null @ beta
  - Full model: logit P(Y = 1) = beta_0 + X_null @ beta + gamma * x_add
  - Test statistic: Delta D = max(0, 2 * (ll_full - ll_null))
  - Finite-sample calibration: parametric bootstrap (default B=5000, seed=0) using
    (r + 1) / (n_valid + 1) over non-degenerate bootstrap draws
  - Multiplicity adjustment: Holm-Bonferroni step-down within each comparison family

Note:
    For manuscript Table IV(b), pass fold-internal clinical baseline logits via ``--comparators``
    with separate Holm families (``m=3`` manual clinical, ``m=2`` automated ASR); ``--null-cols``
    supports multi-covariate null baselines.

Example:
    python scripts/lrt_evaluation.py \\
        --input results/scores.csv \\
        --label-col y \\
        --primary-col prism_ci \\
        --comparators comp_a comp_b \\
        --standardize \\
        --n-boot 5000 \\
        --seed 0 \\
        --output results/lrt_summary.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from prism.stats import holm_bonferroni, param_boot_lrt  # noqa: E402


def zscore(x: np.ndarray) -> np.ndarray:
    """Standardize a 1-D vector to zero mean and unit population standard deviation."""
    arr = np.asarray(x, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("Input score column contains NaN or infinite values.")
    sd = float(arr.std(ddof=0))
    return (arr - float(arr.mean())) / (sd if sd > 0.0 else 1.0)


def run_lrt_table(
    df: pd.DataFrame,
    label_col: str,
    primary_col: str,
    comparators: list[str] | None = None,
    null_cols: list[str] | None = None,
    standardize: bool = False,
    one_way: bool = False,
    n_boot: int = 5000,
    seed: int = 0,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Run nested logistic LRT comparisons and return a Holm-adjusted summary DataFrame."""
    y = df[label_col].to_numpy(dtype=int)
    s_primary = df[primary_col].to_numpy(dtype=float)
    if standardize:
        s_primary = zscore(s_primary)

    if null_cols:
        X_null = np.column_stack(
            [zscore(df[c].to_numpy(dtype=float)) if standardize else df[c].to_numpy(dtype=float) for c in null_cols]
        )
        fwd = param_boot_lrt(X_null, s_primary, y, n_boot=n_boot, seed=seed, n_jobs=n_jobs)
        return pd.DataFrame(
            [
                {
                    "comparison": f"{primary_col} over {'+'.join(null_cols)}",
                    "fwd_ddev": fwd["ddev"],
                    "fwd_p_pboot": fwd["p_pboot"],
                    "fwd_p_chi2": fwd["p_chi2"],
                    "fwd_n_valid": int(fwd["n_valid"]),
                    "fwd_p_holm": fwd["p_pboot"],
                    "fwd_p_chi2_holm": fwd["p_chi2"],
                }
            ]
        )

    if not comparators:
        raise ValueError("Provide either --comparators or --null-cols.")

    rows = []
    for col in comparators:
        s_comp = df[col].to_numpy(dtype=float)
        if standardize:
            s_comp = zscore(s_comp)
        fwd = param_boot_lrt(s_comp, s_primary, y, n_boot=n_boot, seed=seed, n_jobs=n_jobs)
        row = {
            "comparator": col,
            "fwd_ddev": fwd["ddev"],
            "fwd_p_pboot": fwd["p_pboot"],
            "fwd_p_chi2": fwd["p_chi2"],
            "fwd_n_valid": int(fwd["n_valid"]),
        }
        if not one_way:
            rev = param_boot_lrt(s_primary, s_comp, y, n_boot=n_boot, seed=seed, n_jobs=n_jobs)
            row.update(
                {
                    "rev_ddev": rev["ddev"],
                    "rev_p_pboot": rev["p_pboot"],
                    "rev_p_chi2": rev["p_chi2"],
                    "rev_n_valid": int(rev["n_valid"]),
                }
            )
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df["fwd_p_holm"] = holm_bonferroni(out_df["fwd_p_pboot"].tolist())
    out_df["fwd_p_chi2_holm"] = holm_bonferroni(out_df["fwd_p_chi2"].tolist())
    if not one_way:
        out_df["rev_p_holm"] = holm_bonferroni(out_df["rev_p_pboot"].tolist())
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Nested 1-df logistic LRT evaluation.")
    parser.add_argument("--input", type=Path, required=True, help="CSV with labels and score columns.")
    parser.add_argument("--label-col", default="y", help="Binary label column (0/1).")
    parser.add_argument("--primary-col", default="prism_ci", help="Primary model score column.")
    parser.add_argument("--comparators", nargs="+", default=None, help="Comparator score columns.")
    parser.add_argument(
        "--null-cols",
        nargs="+",
        default=None,
        help="Multi-covariate null baseline columns (runs forward nested LRT).",
    )
    parser.add_argument("--one-way", action="store_true", help="Run forward LRT only (skip reverse).")
    parser.add_argument("--standardize", action="store_true", help="Z-score predictor columns first.")
    parser.add_argument("--n-boot", type=int, default=5000, help="Parametric bootstrap draws.")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel worker processes.")
    parser.add_argument("--output", type=Path, required=True, help="Output summary CSV path.")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    out_df = run_lrt_table(
        df,
        label_col=args.label_col,
        primary_col=args.primary_col,
        comparators=args.comparators,
        null_cols=args.null_cols,
        standardize=args.standardize,
        one_way=args.one_way,
        n_boot=args.n_boot,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
