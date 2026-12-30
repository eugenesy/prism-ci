# PRISM-CI

**Cross-Phase Multimodal Pre-Screening for Cognitive Impairment From Verbal-Memory Recordings**

![Status](https://img.shields.io/badge/Manuscript-Under%20Review-lightgrey.svg)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-blue.svg)](pyproject.toml)
[![CI](https://github.com/eugenesy/prism-ci/actions/workflows/ci.yml/badge.svg)](https://github.com/eugenesy/prism-ci/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25784234.svg)](https://doi.org/10.5281/zenodo.25784234)

Reference implementation of **PRISM-CI**, a leakage-free cross-phase multimodal ensemble pipeline for cognitive impairment pre-screening from recorded Chinese Version Verbal Learning Test (CVVLT) assessments.

![PRISM-CI Architecture](assets/architecture.png)

> **Research & Clinical Intended-Use Disclaimer:** This software is a **research prototype** and is **not a medical or diagnostic device**. It must not be used for standalone clinical diagnosis or treatment decisions. In the accompanying study, cognitive impairment is defined operationally as raw Taiwanese MoCA `< 26` (without education adjustment). Because screening prevalence strongly affects calibration and operating-point specificity, **local threshold recalibration is required** before deployment in any new population or clinical setting.

---

## Repository Contents

| Included | Not Included |
|---|---|
| ✅ Core PRISM-CI pipeline (`prism/`): Stage 1 (16 streams), Stage 2 (`S1`–`S4` × 9 training-free combiners), Stage 3 (fixed equal four-phase mean), ablations, calibration, and statistics | ❌ LAST participant audio, video, derived feature matrices, or clinical metadata (restricted under IRB `NYCU113208AE`) |
| ✅ Branch A diarization (`extract/diarize.py`) and 240-d acoustic extractor (`extract/audio_features.py`) | ❌ Cohort-trained Stage 1 checkpoints (see [`checkpoints/README.md`](checkpoints/README.md) for TRIPOD+AI Item 22 privacy rationale) |
| ✅ Branch V 768-d facial/behavioral aggregator (`extract/video_features.py`) and Branch H Whisper-large-v3 + AV-HuBERT Large extractors (`extract/foundation_features.py`) | ❌ Third-party facial estimator repos and comparator re-implementations (documented in [`docs/FEATURE_AND_COMPARATOR_SPECS.md`](docs/FEATURE_AND_COMPARATOR_SPECS.md)) |
| ✅ Parametric-bootstrap nested logistic LRT CLI (`scripts/lrt_evaluation.py`) | ❌ Raw MoCA test items or CVVLT recall word lists |
| ✅ `~35 s` CPU end-to-end synthetic demo (`scripts/run_synthetic_demo.py`; `--full` for exact Branch A LOSO + 10-fold inner CV) | |
| ✅ 19 YAML configurations (`configs/`) and unit/hygiene tests (`tests/`) | |
| ✅ Archival Extended Supplementary Material ([`docs/Supplement_PRISM_CI_extended.pdf`](docs/Supplement_PRISM_CI_extended.pdf)) with 27-item TRIPOD+AI checklist | |
| ✅ Exact feature extraction & comparator specifications ([`docs/FEATURE_AND_COMPARATOR_SPECS.md`](docs/FEATURE_AND_COMPARATOR_SPECS.md)) | |

---

## Installation

Python 3.10–3.12 on CPU is sufficient for the ensemble pipeline, feature extraction, LRT evaluation, and tests. On Linux, ensure `libsndfile1` is installed for `soundfile`.

```bash
git clone https://github.com/eugenesy/prism-ci.git
cd prism-ci
pip install -e ".[dev]"
```

Exact pinned CPU versions used for verification are listed in [`requirements.txt`](requirements.txt).

Optional GPU dependencies for raw media extraction (`nemo_toolkit`, `noisereduce`, `torch`, `torchaudio`, `transformers`, `opencv-python`, and `fairseq`) are imported lazily inside `extract/diarize.py` and `extract/foundation_features.py`, keeping the default CPU installation lightweight.

---

## Quickstart (`~35 s` CPU, Synthetic Data)

Verify the full pipeline end-to-end on purely random, zero-PHI synthetic arrays matching the exact manuscript feature dimensions (`240`, `768`, `1280`, `2048`) across all four recall phases (`IFR`, `SDFR`, `LDFR`, `LDCR`):

```bash
python scripts/run_synthetic_demo.py --out-dir /tmp/prism_ci_demo
```

The default quickstart mode (`~35 s` single-threaded CPU) uses 2-fold inner CV for fast verification; pass `--full` to run exact Branch A LOSO and 10-fold inner CV for Branches V and H (`N_dev=36, N_hold=30, 3` folds).

Expected representative output (**strictly synthetic random smoke-test numbers, no clinical meaning**):

```text
=== PRISM-CI SYNTHETIC DATA DEMO (RANDOMLY GENERATED, NON-CLINICAL) ===
All features, labels, and identifiers below are synthetic random arrays for smoke testing.
Quickstart mode (2-fold inner CV for fast CPU verification); pass --full for exact Branch A LOSO + 10-fold inner CV.

Phases: IFR, SDFR, LDFR, LDCR | Streams/phase: 16 (7A + 7V + 2H)
Stage 2 configs evaluated per phase-fold: min=63, max=72 (deduplicated S1-S4 x 9 combiners)
Synthetic Dev CV (24 samples, 2 folds): rank AUROC=0.875 [0.722, 1.000] | raw AUROC=0.764 | Platt Brier=0.216
Synthetic Hold-Out (20 samples, prev=20.0%): raw AUROC=0.891 [0.625, 1.000] | CITL raw=-1.00 -> reweighted=+0.19
Synthetic Nested LRT (B=200): fwd dDev=9.85 (p=0.0050), rev dDev=3.09 (p=0.0945)
Completed in 32.62 s.
```

Run the test suite:

```bash
pytest -v
```

---

## Running PRISM-CI on Your Own Cohort

Prepare per-phase `.npz` feature matrices and stratified split `.npz` files following [`data/README.md`](data/README.md), then run:

```bash
# Run all 10 outer CV folds and aggregate OOF predictions, thresholds, and metrics
python -m prism.run --config configs/prism_ci.yaml --all-folds

# Optional: also refit on full development cohort and score an external hold-out cohort
python -m prism.run --config configs/prism_ci.yaml --all-folds --holdout-npz "features/holdout_{phase}.npz"
```

> **Numerical precision note:** Feature matrices preserve their stored floating-point dtype (`float32` or `float64`); upcasting `float32` inputs to `float64` across platforms can shift pooled AUROC by `~0.001–0.002` due to linear-solver tolerances.

### Standalone Nested Logistic LRT

Evaluate whether one score column adds statistically significant fit beyond comparator scores (or multi-covariate clinical baselines) with finite-sample parametric bootstrap calibration and Holm-Bonferroni adjustment:

```bash
python scripts/lrt_evaluation.py \
    --input results/scores.csv \
    --label-col y \
    --primary-col prism_ci \
    --comparators comp_a comp_b \
    --standardize \
    --n-boot 5000 \
    --seed 0 \
    --output results/lrt_summary.csv
```

For manuscript **Table IV(b)**, the null predictor is each fold-internal clinical baseline's **logit** (`log(p/(1-p))`) and Holm adjustment is applied separately within the manual clinical family (`m=3`: demographics, manual recall scores, combined) and the automated ASR family (`m=2`: ASR recall, ASR recall + demographics), e.g., passing `--comparators demo_logit scores_logit both_logit --one-way` (or omitting `--one-way` for reverse tests in Supp. Table S6(b)). `scripts/run_synthetic_demo.py` also exercises fold-internal clinical stacking (`load_stage3_fold_scores` + `fit_clinical_arm`) and both Table IV(b) baseline-logit LRT families on synthetic data. The `--null-cols age_years sex_male education_years` option (with optional `--one-way`) is provided as a general multi-covariate LRT utility.

---

## Method Summary

| Component | Specification |
|---|---|
| **Recall phases** | **IFR** (immediate free recall), **SDFR** (30-s delayed free recall), **LDFR** (10-min delayed free recall), **LDCR** (10-min delayed category-cued recall). **INS** (instruction/learning clip) is used only as a diarization template and Branch V baseline reference, never for prediction. |
| **Branch A (`240`-d, 7 streams)** | Diarized 16 kHz participant speech (SortFormer v2.1 + `titanet_large`); 13 MFCC + Δ + ΔΔ × 6 stats (`234`) + 3 global + 3 spectral (`6`). Fold-internal: mean impute → Pearson `\|r\| ≥ 0.1, p ≤ 0.05` (fallback: all) → `StandardScaler` (non-trees) → inner **LOSO** → LR (`C=1.0`), KNN (`k=5`), RBF-SVC (`C=1.0`), RF (`200`), LightGBM, XGBoost (`logloss`), MLP (`(100,)`, `200` iters). |
| **Branch V (`768`-d, 7 streams)** | Whole-clip (`300`) + speech/pause-gated (`294`) + `INS`-normalized (`174`) features from 58 RetinaFace/FIQA (`>0.5`) frame signals. Fold-internal: median impute → zero-variance drop → `RobustScaler` clipped `[-5, 5]` (non-trees) → inner **stratified 10-fold CV** → same 7 models (**LR `C=0.05`, `max_iter=2000`**). |
| **Branch H (`1280 + 2048`-d, 2 streams)** | Frozen `whisper-large-v3` speech mean (`1280`-d) and visual-only `AV-HuBERT Large` (`large_vox_iter5.pt`, `88×88` `25 Hz` mouth-ROI, 24-layer mean+std, `2048`-d), modeled **separately** (never concatenated). Fold-internal: median impute → zero-variance drop → row-wise `L2` norm → `StandardScaler` → LR (`C=0.05`, `max_iter=2000`, inner **stratified 10-fold CV**). |
| **Stage 2 (within-phase)** | `S1`/`S2`/`S3` (top-1/2/3 per branch; H capped at 2 → `K=3,6,8`) + `S4` (global top-`K ∈ {3,5,7,10,16}`), deduplicated × **9 training-free combiners** (`F-mean`, `F-gmean`, `F-hmean`, `F-powmean2`, `F-median`, `F-max`, `F-min`, `F-borda`, `F-vote`) = `63–72` evaluations/phase-fold. |
| **Stage 3 (cross-phase)** | Fixed equal four-phase arithmetic mean (`0` searched parameters). |
| **Inference & Calibration** | Stratified bootstrap (`10,000` draws, `seed=0`); `operating_point_metrics(..., ci_method="clopper_pearson")` is the fast default while `ci_method="bootstrap"` reproduces the manuscript's 10,000-draw stratified bootstrap CIs for non-boundary proportions with exact Clopper–Pearson CIs at `0`/`1` boundaries; Platt scaling (`C=1e6, lbfgs`); prevalence-ratio importance reweighting; primary 1-df nested logistic LRT (`B=5,000`, `seed=0`, `(r+1)/(B+1)`, Holm step-down). |

Full extraction and comparator adaptation details appear in [`docs/FEATURE_AND_COMPARATOR_SPECS.md`](docs/FEATURE_AND_COMPARATOR_SPECS.md).

---

## Paper Artifact Mapping

| Manuscript / Supplement Element | Repository Artifact |
|---|---|
| Fig. 1 (PRISM-CI architecture) | [`assets/architecture.png`](assets/architecture.png) |
| Section III-C / Supp. Table S1 (features & hyperparameters) | `prism/stage1.py`, `prism/classifiers.py`, `extract/diarize.py`, `extract/audio_features.py`, `extract/video_features.py`, `extract/foundation_features.py`, [`docs/FEATURE_AND_COMPARATOR_SPECS.md`](docs/FEATURE_AND_COMPARATOR_SPECS.md) |
| Section III-D / Alg. 1 (Stage 2 & Stage 3) | `prism/fusion.py`, `prism/stage2.py`, `prism/phase_average.py`, `configs/prism_ci.yaml` |
| Table II & Table IV(b) (primary nested LRTs) | `scripts/lrt_evaluation.py`, `prism/stats.py` |
| Table III / Supp. Table S2 / Extended Tables E1–E2 (thresholds & calibration) | `prism/metrics.py`, [`docs/Supplement_PRISM_CI_extended.pdf`](docs/Supplement_PRISM_CI_extended.pdf) |
| Table IV(a)–(b) (clinical & ASR baselines and fold-internal stacked models) | `prism/clinical.py`, `configs/clinical.yaml` |
| Table V (phase, fixed-mean, branch, and LOPO ablations) | `prism/ablations.py`, `configs/ablations/` |
| Table VI(a) / Supp. Table S3(c) / Extended Table E3 (MoCA cutoffs) | `prism/labels.py`, `configs/labels_moca.yaml`, [`docs/Supplement_PRISM_CI_extended.pdf`](docs/Supplement_PRISM_CI_extended.pdf) |
| Supp. Table S4(b) (label-permutation negative control) | `configs/permutation_null.yaml` |
| Supp. Table S5 / Extended Table E4 (demographic subgroups) | [`docs/Supplement_PRISM_CI_extended.pdf`](docs/Supplement_PRISM_CI_extended.pdf) |
| Extended Table E5 (27-item TRIPOD+AI checklist) | [`docs/Supplement_PRISM_CI_extended.pdf`](docs/Supplement_PRISM_CI_extended.pdf) |

---

## Configuration Index (19 YAMLs)

| Path | Purpose |
|---|---|
| `configs/prism_ci.yaml` | Canonical 4-phase, 3-branch (16-stream) PRISM-CI run |
| `configs/permutation_null.yaml` | Label-permutation negative control (`permute_labels: 42`) |
| `configs/clinical.yaml` | Generic schema for demographics, manual CVVLT recall, and ASR recall baselines |
| `configs/labels_moca.yaml` | All 6 MoCA cutoff / exclusion / education-adjusted outcome arms |
| `configs/ablations/abl_phase_{IFR,SDFR,LDFR,LDCR}.yaml` | 4 single-phase ablations |
| `configs/ablations/abl_fixed_mean_64.yaml` | Fixed 64-stream unweighted mean (`stage2: {strategy: all, rule: F-mean}`) |
| `configs/ablations/abl_branch_{A,V,H,AV,AH,VH}.yaml` | 6 modality-subset ablations |
| `configs/ablations/abl_lopo_no_{IFR,SDFR,LDFR,LDCR}.yaml` | 4 leave-one-phase-out ablations |

> **Note:** All ablation configs under `configs/ablations/` reuse cached Stage 1 probabilities (`stage1_from: prism_ci`), so invoke them with `--stages 2,3` after completing `configs/prism_ci.yaml`.

---

## Data Access & Ethics

Data collection was approved by **Institutional Review Board A (IRB-A) of National Yang Ming Chiao Tung University (NYCU)**, protocol **`NYCU113208AE`** (continuing approval renewed November 30, 2025, valid through January 22, 2027), with written informed consent from all participants.

Because participant recordings, derived biometric features, and clinical metadata are protected under IRB restrictions, they are not distributed in this repository. Qualified researchers may request controlled access by contacting the corresponding author, **Yu Te Wang** (`yutewang@as.edu.tw`), with proof of institutional ethics approval and a signed Data Use Agreement.

---

## License & Third-Party Notices

- **Source code, configurations, scripts, and tests:** [MIT License](LICENSE).
- **Archival Extended Supplement PDF** (`docs/Supplement_PRISM_CI_extended.pdf`): excluded from the MIT code license; provided strictly as an archival scientific companion document.
- **External pretrained models:** referenced only by identifier/URL in [`checkpoints/README.md`](checkpoints/README.md) and governed by their respective upstream licenses (including non-commercial research-only terms for AV-HuBERT, RetinaFace, and SortFormer).

---

## Citation

The accompanying manuscript is currently under peer review; its bibliographic citation will be added upon publication. If you use this codebase, please cite the software release:

```bibtex
@software{sy2026prismci_code,
  author  = {Sy, Eugene and Chiu, I and Tsai, Ching-Hung and Wang, Hsin-Min and
             Liu, Pangfeng and Chen, Liang-Yu and Tseng, Sung-Hua and Huang, An-Chun and
             Huang, Chung-Yu and Yen, Ko-Han and Lin, Ming-Hsien and Chen, Liang-Kung and
             Peng, Li-Ning and Wang, Yu Te and Tsao, Yu},
  title   = {{PRISM-CI} Software Release},
  year    = {2026},
  version = {1.0.1},
  doi     = {10.5281/zenodo.25784234},
  url     = {https://github.com/eugenesy/prism-ci}
}
```
