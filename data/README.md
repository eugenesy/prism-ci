# Data Directory & Input Schema

Participant recordings, derived feature matrices, split files, and clinical metadata from the **LAST** cohort are restricted under **NYCU IRB-A protocol `NYCU113208AE`** (continuing approval renewed November 30, 2025, valid through January 22, 2027) and are **not** stored in this repository.

## Controlled Access Request

Qualified researchers may request access by contacting the corresponding author:

- **Yu Te Wang** (`yutewang@as.edu.tw`), Research Center for Information Technology Innovation, Academia Sinica, Taipei, Taiwan.
- Requests require institutional ethics/IRB approval and execution of a Data Use Agreement (DUA).

---

## Running PRISM-CI on Your Own Cohort

To run `configs/prism_ci.yaml` on an external dataset, place per-phase `.npz` files in `data/features/` and split files in `data/splits/`. All files are loaded with `allow_pickle=False`, so string arrays must use fixed-width Unicode dtype (`np.asarray(ids, dtype=str)`).

### 1. Per-Phase Feature Files (`data/features/{phase}.npz`)

Expected recall phase names: `IFR`, `SDFR`, `LDFR`, `LDCR`. (The `INS` instruction/learning clip is used only during upstream diarization and Branch V baseline normalization and is excluded from prediction.)

| Key | Shape | Dtype | Description |
|---|---|---|---|
| `subjects` | `(N,)` | Unicode string (`<U...`) | Unique participant identifiers |
| `y` | `(N,)` | `int64` / `int32` | Binary outcome (`1` = impaired, `0` = unimpaired) |
| `X_audio` | `(N, 240)` | `float64` / `float32` | Branch A MFCC/Δ/ΔΔ/spectral descriptors |
| `X_video` | `(N, 768)` | `float64` / `float32` | Branch V facial/behavioral descriptors |
| `X_whisper` | `(N, 1280)` | `float64` / `float32` | Branch H Whisper-large-v3 speech-mean embedding |
| `X_avhubert` | `(N, 2048)` | `float64` / `float32` | Branch H visual-only AV-HuBERT Large mean+std embedding |

Missing values (`NaN`) inside feature matrices are imputed strictly within each training fold (`mean` for Branch A, `median` for Branches V and H).

### 2. Cross-Validation Split Files (`data/splits/fold_{fold}.npz`)

| Key | Shape | Dtype | Description |
|---|---|---|---|
| `train_ids` | `(N_train,)` | Unicode string (`<U...`) | Training participant IDs for fold `k` |
| `heldout_ids` | `(N_test,)` | Unicode string (`<U...`) | Disjoint held-out participant IDs for fold `k` |

Use `prism.splits.make_folds` and `prism.splits.save_folds` to generate stratified pickle-free splits.

### 3. Reusing Subsets of Branches or Phases

PRISM-CI supports running any non-empty subset of branches (`[A]`, `[V]`, `[H]`, `[A, H]`, etc.) and any subset of recall phases (`[IFR]`, `[LDCR]`, etc.) by editing `branches` and `phases` in your YAML config (see `configs/ablations/`). Only the feature keys required by the configured branches need to be present in each `.npz`.

### 4. Prevalence-Shift Recalibration Note

Because screening prevalence directly shifts predicted risk calibration and threshold-based PPV/specificity, always evaluate local calibration (Brier score, slope, CITL) and recalibrate operating thresholds on target-setting data before any real-world deployment.
