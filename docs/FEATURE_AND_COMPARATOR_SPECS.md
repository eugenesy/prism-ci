# Feature Extraction & Comparator Specifications

Concise technical specification accompanying the PRISM-CI public code release, complementing Supplementary Table S1 of the manuscript.

---

## 1. PRISM-CI Feature Branches

All feature extractors operate independently per participant using fixed pretrained models without label access or cohort-level fitting. Five pre-cut clips are used per participant: **INS** (instruction/learning clip, reference only, excluded from prediction) and four recall phases (**IFR**, **SDFR**, **LDFR**, **LDCR**).

### Branch A — Acoustic Descriptors (`240`-d, `extract/diarize.py`, `extract/audio_features.py`)

- **Audio & diarization (`extract/diarize.py`):** 16 kHz mono 16-bit PCM WAV processed with SortFormer (`nvidia/diar_streaming_sortformer_4spk-v2.1`) and `titanet_large`. Non-stationary spectral noise reduction (`noisereduce`, `prop_decrease=0.8`, first `0.5 s` noise profile) is applied strictly to the temporary diarizer input for timestamp estimation. Per-session speaker labels are then refined on the un-denoised audio using an assessor TitaNet template from **INS** and an unsupervised participant template from **IFR** (`patient_vs_assessor_max_sim=0.5`, `min_win=0.30`, `min_margin=0.12`). When more than two speaker clusters occur, non-assessor turns passing speaker verification are pooled into the participant mask; assessor and overlapping intervals are zero-filled directly on the unmodified raw 16 kHz waveform.
- **MFCC & spectral vector (`240` dims, `N_FFT=1600`, `HOP=512`, `N_MFCC=13`):** computed across the full zero-filled recall waveform (contrasting with Branch H, which masks pooling strictly to active participant-speech frames):
  - 13 MFCCs × 6 summary statistics (`mean`, `std`, `min`, `max`, `median`, `range`) = `78`
  - Global MFCC summaries (`mean`, `std`, `var`) = `3`
  - 13 Δ MFCCs × 6 summary statistics = `78`
  - 13 ΔΔ MFCCs × 6 summary statistics = `78`
  - Spectral summaries (`spectral_rolloff`, `spectral_bandwidth`, `zero_crossing_rate`, frame means using `librosa` defaults: `n_fft`/`frame_length=2048`, `hop_length=512`) = `3`
- **Fold-internal preprocessing (`prism/stage1.py`):** training-mean imputation → Pearson filter (`|r| ≥ 0.1, p ≤ 0.05`; fallback to all columns if none pass) → `StandardScaler` (non-tree models only). Inner OOF: exact **leave-one-subject-out (LOSO)** CV. Logistic regression uses `C=1.0, max_iter=1000`.

### Branch V — Facial & Behavioral Descriptors (`768`-d, `extract/video_features.py`)

- **Frame-level extraction:** RetinaFace face detection (threshold `0.9`) paired with five fixed pretrained estimators and MR-FIQA quality scoring, yielding **58 base per-frame signals** (upstream frame-level extraction is external to this repository; `extract/video_features.py` implements the full cleaning, smoothing, speech/pause gating, `INS` normalization, and 768-d aggregation):
  - 41 facial action units (AUs; upper/lower subsets tracked separately)
  - 8 discrete emotions
  - 2 continuous valence–arousal estimates
  - 3 head-pose angles (`pitch`, `yaw`, `roll` in degrees)
  - 4 gaze signals (2 gaze angles in radians — convert from degrees if an upstream L2CS-Net export stores degrees — + 2 gaze confidences)
- **Cleaning & temporal smoothing:**
  - Quality mask: `face_detected & (fiqa_score > 0.5)` (fallback `> 0.0` if `< 15` valid frames, then `face_detected`).
  - Circular angle unwrapping and isolated single-frame glitch rejection (`> 15°` for head pose, `> 0.5 rad` for gaze), avoiding bleeding across missing-frame gaps.
  - Centered 5-frame rolling median smoothing over valid frames (invalid entries remain `NaN`).
- **Exact `768`-d composition (three concatenated blocks):**
  - **Whole-clip block (`300`-d):** `58 × 5` statistics (`median`, `IQR`, 90th-percentile range `r90`, mean 5-frame absolute velocity `vel5m`, 90th-percentile 5-frame velocity `vel5q90`) = `290` + `10` kinematic summaries (head speed median/q90/stillness, gaze deviation median/aversion fraction, upper/lower AU activity & log-ratio, brow-furrow fraction, smile fraction).
  - **Speech/pause-gated block (`294`-d):** participant active-speech (`S`) vs. non-speech pause (`P`) frames mapped from the diarized waveform → `58 × 5` regime descriptors (`P_med`, `P_vel5m`, `S_vel5m`, `S − P` median difference, `log((S_vel5m + 1e-4)/(P_vel5m + 1e-4))`) = `290` + `4` regime kinematics (`P` gaze aversion, `S` gaze aversion, `P` brow furrow, `P` head stillness).
  - **INS-normalized block (`174`-d):** per-participant relative shifts against the **INS** learning clip → `58 × 3` features (`clip − INS` median, `log` velocity ratio vs. `INS`, and `P − INS` median).
- **Fold-internal preprocessing (`prism/stage1.py`):** training-median imputation → zero-variance column drop → `RobustScaler` clipped to `[-5, 5]` (non-tree models only). Inner OOF: **stratified 10-fold CV** (`seed=42`). Logistic regression uses `C=0.05, max_iter=2000`.

### Branch H — Frozen Foundation-Model Embeddings (`1280`-d + `2048`-d, Separate Streams, `extract/foundation_features.py`)

The two embeddings are **never concatenated**; each feeds its own `L2` logistic regression stream (`C=0.05, max_iter=2000`) under inner **stratified 10-fold CV** (`seed=42`). Neither stream applies **INS** subtraction.

- **Whisper-large-v3 (`1280`-d):** `openai/whisper-large-v3` encoder last hidden state computed over 30-s chunks of the zero-filled 16 kHz participant waveform (chunks without speech are skipped). Active-speech sample masks exclude exact-zero runs of `≥ 160` samples (`10 ms`). Hidden vectors (`20 ms` / `320` samples per frame) are mean-pooled strictly across frames overlapping active participant speech.
- **Visual-only AV-HuBERT Large (`2048`-d):** `large_vox_iter5.pt` (24 Transformer layers, hidden dim `1024`) evaluated in **visual-only mode** (`audio=None`). Tracked 5-point RetinaFace landmarks (5 fps, linearly interpolated to `25 Hz` with 12-frame moving-average smoothing on upper-face anchors) are warped via Umeyama 2D similarity transform onto a canonical `256×256` frame (`IOD = 74 px`) and cropped to an `88×88` grayscale mouth-centered ROI. LayerNormed outputs are averaged across all 24 layers and pooled as `[speech_mean, speech_std]` over active participant-speech frames (fallback to all frames if `< 5` speech frames).
- **Fold-internal preprocessing (`prism/stage1.py`):** per stream, training-median imputation → zero-variance column drop → row-wise `L2` normalization → `StandardScaler`.

---

## 2. Comparator Adaptations & Mandarin Substitutions

All comparators were trained on identical outer 10-fold development splits (`seed=42`), refitted on all 276 development participants for frozen hold-out scoring, and combined across the four recall phases with equal-weight averaging. Third-party comparator source code is not redistributed in this repository.

| Comparator | Architecture & Key Training Settings | Mandarin / Tooling Adaptation |
|---|---|---|
| **Feng *et al.* (DiVA)** | End-to-end audio-visual network (~`60.7M` params in manuscript adaptation; `seed=42`): 6-s segments (3-s stride), `32` RGB `224×224` face frames (`6 Hz`) + `128`-bin log-Mel filterbank (`1024×128`), 4-block `Conv3D`/`Conv2D` stems (`512`-d) → shared & modality-specific encoders (`256`-d) → cross-modal fusion (CMF). Loss in fp32: `L_cls + α L_sim (5-kernel RBF MMD²) + β L_diff (HSIC, σ=1.0, ε=1e-6) + γ (L_adv^c(GRL) + L_adv^p)` with `α=1e-4, β=1.0, γ=1.0`. Optimizer: `AdamW (lr=1e-4, weight_decay=1e-4)`, `CosineAnnealingLR`, batch `32`, max `50` epochs, grad clip `5.0`, `bfloat16` autocast, early stopping (patience `10`) on participant-level 4-phase AUROC over an inner `10%` participant-disjoint validation split. Augmentations (`p=0.5`): flip, brightness `±20%`, rotation `±15°` (video); Gaussian noise `σ=0.1`, SpecAugment time/freq mask (audio). Per-fold fbank z-score fitted strictly on inner training clips. | Adapted from picture description to CVVLT recall phases on identical diarized audio and tracked face crops; trained from scratch on `N=276`. |
| **Pérez-Toro *et al.*** | `whisper-large-zh-cv11` (`1280`-d) + `17` extended voice-activity detection features (`1297`-d) → `MLP(128, identity)`. | Uses `jonatasgrosman/whisper-large-zh-cv11` on identical diarized participant speech. |
| **Agbavor & Liang** | Whisper (`1280`-d) → `SVM + LR + MLP` probability vote. | Evaluated on identical diarized participant speech. |
| **Gao *et al.*** | Whisper + Times-Whisper (`16`-bin temporal mean pooling) + `43` lexical/POS/timing features → top-3 of 4 vote. | Substituted `openai/whisper-large-v3` transcripts and `jieba.posseg` for Mandarin POS tags. |
| **Zhang *et al.*** | `34` acoustic and lexical/POS features → `RandomForest(100)`. | Substituted `jieba` tokenization/POS tags for Mandarin lexical features. |
| **Possemis *et al.* ASR** | `12` automated recall counts (hits, intrusions, repetitions across 4 phases) → `L2 LogisticRegression (C=1.0)`. | Substituted `MediaTek-Research/Breeze-ASR-25` for Taiwanese Mandarin ASR transcription. |
