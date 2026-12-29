# Checkpoints & Pretrained Backbones

No model weights are redistributed in this repository.

---

## Why Cohort-Trained PRISM-CI Checkpoints Are Withheld (TRIPOD+AI Item 22)

Stage 1 of PRISM-CI includes non-parametric and kernel classifiers (**`k`-nearest neighbors** and **radial-basis SVM**) that retain participant-derived biometric feature vectors (acoustic spectral statistics, facial/behavioral descriptors, and speech/lip embeddings) from the `N = 276` development cohort. Under **NYCU IRB-A protocol `NYCU113208AE`**, releasing fitted checkpoints carrying derived participant feature vectors publicly would pose a biometric privacy risk.

Accordingly, only the full training code, hyperparameters, configurations, and preprocessing specifications are released publicly (and `prism/run.py` caches only Stage 1 probability arrays, `prob_cache_*.pkl`, rather than serializing cohort-fitted estimators to disk). Qualified researchers seeking controlled access to cohort-specific artifacts may contact the corresponding author, **Yu Te Wang** (`yutewang@as.edu.tw`), with institutional ethics approval and a signed Data Use Agreement.

---

## Upstream Pretrained Feature-Extraction Backbones

Users extracting features on their own cohorts should download upstream checkpoints directly from their original sources and comply with each license independently.

| Component | Identifier / Checkpoint | Upstream Source | Pipeline Role | License Notice |
|---|---|---|---|---|
| **SortFormer** | `nvidia/diar_streaming_sortformer_4spk-v2.1` | https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1 | Speaker diarization (Branch A & speech masks) | NVIDIA Open Model / **Check non-commercial research terms before any commercial use** |
| **TitaNet-Large** | `titanet_large` | https://huggingface.co/nvidia/speakerverification_en_titanet_large | Assessor speaker embedding matching | Apache 2.0 (verify NeMo model card) |
| **RetinaFace** | `retina-face` (`0.0.17`) | https://github.com/serengil/retinaface | Face detection & 5-point landmarks | MIT wrapper; underlying InsightFace weights carry **non-commercial research-only restrictions** |
| **Whisper-large-v3** | `openai/whisper-large-v3` (rev `06f233fe06e710322aca913c1bc4249a0d71fce1`) | https://huggingface.co/openai/whisper-large-v3 | Branch H speech embedding (`1280`-d) | MIT |
| **AV-HuBERT Large** | `large_vox_iter5.pt` (SHA-256 `f3841f6d00039cf651c70df079993f5bb58021cd09246324a41b852ddcdf02cc`) | https://github.com/facebookresearch/av_hubert | Branch H visual-only lip embedding (`2048`-d) | **Non-commercial research-only** (check Meta/FAIR & VoxCeleb2 dataset terms) |
| **Whisper-large-zh-cv11** | `jonatasgrosman/whisper-large-zh-cv11` | https://huggingface.co/jonatasgrosman/whisper-large-zh-cv11 | Comparator reference only (Pérez-Toro *et al.*) | Apache 2.0 |
| **Breeze-ASR-25** | `MediaTek-Research/Breeze-ASR-25` | https://huggingface.co/MediaTek-Research/Breeze-ASR-25 | Automated recall-count baseline only | Apache 2.0 (verify upstream card) |

> **Note on facial cue estimators:** Branch V uses pretrained facial action unit (ME-GraphAU), emotion (EmotiEffLib), valence–arousal (ELIM), head-pose (6DRepNet), gaze (L2CS-Net), and face image quality assessment (MR-FIQA) models; consult each upstream repository for exact license terms prior to redistribution or commercial deployment.
