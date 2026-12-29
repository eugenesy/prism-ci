"""Feature extraction modules for PRISM-CI.

Modules:
  - ``diarize``: SortFormer v2.1 + TitaNet-Large speaker diarization and raw zero-filling.
  - ``audio_features``: Branch A 240-d MFCC, delta, delta-delta, and spectral descriptors.
  - ``video_features``: Branch V 768-d quality-masked, speech/pause-gated, INS-normalized descriptors.
  - ``foundation_features``: Branch H Whisper-large-v3 (1280-d) and visual-only AV-HuBERT Large (2048-d).
"""
