"""Branch A acoustic feature extractor (240-d MFCC, delta, delta-delta, and spectral descriptors).

Expected input: 16 kHz mono WAV waveform containing diarized participant speech with
non-participant/overlap intervals zero-filled.

Feature breakdown (240 dimensions total):
  - 13 MFCCs x 6 statistics (mean, std, min, max, median, range) = 78
  - 3 global MFCC summaries (mean, std, var) = 3
  - 13 delta MFCCs x 6 statistics = 78
  - 13 delta-delta MFCCs x 6 statistics = 78
  - 3 spectral summaries (rolloff, bandwidth, zero-crossing rate) = 3
"""
from __future__ import annotations

import os
from pathlib import Path

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

SR: int = 16000
N_MFCC: int = 13
N_FFT: int = 1600
HOP: int = 512
STATS: tuple[str, ...] = ("mean", "std", "min", "max", "median", "range")


def _build_feature_keys() -> tuple[str, ...]:
    keys: list[str] = []
    for i in range(1, N_MFCC + 1):
        keys.extend(f"mfcc_{i}_{s}" for s in STATS)
    keys.extend(["mfcc_global_mean", "mfcc_global_std", "mfcc_global_var"])
    for i in range(1, N_MFCC + 1):
        for prefix in ("mfcc_delta", "mfcc_delta2"):
            keys.extend(f"{prefix}_{i}_{s}" for s in STATS)
    keys.extend(["spectral_rolloff", "spectral_bandwidth", "zero_crossing_rate"])
    return tuple(keys)


FEATURE_KEYS: tuple[str, ...] = _build_feature_keys()
assert len(FEATURE_KEYS) == 240


def _summarize(arr: np.ndarray, prefix: str) -> dict[str, float]:
    funcs = (np.mean, np.std, np.min, np.max, np.median, np.ptp)
    return {f"{prefix}_{stat}": float(fn(arr)) for stat, fn in zip(STATS, funcs)}


def extract_features_from_array(
    y: np.ndarray,
    sr: int = SR,
    qc: dict | None = None,
) -> dict[str, float]:
    """Extract the exact 240 Branch A features from a 1-D float waveform."""
    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.ndim != 1 or y_arr.size == 0:
        raise ValueError("Input waveform must be a non-empty 1-D array.")
    if sr != SR:
        y_arr = librosa.resample(y_arr, orig_sr=sr, target_sr=SR)
        sr = SR

    if qc is not None:
        qc["no_participant_speech"] = bool(np.count_nonzero(y_arr) < N_FFT)

    mfcc = librosa.feature.mfcc(y=y_arr, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP)
    n_frames = mfcc.shape[1]
    if n_frames >= 9:
        delta1 = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
    else:
        width = max(3, n_frames if n_frames % 2 == 1 else n_frames - 1)
        if n_frames < 3:
            delta1 = np.zeros_like(mfcc)
            delta2 = np.zeros_like(mfcc)
        else:
            delta1 = librosa.feature.delta(mfcc, width=width)
            delta2 = librosa.feature.delta(mfcc, order=2, width=width)

    feats: dict[str, float] = {}
    for i in range(N_MFCC):
        feats.update(_summarize(mfcc[i], f"mfcc_{i + 1}"))
    feats["mfcc_global_mean"] = float(mfcc.mean())
    feats["mfcc_global_std"] = float(mfcc.std())
    feats["mfcc_global_var"] = float(mfcc.var())
    for i in range(N_MFCC):
        feats.update(_summarize(delta1[i], f"mfcc_delta_{i + 1}"))
        feats.update(_summarize(delta2[i], f"mfcc_delta2_{i + 1}"))

    feats["spectral_rolloff"] = float(np.mean(librosa.feature.spectral_rolloff(y=y_arr, sr=sr)))
    feats["spectral_bandwidth"] = float(np.mean(librosa.feature.spectral_bandwidth(y=y_arr, sr=sr)))
    feats["zero_crossing_rate"] = float(np.mean(librosa.feature.zero_crossing_rate(y_arr)))
    return feats


def phase_features(wav_path: str | Path, qc: dict | None = None) -> dict[str, float]:
    """Read a WAV file (via soundfile) and return its 240 Branch A features."""
    path = Path(wav_path)
    soundfile.info(str(path))
    y, sr = librosa.load(str(path), sr=SR, mono=True)
    if y.size == 0:
        raise ValueError("Empty audio waveform.")
    return extract_features_from_array(y, sr=sr, qc=qc)


def _extract_one(wav_path: Path) -> tuple[dict[str, float] | None, str, dict]:
    qc: dict = {}
    if not wav_path.is_file() or wav_path.stat().st_size == 0:
        return None, "missing_or_empty_wav", qc
    try:
        with threadpool_limits(1):
            feats = phase_features(wav_path, qc=qc)
        return feats, "", qc
    except Exception as exc:
        # Record exception class name only so local filesystem paths never enter QC logs.
        return None, type(exc).__name__, {}


def build_phase_table(
    audio_dir: str | Path,
    subjects: list[str],
    phase: str,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Build a (n_subjects, 240 + QC) DataFrame for files `{audio_dir}/{sid}/{sid}_{phase}.wav`."""
    root = Path(audio_dir)
    subj_list = [str(s) for s in subjects]
    paths = [root / s / f"{s}_{phase}.wav" for s in subj_list]
    if n_jobs <= 1:
        results = [_extract_one(p) for p in paths]
    else:
        results = Parallel(n_jobs=n_jobs)(delayed(_extract_one)(p) for p in paths)

    rows = [r[0] if r[0] is not None else dict.fromkeys(FEATURE_KEYS, np.nan) for r in results]
    df = pd.DataFrame(rows, index=pd.Index(subj_list, name="subject"), columns=list(FEATURE_KEYS))
    df["extract_status"] = [r[1] for r in results]
    df["no_participant_speech"] = pd.array(
        [r[2].get("no_participant_speech") for r in results], dtype="boolean"
    )
    return df
