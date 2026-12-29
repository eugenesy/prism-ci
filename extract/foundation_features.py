"""Branch H frozen foundation-model extractors (Whisper-large-v3 1280-d and AV-HuBERT Large 2048-d).

The two embeddings are kept strictly separate (never concatenated):
  - **Whisper-large-v3 (1280-d):** final-layer encoder hidden states computed over 30 s chunks
    of the diarized, zero-filled 16 kHz participant waveform (chunks without speech skipped),
    mean-pooled over 20 ms encoder frames overlapping active participant speech.
  - **Visual-only AV-HuBERT Large (2048-d):** ``large_vox_iter5.pt`` evaluated in visual-only
    mode (``audio=None``) on 25 Hz aligned ``88x88`` grayscale mouth crops derived via closed-form
    Umeyama 2D similarity warping of tracked 5-point RetinaFace landmarks (12-frame moving-average
    smoothing on upper-face anchors). LayerNormed representations are averaged across all 24
    Transformer layers and pooled as ``[speech_mean, speech_std]`` over active participant speech
    (falling back to all frames when fewer than 5 speech frames exist).

Heavy optional dependencies (``torch``, ``transformers``, ``cv2``, ``fairseq``) are imported
lazily so geometry, chunking, masking, and pooling helpers remain importable and testable on CPU.
Privacy: never prints or logs participant identifiers.
"""
from __future__ import annotations

import hashlib
import sys
from argparse import Namespace
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

# Whisper-large-v3 constants
WHISPER_SR: int = 16000
WHISPER_FRAME_SAMPLES: int = 320  # 20 ms per encoder frame at 16 kHz
WHISPER_CHUNK_SAMPLES: int = 30 * WHISPER_SR
WHISPER_FRAMES_PER_CHUNK: int = 1500
WHISPER_MODEL_ID: str = "openai/whisper-large-v3"
WHISPER_REVISION: str = "06f233fe06e710322aca913c1bc4249a0d71fce1"
WHISPER_DIM: int = 1280

# Visual-only AV-HuBERT Large constants
AVHUBERT_SR: int = 16000
AVHUBERT_TARGET_FPS: float = 25.0
AVHUBERT_CROP_SIZE: int = 88
AVHUBERT_SMOOTH_WINDOW: int = 12
AVHUBERT_MAX_CHUNK_FRAMES: int = 750
AVHUBERT_MIN_TAIL_FRAMES: int = 5
AVHUBERT_MIN_SPEECH_FRAMES: int = 5
AVHUBERT_DIM: int = 2048
AVHUBERT_CHECKPOINT_FILE: str = "large_vox_iter5.pt"
AVHUBERT_CHECKPOINT_SHA256: str = "f3841f6d00039cf651c70df079993f5bb58021cd09246324a41b852ddcdf02cc"

# Canonical 256x256 frontal upper-face anchor: (right_eye, left_eye, nose), IOD = 74 px
# Image-left corresponds to anatomical right (re_x < le_x).
CANONICAL_UPPER_FACE: np.ndarray = np.array(
    [[91.0, 108.0], [165.0, 108.0], [128.0, 148.0]], dtype=np.float64
)


# ---------------------------------------------------------------------------
# Whisper-large-v3 (1280-d)
# ---------------------------------------------------------------------------

def active_speech_sample_mask(x: np.ndarray, min_zero_run: int = 160) -> np.ndarray:
    """Return True except inside exact-zero runs of length >= ``min_zero_run`` samples (10 ms at 16 kHz)."""
    arr = np.asarray(x)
    zeros = np.r_[False, arr == 0, False]
    edges = np.diff(zeros.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    mask = np.ones(len(arr), dtype=bool)
    for s, e in zip(starts, ends):
        if e - s >= min_zero_run:
            mask[s:e] = False
    return mask


def whisper_frame_mask(sample_mask: np.ndarray, n_frames: int = WHISPER_FRAMES_PER_CHUNK) -> np.ndarray:
    """Frame ``i`` covers samples ``[320*i, 320*(i+1))``; True if any sample is active speech."""
    m = np.zeros(n_frames * WHISPER_FRAME_SAMPLES, dtype=bool)
    s = np.asarray(sample_mask, dtype=bool)[: n_frames * WHISPER_FRAME_SAMPLES]
    m[: s.size] = s
    return m.reshape(n_frames, WHISPER_FRAME_SAMPLES).any(axis=1)


def whisper_speech_chunks(sample_mask: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Return starting sample offsets of 30 s chunks containing speech and concatenated frame masks."""
    sm = np.asarray(sample_mask, dtype=bool)
    starts = [s for s in range(0, len(sm), WHISPER_CHUNK_SAMPLES) if sm[s : s + WHISPER_CHUNK_SAMPLES].any()]
    if not starts:
        return [], np.zeros(0, dtype=bool)
    masks = [whisper_frame_mask(sm[s : s + WHISPER_CHUNK_SAMPLES]) for s in starts]
    return starts, np.concatenate(masks)


def whisper_speech_frame_mean(hidden: np.ndarray, fmask: np.ndarray) -> np.ndarray:
    """Average encoder hidden states ``(T, D)`` across active-speech frames ``fmask``."""
    if not fmask.any():
        return np.full(hidden.shape[1], np.nan, dtype=np.float32)
    return hidden[fmask].mean(axis=0).astype(np.float32)


@lru_cache(maxsize=1)
def load_whisper_encoder(
    model_id: str = WHISPER_MODEL_ID,
    device: str = "cuda",
    revision: str | None = WHISPER_REVISION,
):
    """Load and cache a frozen ``WhisperModel`` encoder and feature extractor (lazy imports)."""
    import torch
    from transformers import WhisperFeatureExtractor, WhisperModel

    kw = {"revision": revision} if revision else {}
    fe = WhisperFeatureExtractor.from_pretrained(model_id, **kw)
    model = WhisperModel.from_pretrained(model_id, torch_dtype=torch.float32, **kw)
    return fe, model.to(device).eval()


def extract_whisper_embedding(
    wav: np.ndarray,
    sr: int = WHISPER_SR,
    model_id: str = WHISPER_MODEL_ID,
    device: str = "cuda",
    batch_size: int = 4,
    revision: str | None = WHISPER_REVISION,
    fe=None,
    model=None,
    encoder_fn: Callable[[list[np.ndarray]], np.ndarray] | None = None,
) -> np.ndarray:
    """Extract the active-speech mean Whisper encoder embedding (1280-d for Whisper-large-v3).

    Accepts ``float32``/``float64`` waveforms in ``[-1, 1]`` or ``int16`` PCM (automatically
    scaled by ``1 / 32768.0``). Returns an all-``NaN`` vector if no active participant speech
    is present. ``encoder_fn`` may be injected for CPU unit testing (takes list of <=30 s float
    waveforms, returns ``(n_chunks, 1500, D)`` hidden states).
    """
    if sr != WHISPER_SR:
        raise ValueError(f"Expected {WHISPER_SR} Hz waveform, got {sr} Hz.")
    arr = np.asarray(wav)
    if arr.ndim != 1:
        raise ValueError("Input waveform must be 1-D.")
    if np.issubdtype(arr.dtype, np.integer):
        if arr.dtype != np.int16:
            raise TypeError(
                f"Unsupported integer PCM dtype {arr.dtype}; pass float32 in [-1, 1] or int16."
            )
        x = arr.astype(np.float32) / 32768.0
    else:
        x = arr.astype(np.float32, copy=False)

    out_dim = int(model.config.d_model) if model is not None else WHISPER_DIM
    starts, fmask = whisper_speech_chunks(active_speech_sample_mask(x))
    if not starts:
        return np.full(out_dim, np.nan, dtype=np.float32)

    chunks = [x[s : s + WHISPER_CHUNK_SAMPLES] for s in starts]
    if encoder_fn is not None:
        hidden = np.asarray(encoder_fn(chunks), dtype=np.float32)
    else:
        import torch

        if fe is None or model is None:
            fe, model = load_whisper_encoder(model_id=model_id, device=device, revision=revision)
        parts: list[np.ndarray] = []
        with torch.no_grad():
            for b in range(0, len(chunks), batch_size):
                feats = fe(chunks[b : b + batch_size], sampling_rate=sr, return_tensors="pt").input_features.to(device)
                parts.append(model.encoder(feats).last_hidden_state.float().cpu().numpy())
        hidden = np.concatenate(parts, axis=0)

    if hidden.shape[:2] != (len(starts), WHISPER_FRAMES_PER_CHUNK):
        raise ValueError(
            f"Expected encoder shape ({len(starts)}, {WHISPER_FRAMES_PER_CHUNK}, D), got {hidden.shape}."
        )
    vec = whisper_speech_frame_mean(hidden.reshape(-1, hidden.shape[-1]), fmask)
    if not np.isfinite(vec).all():
        raise ValueError("Non-finite value produced in Whisper embedding.")
    return vec


# ---------------------------------------------------------------------------
# Visual-only AV-HuBERT Large (2048-d)
# ---------------------------------------------------------------------------

def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fit_similarity_2d(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Closed-form Umeyama 2D similarity matrix ``(2, 3)`` mapping ``src (K, 2)`` to ``dst (K, 2)``."""
    s = np.asarray(src, dtype=np.float64)
    d = np.asarray(dst, dtype=np.float64)
    mu_s = s.mean(axis=0)
    mu_d = d.mean(axis=0)
    ds = s - mu_s
    dd = d - mu_d
    var_s = float(np.sum(ds * ds) / len(s))
    if var_s <= 1e-12:
        M = np.zeros((2, 3), dtype=np.float64)
        M[0, 0] = M[1, 1] = 1.0
        M[:, 2] = mu_d - mu_s
        return M
    cov = (dd.T @ ds) / len(s)
    U, S, Vt = np.linalg.svd(cov)
    sign = np.ones(2, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        sign[-1] = -1.0
    R = U @ np.diag(sign) @ Vt
    scale = float(np.sum(S * sign) / var_s)
    M = np.zeros((2, 3), dtype=np.float64)
    M[:, :2] = scale * R
    M[:, 2] = mu_d - (M[:, :2] @ mu_s)
    return M


def smooth_moving_average(arr: np.ndarray, window: int = AVHUBERT_SMOOTH_WINDOW) -> np.ndarray:
    """Centered moving average along axis 0 with edge padding."""
    if len(arr) <= 1 or window <= 1:
        return arr.copy()
    w = min(window, len(arr))
    half_l = w // 2
    half_r = w - 1 - half_l
    padded = np.pad(arr, ((half_l, half_r), (0, 0), (0, 0)), mode="edge")
    cs = np.cumsum(padded, axis=0, dtype=np.float64)
    cs = np.concatenate([np.zeros((1, *arr.shape[1:]), dtype=np.float64), cs], axis=0)
    return (cs[w:] - cs[:-w]) / float(w)


def build_25fps_warp_matrices(
    lm_df: pd.DataFrame,
    n_orig_frames: int,
    orig_fps: float,
    target_fps: float = AVHUBERT_TARGET_FPS,
    crop_size: int = AVHUBERT_CROP_SIZE,
    window_margin: int = AVHUBERT_SMOOTH_WINDOW,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute original-frame indices and ``(T_25, 2, 3)`` affine warps for aligned mouth ROIs.

    Returns ``(sample_orig_idx, M_crop)`` where ``M_crop`` is ``None`` if no valid detections exist.
    """
    n_25 = max(1, int(round(n_orig_frames * float(target_fps) / float(orig_fps))))
    sample_orig = np.clip(
        np.round(np.arange(n_25, dtype=np.float64) * float(orig_fps) / float(target_fps)).astype(np.int64),
        0,
        max(0, n_orig_frames - 1),
    )

    lm_cols = ["re_x", "re_y", "le_x", "le_y", "nose_x", "nose_y", "mr_x", "mr_y", "ml_x", "ml_y"]
    ok = lm_df["face_detected"].fillna(False).to_numpy(dtype=bool).copy()
    vals = lm_df[lm_cols].to_numpy(dtype=np.float64)
    ok = ok & np.isfinite(vals).all(axis=1)
    if not ok.any():
        return sample_orig, None

    det_frames = lm_df.loc[ok, "frame"].to_numpy(dtype=np.float64)
    det_vals = vals[ok]
    order = np.argsort(det_frames)
    det_frames = det_frames[order]
    det_vals = det_vals[order]

    interp = np.empty((len(sample_orig), 10), dtype=np.float64)
    for j in range(10):
        interp[:, j] = np.interp(sample_orig.astype(np.float64), det_frames, det_vals[:, j])
    pts5 = interp.reshape(len(sample_orig), 5, 2)

    upper3_smooth = smooth_moving_average(pts5[:, :3, :], window=window_margin)
    mouth_center = 0.5 * (pts5[:, 3, :] + pts5[:, 4, :])

    half = 0.5 * float(crop_size)
    M_all = np.empty((len(sample_orig), 2, 3), dtype=np.float64)
    for t in range(len(sample_orig)):
        M256 = fit_similarity_2d(upper3_smooth[t], CANONICAL_UPPER_FACE)
        mc_256 = M256[:, :2] @ mouth_center[t] + M256[:, 2]
        M_crop = M256.copy()
        M_crop[0, 2] += half - mc_256[0]
        M_crop[1, 2] += half - mc_256[1]
        M_all[t] = M_crop
    return sample_orig, M_all


def crop_mouth_rois(
    video_path: str | Path,
    lm_csv_path: str | Path,
    target_fps: float = AVHUBERT_TARGET_FPS,
    crop_size: int = AVHUBERT_CROP_SIZE,
    window_margin: int = AVHUBERT_SMOOTH_WINDOW,
) -> tuple[np.ndarray, float, int, bool]:
    """Decode ``video_path`` and extract aligned ``(T_25, crop_size, crop_size) uint8`` grayscale mouth ROIs."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError("Cannot open video file.")
    orig_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not np.isfinite(orig_fps) or orig_fps <= 0:
        orig_fps = 30.0
    n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n_est <= 0:
        cap.release()
        raise ValueError("Unreadable frame count in video file.")

    lm_df = pd.read_csv(lm_csv_path)
    sample_orig, M_all = build_25fps_warp_matrices(
        lm_df, n_est, orig_fps, target_fps=target_fps, crop_size=crop_size, window_margin=window_margin
    )
    fallback = M_all is None

    needed: dict[int, list[int]] = {}
    for t25, oidx in enumerate(sample_orig.tolist()):
        needed.setdefault(oidx, []).append(t25)

    rois: list[np.ndarray | None] = [None] * len(sample_orig)
    orig_idx = 0
    max_needed = int(sample_orig[-1]) if len(sample_orig) else -1
    try:
        while cap.grab():
            if orig_idx in needed:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                for t25 in needed[orig_idx]:
                    if fallback:
                        h, w = gray.shape[:2]
                        s = min(h, w)
                        y0, x0 = (h - s) // 2, (w - s) // 2
                        rois[t25] = cv2.resize(
                            gray[y0 : y0 + s, x0 : x0 + s],
                            (crop_size, crop_size),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    else:
                        rois[t25] = cv2.warpAffine(
                            gray,
                            M_all[t25],
                            (crop_size, crop_size),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE,
                        )
            orig_idx += 1
            if orig_idx > max_needed:
                break
    finally:
        cap.release()

    valid_rois = [r for r in rois if r is not None]
    if not valid_rois:
        raise RuntimeError("Decoded 0 mouth ROIs from video file.")
    return np.stack(valid_rois, axis=0).astype(np.uint8, copy=False), orig_fps, orig_idx, fallback


def chunk_ranges_25hz(
    n_frames: int,
    max_frames: int = AVHUBERT_MAX_CHUNK_FRAMES,
    min_tail: int = AVHUBERT_MIN_TAIL_FRAMES,
) -> list[tuple[int, int]]:
    """Split ``[0, n_frames)`` into valid non-overlapping chunks without zero padding."""
    if n_frames <= 0:
        raise ValueError(f"Invalid frame count: {n_frames}")
    if n_frames <= max_frames:
        return [(0, n_frames)]
    chunks = [(s, min(s + max_frames, n_frames)) for s in range(0, n_frames, max_frames)]
    if len(chunks) >= 2 and (chunks[-1][1] - chunks[-1][0]) < min_tail:
        prev_s, _ = chunks[-2]
        _, last_e = chunks[-1]
        chunks = chunks[:-2] + [(prev_s, last_e)]
    return chunks


def active_speech_mask_25hz(
    wav: np.ndarray,
    n_frames_25: int,
    sr: int = AVHUBERT_SR,
    fps: float = AVHUBERT_TARGET_FPS,
) -> np.ndarray:
    """Map non-zero samples in a zero-filled participant WAV onto 25 Hz video frames."""
    if n_frames_25 <= 0:
        return np.zeros(0, dtype=bool)
    step = sr / float(fps)
    idx = np.arange(n_frames_25)
    starts = np.minimum((idx * step).astype(int), len(wav))
    ends = np.minimum(((idx + 1) * step).astype(int), len(wav))
    cs = np.empty(len(wav) + 1, dtype=np.int64)
    cs[0] = 0
    np.cumsum(np.abs(wav) > 0, out=cs[1:])
    return (cs[ends] - cs[starts]) > 0


def pool_avhubert_speech_stats(
    seq: np.ndarray,
    speech_mask: np.ndarray,
    min_speech_frames: int = AVHUBERT_MIN_SPEECH_FRAMES,
) -> tuple[np.ndarray, bool]:
    """Pool ``(T_25, C)`` frame embeddings as ``[mean, std]`` over active speech (with fallback)."""
    sm = np.asarray(speech_mask, dtype=bool)
    used_fallback = int(sm.sum()) < min_speech_frames
    sub = seq if used_fallback else seq[sm]
    mean = np.mean(sub, axis=0, dtype=np.float64).astype(np.float32)
    if len(sub) > 1:
        std = np.std(sub, axis=0, dtype=np.float64).astype(np.float32)
    else:
        std = np.zeros(seq.shape[1], dtype=np.float32)
    return np.concatenate([mean, std]).astype(np.float32), used_fallback


def load_avhubert_visual_encoder(
    ckpt_path: str | Path,
    user_dir: str | Path,
    device: str = "cuda",
    verify_sha256: bool = True,
) -> dict:
    """Load the pretrained ``large_vox_iter5.pt`` AV-HuBERT encoder (lazy ``fairseq`` import)."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if verify_sha256:
        sha = _file_sha256(path)
        if sha != AVHUBERT_CHECKPOINT_SHA256:
            raise ValueError(f"Checksum mismatch for {path.name}: {sha} != {AVHUBERT_CHECKPOINT_SHA256}")

    if len(sys.argv) < 2:
        sys.argv = sys.argv + [""] * (2 - len(sys.argv))
    from fairseq import checkpoint_utils, utils

    utils.import_user_module(Namespace(user_dir=str(user_dir)))
    models, _, task = checkpoint_utils.load_model_ensemble_and_task([str(path)])
    model = models[0]
    if hasattr(model, "decoder"):
        raise ValueError("Expected pretrained encoder-only AV-HuBERT checkpoint without decoder.")
    return {
        "model": model.to(device).eval(),
        "image_mean": float(task.cfg.image_mean),
        "image_std": float(task.cfg.image_std),
    }


def forward_avhubert_visual_layers(model, features_video) -> np.ndarray:
    """Run visual-only (``audio=None``) Transformer forward and average all 24 LayerNormed layers."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        features_audio = features_video.new_zeros(
            features_video.size(0), model.encoder_embed_dim, features_video.size(-1)
        )
        if model.modality_fuse == "concat":
            features = torch.cat([features_audio, features_video], dim=1)
        elif model.modality_fuse == "add":
            features = features_audio + features_video
        else:
            raise ValueError(f"Unsupported modality_fuse: {model.modality_fuse}")

        features = model.layer_norm(features.transpose(1, 2))
        if model.post_extract_proj is not None:
            features = model.post_extract_proj(features)
        x = model.dropout_input(features)

        n_layers = len(model.encoder.layers)
        _, layer_results = model.encoder.extract_features(x, padding_mask=None, tgt_layer=n_layers - 1)
        if len(layer_results) != n_layers:
            raise RuntimeError(f"Expected {n_layers} layers in layer_results, got {len(layer_results)}.")

        all_h = torch.stack([lr[0].transpose(0, 1).squeeze(0) for lr in layer_results], dim=0)
        norm_h = F.layer_norm(all_h, (all_h.size(-1),))
        return norm_h.mean(dim=0).detach().float().cpu().numpy()


def extract_avhubert_embedding(
    rois_u8: np.ndarray,
    wav_int16: np.ndarray,
    model=None,
    image_mean: float = 0.421,
    image_std: float = 0.165,
    device: str = "cuda",
    forward_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, bool]:
    """Extract the 2048-d visual-only AV-HuBERT Large ``[speech_mean, speech_std]`` embedding.

    ``forward_fn`` may be injected for CPU unit testing (takes normalized ``(T_seg, 88, 88)``
    float32 chunk, returns ``(T_seg, C)`` layer-averaged frame embeddings).
    """
    if rois_u8.ndim != 3:
        raise ValueError(f"Expected rois_u8 shape (T, H, W), got {rois_u8.shape}.")
    n_frames = len(rois_u8)
    chunks = chunk_ranges_25hz(n_frames)
    sp_mask = active_speech_mask_25hz(wav_int16, n_frames)

    v_norm = ((rois_u8.astype(np.float32) / 255.0) - float(image_mean)) / float(image_std)
    seq_parts: list[np.ndarray] = []
    if forward_fn is not None:
        for s, e in chunks:
            part = np.asarray(forward_fn(v_norm[s:e]), dtype=np.float32)
            if not np.isfinite(part).all():
                raise ValueError("Non-finite value produced in AV-HuBERT output.")
            seq_parts.append(part)
    else:
        import torch

        if model is None:
            raise ValueError("Either `model` or `forward_fn` must be provided.")
        with torch.no_grad():
            for s, e in chunks:
                v_ten = (
                    torch.from_numpy(np.ascontiguousarray(v_norm[s:e]))
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .to(device)
                )
                feat_v = model.forward_features(v_ten, modality="video")
                part = forward_avhubert_visual_layers(model, feat_v)
                if not np.isfinite(part).all():
                    raise ValueError("Non-finite value produced in AV-HuBERT output.")
                seq_parts.append(part)

    seq = np.concatenate(seq_parts, axis=0)
    if len(seq) != n_frames:
        raise RuntimeError(f"AV-HuBERT output length mismatch: {len(seq)} != {n_frames}.")
    return pool_avhubert_speech_stats(seq, sp_mask)
