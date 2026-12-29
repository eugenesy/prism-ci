"""CPU unit tests for diarization, Branch V (768-d), and Branch H extraction helpers."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from extract.diarize import SR, diarize_session, write_diarized_session
from extract.foundation_features import (
    AVHUBERT_DIM,
    WHISPER_DIM,
    WHISPER_FRAMES_PER_CHUNK,
    active_speech_sample_mask,
    build_25fps_warp_matrices,
    chunk_ranges_25hz,
    extract_avhubert_embedding,
    extract_whisper_embedding,
    fit_similarity_2d,
    whisper_speech_chunks,
)
from extract.video_features import (
    BASE_SIGNALS,
    FEATURE_KEYS,
    baseline_stats_from_clip,
    extract_branch_v_features,
    prepare_clip,
    unwrap_and_despike_angles,
)


def _write_pcm16(path: Path, samples: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.asarray(samples, dtype="<i2").tobytes())


def test_diarize_session_assigns_and_zero_fills(tmp_path: Path) -> None:
    # Build 2 s INS (assessor), 2 s IFR (1 s assessor + 1 s participant), 2 s SDFR (0.5 s overlap + 1.5 s participant)
    wav_dir = tmp_path / "raw"
    ins = np.full(2 * SR, 1000, dtype="<i2")
    ifr = np.concatenate([np.full(SR, 2000, dtype="<i2"), np.full(SR, 3000, dtype="<i2")])
    sdfr = np.concatenate([np.full(SR // 2, 1500, dtype="<i2"), np.full(int(1.5 * SR), 5000, dtype="<i2")])
    _write_pcm16(wav_dir / "S01_INS.wav", ins)
    _write_pcm16(wav_dir / "S01_IFR.wav", ifr)
    _write_pcm16(wav_dir / "S01_SDFR.wav", sdfr)

    enhance_called = []

    def fake_enhance(audio: np.ndarray, cfg: dict) -> np.ndarray:
        enhance_called.append(len(audio))
        return audio * 0.5  # must NOT alter raw masked output

    def fake_sortformer(models, audio: np.ndarray, cfg: dict):
        # Returns assessor as spk0 (dominant in INS) and participant as spk1, with overlap in SDFR [4.0, 4.5]
        return {
            "spk0": [(0.0, 2.0), (2.0, 3.0), (4.0, 4.5)],
            "spk1": [(3.0, 4.0), (4.0, 6.0)],
        }

    def fake_embed(models, chunk: np.ndarray, cfg: dict) -> np.ndarray:
        # Distinguish assessor vs participant deterministically by amplitude magnitude (after /32768)
        amp = float(np.mean(np.abs(chunk))) * 32768.0
        if amp < 2500.0:
            return np.array([1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0], dtype=np.float32)

    res = diarize_session(
        wav_dir,
        "S01",
        sortformer_fn=fake_sortformer,
        embed_fn=fake_embed,
        enhance_fn=fake_enhance,
    )
    assert res["status"] == "ok"
    assert enhance_called == [6 * SR]
    assert res["qc"]["template_ok"] is True
    assert res["qc"]["n_speakers"] == 2
    assert "INS" not in res["participant_wavs"]

    # IFR: first 1 s zero-filled (assessor), second 1 s preserves exact raw PCM16 amplitude 3000
    ifr_out = res["participant_wavs"]["IFR"]
    assert np.all(ifr_out[:SR] == 0)
    assert np.all(ifr_out[SR:] == 3000)

    # SDFR: first 0.5 s zero-filled (overlap), remaining 1.5 s preserves exact raw PCM16 amplitude 5000
    sdfr_out = res["participant_wavs"]["SDFR"]
    assert np.all(sdfr_out[: SR // 2] == 0)
    assert np.all(sdfr_out[SR // 2 :] == 5000)

    out_root = tmp_path / "diarized"
    write_diarized_session(res, out_root, "S01")
    assert (out_root / "rttm" / "S01.rttm").is_file()
    assert (out_root / "participant_wavs" / "S01" / "S01_IFR.wav").is_file()


def test_video_features_768d_and_angle_cleaning() -> None:
    assert len(BASE_SIGNALS) == 58
    assert len(FEATURE_KEYS) == 768

    # Circular wraparound across +178 -> -179 (+3 deg) plus an isolated 40 deg glitch
    vals = np.array([175.0, 178.0, -179.0, -140.0, -177.0, -175.0])
    valid = np.ones(len(vals), dtype=bool)
    unw, cv, _, n_spikes = unwrap_and_despike_angles(vals, valid, is_degrees=True, max_step=15.0)
    assert n_spikes >= 1
    assert not cv[3]  # isolated spike dropped
    assert np.isclose(unw[2] - unw[1], 3.0)

    def _make_tables(n: int = 40, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
        rng = np.random.default_rng(seed)
        face_cols = {
            "frame": np.arange(n),
            "face_detected": np.ones(n, dtype=bool),
            "fiqa_score": np.full(n, 0.8),
        }
        for col in BASE_SIGNALS:
            if col.startswith("gaze_"):
                continue
            face_cols[col] = rng.normal(0.4, 0.1, size=n)
        gaze_cols = {
            "frame": np.arange(n),
            "gaze_detected": np.ones(n, dtype=bool),
            "gaze_pitch_degrees": rng.normal(0.0, 0.05, size=n),  # upstream column name holding radians
            "gaze_yaw_degrees": rng.normal(0.0, 0.05, size=n),
            "gaze_pitch_confidence": np.full(n, 0.9),
            "gaze_yaw_confidence": np.full(n, 0.9),
        }
        return pd.DataFrame(face_cols), pd.DataFrame(gaze_cols)

    ins_clip, _ = prepare_clip(*_make_tables(40, seed=1))
    baseline = baseline_stats_from_clip(ins_clip)
    ph_clip, _ = prepare_clip(*_make_tables(40, seed=2))
    sp_mask = np.array([i < 20 for i in range(40)], dtype=bool)

    feats = extract_branch_v_features(ph_clip, sp_mask, baseline)
    assert tuple(feats.keys()) == FEATURE_KEYS
    assert len(feats) == 768
    assert all(np.isfinite(v) for v in feats.values())

    # Degree-scale values passed under gaze_*_degrees must raise ValueError
    face_bad, gaze_bad = _make_tables(10, seed=3)
    gaze_bad["gaze_pitch_degrees"] = 25.0
    with pytest.raises(ValueError, match="exceeds pi rad"):
        prepare_clip(face_bad, gaze_bad)


def test_whisper_speech_mask_and_pooling() -> None:
    # Single-sample zero inside speech stays True; >=160-sample zero run becomes False
    wav = np.full(3000, 0.1, dtype=np.float32)
    wav[50] = 0.0
    wav[500:700] = 0.0
    sm = active_speech_sample_mask(wav, min_zero_run=160)
    assert sm[50]
    assert not sm[500:700].any()

    starts, fmask = whisper_speech_chunks(sm)
    assert starts == [0]
    assert fmask.shape == (WHISPER_FRAMES_PER_CHUNK,)

    def fake_enc(chunks: list[np.ndarray]) -> np.ndarray:
        assert len(chunks) == 1
        return np.ones((1, WHISPER_FRAMES_PER_CHUNK, WHISPER_DIM), dtype=np.float32) * 2.5

    vec = extract_whisper_embedding(wav, encoder_fn=fake_enc)
    assert vec.shape == (WHISPER_DIM,) and vec.dtype == np.float32
    np.testing.assert_allclose(vec, 2.5)

    # Silent clip returns all-NaN (1280,)
    silent_vec = extract_whisper_embedding(np.zeros(1600, dtype=np.float32), encoder_fn=fake_enc)
    assert silent_vec.shape == (WHISPER_DIM,) and np.isnan(silent_vec).all()

    # int16 PCM input scales identically to float32 / 32768.0; unsupported int dtype raises TypeError
    wav_i16 = np.full(3000, 16384, dtype="<i2")
    wav_i16[500:700] = 0
    seen_chunks: list[np.ndarray] = []

    def capture_enc(chunks: list[np.ndarray]) -> np.ndarray:
        seen_chunks.extend(chunks)
        return np.ones((len(chunks), WHISPER_FRAMES_PER_CHUNK, WHISPER_DIM), dtype=np.float32)

    extract_whisper_embedding(wav_i16, encoder_fn=capture_enc)
    extract_whisper_embedding(wav_i16.astype(np.float32) / 32768.0, encoder_fn=capture_enc)
    assert len(seen_chunks) == 2
    np.testing.assert_array_equal(seen_chunks[0], seen_chunks[1])
    with pytest.raises(TypeError, match="Unsupported integer PCM dtype"):
        extract_whisper_embedding(wav_i16.astype(np.int32), encoder_fn=capture_enc)


def test_avhubert_umeyama_warp_chunking_and_pooling() -> None:
    # Exact 2D similarity recovery: scale=1.5, rot=30 deg, t=(12, -7)
    theta = np.deg2rad(30.0)
    scale = 1.5
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    t = np.array([12.0, -7.0])
    src = np.array([[10.0, 20.0], [50.0, 20.0], [30.0, 45.0]])
    dst = scale * (src @ R.T) + t
    M = fit_similarity_2d(src, dst)
    mapped = src @ M[:, :2].T + M[:, 2]
    np.testing.assert_allclose(mapped, dst, atol=1e-10)

    # 30 fps -> 25 Hz warp matrices center the mouth midpoint at (44, 44)
    lm_df = pd.DataFrame(
        {
            "frame": [0, 30, 60],
            "face_detected": [True, True, True],
            "re_x": [91.0, 91.0, 91.0],
            "re_y": [108.0, 108.0, 108.0],
            "le_x": [165.0, 165.0, 165.0],
            "le_y": [108.0, 108.0, 108.0],
            "nose_x": [128.0, 128.0, 128.0],
            "nose_y": [148.0, 148.0, 148.0],
            "mr_x": [110.0, 110.0, 110.0],
            "mr_y": [175.0, 175.0, 175.0],
            "ml_x": [146.0, 146.0, 146.0],
            "ml_y": [175.0, 175.0, 175.0],
        }
    )
    sample_orig, M_all = build_25fps_warp_matrices(lm_df, n_orig_frames=60, orig_fps=30.0)
    assert len(sample_orig) == 50
    assert M_all is not None and M_all.shape == (50, 2, 3)
    mc = np.array([128.0, 175.0])
    mc_warped = M_all[0, :, :2] @ mc + M_all[0, :, 2]
    np.testing.assert_allclose(mc_warped, [44.0, 44.0], atol=1e-10)

    # Tail < 5 frames merges into prior chunk without zero padding
    assert chunk_ranges_25hz(753) == [(0, 753)]
    assert chunk_ranges_25hz(760) == [(0, 750), (750, 760)]

    # Visual-only pooling -> (2048,) float32; <5 speech frames triggers all-frame fallback
    rois = np.zeros((20, 88, 88), dtype=np.uint8)
    wav_silent = np.zeros(16000, dtype="<i2")

    def fake_fwd(chunk: np.ndarray) -> np.ndarray:
        return np.ones((len(chunk), 1024), dtype=np.float32) * 3.0

    emb, used_fb = extract_avhubert_embedding(rois, wav_silent, forward_fn=fake_fwd)
    assert emb.shape == (AVHUBERT_DIM,) and emb.dtype == np.float32
    assert used_fb is True
    np.testing.assert_allclose(emb[:1024], 3.0)
    np.testing.assert_allclose(emb[1024:], 0.0)
