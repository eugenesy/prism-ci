"""SortFormer v2.1 + TitaNet-Large speaker diarization for CVVLT recordings.

Isolates participant speech across a session's five pre-cut clips (``INS``, ``IFR``,
``SDFR``, ``LDFR``, ``LDCR``), using ``INS`` as the dominant assessor voice reference.

Non-stationary spectral noise reduction (``noisereduce``) is applied strictly to the
temporary waveform passed into SortFormer for timestamp estimation. Output WAVs mask
the original unmodified 16 kHz mono PCM16 waveform by zero-filling assessor and
overlapping intervals.

Optional dependencies (``nemo_toolkit``, ``torch``, ``torchaudio``, ``noisereduce``,
``soundfile``) are imported lazily inside GPU/audio helpers so this module imports
cleanly in lightweight CPU environments.
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import wave
from pathlib import Path
from typing import Callable

import numpy as np

SR: int = 16000
PHASE_ORDER: tuple[str, ...] = ("INS", "IFR", "SDFR", "LDFR", "LDCR")
RECALL_PHASES: tuple[str, ...] = ("IFR", "SDFR", "LDFR", "LDCR")

DEFAULT_DIARIZE_CONFIG: dict = {
    "sortformer_model": "nvidia/diar_streaming_sortformer_4spk-v2.1",
    "titanet_model": "titanet_large",
    "sr": SR,
    "chunk_len": 340,
    "chunk_right_context": 40,
    "fifo_len": 40,
    "spkcache_update_period": 300,
    "spkcache_len": 188,
    "pred_score_threshold": 0.25,
    "noise_clip_s": 0.5,
    "noise_prop_decrease": 0.8,
    "min_dur_s": 0.5,
    "patient_vs_assessor_max_sim": 0.5,
    "min_win": 0.30,
    "min_margin": 0.12,
}

log = logging.getLogger(__name__)


def read_wav_pcm16(path: str | Path) -> np.ndarray:
    """Read a 16 kHz mono 16-bit PCM WAV file into an ``int16`` array."""
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SR or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError("Expected 16 kHz mono 16-bit PCM WAV.")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").copy()


def load_diarization_models(cfg: dict | None = None, device: str = "cuda") -> dict:
    """Load SortFormer v2.1 and TitaNet-Large via NeMo (lazy import)."""
    from nemo.collections.asr.models import EncDecSpeakerLabelModel, SortformerEncLabelModel

    d = dict(DEFAULT_DIARIZE_CONFIG) if cfg is None else dict(DEFAULT_DIARIZE_CONFIG, **cfg)
    sf_model = SortformerEncLabelModel.from_pretrained(d["sortformer_model"]).to(device).eval()
    modules = sf_model.sortformer_modules
    for key in (
        "chunk_len",
        "chunk_right_context",
        "fifo_len",
        "spkcache_update_period",
        "pred_score_threshold",
    ):
        setattr(modules, key, d[key])
    if modules.spkcache_len != d["spkcache_len"]:
        raise ValueError(
            f"Unexpected spkcache_len {modules.spkcache_len}; expected {d['spkcache_len']}."
        )
    tn_model = EncDecSpeakerLabelModel.from_pretrained(d["titanet_model"]).to(device).eval()
    return {"sortformer": sf_model, "titanet": tn_model}


def _denoise_for_diarizer(audio: np.ndarray, cfg: dict) -> np.ndarray:
    """Apply non-stationary noise reduction strictly for diarizer timestamp estimation."""
    import noisereduce as nr

    sr = int(cfg["sr"])
    n_noise = min(int(cfg["noise_clip_s"] * sr), len(audio) // 4)
    return nr.reduce_noise(
        y=audio,
        sr=sr,
        y_noise=audio[:n_noise] if n_noise > 0 else None,
        stationary=False,
        prop_decrease=float(cfg["noise_prop_decrease"]),
    )


def _sortformer_segments(models: dict, audio: np.ndarray, cfg: dict) -> dict[str, list[tuple[float, float]]]:
    """Run SortFormer on a float32 mono waveform and return ``{speaker: [(start_s, end_s)]}``."""
    import torch
    import torchaudio

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_wav = Path(tmp_dir) / "session.wav"
        torchaudio.save(str(tmp_wav), torch.tensor(audio, dtype=torch.float32).unsqueeze(0), int(cfg["sr"]))
        res = models["sortformer"].diarize(str(tmp_wav), verbose=False)

    segments: dict[str, list[tuple[float, float]]] = {}
    for entry in (res[0] if res else []):
        parts = str(entry).split()
        if len(parts) >= 3:
            segments.setdefault(parts[2], []).append((float(parts[0]), float(parts[1])))
    return segments


def _embed_chunk(models: dict, chunk: np.ndarray, cfg: dict) -> np.ndarray | None:
    """Compute a unit-norm TitaNet speaker embedding for a float32 waveform chunk."""
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        sf.write(tmp.name, chunk, int(cfg["sr"]))
        vec = models["titanet"].get_embedding(tmp.name).squeeze().cpu().numpy().astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else None


def clip_segments_to_audio(
    segments: dict[str, list[tuple[float, float]]],
    n_samples: int,
    sr: int = SR,
) -> dict[str, list[tuple[float, float]]]:
    """Clamp speaker turn intervals to ``[0, n_samples / sr]``."""
    clipped: dict[str, list[tuple[float, float]]] = {}
    for spk, turns in segments.items():
        kept: list[tuple[float, float]] = []
        for start_s, end_s in turns:
            a, b = start_s * sr, end_s * sr
            if b <= 0.0 or a >= n_samples:
                continue
            kept.append((max(a, 0.0) / sr, min(b, float(n_samples)) / sr))
        clipped[spk] = kept
    return clipped


def assign_speakers(
    audio: np.ndarray,
    segments: dict[str, list[tuple[float, float]]],
    assessor: str,
    phase_windows: dict[str, tuple[float, float]],
    models: dict | None,
    cfg: dict,
    embed_fn: Callable[[dict | None, np.ndarray, dict], np.ndarray | None] = _embed_chunk,
) -> tuple[dict[str, list[tuple[float, float]]], bool, int, str, int]:
    """Refine speaker labels via TitaNet cosine similarity against ``INS`` assessor and ``IFR`` participant templates.

    Segments shorter than ``min_dur_s`` (or where embedding fails) retain their original
    diarizer label. Ambiguous segments outside ``min_win`` / ``min_margin`` are dropped.
    """
    sr = int(cfg["sr"])
    min_dur_s = float(cfg["min_dur_s"])
    embed_errors = 0

    def _safe_embed(start_s: float, end_s: float) -> np.ndarray | None:
        nonlocal embed_errors
        if end_s - start_s < min_dur_s:
            return None
        s_idx = max(0, int(start_s * sr))
        e_idx = min(len(audio), int(end_s * sr))
        if e_idx - s_idx < int(min_dur_s * sr):
            return None
        try:
            return embed_fn(models, audio[s_idx:e_idx].astype(np.float32), cfg)
        except Exception as exc:
            embed_errors += 1
            log.warning("Speaker embedding failed (%.2f-%.2f s): %s", start_s, end_s, type(exc).__name__)
            return None

    ins_start, ins_end = phase_windows["INS"]
    ifr_window = phase_windows.get("IFR")

    assessor_vecs = [
        vec
        for start_s, end_s in segments.get(assessor, [])
        if start_s >= ins_start and end_s <= ins_end
        for vec in [_safe_embed(start_s, end_s)]
        if vec is not None
    ]
    if not assessor_vecs:
        return segments, False, 0, "no_assessor_template", embed_errors

    template_a = np.mean(assessor_vecs, axis=0)
    template_a = template_a / (np.linalg.norm(template_a) + 1e-8)

    template_p: np.ndarray | None = None
    if ifr_window is not None:
        ifr_start, ifr_end = ifr_window
        part_vecs: list[np.ndarray] = []
        for spk, turns in segments.items():
            if spk == assessor:
                continue
            for start_s, end_s in turns:
                if start_s >= ifr_start and end_s <= ifr_end and (end_s - start_s) >= min_dur_s:
                    vec = _safe_embed(start_s, end_s)
                    if vec is not None and float(template_a @ vec) < float(cfg["patient_vs_assessor_max_sim"]):
                        part_vecs.append(vec)
        if part_vecs:
            cand = np.mean(part_vecs, axis=0)
            norm = float(np.linalg.norm(cand))
            template_p = cand / norm if norm > 1e-8 else None

    reason = "" if template_p is not None else "no_participant_template"
    part_id = next((k for k in segments if k != assessor), "speaker_participant")
    new_assessor: list[tuple[float, float]] = []
    new_participant: list[tuple[float, float]] = []
    dropped = 0
    min_win = float(cfg["min_win"])
    min_margin = float(cfg["min_margin"])

    for spk, turns in segments.items():
        for start_s, end_s in turns:
            vec = _safe_embed(start_s, end_s)
            if vec is None:
                (new_assessor if spk == assessor else new_participant).append((start_s, end_s))
                continue
            sim_a = float(template_a @ vec)
            if template_p is not None:
                sim_p = float(template_p @ vec)
                if sim_a >= min_win and (sim_a - sim_p) >= min_margin:
                    is_assessor = True
                elif sim_p >= min_win and (sim_p - sim_a) >= min_margin:
                    is_assessor = False
                else:
                    dropped += 1
                    continue
            elif sim_a >= min_win + min_margin:
                is_assessor = True
            elif sim_a < min_win:
                is_assessor = False
            else:
                dropped += 1
                continue
            (new_assessor if is_assessor else new_participant).append((start_s, end_s))

    return {assessor: new_assessor, part_id: new_participant}, template_p is not None, dropped, reason, embed_errors


def diarize_session(
    wav_dir: str | Path,
    subject: str,
    cfg: dict | None = None,
    device: str = "cuda",
    models: dict | None = None,
    sortformer_fn: Callable | None = None,
    embed_fn: Callable | None = None,
    enhance_fn: Callable | None = None,
) -> dict:
    """Diarize one session's clips ``{wav_dir}/{subject}_{phase}.wav`` and zero-fill non-participant audio.

    ``sortformer_fn``, ``embed_fn``, and ``enhance_fn`` may be injected for CPU unit testing.
    Participant IDs are never printed or logged.
    """
    d = dict(DEFAULT_DIARIZE_CONFIG) if cfg is None else dict(DEFAULT_DIARIZE_CONFIG, **cfg)
    sr = int(d["sr"])
    sf_call = sortformer_fn or _sortformer_segments
    emb_call = embed_fn or _embed_chunk
    enh_call = enhance_fn or _denoise_for_diarizer

    def _fail(reason: str, rttm: str = "") -> dict:
        return {
            "status": "failed",
            "reason": reason,
            "rttm": rttm,
            "participant_wavs": {},
            "qc": {
                "n_speakers": 0,
                "participant_seconds": {},
                "dropped_segments": 0,
                "template_ok": False,
                "embed_errors": 0,
            },
        }

    root = Path(wav_dir)
    paths = {p: root / f"{subject}_{p}.wav" for p in PHASE_ORDER if (root / f"{subject}_{p}.wav").is_file()}
    if "INS" not in paths:
        return _fail("missing_INS")
    phases = [p for p in PHASE_ORDER if p in paths]
    if len(phases) < 2:
        return _fail("no_recall_phase")

    try:
        raw = {p: read_wav_pcm16(paths[p]) for p in phases}
    except Exception as exc:
        return _fail(f"unreadable:{type(exc).__name__}")
    if any(len(arr) == 0 for arr in raw.values()):
        return _fail("zero_length_phase")

    f32 = {p: arr.astype(np.float32) / 32768.0 for p, arr in raw.items()}
    phase_windows: dict[str, tuple[float, float]] = {}
    cursor = 0.0
    for p in phases:
        phase_windows[p] = (cursor, cursor + len(raw[p]) / float(sr))
        cursor = phase_windows[p][1]

    combined = np.concatenate([f32[p] for p in phases])
    try:
        diar_input = enh_call(combined, d)
        segments = sf_call(models, diar_input, d)
    except Exception as exc:
        return _fail(f"diarizer:{type(exc).__name__}")

    rttm = "".join(
        f"SPEAKER {subject} 1 {s:.3f} {e - s:.3f} <NA> <NA> {spk} <NA> <NA>\n"
        for spk, turns in segments.items()
        for s, e in sorted(turns)
    )
    n_speakers = sum(1 for turns in segments.values() if turns)
    segments = clip_segments_to_audio(segments, len(combined), sr)

    ins_start, ins_end = phase_windows["INS"]
    ins_dur = {
        spk: sum(max(0.0, min(e, ins_end) - max(s, ins_start)) for s, e in turns if e > ins_start and s < ins_end)
        for spk, turns in segments.items()
    }
    if not ins_dur:
        return _fail("no_speakers_detected", rttm=rttm)
    assessor = max(ins_dur, key=ins_dur.get)

    try:
        segments, template_ok, dropped, reason, embed_errors = assign_speakers(
            combined, segments, assessor, phase_windows, models, d, embed_fn=emb_call
        )
    except Exception as exc:
        template_ok, dropped, reason, embed_errors = False, 0, f"assignment:{type(exc).__name__}", 0

    participant_wavs: dict[str, np.ndarray] = {}
    participant_seconds: dict[str, float] = {}
    for p in phases:
        if p == "INS":
            continue
        n = len(raw[p])
        t0, t1 = phase_windows[p]
        mask_a = np.zeros(n, dtype=bool)
        mask_p = np.zeros(n, dtype=bool)
        for spk, turns in segments.items():
            for s, e in turns:
                if e <= t0 or s >= t1:
                    continue
                a = max(0, int((s - t0) * sr))
                b = min(n, int((e - t0) * sr))
                (mask_a if spk == assessor else mask_p)[a:b] = True
        keep = mask_p & ~mask_a
        # Mask the original unmodified 16 kHz waveform; non-participant and overlap samples are zeroed.
        participant_wavs[p] = np.where(keep, raw[p], 0).astype("<i2")
        participant_seconds[p] = float(keep.sum()) / float(sr)

    return {
        "status": "ok",
        "reason": reason,
        "rttm": rttm,
        "participant_wavs": participant_wavs,
        "qc": {
            "n_speakers": n_speakers,
            "participant_seconds": participant_seconds,
            "dropped_segments": dropped,
            "template_ok": template_ok,
            "embed_errors": embed_errors,
            "device": device,
        },
    }


def write_diarized_session(result: dict, out_root: str | Path, subject: str) -> None:
    """Write RTTM and zero-filled recall-phase WAVs under ``{out_root}/participant_wavs/{subject}/``."""
    root = Path(out_root)
    rttm_dir = root / "rttm"
    rttm_dir.mkdir(parents=True, exist_ok=True)
    rttm_path = rttm_dir / f"{subject}.rttm"
    rttm_path.unlink(missing_ok=True)
    if result.get("rttm"):
        rttm_path.write_text(result["rttm"], encoding="utf-8")

    subj_dir = root / "participant_wavs" / subject
    shutil.rmtree(subj_dir, ignore_errors=True)
    for phase, arr in result.get("participant_wavs", {}).items():
        subj_dir.mkdir(parents=True, exist_ok=True)
        with wave.open(str(subj_dir / f"{subject}_{phase}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(np.asarray(arr, dtype="<i2").tobytes())
