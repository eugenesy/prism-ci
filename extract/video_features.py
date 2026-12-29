"""Branch V facial and behavioral feature aggregator (768-d per recall phase).

Transforms frame-level exports from RetinaFace/MR-FIQA and five pretrained vision models
(58 base signals: 41 action units, 8 emotions, 2 valence-arousal values, 3 head-pose angles,
2 gaze angles, and 2 gaze confidences) plus diarized participant speech masks and the ``INS``
baseline clip into the exact 768-dimensional Branch V representation.

Exact feature breakdown (768 dimensions total):
  - Whole-clip block (300-d): 58 signals x 5 stats (med, iqr, r90, vel5m, vel5q90) = 290
    + 10 kinematic summaries.
  - Speech/pause-gated block (294-d): 58 signals x 5 regime descriptors (P_med, P_vel5m,
    S_vel5m, S_minus_P_med, log_S_over_P_vel5) = 290 + 4 regime kinematics.
  - INS-normalized block (174-d): 58 signals x 3 baseline-relative descriptors (dINS_med,
    log_dINS_vel5, P_dINS_med) = 174.

Angle unit convention:
  - Head-pose columns (``headpose_pitch``, ``headpose_yaw``, ``headpose_roll``) are in **degrees**
    and unwrapped circularly modulo 360 deg with ``max_step = 15.0`` deg.
  - Gaze-angle columns (``gaze_pitch``, ``gaze_yaw``) are in **radians** (no modulo-360 wrapping;
    despiked with ``max_step = 0.5`` rad). Convert from degrees beforehand if an upstream L2CS-Net
    export stores degrees. If an upstream export retains column names
    ``gaze_pitch_degrees`` / ``gaze_yaw_degrees`` holding radian values, ``_normalize_gaze_columns``
    maps them automatically.

Privacy: this module never prints or logs participant identifiers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

REFERENCE_PHASE: str = "INS"
RECALL_PHASES: tuple[str, ...] = ("IFR", "SDFR", "LDFR", "LDCR")

AU_NAMES: tuple[str, ...] = (
    "Inner brow raiser", "Outer brow raiser", "Brow lowerer", "Upper lid raiser",
    "Cheek raiser", "Lid tightener", "Nose wrinkler", "Upper lip raiser",
    "Nasolabial deepener", "Lip corner puller", "Sharp lip puller", "Dimpler",
    "Lip corner depressor", "Lower lip depressor", "Chin raiser", "Lip pucker",
    "Tongue show", "Lip stretcher", "Lip funneler", "Lip tightener",
    "Lip pressor", "Lips part", "Jaw drop", "Mouth stretch", "Lip bite",
    "Nostril dilator", "Nostril compressor",
    "Inner brow raiser (L)", "Inner brow raiser (R)",
    "Outer brow raiser (L)", "Outer brow raiser (R)",
    "Brow lowerer (L)", "Brow lowerer (R)",
    "Cheek raiser (L)", "Cheek raiser (R)",
    "Upper lip raiser (L)", "Upper lip raiser (R)",
    "Lip corner puller (L)", "Lip corner puller (R)",
    "Dimpler (L)", "Dimpler (R)",
)
UPPER_AUS: tuple[str, ...] = (
    "Inner brow raiser", "Outer brow raiser", "Brow lowerer", "Upper lid raiser",
    "Cheek raiser", "Lid tightener", "Nose wrinkler",
    "Inner brow raiser (L)", "Inner brow raiser (R)",
    "Outer brow raiser (L)", "Outer brow raiser (R)",
    "Brow lowerer (L)", "Brow lowerer (R)",
    "Cheek raiser (L)", "Cheek raiser (R)",
)
LOWER_AUS: tuple[str, ...] = tuple(a for a in AU_NAMES if a not in set(UPPER_AUS))
EMOTIONS: tuple[str, ...] = (
    "Anger", "Contempt", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"
)
VA_COLS: tuple[str, ...] = ("Valence", "Arousal")
HEADPOSE: tuple[str, ...] = ("headpose_pitch", "headpose_yaw", "headpose_roll")
GAZE_ANGLES: tuple[str, ...] = ("gaze_pitch", "gaze_yaw")
GAZE_CONF: tuple[str, ...] = ("gaze_pitch_confidence", "gaze_yaw_confidence")

BASE_SIGNALS: tuple[str, ...] = AU_NAMES + EMOTIONS + VA_COLS + HEADPOSE + GAZE_ANGLES + GAZE_CONF
assert len(BASE_SIGNALS) == 58

STAT5: tuple[str, ...] = ("med", "iqr", "r90", "vel5m", "vel5q90")
KIN_ALL: tuple[str, ...] = (
    "kin_head_ang_speed_med", "kin_head_ang_speed_q90", "kin_head_stillness_frac",
    "kin_gaze_dev_med", "kin_gaze_aversion_frac",
    "kin_au_upper_activity", "kin_au_lower_activity", "kin_upper_to_lower_ratio",
    "kin_brow_furrow_frac", "kin_smile_frac",
)
KIN_REGIME: tuple[str, ...] = (
    "kin_P_gaze_aversion_frac", "kin_S_gaze_aversion_frac",
    "kin_P_brow_furrow_frac", "kin_P_head_stillness_frac",
)


def _build_feature_keys() -> tuple[str, ...]:
    keys: list[str] = []
    # Whole-clip block: 58 * 5 + 10 = 300
    for col in BASE_SIGNALS:
        keys.extend(f"{col}_{s}" for s in STAT5)
    keys.extend(KIN_ALL)
    # Speech/pause-gated block: 58 * 5 + 4 = 294
    for col in BASE_SIGNALS:
        keys.extend(
            [
                f"{col}_P_med",
                f"{col}_P_vel5m",
                f"{col}_S_vel5m",
                f"{col}_S_minus_P_med",
                f"{col}_log_S_over_P_vel5",
            ]
        )
    keys.extend(KIN_REGIME)
    # INS-normalized block: 58 * 3 = 174
    for col in BASE_SIGNALS:
        keys.extend([f"{col}_dINS_med", f"{col}_log_dINS_vel5", f"{col}_P_dINS_med"])
    return tuple(keys)


FEATURE_KEYS: tuple[str, ...] = _build_feature_keys()
assert len(FEATURE_KEYS) == 768


def _normalize_gaze_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize gaze-angle column names to ``gaze_pitch`` / ``gaze_yaw`` (values in radians)."""
    rename_map: dict[str, str] = {}
    for dst_col, src_col in (
        ("gaze_pitch", "gaze_pitch_degrees"),
        ("gaze_yaw", "gaze_yaw_degrees"),
    ):
        if dst_col not in df.columns and src_col in df.columns:
            vals = pd.to_numeric(df[src_col], errors="coerce").to_numpy(dtype=float)
            finite = vals[np.isfinite(vals)]
            if finite.size and float(np.max(np.abs(finite))) > np.pi + 0.1:
                raise ValueError(
                    f"Column '{src_col}' exceeds pi rad (max |val|={float(np.max(np.abs(finite))):.2f}); "
                    "convert gaze angles from degrees to radians before calling prepare_clip()."
                )
            rename_map[src_col] = dst_col
    return df.rename(columns=rename_map) if rename_map else df


def _ang_diff(a: float, b: float, is_degrees: bool) -> float:
    diff = float(a) - float(b)
    if is_degrees:
        return ((diff + 180.0) % 360.0) - 180.0
    return diff


def unwrap_and_despike_angles(
    vals: np.ndarray,
    valid_mask: np.ndarray,
    is_degrees: bool = True,
    max_step: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Circularly unwrap degree angles and reject isolated single-frame glitches above ``max_step``."""
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    clean_valid = np.asarray(valid_mask, dtype=bool).copy() & np.isfinite(arr)
    n_spikes = 0

    # Pass 1: drop isolated 1-frame spikes whose immediate neighbors agree within max_step.
    ok_idx = np.flatnonzero(clean_valid)
    isolated: list[int] = []
    for k in range(1, len(ok_idx) - 1):
        t_prev, t_cur, t_next = int(ok_idx[k - 1]), int(ok_idx[k]), int(ok_idx[k + 1])
        if t_cur == t_prev + 1 and t_next == t_cur + 1:
            d1 = _ang_diff(arr[t_cur], arr[t_prev], is_degrees)
            d2 = _ang_diff(arr[t_next], arr[t_cur], is_degrees)
            d12 = _ang_diff(arr[t_next], arr[t_prev], is_degrees)
            if abs(d1) > max_step and abs(d2) > max_step and abs(d12) <= max_step:
                isolated.append(t_cur)
    if isolated:
        clean_valid[isolated] = False
        n_spikes += len(isolated)

    # Pass 2: unwrap locally within contiguous valid runs without steps > max_step.
    out = np.full(n, np.nan, dtype=float)
    step_ok = np.zeros(n, dtype=bool)
    for t in range(n):
        if not clean_valid[t]:
            continue
        if t == 0 or not clean_valid[t - 1]:
            out[t] = arr[t]
            continue
        diff = _ang_diff(arr[t], arr[t - 1], is_degrees)
        if abs(diff) > max_step:
            n_spikes += 1
            step_ok[t] = False
            out[t] = arr[t]
        else:
            step_ok[t] = True
            out[t] = out[t - 1] + diff
    return out, clean_valid, step_ok, n_spikes


def smooth_valid_signal(vals: np.ndarray, valid_mask: np.ndarray, window: int = 5) -> np.ndarray:
    """Apply centered rolling-median smoothing strictly within valid entries; invalid stay NaN."""
    arr = np.asarray(vals, dtype=float)
    ok = np.asarray(valid_mask, dtype=bool) & np.isfinite(arr)
    masked = np.where(ok, arr, np.nan)
    smoothed = pd.Series(masked).rolling(window=window, center=True, min_periods=1).median().to_numpy()
    return np.where(ok, smoothed, np.nan)


def participant_speech_mask_from_wav(wav_path: str | Path, n_frames: int, fps: float = 30.0) -> np.ndarray:
    """Map non-zero samples in a diarized zero-filled WAV onto frame bins ``[0, n_frames)``."""
    sr, wav = wavfile.read(str(wav_path))
    if n_frames <= 0:
        return np.zeros(0, dtype=bool)
    step = sr / float(fps)
    idx = np.arange(n_frames)
    starts = np.minimum((idx * step).astype(int), len(wav))
    ends = np.minimum(((idx + 1) * step).astype(int), len(wav))
    cs = np.empty(len(wav) + 1, dtype=np.int64)
    cs[0] = 0
    np.cumsum(np.abs(wav) > 0, out=cs[1:])
    return (cs[ends] - cs[starts]) > 0


def _vel5_mask(valid: np.ndarray, step_ok: np.ndarray, regime: np.ndarray | None) -> np.ndarray:
    if len(valid) <= 5:
        return np.zeros(0, dtype=bool)
    m = valid[:-5] & valid[5:]
    for lag in range(1, 6):
        m &= valid[lag : len(valid) - 5 + lag]
        m &= step_ok[lag : len(valid) - 5 + lag]
    if regime is not None:
        m &= regime[:-5] & regime[5:]
    return m


def _signal_stats(
    vals: np.ndarray,
    valid: np.ndarray,
    step_ok: np.ndarray,
    regime: np.ndarray | None = None,
) -> tuple[float, float, float, float, float]:
    """Compute ``(med, iqr, r90, vel5_mean, vel5_q90)`` over valid frames in ``regime``."""
    pt_mask = (valid & regime) if regime is not None else valid
    x = vals[pt_mask]
    x = x[np.isfinite(x)]
    if len(x) < 2:
        med = iqr = r90 = np.nan
    else:
        q10, q25, med_v, q75, q90 = np.percentile(x, [10.0, 25.0, 50.0, 75.0, 90.0])
        med, iqr, r90 = float(med_v), float(q75 - q25), float(q90 - q10)

    vm = _vel5_mask(valid, step_ok, regime)
    if vm.any():
        dv = np.abs(vals[5:] - vals[:-5])[vm]
        dv = dv[np.isfinite(dv)]
    else:
        dv = np.empty(0, dtype=float)
    if len(dv) == 0:
        return med, iqr, r90, np.nan, np.nan
    return med, iqr, r90, float(np.mean(dv)), float(np.percentile(dv, 90.0))


def prepare_clip(face_df: pd.DataFrame, gaze_df: pd.DataFrame) -> tuple[dict, int]:
    """Merge face and gaze frame tables, apply FIQA masking, despike angles, and smooth."""
    gaze_norm = _normalize_gaze_columns(gaze_df)
    df = face_df.merge(gaze_norm, on="frame", how="outer").set_index("frame").sort_index()
    df = df.reindex(range(int(df.index.min()), int(df.index.max()) + 1))

    face_ok = df["face_detected"].fillna(False).to_numpy(dtype=bool)
    fiqa = df["fiqa_score"].to_numpy(dtype=float)
    q_mask = face_ok & np.isfinite(fiqa) & (fiqa > 0.5)
    if q_mask.sum() < 15:
        q_mask = face_ok & np.isfinite(fiqa) & (fiqa > 0.0)
    if q_mask.sum() == 0:
        q_mask = face_ok

    gaze_ok_raw = q_mask & df["gaze_detected"].fillna(False).to_numpy(dtype=bool)
    step_q = q_mask.copy()

    signals: dict[str, np.ndarray] = {}
    valids: dict[str, np.ndarray] = {}
    steps: dict[str, np.ndarray] = {}
    total_spikes = 0

    for col in AU_NAMES + EMOTIONS + VA_COLS + GAZE_CONF:
        raw = df[col].to_numpy(dtype=float)
        base_m = gaze_ok_raw if col in GAZE_CONF else q_mask
        ok = base_m & np.isfinite(raw)
        signals[col] = smooth_valid_signal(raw, ok, window=5)
        valids[col] = ok
        steps[col] = ok & step_q

    for col in HEADPOSE:
        raw = df[col].to_numpy(dtype=float)
        unw, cv, sk, ns = unwrap_and_despike_angles(raw, q_mask, is_degrees=True, max_step=15.0)
        total_spikes += ns
        signals[col] = smooth_valid_signal(unw, cv, window=5)
        valids[col] = cv
        steps[col] = sk

    for col in GAZE_ANGLES:
        raw = df[col].to_numpy(dtype=float)
        unw, cv, sk, ns = unwrap_and_despike_angles(raw, gaze_ok_raw, is_degrees=False, max_step=0.5)
        total_spikes += ns
        signals[col] = smooth_valid_signal(unw, cv, window=5)
        valids[col] = cv
        steps[col] = sk

    return {
        "n_frames": len(df),
        "q_mask": q_mask,
        "signals": signals,
        "valids": valids,
        "steps": steps,
    }, total_spikes


def _kinematics(clip: dict, regime: np.ndarray | None, gaze_center: tuple[float, float]) -> dict[str, float]:
    sig, val, stp = clip["signals"], clip["valids"], clip["steps"]
    reg = np.ones(clip["n_frames"], dtype=bool) if regime is None else regime

    hp_v = val["headpose_pitch"] & val["headpose_yaw"] & val["headpose_roll"]
    hp_s = stp["headpose_pitch"] & stp["headpose_yaw"] & stp["headpose_roll"]
    vm = _vel5_mask(hp_v, hp_s, reg)
    if vm.any():
        dp = (sig["headpose_pitch"][5:] - sig["headpose_pitch"][:-5])[vm]
        dy = (sig["headpose_yaw"][5:] - sig["headpose_yaw"][:-5])[vm]
        dr = (sig["headpose_roll"][5:] - sig["headpose_roll"][:-5])[vm]
        spd = np.sqrt(dp * dp + dy * dy + dr * dr)
        spd = spd[np.isfinite(spd)]
    else:
        spd = np.empty(0, dtype=float)
    hp_med = float(np.median(spd)) if len(spd) else np.nan
    hp_q90 = float(np.percentile(spd, 90.0)) if len(spd) else np.nan
    hp_still = float(np.mean(spd < 1.0)) if len(spd) else np.nan

    g0_m, g1_m = gaze_center
    gz_m = reg & val["gaze_pitch"] & val["gaze_yaw"]
    if gz_m.any() and np.isfinite(g0_m) and np.isfinite(g1_m):
        dev = np.hypot(sig["gaze_pitch"][gz_m] - g0_m, sig["gaze_yaw"][gz_m] - g1_m)
        dev = dev[np.isfinite(dev)]
    else:
        dev = np.empty(0, dtype=float)
    gz_med = float(np.median(dev)) if len(dev) else np.nan
    gz_av = float(np.mean(dev > 0.25)) if len(dev) else np.nan

    qm = reg & clip["q_mask"]
    if qm.sum() >= 2:
        up = float(np.nanmean(np.column_stack([sig[c][qm] for c in UPPER_AUS])))
        lo = float(np.nanmean(np.column_stack([sig[c][qm] for c in LOWER_AUS])))
        ratio = float(np.log((up + 1e-4) / (lo + 1e-4))) if np.isfinite(up) and np.isfinite(lo) else np.nan
        brow = float(np.nanmean(sig["Brow lowerer"][qm] > 0.5))
        smile = float(np.nanmean((sig["Lip corner puller"][qm] > 0.5) & (sig["Cheek raiser"][qm] > 0.3)))
    else:
        up = lo = ratio = brow = smile = np.nan

    return {
        "kin_head_ang_speed_med": hp_med,
        "kin_head_ang_speed_q90": hp_q90,
        "kin_head_stillness_frac": hp_still,
        "kin_gaze_dev_med": gz_med,
        "kin_gaze_aversion_frac": gz_av,
        "kin_au_upper_activity": up,
        "kin_au_lower_activity": lo,
        "kin_upper_to_lower_ratio": ratio,
        "kin_brow_furrow_frac": brow,
        "kin_smile_frac": smile,
    }


def _safe_log_ratio(num: float, den: float) -> float:
    if not (np.isfinite(num) and np.isfinite(den)):
        return np.nan
    return float(np.log((num + 1e-4) / (den + 1e-4)))


def _safe_diff(a: float, b: float) -> float:
    return float(a - b) if (np.isfinite(a) and np.isfinite(b)) else np.nan


def baseline_stats_from_clip(clip: dict) -> dict[str, tuple[float, float, float, float, float]]:
    """Compute reference whole-clip statistics from a prepared ``INS`` clip."""
    sig, val, stp = clip["signals"], clip["valids"], clip["steps"]
    return {col: _signal_stats(sig[col], val[col], stp[col], None) for col in BASE_SIGNALS}


def extract_branch_v_features(
    clip: dict,
    speech_mask: np.ndarray,
    ins_baseline_stats: dict[str, tuple[float, float, float, float, float]],
) -> dict[str, float]:
    """Compute the exact ordered 768-d Branch V feature vector for one recall clip."""
    sig, val, stp = clip["signals"], clip["valids"], clip["steps"]
    n = clip["n_frames"]
    g0 = float(np.nanmedian(sig["gaze_pitch"][val["gaze_pitch"]])) if val["gaze_pitch"].any() else np.nan
    g1 = float(np.nanmedian(sig["gaze_yaw"][val["gaze_yaw"]])) if val["gaze_yaw"].any() else np.nan
    gz_center = (g0, g1)

    all_stats = {col: _signal_stats(sig[col], val[col], stp[col], None) for col in BASE_SIGNALS}
    kin_all = _kinematics(clip, None, gz_center)

    sm = np.asarray(speech_mask, dtype=bool)
    sp = np.pad(sm, (0, n - len(sm)), constant_values=False) if len(sm) < n else sm[:n]
    pa = ~sp

    p_stats = {col: _signal_stats(sig[col], val[col], stp[col], pa) for col in BASE_SIGNALS}
    s_stats = {col: _signal_stats(sig[col], val[col], stp[col], sp) for col in BASE_SIGNALS}
    kin_p = _kinematics(clip, pa, gz_center)
    kin_s = _kinematics(clip, sp, gz_center)

    feats: dict[str, float] = {}
    # Whole-clip block (300-d)
    for col in BASE_SIGNALS:
        for name, val_s in zip(STAT5, all_stats[col]):
            feats[f"{col}_{name}"] = val_s
    for k in KIN_ALL:
        feats[k] = kin_all[k]

    # Speech/pause-gated block (294-d)
    for col in BASE_SIGNALS:
        p_med, _, _, p_v5, _ = p_stats[col]
        s_med, _, _, s_v5, _ = s_stats[col]
        feats[f"{col}_P_med"] = p_med
        feats[f"{col}_P_vel5m"] = p_v5
        feats[f"{col}_S_vel5m"] = s_v5
        feats[f"{col}_S_minus_P_med"] = _safe_diff(s_med, p_med)
        feats[f"{col}_log_S_over_P_vel5"] = _safe_log_ratio(s_v5, p_v5)
    feats["kin_P_gaze_aversion_frac"] = kin_p["kin_gaze_aversion_frac"]
    feats["kin_S_gaze_aversion_frac"] = kin_s["kin_gaze_aversion_frac"]
    feats["kin_P_brow_furrow_frac"] = kin_p["kin_brow_furrow_frac"]
    feats["kin_P_head_stillness_frac"] = kin_p["kin_head_stillness_frac"]

    # INS-normalized block (174-d)
    for col in BASE_SIGNALS:
        b_med, _, _, b_v5, _ = ins_baseline_stats[col]
        c_med, _, _, c_v5, _ = all_stats[col]
        p_med = p_stats[col][0]
        feats[f"{col}_dINS_med"] = _safe_diff(c_med, b_med)
        feats[f"{col}_log_dINS_vel5"] = _safe_log_ratio(c_v5, b_v5)
        feats[f"{col}_P_dINS_med"] = _safe_diff(p_med, b_med)

    return feats


def extract_phase_matrix(
    face_dir: str | Path,
    gaze_dir: str | Path,
    participant_wav_dir: str | Path,
    subjects: list[str],
    phase: str,
    fps: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build an ``(N, 768) float32`` Branch V matrix for ``phase`` referencing ``INS`` CSVs.

    Expected layout:
      - ``{face_dir}/{phase}/{sid}_{phase}.csv`` (and ``INS``)
      - ``{gaze_dir}/{phase}/{sid}_{phase}.csv`` (and ``INS``)
      - ``{participant_wav_dir}/{sid}/{sid}_{phase}.wav``
    """
    face_root, gaze_root, wav_root = Path(face_dir), Path(gaze_dir), Path(participant_wav_dir)
    rows: list[list[float]] = []
    for sid in subjects:
        ins_face = pd.read_csv(face_root / REFERENCE_PHASE / f"{sid}_{REFERENCE_PHASE}.csv")
        ins_gaze = pd.read_csv(gaze_root / REFERENCE_PHASE / f"{sid}_{REFERENCE_PHASE}.csv")
        ins_clip, _ = prepare_clip(ins_face, ins_gaze)
        baseline = baseline_stats_from_clip(ins_clip)

        ph_face = pd.read_csv(face_root / phase / f"{sid}_{phase}.csv")
        ph_gaze = pd.read_csv(gaze_root / phase / f"{sid}_{phase}.csv")
        ph_clip, _ = prepare_clip(ph_face, ph_gaze)
        sp_mask = participant_speech_mask_from_wav(wav_root / sid / f"{sid}_{phase}.wav", ph_clip["n_frames"], fps=fps)
        feats = extract_branch_v_features(ph_clip, sp_mask, baseline)
        rows.append([feats[k] for k in FEATURE_KEYS])

    return np.asarray(rows, dtype=np.float32), np.asarray(FEATURE_KEYS)
