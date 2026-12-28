"""Shared audio analysis, loudness matching, resampling, and splicing utilities.

Pure NumPy / SciPy / SoundFile DSP — zero cloud, zero WebAudio, zero destructive writes.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy import signal

DEFAULT_VOCAL_SR = 44100
DEFAULT_DAW_SR = 48000
RUBBERBAND_BIN = Path("/opt/homebrew/bin/rubberband")

# Directories containing third-party/commercial/celebrity examples that must NEVER be read.
BLOCKED_PATH_MARKERS = (
    "Seed-VC/examples",
    "examples/source",
    "examples/reference",
)


def assert_authorized_audio_path(path: str | Path) -> Path:
    """Reject paths pointing at bundled commercial/celebrity demo folders."""
    resolved = Path(path).expanduser().resolve()
    as_str = str(resolved)
    for marker in BLOCKED_PATH_MARKERS:
        if marker in as_str:
            raise PermissionError(
                f"Blocked audio path '{resolved}': commercial/example demo directories are disallowed."
            )
    return resolved


def sha256_file(path: str | Path, max_bytes: Optional[int] = None) -> str:
    h = hashlib.sha256()
    read_total = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
            read_total += len(chunk)
            if max_bytes is not None and read_total >= max_bytes:
                break
    return h.hexdigest()


def load_mono(path: str | Path, target_sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
    p = assert_authorized_audio_path(path)
    data, sr = sf.read(str(p), dtype="float32", always_2d=True)
    mono = np.mean(data, axis=1).astype(np.float32)
    if target_sr is not None and sr != target_sr:
        mono = resample_audio(mono, sr, target_sr)
        sr = target_sr
    return mono, int(sr)


def load_stereo(path: str | Path, target_sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
    p = assert_authorized_audio_path(path)
    data, sr = sf.read(str(p), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        stereo = np.repeat(data, 2, axis=1)
    else:
        stereo = data[:, :2].copy()
    if target_sr is not None and sr != target_sr:
        l = resample_audio(stereo[:, 0], sr, target_sr)
        r = resample_audio(stereo[:, 1], sr, target_sr)
        stereo = np.stack([l, r], axis=1)
        sr = target_sr
    return stereo.astype(np.float32), int(sr)


def save_wav(path: str | Path, audio: np.ndarray, sr: int, subtype: str = "PCM_24") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.999:
        arr = arr * (0.99 / peak)
    sf.write(str(p), arr, int(sr), subtype=subtype)
    return p


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or audio.size == 0:
        return np.asarray(audio, dtype=np.float32)
    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    if audio.ndim == 1:
        return signal.resample_poly(audio, up, down).astype(np.float32)
    chans = [signal.resample_poly(audio[:, c], up, down).astype(np.float32) for c in range(audio.shape[1])]
    return np.stack(chans, axis=1)


def _k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    """Approximate ITU-R BS.1770 K-weighting shelf + HPF for perceptual LUFS."""
    if x.size < 32:
        return x
    # Pre-filter high shelf (~1.5 kHz, +4 dB)
    nyq = sr * 0.5
    f_hp = min(38.0 / nyq, 0.45)
    b_hp, a_hp = signal.butter(2, f_hp, btype="highpass")
    y = signal.lfilter(b_hp, a_hp, x)
    # High-shelf approximation via peaking boost at 3 kHz
    w0 = 2.0 * math.pi * min(3000.0, nyq * 0.8) / sr
    A = 10.0 ** (3.2 / 40.0)
    alpha = math.sin(w0) / (2.0 * 0.707)
    cosw = math.cos(w0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cosw
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cosw
    a2 = 1.0 - alpha / A
    b_pk = np.array([b0, b1, b2], dtype=np.float64) / a0
    a_pk = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return signal.lfilter(b_pk, a_pk, y).astype(np.float64)


def measure_lufs(audio: np.ndarray, sr: int) -> float:
    """Integrated gated loudness estimate (ITU-R BS.1770 style, dB LUFS)."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return -70.0
    if arr.ndim == 1:
        kw = _k_weight(arr, sr)
        power = kw ** 2
    else:
        power = np.zeros(arr.shape[0], dtype=np.float64)
        for c in range(arr.shape[1]):
            kw = _k_weight(arr[:, c], sr)
            power += kw ** 2
    block_len = max(1, int(0.4 * sr))
    hop = max(1, int(0.1 * sr))
    if power.size < block_len:
        ms = float(np.mean(power))
        return -70.0 if ms <= 1e-12 else float(-0.691 + 10.0 * math.log10(ms))
    energies = []
    for start in range(0, power.size - block_len + 1, hop):
        ms = float(np.mean(power[start : start + block_len]))
        if ms > 1e-10:
            l_val = -0.691 + 10.0 * math.log10(ms)
            if l_val > -70.0:
                energies.append(ms)
    if not energies:
        return -70.0
    e_arr = np.array(energies, dtype=np.float64)
    rel_gate = -0.691 + 10.0 * math.log10(float(np.mean(e_arr))) - 10.0
    gated = e_arr[(-0.691 + 10.0 * np.log10(e_arr)) >= rel_gate]
    if gated.size == 0:
        gated = e_arr
    return float(-0.691 + 10.0 * math.log10(float(np.mean(gated))))


def db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def lin_to_db(lin: float, floor_db: float = -120.0) -> float:
    if lin <= 0.0:
        return floor_db
    return max(floor_db, float(20.0 * math.log10(lin)))


def match_loudness(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = -18.0,
    peak_ceiling_db: float = -1.0,
    attenuation_only: bool = False,
) -> Tuple[np.ndarray, float, float]:
    """Scale audio to target_lufs with peak ceiling protection.

    Returns (scaled_audio, applied_gain_db, final_lufs).
    """
    arr = np.asarray(audio, dtype=np.float32)
    cur_lufs = measure_lufs(arr, sr)
    if cur_lufs <= -65.0 or arr.size == 0:
        return arr.copy(), 0.0, cur_lufs
    delta_db = target_lufs - cur_lufs
    if attenuation_only and delta_db > 0.0:
        delta_db = 0.0
    gain = db_to_lin(delta_db)
    peak = float(np.max(np.abs(arr)))
    ceiling = db_to_lin(peak_ceiling_db)
    if peak * gain > ceiling and peak > 1e-9:
        gain = ceiling / peak
        delta_db = lin_to_db(gain)
    out = (arr * gain).astype(np.float32)
    final_lufs = measure_lufs(out, sr)
    return out, round(delta_db, 3), round(final_lufs, 3)


def analyze_recording_quality(path: str | Path) -> Dict[str, Any]:
    """Analyze clean voice reference recording quality (Section 5 Step 2)."""
    mono, sr = load_mono(path)
    duration = float(mono.size / sr) if sr > 0 else 0.0
    if mono.size == 0:
        return {
            "ok": False,
            "duration_sec": 0.0,
            "snr_db": 0.0,
            "noise_floor_dbfs": -120.0,
            "silence_ratio": 1.0,
            "clipped_samples": 0,
            "peak_dbfs": -120.0,
            "lufs": -70.0,
            "quality_grade": "unusable",
            "warnings": ["Recording file is empty."],
        }
    peak = float(np.max(np.abs(mono)))
    peak_dbfs = lin_to_db(peak)
    clipped = int(np.sum(np.abs(mono) >= 0.995))

    frame_len = max(1, int(0.025 * sr))
    n_frames = max(1, mono.size // frame_len)
    trimmed = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12)
    frame_db = 20.0 * np.log10(frame_rms)

    noise_floor_db = float(np.percentile(frame_db, 10))
    speech_level_db = float(np.percentile(frame_db, 90))
    snr_db = max(0.0, speech_level_db - noise_floor_db)
    silence_thresh = max(-52.0, noise_floor_db + 6.0)
    silence_ratio = float(np.mean(frame_db < silence_thresh))
    lufs = measure_lufs(mono, sr)

    warnings: List[str] = []
    if duration < 10.0:
        warnings.append(f"Short reference ({duration:.1f}s). Recommend 10–30s for best zero-shot stability.")
    if clipped > 10:
        warnings.append(f"Detected {clipped} clipped samples. Lower input gain and re-record for cleanest results.")
    if snr_db < 18.0:
        warnings.append(f"Elevated noise floor (SNR {snr_db:.1f} dB). Move closer to mic or reduce room noise.")
    if silence_ratio > 0.55:
        warnings.append(f"High silence ratio ({silence_ratio*100:.0f}%). Trim long pauses for better conditioning.")
    if peak_dbfs < -28.0:
        warnings.append(f"Low input level ({peak_dbfs:.1f} dBFS peak). Aim around -12 to -6 dBFS.")

    if clipped > 100 or duration < 3.0 or snr_db < 10.0:
        grade = "poor"
    elif warnings:
        grade = "fair"
    elif duration >= 10.0 and snr_db >= 25.0 and clipped == 0:
        grade = "excellent"
    else:
        grade = "good"

    return {
        "ok": True,
        "sample_rate": sr,
        "duration_sec": round(duration, 3),
        "snr_db": round(snr_db, 2),
        "noise_floor_dbfs": round(noise_floor_db, 2),
        "speech_level_dbfs": round(speech_level_db, 2),
        "silence_ratio": round(silence_ratio, 3),
        "clipped_samples": clipped,
        "peak_dbfs": round(peak_dbfs, 2),
        "lufs": round(lufs, 2),
        "quality_grade": grade,
        "warnings": warnings,
    }


def find_nearest_zero_crossing(audio: np.ndarray, idx: int, search_window: int = 256) -> int:
    n = audio.size
    if n < 2:
        return 0
    lo = max(1, idx - search_window)
    hi = min(n - 1, idx + search_window)
    best = max(0, min(n - 1, idx))
    best_dist = search_window + 1
    for i in range(lo, hi):
        if (audio[i - 1] <= 0.0 and audio[i] >= 0.0) or (audio[i - 1] >= 0.0 and audio[i] <= 0.0):
            dist = abs(i - idx)
            if dist < best_dist:
                best_dist = dist
                best = i
    return best


def splice_with_crossfade(
    original: np.ndarray,
    replacement_segment: np.ndarray,
    start_sample: int,
    end_sample: int,
    crossfade_samples: int = 1540,
) -> Tuple[np.ndarray, int, int]:
    """Splice replacement_segment into original[start_sample:end_sample] with equal-power cosine crossfades.

    Guarantees EXACT bit-for-bit sample identity outside [s_lo, s_hi].
    Returns (spliced_audio, modified_lo, modified_hi).
    """
    orig = np.asarray(original, dtype=np.float32)
    repl = np.asarray(replacement_segment, dtype=np.float32)
    n = orig.size
    s0 = max(0, min(n, int(start_sample)))
    s1 = max(s0, min(n, int(end_sample)))
    span = s1 - s0
    if span <= 0:
        return orig.copy(), s0, s0
    if repl.size != span:
        # Linearly trim or pad replacement cleanly without moving outer region bounds
        if repl.size > span:
            repl = repl[:span]
        else:
            repl = np.pad(repl, (0, span - repl.size))

    cf = min(int(crossfade_samples), span // 3)
    out = orig.copy()
    if cf <= 1:
        out[s0:s1] = repl
        return out, s0, s1

    t = np.linspace(0.0, 0.5 * math.pi, cf, dtype=np.float32)
    fade_in = np.sin(t)
    fade_out = np.cos(t)

    # Interior exact replacement
    out[s0 + cf : s1 - cf] = repl[cf : span - cf]
    # Left crossfade
    out[s0 : s0 + cf] = orig[s0 : s0 + cf] * fade_out + repl[:cf] * fade_in
    # Right crossfade
    out[s1 - cf : s1] = repl[span - cf : span] * fade_out + orig[s1 - cf : s1] * fade_in
    return out, s0, s1


def rubberband_pitch_shift_formant(
    input_wav: str | Path,
    output_wav: str | Path,
    semitones: float,
    preserve_formants: bool = True,
    time_ratio: float = 1.0,
) -> Dict[str, Any]:
    """Run local Rubber Band R3 formant-preserving pitch/time shift (subprocess)."""
    if not RUBBERBAND_BIN.exists():
        return {"ok": False, "error": f"Rubber Band binary not found at {RUBBERBAND_BIN}"}
    in_p = assert_authorized_audio_path(input_wav)
    out_p = Path(output_wav)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(RUBBERBAND_BIN), "-3", "-q"]
    if preserve_formants:
        cmd.append("-F")
    if abs(semitones) > 1e-4:
        cmd.extend(["-p", f"{semitones:.4f}"])
    if abs(time_ratio - 1.0) > 1e-4:
        cmd.extend(["-t", f"{time_ratio:.5f}"])
    cmd.extend([str(in_p), str(out_p)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0 or not out_p.exists():
        return {"ok": False, "error": proc.stderr.strip() or f"rubberband exit {proc.returncode}"}
    return {"ok": True, "output_wav": str(out_p), "engine": "rubberband_r3", "preserve_formants": preserve_formants}
