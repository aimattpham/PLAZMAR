"""Honest Vocal Quality Evaluation (Section 18) & Automatic Best Model Selection (Section 19).

- Separates objective acoustic measurements from Matt's human listening ratings.
- NEVER invents 100/100 scores.
- Explicitly discloses that speaker embeddings are imperfect estimates.
- Explicitly discloses that stored ratings improve recommendations — NOT neural model training.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import librosa
import numpy as np

from vocal_studio import PREFS_FILE, TMP_DIR
from vocal_studio.audio_utils import DEFAULT_VOCAL_SR, load_mono, measure_lufs
from vocal_studio.seed_vc_client import SeedVCClient, get_seed_vc_client
from vocal_studio.stage_a_performance import render_guide_vocal
from vocal_studio.voice_profiles import get_active_reference_wavs, get_profile


def _band_energy_db(y: np.ndarray, sr: int, f_lo: float, f_hi: float) -> float:
    spec = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    val = float(np.mean(spec[mask, :])) if np.any(mask) else 1e-12
    return float(10.0 * math.log10(max(val, 1e-12)))


def evaluate_vocal_take(
    vocal_wav: str | Path,
    *,
    reference_wav: Optional[str | Path] = None,
    target_midi_notes: Optional[List[Dict[str, Any]]] = None,
    instrumental_wav: Optional[str | Path] = None,
    campplus_cosine_similarity: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute honest, separate physical measurements for a vocal take."""
    y, sr = load_mono(vocal_wav, target_sr=DEFAULT_VOCAL_SR)
    if y.size < 2048:
        return {"ok": False, "error": "Vocal audio too short to evaluate."}

    # SNR & cleanliness
    frame_len = int(0.025 * sr)
    nf = max(1, y.size // frame_len)
    rms_f = np.sqrt(np.mean(y[: nf * frame_len].reshape(nf, frame_len) ** 2, axis=1) + 1e-12)
    db_f = 20.0 * np.log10(rms_f)
    snr_db = max(0.0, float(np.percentile(db_f, 90) - np.percentile(db_f, 10)))
    clipped = int(np.sum(np.abs(y) >= 0.995))

    # Pitch accuracy & high-note stability
    f0, vf, _ = librosa.pyin(y, fmin=70.0, fmax=1050.0, sr=sr, hop_length=512)
    times = librosa.times_like(f0, sr=sr, hop_length=512)
    cents_errs = []
    high_pitches = []
    for i, hz in enumerate(f0):
        if not (vf[i] and np.isfinite(hz) and hz > 50.0):
            continue
        t = float(times[i])
        mf = 69.0 + 12.0 * math.log2(float(hz) / 440.0)
        if mf >= 60.0:
            high_pitches.append(mf * 100.0)
        if target_midi_notes:
            for n in target_midi_notes:
                if float(n["start_sec"]) <= t <= float(n["end_sec"]):
                    cents_errs.append((mf - float(n["pitch"])) * 100.0)
                    break

    pitch_rmse = round(float(np.sqrt(np.mean(np.array(cents_errs) ** 2))), 2) if cents_errs else None
    in_tune_pct = round(float(100.0 * np.mean(np.abs(np.array(cents_errs)) <= 35.0)), 1) if cents_errs else None
    high_std = round(float(np.std(high_pitches)), 2) if len(high_pitches) >= 4 else None

    # Rhythm onset accuracy
    onset_mae_ms = None
    if target_midi_notes:
        det_onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=True)
        if len(det_onsets) > 0:
            errs = []
            for n in target_midi_notes:
                t0 = float(n["start_sec"])
                nearest = float(det_onsets[np.argmin(np.abs(det_onsets - t0))])
                errs.append(abs(nearest - t0) * 1000.0)
            onset_mae_ms = round(float(np.median(errs)), 1)

    # Consonant clarity (3.5–8.5 kHz vs vocal core 300–2500 Hz)
    cons_db = _band_energy_db(y, sr, 3500.0, 8500.0) - _band_energy_db(y, sr, 300.0, 2500.0)

    # Mix intelligibility margin (1.5–4.5 kHz vocal vs instrumental)
    mix_margin_db = None
    if instrumental_wav and Path(instrumental_wav).exists():
        inst, _ = load_mono(instrumental_wav, target_sr=sr)
        ml = min(y.size, inst.size)
        if ml > 2048:
            mix_margin_db = round(
                _band_energy_db(y[:ml], sr, 1500.0, 4500.0) - _band_energy_db(inst[:ml], sr, 1500.0, 4500.0),
                2,
            )

    return {
        "ok": True,
        "vocal_wav": str(vocal_wav),
        "lufs": round(measure_lufs(y, sr), 2),
        "objective_measurements": {
            "vocal_identity_similarity": {
                "campplus_cosine": campplus_cosine_similarity,
                "unit": "cosine (-1..1)",
                "disclaimer": "Speaker embedding similarity is an imperfect estimate — cannot prove exact vocal match.",
            },
            "pitch_accuracy": {
                "rmse_cents": pitch_rmse,
                "in_tune_within_35c_pct": in_tune_pct,
                "unit": "cents",
            },
            "rhythm_accuracy": {
                "median_onset_error_ms": onset_mae_ms,
                "unit": "ms",
            },
            "consonant_clarity": {
                "ratio_3k5_8k5_vs_core_db": round(cons_db, 2),
                "unit": "dB",
            },
            "audio_cleanliness": {
                "snr_db": round(snr_db, 2),
                "clipped_samples": clipped,
            },
            "high_note_stability": {
                "cents_std_above_c4": high_std,
                "unit": "cents",
            },
            "mix_intelligibility": {
                "presence_margin_1k5_4k5_db": mix_margin_db,
                "unit": "dB",
            },
            "pronunciation": "Requires human listening confirmation alongside formant trajectory checks.",
            "naturalness": "Subjective — rate by ear below.",
            "emotional_performance": "Subjective — rate by ear below.",
        },
        "no_fake_100_score": True,
    }


def record_human_rating(
    take_id: str,
    *,
    naturalness: int,
    emotional_performance: int,
    pronunciation: int,
    notes: str = "",
    preferred_model: str = "",
) -> Dict[str, Any]:
    """Store Matt's subjective ratings locally to bias recommendations (NOT neural training)."""
    data = {"ratings": [], "manual_model_overrides": {}}
    if PREFS_FILE.exists():
        try:
            data = json.loads(PREFS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    entry = {
        "take_id": take_id,
        "naturalness_1_to_5": max(1, min(5, int(naturalness))),
        "emotional_performance_1_to_5": max(1, min(5, int(emotional_performance))),
        "pronunciation_1_to_5": max(1, min(5, int(pronunciation))),
        "notes": notes,
        "preferred_model": preferred_model,
        "timestamp": time.time(),
    }
    data.setdefault("ratings", []).append(entry)
    PREFS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {
        "ok": True,
        "saved": entry,
        "note": "Stored locally as preference feedback (this is NOT neural model fine-tuning).",
    }


def set_manual_model_override(task_name: str, engine_id: str) -> Dict[str, Any]:
    data = {"ratings": [], "manual_model_overrides": {}}
    if PREFS_FILE.exists():
        try:
            data = json.loads(PREFS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    data.setdefault("manual_model_overrides", {})[task_name] = engine_id
    PREFS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"ok": True, "manual_model_overrides": data["manual_model_overrides"]}


def benchmark_models_across_tasks(
    profile_id: str,
    *,
    client: Optional[SeedVCClient] = None,
    quick_subset: bool = False,
) -> Dict[str, Any]:
    """Benchmark available local conversion engines on standardized bilingual singing tasks."""
    refs = get_active_reference_wavs(profile_id)
    prof = get_profile(profile_id)
    if not refs or not prof:
        return {"ok": False, "error": f"Profile '{profile_id}' not found"}

    all_tasks = [
        ("soft_en", "en", [53, 55, 57], "Soft light", dict(power=0.35, intimacy=0.80)),
        ("powerful_en", "en", [57, 60, 62], "Rise high", dict(power=0.90, intimacy=0.15)),
        ("soft_es", "es", [53, 55, 56], "Brisa hoy", dict(power=0.35, intimacy=0.80)),
        ("powerful_es", "es", [58, 60, 63], "Fuego hoy", dict(power=0.90, intimacy=0.15)),
        ("low_notes", "en", [48, 50, 52], "Low ground", dict(power=0.55)),
        ("mid_notes", "en", [55, 57, 58], "Mid glow", dict(power=0.60)),
        ("high_notes", "en", [64, 65, 67], "Sky high", dict(power=0.80, register_mode="head")),
        ("falsetto", "en", [67, 69, 67], "Ooh ah", dict(power=0.35, register_mode="falsetto", airiness=0.70)),
        ("rapid_syllables", "es", [55, 55, 57, 58, 57, 55], "Corre pero canta ya", dict(power=0.65)),
        ("sustained_vowels", "es", [55], "Aaa", dict(power=0.60)),
        ("vibrato", "en", [57], "Stay", dict(power=0.60, vibrato_depth_cents=28.0)),
        ("emotional_transitions", "es", [53, 57, 60], "Siento luz", dict(power=0.72, legato_glide_ms=75.0)),
    ]
    tasks = all_tasks[:4] if quick_subset else all_tasks
    engines = [("seed_vc_200m_f0_44k_mps_30", "mps", 30, None)]
    if prof.get("active_adapter_path"):
        engines.append(("seed_vc_200m_f0_44k_mps_adapter", "mps", 30, prof["active_adapter_path"]))

    svc = client or get_seed_vc_client()
    matrix: Dict[str, Any] = {}
    selected_defaults: Dict[str, str] = {}
    for task_id, lang, pitches, text, kw in tasks:
        notes = []
        t = 0.0
        dur = 0.35 if len(pitches) > 3 else 0.9 if len(pitches) == 1 else 0.45
        for p in pitches:
            notes.append({"pitch": p, "start_sec": t, "end_sec": t + dur, "velocity": 0.82})
            t += dur
        g_wav = TMP_DIR / f"bmat_{task_id}_guide.wav"
        render_guide_vocal(notes, g_wav, lyrics=text, language=lang, **kw)
        task_results = []
        for eng_id, dev, steps, adp in engines:
            out_wav = TMP_DIR / f"bmat_{task_id}_{eng_id}.wav"
            r = svc.convert(g_wav, refs, out_wav, device=dev, diffusion_steps=steps, personal_adapter_path=adp)
            task_results.append(
                {
                    "engine_id": eng_id,
                    "ok": r.get("ok"),
                    "campplus_cosine_similarity": r.get("campplus_cosine_similarity"),
                    "f0_rmse_cents": r.get("f0_rmse_cents"),
                    "rtf": r.get("rtf"),
                    "rss_mb": r.get("rss_mb"),
                }
            )
            if out_wav.exists():
                out_wav.unlink()
        if g_wav.exists():
            g_wav.unlink()
        ok_runs = [x for x in task_results if x.get("ok")]
        winner = max(ok_runs, key=lambda x: float(x.get("campplus_cosine_similarity") or 0.0))["engine_id"] if ok_runs else "unavailable"
        matrix[task_id] = task_results
        selected_defaults[task_id] = winner

    return {
        "ok": True,
        "profile_id": profile_id,
        "tasks_tested": len(tasks),
        "applio_rvc_status": "BLOCKED_MISSING_PRETRAINED_WEIGHTS",
        "matrix": matrix,
        "recommended_by_task": selected_defaults,
        "manual_override_supported": True,
    }
