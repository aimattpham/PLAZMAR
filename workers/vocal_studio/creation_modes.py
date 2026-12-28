"""Six Supported Vocal Creation Modes (Section 3) — Two-Stage SVC Workflow.

Every mode retains:
- Original guide vocal WAV
- Converted personal vocal WAV (via real Seed-VC 200M F0 44.1 kHz)
- Editable MIDI notes, lyrics, syllable plan, and exact parameters
- Loudness-matched (-18.0 LUFS) instant A/B switching
Never retrieves or reconstructs protected commercial performances.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import librosa
import numpy as np

from vocal_studio import TMP_DIR
from vocal_studio.audio_utils import (
    DEFAULT_VOCAL_SR,
    assert_authorized_audio_path,
    load_mono,
    match_loudness,
    rubberband_pitch_shift_formant,
    save_wav,
)
from vocal_studio.seed_vc_client import SeedVCClient, get_seed_vc_client
from vocal_studio.stage_a_performance import render_guide_vocal
from vocal_studio.voice_profiles import get_active_reference_wavs, get_profile


def extract_hummed_melody_to_midi(
    hum_wav: str | Path,
    *,
    bpm: float = 128.0,
    min_note_sec: float = 0.14,
) -> Dict[str, Any]:
    """Extract editable MIDI notes & per-note confidence from Matt's hummed melody."""
    y, sr = load_mono(hum_wav, target_sr=22050)
    if y.size < 2048:
        return {"ok": False, "error": "Hummed audio too short"}

    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=float(librosa.note_to_hz("E2")),
        fmax=float(librosa.note_to_hz("C6")),
        sr=sr,
        frame_length=2048,
        hop_length=256,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=256)
    midi_notes: List[Dict[str, Any]] = []
    cur_start: Optional[float] = None
    cur_pitches: List[float] = []
    cur_probs: List[float] = []

    def _flush(end_t: float) -> None:
        nonlocal cur_start, cur_pitches, cur_probs
        if cur_start is None or not cur_pitches:
            return
        dur = end_t - cur_start
        if dur >= min_note_sec:
            med_hz = float(np.median(cur_pitches))
            midi_val = int(round(69.0 + 12.0 * math.log2(max(med_hz, 20.0) / 440.0)))
            conf = float(np.mean(cur_probs)) if cur_probs else 0.5
            midi_notes.append(
                {
                    "pitch": midi_val,
                    "note_name": librosa.midi_to_note(midi_val),
                    "start_sec": round(cur_start, 4),
                    "end_sec": round(end_t, 4),
                    "velocity": 0.82,
                    "confidence": round(conf, 3),
                    "uncertain": conf < 0.60,
                    "lyric": "la",
                }
            )
        cur_start = None
        cur_pitches = []
        cur_probs = []

    for i, hz in enumerate(f0):
        t = float(times[i])
        v = bool(voiced_flag[i]) and np.isfinite(hz) and hz > 60.0
        p = float(voiced_prob[i]) if np.isfinite(voiced_prob[i]) else 0.0
        if v:
            midi_f = 69.0 + 12.0 * math.log2(hz / 440.0)
            if cur_start is None:
                cur_start = t
                cur_pitches = [hz]
                cur_probs = [p]
            else:
                med_m = 69.0 + 12.0 * math.log2(float(np.median(cur_pitches)) / 440.0)
                if abs(midi_f - med_m) > 0.85:
                    _flush(t)
                    cur_start = t
                    cur_pitches = [hz]
                    cur_probs = [p]
                else:
                    cur_pitches.append(hz)
                    cur_probs.append(p)
        else:
            _flush(t)
    _flush(float(times[-1]) if times.size else float(y.size / sr))
    return {"ok": True, "midi_notes": midi_notes, "bpm": bpm, "source_wav": str(hum_wav)}


def _build_melody_from_lyrics(
    lyrics: str,
    *,
    key_root_midi: int = 53,  # F3 (matches F minor default EDM key)
    scale: str = "minor",
    bpm: float = 128.0,
    style: str = "anthem",
    language: str = "auto",
) -> List[Dict[str, Any]]:
    from vocal_studio.bilingual_phonetics import text_to_syllables

    intervals = [0, 2, 3, 5, 7, 8, 10, 12, 14, 15] if scale == "minor" else [0, 2, 4, 5, 7, 9, 11, 12, 14, 16]
    syls = text_to_syllables(lyrics or "Into the light we rise tonight", language=language)
    beat_sec = 60.0 / max(60.0, float(bpm))

    patterns = {
        "intimate": {
            "degrees": [0, 1, 2, 1, 3, 2, 0, 2, 3, 2, 1, 0],
            "beats": [0.75, 0.5, 0.75, 0.5, 1.0, 0.5, 0.75, 0.5, 1.0, 0.5, 0.5, 1.25],
            "vel": 0.68,
            "oct_shift": 0,
        },
        "anthem": {
            "degrees": [0, 2, 4, 5, 7, 5, 4, 2, 4, 5, 7, 8],
            "beats": [0.5, 0.5, 0.5, 0.5, 1.0, 0.5, 0.5, 1.0, 0.5, 0.5, 0.75, 1.25],
            "vel": 0.90,
            "oct_shift": 0,
        },
        "syncopated": {
            "degrees": [2, 2, 4, 3, 5, 4, 2, 0, 4, 5, 4, 2],
            "beats": [0.375, 0.375, 0.5, 0.25, 0.75, 0.5, 0.5, 0.75, 0.375, 0.375, 0.5, 1.0],
            "vel": 0.85,
            "oct_shift": 0,
        },
        "hypnotic": {
            "degrees": [0, 0, 3, 2, 0, 4, 3, 2, 0, 0, 5, 4],
            "beats": [0.5, 0.5, 0.75, 0.25, 0.5, 1.0, 0.5, 0.5, 0.5, 0.5, 0.75, 1.25],
            "vel": 0.78,
            "oct_shift": 0,
        },
    }
    pat = patterns.get(style, patterns["anthem"])
    notes: List[Dict[str, Any]] = []
    t = 0.0
    for i, s_obj in enumerate(syls):
        deg = pat["degrees"][i % len(pat["degrees"])]
        dur = pat["beats"][i % len(pat["beats"])] * beat_sec
        midi_val = key_root_midi + pat["oct_shift"] + intervals[deg % len(intervals)]
        notes.append(
            {
                "pitch": int(midi_val),
                "start_sec": round(t, 4),
                "end_sec": round(t + dur, 4),
                "velocity": round(pat["vel"] + (0.06 if s_obj["stressed"] else -0.04), 3),
                "lyric": s_obj["text"],
                "language": s_obj["language"],
                "stressed": s_obj["stressed"],
                "syllable_id": f"syl_{i:03d}",
            }
        )
        t += dur
    return notes


def _run_two_stage_conversion(
    guide_wav: Path,
    profile_id: Optional[str],
    out_dir: Path,
    tag: str,
    *,
    diffusion_steps: int = 30,
    cfg_rate: float = 0.72,
    auto_f0_adjust: bool = False,
    semi_tone_shift: float = 0.0,
    client: Optional[SeedVCClient] = None,
) -> Dict[str, Any]:
    g_audio, _ = load_mono(guide_wav, target_sr=DEFAULT_VOCAL_SR)
    g_matched, _, g_lufs = match_loudness(g_audio, DEFAULT_VOCAL_SR, target_lufs=-18.0)
    g_matched_path = out_dir / f"{tag}_guide_matched.wav"
    save_wav(g_matched_path, g_matched, DEFAULT_VOCAL_SR)

    result: Dict[str, Any] = {
        "guide_wav": str(g_matched_path),
        "guide_lufs": g_lufs,
        "converted_wav": None,
        "stage_b_engine": "none",
    }
    if not profile_id:
        return result

    refs = get_active_reference_wavs(profile_id)
    prof = get_profile(profile_id)
    if not refs or not prof:
        result["stage_b_error"] = f"Profile '{profile_id}' has no available reference audio."
        return result

    conv_raw = out_dir / f"{tag}_converted_raw.wav"
    conv_matched = out_dir / f"{tag}_converted.wav"
    svc = client or get_seed_vc_client()
    adapter = prof.get("active_adapter_path")
    res = svc.convert(
        guide_wav,
        refs,
        conv_raw,
        device="mps",
        diffusion_steps=diffusion_steps,
        inference_cfg_rate=cfg_rate,
        auto_f0_adjust=auto_f0_adjust,
        semi_tone_shift=semi_tone_shift,
        personal_adapter_path=adapter,
    )
    if not res.get("ok"):
        result["stage_b_error"] = res.get("error")
        return result
    c_audio, _ = load_mono(conv_raw, target_sr=DEFAULT_VOCAL_SR)
    c_matched, _, c_lufs = match_loudness(c_audio, DEFAULT_VOCAL_SR, target_lufs=-18.0)
    save_wav(conv_matched, c_matched, DEFAULT_VOCAL_SR)
    result.update(
        {
            "converted_wav": str(conv_matched),
            "converted_lufs": c_lufs,
            "stage_b_engine": res.get("engine"),
            "device": res.get("device"),
            "diffusion_steps": res.get("diffusion_steps"),
            "rtf": res.get("rtf"),
            "campplus_cosine_similarity": res.get("campplus_cosine_similarity"),
            "f0_rmse_cents": res.get("f0_rmse_cents"),
            "adapter_applied": res.get("adapter_applied", False),
        }
    )
    return result


def mode_1_sing_for_me(
    lyrics: str,
    profile_id: str,
    out_dir: str | Path,
    *,
    midi_notes: Optional[List[Dict[str, Any]]] = None,
    emotion: str = "anthem",
    spanish_target: str = "latam_neutral",
    bpm: float = 128.0,
    key_root_midi: int = 53,
    diffusion_steps: int = 30,
    pronunciation_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    client: Optional[SeedVCClient] = None,
) -> Dict[str, Any]:
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    notes = midi_notes or _build_melody_from_lyrics(lyrics, key_root_midi=key_root_midi, bpm=bpm, style=emotion)
    em_presets = {
        "intimate": dict(vibrato_depth_cents=12.0, breathiness=0.14, power=0.40, intimacy=0.80, airiness=0.35),
        "anthem": dict(vibrato_depth_cents=22.0, breathiness=0.06, power=0.85, intimacy=0.20, airiness=0.25),
        "euphoric": dict(vibrato_depth_cents=20.0, breathiness=0.10, power=0.72, intimacy=0.25, airiness=0.60),
        "melancholic": dict(vibrato_depth_cents=16.0, breathiness=0.14, power=0.48, intimacy=0.70, airiness=0.30),
    }
    ep = em_presets.get(emotion, em_presets["anthem"])
    guide_raw = od / "mode1_guide_raw.wav"
    g_meta = render_guide_vocal(
        notes,
        guide_raw,
        lyrics=lyrics,
        spanish_target=spanish_target,
        pronunciation_overrides=pronunciation_overrides,
        **ep,
    )
    conv = _run_two_stage_conversion(
        guide_raw, profile_id, od, "mode1", diffusion_steps=diffusion_steps, client=client
    )
    return {
        "ok": True,
        "mode": "sing_it_for_me",
        "lyrics": lyrics,
        "emotion": emotion,
        "midi_notes": g_meta["aligned_notes"],
        **conv,
    }


def mode_2_improve_singing(
    recorded_wav: str | Path,
    out_dir: str | Path,
    *,
    keep_delivery: float = 0.70,
    target_key_root_midi: int = 53,
    scale: str = "minor",
    profile_id: Optional[str] = None,
    use_seed_vc_polish: bool = False,
    client: Optional[SeedVCClient] = None,
) -> Dict[str, Any]:
    """Gently correct pitch center drift while preserving expressive bends & vibrato."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    src = assert_authorized_audio_path(recorded_wav)
    y, sr = load_mono(src, target_sr=DEFAULT_VOCAL_SR)
    f0, vf, _ = librosa.pyin(y, fmin=80.0, fmax=900.0, sr=sr, hop_length=512)
    valid = f0[vf & np.isfinite(f0)]
    shift_semitones = 0.0
    if valid.size:
        med_midi = 69.0 + 12.0 * math.log2(float(np.median(valid)) / 440.0)
        intervals = [0, 2, 3, 5, 7, 8, 10] if scale == "minor" else [0, 2, 4, 5, 7, 9, 11]
        best_err = 999.0
        for deg in intervals:
            pc_tgt = (target_key_root_midi + deg) % 12
            pc_cur = med_midi % 12.0
            diff = ((pc_tgt - pc_cur + 6.0) % 12.0) - 6.0
            if abs(diff) < abs(best_err):
                best_err = diff
        # Pull gently scaled by (1 - keep_delivery)
        shift_semitones = float(np.clip(best_err * (1.0 - keep_delivery), -1.0, 1.0))

    corrected_path = od / "mode2_improved.wav"
    rb = rubberband_pitch_shift_formant(src, corrected_path, shift_semitones, preserve_formants=True)
    if not rb.get("ok"):
        save_wav(corrected_path, y, sr)
    orig_m, _, o_lufs = match_loudness(y, sr, target_lufs=-18.0)
    imp_y, _ = load_mono(corrected_path, target_sr=DEFAULT_VOCAL_SR)
    imp_m, _, i_lufs = match_loudness(imp_y, DEFAULT_VOCAL_SR, target_lufs=-18.0)
    orig_m_path = od / "mode2_original_matched.wav"
    save_wav(orig_m_path, orig_m, DEFAULT_VOCAL_SR)
    save_wav(corrected_path, imp_m, DEFAULT_VOCAL_SR)
    out = {
        "ok": True,
        "mode": "improve_my_singing",
        "original_wav": str(orig_m_path),
        "original_lufs": o_lufs,
        "improved_wav": str(corrected_path),
        "improved_lufs": i_lufs,
        "applied_shift_semitones": round(shift_semitones, 3),
        "keep_delivery": keep_delivery,
        "formant_preserved": bool(rb.get("ok")),
    }
    if use_seed_vc_polish and profile_id:
        out["seed_vc_polish"] = _run_two_stage_conversion(
            corrected_path, profile_id, od, "mode2_polish", diffusion_steps=25, client=client
        )
    return out


def mode_3_hum_to_vocal(
    hum_wav: str | Path,
    lyrics: str,
    profile_id: str,
    out_dir: str | Path,
    *,
    bpm: float = 128.0,
    spanish_target: str = "latam_neutral",
    midi_override: Optional[List[Dict[str, Any]]] = None,
    diffusion_steps: int = 30,
    client: Optional[SeedVCClient] = None,
) -> Dict[str, Any]:
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    extracted = extract_hummed_melody_to_midi(hum_wav, bpm=bpm)
    notes = midi_override if midi_override else extracted.get("midi_notes", [])
    if not notes:
        return {"ok": False, "error": "Could not detect voiced melody notes from hummed take."}
    guide_raw = od / "mode3_guide_raw.wav"
    g_meta = render_guide_vocal(notes, guide_raw, lyrics=lyrics, spanish_target=spanish_target)
    conv = _run_two_stage_conversion(guide_raw, profile_id, od, "mode3", diffusion_steps=diffusion_steps, client=client)
    return {
        "ok": True,
        "mode": "hum_to_finished_vocal",
        "extracted_notes_count": len(extracted.get("midi_notes", [])),
        "midi_notes": g_meta["aligned_notes"],
        **conv,
    }


def mode_4_lyrics_to_melody(
    lyrics: str,
    out_dir: str | Path,
    *,
    key_root_midi: int = 53,
    scale: str = "minor",
    bpm: float = 128.0,
    spanish_target: str = "latam_neutral",
    language: str = "auto",
) -> Dict[str, Any]:
    """Generate 4 original melody & phrasing alternatives with editable MIDI & rendered guide vocals."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    variants = [
        ("A", "intimate", "Intimate Verse Contour"),
        ("B", "anthem", "Anthemic Rising Hook"),
        ("C", "syncopated", "Syncopated EDM Bounce"),
        ("D", "hypnotic", "Hypnotic Melodic Techno"),
    ]
    options: List[Dict[str, Any]] = []
    for slot, style, label in variants:
        notes = _build_melody_from_lyrics(lyrics, key_root_midi=key_root_midi, scale=scale, bpm=bpm, style=style, language=language)
        wav_path = od / f"mode4_melody_{slot}.wav"
        g_meta = render_guide_vocal(notes, wav_path, lyrics=lyrics, language=language, spanish_target=spanish_target)
        options.append(
            {
                "slot": slot,
                "style": style,
                "label": label,
                "guide_wav": str(wav_path),
                "lufs": g_meta.get("lufs"),
                "duration_sec": g_meta.get("duration_sec"),
                "midi_notes": g_meta.get("aligned_notes", notes),
            }
        )
    return {"ok": True, "mode": "lyrics_to_melody", "lyrics": lyrics, "bpm": bpm, "options": options}


def mode_5_midi_to_voice(
    midi_notes: List[Dict[str, Any]],
    lyrics: str,
    profile_id: str,
    out_dir: str | Path,
    *,
    spanish_target: str = "latam_neutral",
    pronunciation_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    diffusion_steps: int = 30,
    expressive_kwargs: Optional[Dict[str, Any]] = None,
    client: Optional[SeedVCClient] = None,
) -> Dict[str, Any]:
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    guide_raw = od / "mode5_guide_raw.wav"
    g_meta = render_guide_vocal(
        midi_notes,
        guide_raw,
        lyrics=lyrics,
        spanish_target=spanish_target,
        pronunciation_overrides=pronunciation_overrides,
        **(expressive_kwargs or {}),
    )
    conv = _run_two_stage_conversion(guide_raw, profile_id, od, "mode5", diffusion_steps=diffusion_steps, client=client)
    return {"ok": True, "mode": "midi_to_my_voice", "midi_notes": g_meta["aligned_notes"], **conv}


def mode_6_convert_guide_vocal(
    guide_wav: str | Path,
    profile_id: str,
    out_dir: str | Path,
    *,
    user_authorized: bool = False,
    diffusion_steps: int = 30,
    auto_f0_adjust: bool = True,
    semi_tone_shift: float = 0.0,
    client: Optional[SeedVCClient] = None,
) -> Dict[str, Any]:
    if not user_authorized:
        return {
            "ok": False,
            "error": "Explicit authorization required: confirm this guide vocal is your own recording or licensed/permitted.",
        }
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    safe_guide = assert_authorized_audio_path(guide_wav)
    conv = _run_two_stage_conversion(
        safe_guide,
        profile_id,
        od,
        "mode6",
        diffusion_steps=diffusion_steps,
        auto_f0_adjust=auto_f0_adjust,
        semi_tone_shift=semi_tone_shift,
        client=client,
    )
    return {"ok": bool(conv.get("converted_wav")), "mode": "convert_a_guide_vocal", **conv}
