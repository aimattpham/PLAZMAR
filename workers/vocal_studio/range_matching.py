"""Automatic Vocal Range Discovery (Section 9) & Intelligent Guide Voice Matching (Section 10).

- Distinguishes Recorded Comfortable, Estimated Usable, and Experimental Generated ranges.
- Never diagnoses vocal anatomy or certifies medical/technique safety.
- Never transposes Matt's song silently — offers 5 transparent, auditionable options.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import librosa
import numpy as np

from vocal_studio.audio_utils import load_mono


def _hz_to_midi(hz: float) -> float:
    return float(69.0 + 12.0 * math.log2(max(hz, 20.0) / 440.0))


def _midi_name(m: int) -> str:
    return str(librosa.midi_to_note(int(m)))


def discover_vocal_range(
    singing_wavs: List[str | Path],
    speaking_wavs: Optional[List[str | Path]] = None,
) -> Dict[str, Any]:
    """Measure comfortable singing & speaking pitch profile and return interactive keyboard map."""
    all_midis: List[np.ndarray] = []
    jitters: List[float] = []
    for p in singing_wavs:
        y, sr = load_mono(p, target_sr=22050)
        if y.size < 2048:
            continue
        f0, vf, _ = librosa.pyin(y, fmin=65.0, fmax=1050.0, sr=sr, hop_length=256)
        valid = f0[vf & np.isfinite(f0)]
        if valid.size >= 5:
            mv = 69.0 + 12.0 * np.log2(valid / 440.0)
            all_midis.append(mv)
            # Frame-to-frame transition jitter in cents
            diffs = np.abs(np.diff(mv)) * 100.0
            jitters.append(float(np.median(diffs)))

    speaking_hz = 135.0
    if speaking_wavs:
        sp_vals = []
        for p in speaking_wavs:
            y, sr = load_mono(p, target_sr=22050)
            f0, vf, _ = librosa.pyin(y, fmin=65.0, fmax=420.0, sr=sr, hop_length=256)
            v = f0[vf & np.isfinite(f0)]
            if v.size:
                sp_vals.append(v)
        if sp_vals:
            speaking_hz = float(np.median(np.concatenate(sp_vals)))

    if all_midis:
        cat = np.concatenate(all_midis)
        low_c = int(round(float(np.percentile(cat, 5))))
        high_c = int(round(float(np.percentile(cat, 95))))
        if not speaking_wavs:
            speaking_hz = float(440.0 * (2.0 ** ((float(np.median(cat)) - 69.0) / 12.0)))
    else:
        low_c, high_c = 46, 64

    low_c = max(36, min(72, low_c))
    high_c = max(low_c + 6, min(80, high_c))
    sp_midi = int(round(_hz_to_midi(speaking_hz)))
    chest_lo = low_c
    chest_hi = min(high_c, sp_midi + 8)
    head_lo = max(chest_hi - 2, low_c + 4)
    head_hi = min(84, high_c + 4)
    falsetto_lo = head_hi - 2
    falsetto_hi = min(84, head_hi + 6)

    est_lo = max(36, low_c - 2)
    est_hi = min(84, high_c + 3)
    exp_lo = max(36, est_lo - 3)
    exp_hi = min(84, est_hi + 5)

    keyboard_map = []
    for m in range(36, 85):
        if low_c <= m <= high_c:
            zone = "recorded_comfortable"
        elif est_lo <= m <= est_hi:
            zone = "estimated_usable"
        elif exp_lo <= m <= exp_hi:
            zone = "experimental_generated"
        else:
            zone = "out_of_range"
        keyboard_map.append({"midi": m, "note": _midi_name(m), "zone": zone})

    median_jitter = float(np.median(jitters)) if jitters else 0.0
    return {
        "ok": True,
        "speaking_pitch_hz": round(speaking_hz, 2),
        "speaking_pitch_note": _midi_name(sp_midi),
        "recorded_comfortable_low_midi": low_c,
        "recorded_comfortable_high_midi": high_c,
        "recorded_comfortable_range": f"{_midi_name(low_c)}–{_midi_name(high_c)}",
        "estimated_usable_range": f"{_midi_name(est_lo)}–{_midi_name(est_hi)}",
        "experimental_generated_range": f"{_midi_name(exp_lo)}–{_midi_name(exp_hi)}",
        "registers": {
            "chest": {"low_midi": chest_lo, "high_midi": chest_hi, "label": f"{_midi_name(chest_lo)}–{_midi_name(chest_hi)}"},
            "mixed_head_estimate": {"low_midi": head_lo, "high_midi": head_hi, "label": f"{_midi_name(head_lo)}–{_midi_name(head_hi)}"},
            "falsetto_estimate": {"low_midi": falsetto_lo, "high_midi": falsetto_hi, "label": f"{_midi_name(falsetto_lo)}–{_midi_name(falsetto_hi)}"},
        },
        "sustained_stability_cents_jitter": round(median_jitter, 2),
        "transition_consistency": "steady" if median_jitter < 35.0 else "moderate" if median_jitter < 70.0 else "variable",
        "keyboard_map": keyboard_map,
        "disclaimer": (
            "Acoustic range estimates for music production and guide-voice matching only — "
            "not a medical diagnosis or certification of safe vocal technique."
        ),
    }


def evaluate_guide_compatibility(
    range_profile: Dict[str, Any],
    *,
    guide_wav: Optional[str | Path] = None,
    midi_notes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compare a guide performance's F0 & sustained highs against Matt's comfortable range."""
    pitches: List[float] = []
    sustained_high_count = 0
    low_c = int(range_profile.get("recorded_comfortable_low_midi", 46))
    high_c = int(range_profile.get("recorded_comfortable_high_midi", 65))
    formant_centroid_hz = 0.0

    if midi_notes:
        for n in midi_notes:
            p = float(n["pitch"])
            pitches.append(p)
            if p > high_c and (float(n.get("end_sec", 0)) - float(n.get("start_sec", 0))) >= 0.38:
                sustained_high_count += 1
    if guide_wav:
        y, sr = load_mono(guide_wav, target_sr=22050)
        if y.size > 2048:
            f0, vf, _ = librosa.pyin(y, fmin=70.0, fmax=1050.0, sr=sr, hop_length=256)
            valid = f0[vf & np.isfinite(f0)]
            if valid.size and not pitches:
                pitches = [69.0 + 12.0 * math.log2(float(hz) / 440.0) for hz in valid]
            spec = librosa.feature.spectral_centroid(y=y, sr=sr)
            formant_centroid_hz = float(np.median(spec))

    if not pitches:
        return {"ok": False, "error": "No melodic pitches found in guide."}

    arr = np.array(pitches, dtype=np.float32)
    med_m = float(np.median(arr))
    min_m = float(np.min(arr))
    max_m = float(np.max(arr))
    span = max_m - min_m
    over_high = max(0.0, max_m - high_c)
    under_low = max(0.0, low_c - min_m)

    if over_high > 1.5 or under_low > 2.5 or sustained_high_count >= 2:
        compat = "mismatch"
    elif over_high > 0.0 or under_low > 0.0:
        compat = "stretched"
    else:
        compat = "ideal"

    suggested_shift = 0
    if over_high > 0:
        suggested_shift = -int(math.ceil(over_high))
    elif under_low > 0:
        suggested_shift = int(math.ceil(under_low))

    options = [
        {
            "id": "compatible_guide_voice",
            "title": "1. Keep original melody & switch guide register",
            "action": "switch_guide_register",
            "preserves_key": True,
            "tradeoff": "Preserves exact song key and melody; guide shifts into warmer chest/mixed resonance.",
        },
        {
            "id": "different_register",
            "title": "2. Regenerate guide in closer octave/register",
            "action": "regenerate_guide_octave",
            "preserves_key": True,
            "octave_shift": -1 if over_high >= 7 else 0,
            "tradeoff": "Same musical key, lower singing strain and fewer formant artifacts.",
        },
        {
            "id": "transpose_melody",
            "title": f"3. Transpose melody by {suggested_shift:+d} semitone(s) (requires approval)",
            "action": "transpose_melody",
            "suggested_semitones": suggested_shift,
            "preserves_key": False,
            "tradeoff": "Changes song key to center squarely inside your comfortable range.",
        },
        {
            "id": "adjust_high_notes",
            "title": "4. Adjust only outlier individual high notes",
            "action": "clamp_outlier_notes",
            "max_midi": high_c,
            "preserves_key": True,
            "tradeoff": "Keeps verse/chorus key intact; lowers only peaks exceeding your comfortable ceiling.",
        },
        {
            "id": "experimental_extended",
            "title": "5. Experimental extended-range conversion (Anti-Chipmunk)",
            "action": "extended_range_seed_vc",
            "preserves_key": True,
            "tradeoff": "Keeps original high notes with formant preservation + 40-step Seed-VC; audition carefully for thinness.",
        },
    ]

    return {
        "ok": True,
        "compatibility": compat,
        "auto_transposed": False,  # NEVER transpose silently!
        "median_f0_hz": round(440.0 * (2.0 ** ((med_m - 69.0) / 12.0)), 2),
        "median_note": _midi_name(int(round(med_m))),
        "lowest_note": _midi_name(int(round(min_m))),
        "highest_note": _midi_name(int(round(max_m))),
        "melody_span_semitones": round(span, 1),
        "sustained_high_notes_above_ceiling": sustained_high_count,
        "semitones_above_comfortable": round(over_high, 1),
        "semitones_below_comfortable": round(under_low, 1),
        "suggested_shift_semitones": suggested_shift,
        "spectral_formant_centroid_hz": round(formant_centroid_hz, 1),
        "options": options,
    }
