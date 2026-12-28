"""Guided Personal Voice Recording Studio & Bilingual Curriculum (Sections 7 & 8).

Provides 3 programs (Quick Start 10–30s, Standard 10–20m, Advanced 30–60m+),
original bilingual English + Latin American Spanish exercises across Sections A–I,
guide tone generator, pause/resume session persistence, dry vs processed separation,
and real Coverage & Gap Reports that never pressure out-of-range singing.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from vocal_studio import CURRICULUM_DIR
from vocal_studio.audio_utils import DEFAULT_VOCAL_SR, analyze_recording_quality, save_wav
from vocal_studio.bilingual_phonetics import SPANISH_REGIONAL_TARGETS

PROGRAMS: Dict[str, Dict[str, Any]] = {
    "quick_start": {
        "id": "quick_start",
        "label": "Quick Start (10–30s)",
        "description": "Fast zero-shot voice profile capture. Focus on clarity and relaxed delivery.",
        "target_minutes": 0.5,
    },
    "standard": {
        "id": "standard",
        "label": "Standard Voice Model (10–20 min)",
        "description": "Balanced bilingual speaking, sustained vowels, chest/mixed registers, and expression.",
        "target_minutes": 15.0,
    },
    "advanced": {
        "id": "advanced",
        "label": "Advanced Voice Model (30–60+ min)",
        "description": "Full Sections A–I coverage expanded dynamically based on measured phonetic and pitch gaps.",
        "target_minutes": 40.0,
    },
}

EXERCISES: List[Dict[str, Any]] = [
    # Section A: Natural Speaking
    {"id": "A1", "section": "A", "title": "Relaxed English Speech", "lang": "en", "register": "speaking", "target_midi": 50, "programs": ["quick_start", "standard", "advanced"], "instruction": "Speak naturally at a relaxed volume, 10–15 seconds, no hype.", "prompt_text": "Tonight we build something honest from the ground up. Keep the room quiet and breathe between lines."},
    {"id": "A2", "section": "A", "title": "Relaxed Spanish Speech", "lang": "es", "register": "speaking", "target_midi": 50, "programs": ["quick_start", "standard", "advanced"], "instruction": "Habla relajado y natural en tu acento habitual.", "prompt_text": "Esta noche cantamos con calma, escuchando cada palabra y dejando respirar la música."},
    {"id": "A3", "section": "A", "title": "Soft Conversational Speech", "lang": "en", "register": "speaking", "target_midi": 48, "programs": ["standard", "advanced"], "instruction": "Close, warm, late-night conversation energy.", "prompt_text": "Stay close when the lights go low. We can take our time with every sound."},
    {"id": "A4", "section": "A", "title": "Projected Speech", "lang": "es", "register": "speaking", "target_midi": 54, "programs": ["standard", "advanced"], "instruction": "Speak across a small room without shouting or straining.", "prompt_text": "¡Listos para el cambio! Sube la energía cuando entra el bajo."},
    # Section B: Sustained Vowels (EN + 5 Spanish pure vowels A E I O U)
    {"id": "B1", "section": "B", "title": "Spanish Pure Vowel A", "lang": "es", "register": "chest", "target_midi": 53, "vowel": "A", "programs": ["quick_start", "standard", "advanced"], "instruction": "Hold a steady, relaxed 'AH' for 4 seconds at the guide pitch.", "prompt_text": "Aaaaaaa (open, relaxed jaw)"},
    {"id": "B2", "section": "B", "title": "Spanish Pure Vowel E", "lang": "es", "register": "chest", "target_midi": 55, "vowel": "E", "programs": ["standard", "advanced"], "instruction": "Hold a pure, un-glided Spanish 'EH' for 4 seconds.", "prompt_text": "Eeeeeee (steady pure vowel)"},
    {"id": "B3", "section": "B", "title": "Spanish Pure Vowel I", "lang": "es", "register": "chest", "target_midi": 57, "vowel": "I", "programs": ["standard", "advanced"], "instruction": "Hold a bright, forward 'EE' gently without tension.", "prompt_text": "Iiiiiii (relaxed tongue)"},
    {"id": "B4", "section": "B", "title": "Spanish Pure Vowel O", "lang": "es", "register": "chest", "target_midi": 53, "vowel": "O", "programs": ["standard", "advanced"], "instruction": "Hold a rounded, pure Spanish 'OH' for 4 seconds.", "prompt_text": "Ooooooo (no 'ow' glide)"},
    {"id": "B5", "section": "B", "title": "Spanish Pure Vowel U", "lang": "es", "register": "chest", "target_midi": 52, "vowel": "U", "programs": ["standard", "advanced"], "instruction": "Hold a soft, warm 'OO' for 4 seconds.", "prompt_text": "Uuuuuuu (gentle breath)"},
    {"id": "B6", "section": "B", "title": "English Vowel Variety", "lang": "en", "register": "chest", "target_midi": 55, "vowel": "AE_UH_IH", "programs": ["standard", "advanced"], "instruction": "Sing each vowel smoothly for 2 seconds.", "prompt_text": "cat (æ) · sky (aɪ) · stay (eɪ) · home (oʊ) · glow (oʊ)"},
    # Section C: Chest Voice
    {"id": "C1", "section": "C", "title": "Low Chest Anchor", "lang": "en", "register": "chest", "target_midi": 48, "programs": ["standard", "advanced"], "instruction": "Comfortable lower note, warm resonant chest.", "prompt_text": "Hold low, feel the ground beneath the kick."},
    {"id": "C2", "section": "C", "title": "Mid Chest Swell", "lang": "es", "register": "chest", "target_midi": 55, "programs": ["standard", "advanced"], "instruction": "Start soft, grow gently, then fade back down.", "prompt_text": "Desde la sombra hacia la luz."},
    # Section D: Mixed & Head Voice (auto-transposable, comfort-first)
    {"id": "D1", "section": "D", "title": "Comfortable Mixed Bridge", "lang": "en", "register": "mixed", "target_midi": 60, "transposable": True, "programs": ["standard", "advanced"], "instruction": "Auto-transposed to your comfortable range. Never force or strain.", "prompt_text": "Rising light across the skyline."},
    {"id": "D2", "section": "D", "title": "Gentle Head Voice Glide", "lang": "es", "register": "head", "target_midi": 64, "transposable": True, "programs": ["advanced"], "instruction": "Easy light head resonance. Skip freely if uncomfortable.", "prompt_text": "Vuela alto sin peso hoy."},
    # Section E: Falsetto
    {"id": "E1", "section": "E", "title": "Soft Falsetto Vowel", "lang": "en", "register": "falsetto", "target_midi": 67, "transposable": True, "programs": ["standard", "advanced"], "instruction": "Light airy falsetto 'ooh' and 'ahh' with zero pushing.", "prompt_text": "Ooh — aah (gentle breathy glide)"},
    {"id": "E2", "section": "E", "title": "Falsetto Short Phrase", "lang": "es", "register": "falsetto", "target_midi": 65, "transposable": True, "programs": ["advanced"], "instruction": "Soft melodic float.", "prompt_text": "Siento el aire respirar."},
    # Section F: 9 Expressions
    *[{"id": f"F{i+1}", "section": "F", "title": f"Expression: {expr}", "lang": "en" if i % 2 == 0 else "es", "register": "chest", "expression": expr.lower(), "target_midi": 55, "programs": (["standard", "advanced"] if i < 4 else ["advanced"]), "instruction": f"Sing with {expr.lower()} intention at a comfortable pitch.", "prompt_text": txt}
      for i, (expr, txt) in enumerate([
          ("Intimate", "Right beside you when the beat fades out."),
          ("Romantic", "Quédate conmigo bajo el cielo azul."),
          ("Euphoric", "Hands up high we made it through the dark!"),
          ("Melancholic", "Se apaga el eco de tu voz aquí."),
          ("Energetic", "Move fast now let the rhythm take control."),
          ("Powerful", "Fuego en el pecho cuando rompe el drop."),
          ("Soft", "Quiet hearts still hear the melody."),
          ("Airy", "Brisa suave sobre el mar de sal."),
          ("Restrained", "Hold it back before the final turn."),
      ])],
    # Section G: English Pronunciation
    {"id": "G1", "section": "G", "title": "English Consonants & Clusters", "lang": "en", "register": "chest", "target_midi": 55, "programs": ["standard", "advanced"], "instruction": "Articulate crisp t, k, s, sh, th, ch transitions cleanly.", "prompt_text": "Silver sparks shatter straight through the velvet sky."},
    {"id": "G2", "section": "G", "title": "English Singing Articulation", "lang": "en", "register": "chest", "target_midi": 57, "programs": ["advanced"], "instruction": "Keep vowels long and consonants quick on the beat.", "prompt_text": "Chasing electric shadows back into the dawn."},
    # Section H: Spanish Pronunciation (pure vowels, R/RR, Ñ, diphthongs)
    {"id": "H1", "section": "H", "title": "Tapped & Rolled R + Ñ", "lang": "es", "register": "chest", "phoneme_focus": ["r_tap", "r_roll", "ny"], "target_midi": 55, "programs": ["standard", "advanced"], "instruction": "Clear contrast between single tapped 'r', rolled 'rr', and 'ñ'.", "prompt_text": "Corre pero sueña mañana en la tierra del ritmo."},
    {"id": "H2", "section": "H", "title": "Diphthongs & Pure Vowels", "lang": "es", "register": "chest", "phoneme_focus": ["diphthongs"], "target_midi": 57, "programs": ["standard", "advanced"], "instruction": "Smooth vowel glides without English 'uh' coloring.", "prompt_text": "Cielo abierto, fuego nuevo, siempre quiero oír tu voz."},
    {"id": "H3", "section": "H", "title": "Connected Speech & Stress", "lang": "es", "register": "chest", "phoneme_focus": ["stress", "connected"], "target_midi": 54, "programs": ["advanced"], "instruction": "Link words musically while honoring natural syllable stress.", "prompt_text": "Cuando llega la madrugada el corazón late fuerte otra vez."},
    # Section I: Singing Transitions
    {"id": "I1", "section": "I", "title": "Legato & Smooth Slide", "lang": "en", "register": "chest", "transition": "legato", "target_midi": 55, "programs": ["standard", "advanced"], "instruction": "Connect notes smoothly without breaking airflow.", "prompt_text": "Glide from F3 up to C4 and back down."},
    {"id": "I2", "section": "I", "title": "Staccato & Crisp Attacks", "lang": "es", "register": "chest", "transition": "staccato", "target_midi": 55, "programs": ["advanced"], "instruction": "Short clean pulses with soft and strong attacks.", "prompt_text": "Pa — pa — pa — ta — ka — la."},
    {"id": "I3", "section": "I", "title": "Straight vs Gentle Vibrato", "lang": "en", "register": "chest", "transition": "vibrato", "target_midi": 57, "programs": ["advanced"], "instruction": "Hold 2 seconds straight, then let gentle vibrato bloom.", "prompt_text": "Aaaaaaa (straight -> warm vibrato)"},
    {"id": "I4", "section": "I", "title": "Controlled Phrase Endings", "lang": "es", "register": "chest", "transition": "ending", "target_midi": 53, "programs": ["advanced"], "instruction": "Taper cleanly into silence with zero breath slam.", "prompt_text": "Silencio antes del despertar."},
]


def generate_guide_tone_wav(midi_note: int, output_wav: str | Path, duration_sec: float = 1.6, sr: int = DEFAULT_VOCAL_SR) -> Path:
    freq = 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    tone = 0.20 * (0.72 * np.sin(2 * np.pi * freq * t) + 0.20 * np.sin(4 * np.pi * freq * t) + 0.08 * np.sin(6 * np.pi * freq * t))
    env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, (duration_sec - t) / 0.16)
    return save_wav(output_wav, (tone * env).astype(np.float32), sr)


def _session_path(session_id: str) -> Path:
    return CURRICULUM_DIR / session_id / "session.json"


def create_recording_session(
    session_id: str,
    *,
    program_id: str = "standard",
    spanish_target: str = "latam_neutral",
    comfortable_midi_range: Optional[List[int]] = None,
) -> Dict[str, Any]:
    sdir = CURRICULUM_DIR / session_id
    (sdir / "dry_takes").mkdir(parents=True, exist_ok=True)
    (sdir / "processed_assets").mkdir(parents=True, exist_ok=True)
    lo, hi = (comfortable_midi_range[0], comfortable_midi_range[1]) if (comfortable_midi_range and len(comfortable_midi_range) == 2) else (46, 65)

    items = []
    for ex in EXERCISES:
        if program_id in ex.get("programs", []):
            ex_c = dict(ex)
            tgt = int(ex_c["target_midi"])
            if ex_c.get("transposable") and (tgt > hi or tgt < lo):
                ex_c["original_target_midi"] = tgt
                ex_c["target_midi"] = max(lo, min(hi, tgt))
                ex_c["auto_transposed_for_comfort"] = True
            ex_c["status"] = "pending"
            ex_c["take_wav"] = None
            ex_c["quality"] = None
            items.append(ex_c)

    state = {
        "session_id": session_id,
        "program_id": program_id,
        "program": PROGRAMS.get(program_id, PROGRAMS["standard"]),
        "spanish_target": spanish_target,
        "spanish_target_info": SPANISH_REGIONAL_TARGETS.get(spanish_target, SPANISH_REGIONAL_TARGETS["latam_neutral"]),
        "comfortable_midi_range": [lo, hi],
        "paused": False,
        "current_index": 0,
        "created_at": time.time(),
        "items": items,
    }
    _session_path(session_id).write_text(json.dumps(state, indent=2), encoding="utf-8")
    return {"ok": True, "session": state}


def record_exercise_action(
    session_id: str,
    exercise_id: str,
    action: str,  # accept | retake | skip | pause | resume
    take_wav: Optional[str | Path] = None,
) -> Dict[str, Any]:
    sp = _session_path(session_id)
    if not sp.exists():
        return {"ok": False, "error": f"Recording session '{session_id}' not found"}
    state = json.loads(sp.read_text(encoding="utf-8"))
    if action == "pause":
        state["paused"] = True
    elif action == "resume":
        state["paused"] = False
    else:
        for i, item in enumerate(state["items"]):
            if item["id"] == exercise_id:
                if action == "accept" and take_wav:
                    dst = CURRICULUM_DIR / session_id / "dry_takes" / f"{exercise_id}_dry.wav"
                    shutil.copy2(take_wav, dst)
                    item["take_wav"] = str(dst)
                    item["quality"] = analyze_recording_quality(dst)
                    item["status"] = "accepted"
                    state["current_index"] = min(len(state["items"]) - 1, i + 1)
                elif action == "retake":
                    item["status"] = "retake_requested"
                    state["current_index"] = i
                elif action == "skip":
                    item["status"] = "skipped"
                    state["current_index"] = min(len(state["items"]) - 1, i + 1)
                break
    sp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return {"ok": True, "session": state, "coverage": compute_coverage_report(state)}


def compute_coverage_report(state: Dict[str, Any]) -> Dict[str, Any]:
    """Identify missing pitches, registers, vowels, expressions, and Spanish pronunciation gaps."""
    accepted = [x for x in state.get("items", []) if x.get("status") == "accepted"]
    total = len(state.get("items", []))
    acc_sections = {x["section"] for x in accepted}
    missing_sections = [s for s in "ABCDEFGHI" if s not in acc_sections]
    acc_vowels = {x["vowel"] for x in accepted if x.get("vowel")}
    missing_es_vowels = [v for v in ("A", "E", "I", "O", "U") if v not in acc_vowels]
    acc_regs = {x.get("register") for x in accepted if x.get("register")}
    missing_regs = [r for r in ("speaking", "chest", "mixed", "head", "falsetto") if r not in acc_regs]
    acc_ph = set()
    for x in accepted:
        for pf in x.get("phoneme_focus", []):
            acc_ph.add(pf)
    missing_es_ph = [p for p in ("r_tap", "r_roll", "ny", "diphthongs") if p not in acc_ph]
    lo, hi = state.get("comfortable_midi_range", [46, 65])
    recommended = [
        {"id": x["id"], "title": x["title"], "section": x["section"], "target_midi": max(lo, min(hi, int(x["target_midi"])))}
        for x in state.get("items", [])
        if x.get("status") != "accepted"
    ][:6]

    return {
        "accepted_count": len(accepted),
        "total_items": total,
        "completion_pct": round(100.0 * len(accepted) / max(1, total), 1),
        "missing_sections": missing_sections,
        "missing_spanish_vowels": missing_es_vowels,
        "missing_registers": missing_regs,
        "missing_spanish_phonemes": missing_es_ph,
        "recommended_next_exercises": recommended,
        "comfort_note": f"All recommendations remain transposed inside comfortable MIDI {lo}–{hi} (never forcing out-of-range notes).",
    }
