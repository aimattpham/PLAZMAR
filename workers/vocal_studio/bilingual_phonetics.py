"""Deterministic Bilingual (English + Latin American Spanish) Phonetics & Syllable Engine.

Maps lyrics to syllables, stress weights, vowel formant trajectories (F1..F4 + bandwidths),
Spanish pure vowels (A, E, I, O, U), tapped/rolled R modulation, Ñ palatal-nasal,
diphthongs, and selectable Latin American regional targets — with per-syllable user overrides.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# Formant definitions: (F1, F2, F3, F4, B1, B2, B3, B4, voiced, noise_amp, special)
PHONEME_TARGETS: Dict[str, Tuple[float, float, float, float, float, float, float, float, float, float, str]] = {
    # Spanish pure vowels & shared singing vowels
    "a": (730, 1090, 2440, 3300, 80, 110, 150, 220, 1.0, 0.02, "vowel"),
    "e": (530, 1840, 2480, 3400, 70, 115, 160, 230, 1.0, 0.02, "vowel"),
    "i": (270, 2290, 3010, 3700, 60, 120, 175, 240, 1.0, 0.02, "vowel"),
    "o": (570, 840, 2410, 3250, 75, 105, 155, 220, 1.0, 0.02, "vowel"),
    "u": (300, 870, 2240, 3150, 65, 105, 160, 220, 1.0, 0.02, "vowel"),
    # Additional English vowels
    "ae": (660, 1720, 2410, 3350, 80, 125, 170, 230, 1.0, 0.03, "vowel"),
    "ah": (640, 1190, 2390, 3300, 80, 115, 160, 220, 1.0, 0.02, "vowel"),
    "eh": (580, 1780, 2480, 3380, 75, 120, 165, 230, 1.0, 0.02, "vowel"),
    "ih": (390, 1990, 2550, 3450, 70, 120, 165, 235, 1.0, 0.02, "vowel"),
    "uh": (440, 1020, 2240, 3200, 75, 115, 160, 225, 1.0, 0.02, "vowel"),
    # Nasals & liquids
    "m": (260, 920, 2200, 3100, 110, 180, 240, 300, 0.85, 0.02, "nasal"),
    "n": (280, 1650, 2450, 3300, 110, 190, 240, 300, 0.85, 0.02, "nasal"),
    "ny": (275, 2120, 2750, 3450, 100, 180, 230, 300, 0.90, 0.02, "palatal_nasal"),
    "l": (360, 1060, 2650, 3400, 90, 140, 190, 250, 0.92, 0.02, "liquid"),
    "r_tap": (420, 1320, 1800, 3100, 110, 160, 210, 260, 0.80, 0.05, "r_tap"),
    "r_roll": (420, 1320, 1780, 3080, 110, 160, 210, 260, 0.82, 0.08, "r_roll"),
    "y": (290, 2180, 2900, 3550, 75, 130, 180, 240, 0.92, 0.03, "glide"),
    "sh": (350, 2150, 2950, 3850, 180, 280, 350, 420, 0.10, 0.55, "fricative"),
    "s": (420, 4200, 5600, 7000, 260, 420, 550, 600, 0.05, 0.50, "sibilant"),
    "f": (400, 1800, 3400, 5200, 220, 380, 480, 560, 0.08, 0.30, "fricative"),
    "h": (500, 1500, 2500, 3400, 200, 320, 400, 480, 0.18, 0.38, "aspiration"),
    "v": (340, 1300, 2500, 3400, 140, 220, 280, 340, 0.65, 0.18, "voiced_fric"),
    "z": (320, 3800, 5200, 6800, 200, 340, 450, 520, 0.55, 0.34, "voiced_fric"),
    "b": (240, 900, 2150, 3100, 110, 170, 220, 280, 0.60, 0.12, "plosive"),
    "d": (260, 1650, 2500, 3300, 110, 170, 220, 280, 0.60, 0.14, "plosive"),
    "g": (250, 1250, 2300, 3200, 110, 170, 220, 280, 0.60, 0.14, "plosive"),
    "p": (320, 1100, 2300, 3200, 180, 280, 360, 440, 0.02, 0.36, "plosive"),
    "t": (380, 2100, 3400, 4400, 200, 320, 400, 480, 0.02, 0.42, "plosive"),
    "k": (340, 1550, 2650, 3600, 190, 300, 380, 460, 0.02, 0.38, "plosive"),
    "w": (310, 760, 2200, 3150, 80, 120, 170, 230, 0.90, 0.02, "glide"),
}

SPANISH_REGIONAL_TARGETS: Dict[str, Dict[str, Any]] = {
    "latam_neutral": {
        "label": "Neutral Latin American",
        "s_aspiration": 0.0,
        "ll_y_mode": "y",
        "r_roll_depth": 0.72,
        "description": "Balanced pan-Latin American vowel purity, crisp syllable-final /s/, palatal /y/.",
    },
    "mexican": {
        "label": "Mexican Spanish",
        "s_aspiration": 0.0,
        "ll_y_mode": "y",
        "r_roll_depth": 0.78,
        "description": "Clear crisp /s/, firm consonants, expressive vowel purity.",
    },
    "colombian": {
        "label": "Colombian (Andean) Spanish",
        "s_aspiration": 0.02,
        "ll_y_mode": "y",
        "r_roll_depth": 0.70,
        "description": "Even melodic cadence, pure steady vowels, crisp articulation.",
    },
    "caribbean": {
        "label": "Caribbean Spanish",
        "s_aspiration": 0.55,
        "ll_y_mode": "y",
        "r_roll_depth": 0.62,
        "description": "Softened / aspirated coda /s/, warm relaxed rhythmic flow.",
    },
    "rioplatense": {
        "label": "Rioplatense (AR/UY)",
        "s_aspiration": 0.35,
        "ll_y_mode": "sh",
        "r_roll_depth": 0.68,
        "description": "Distinctive sheísmo/zheísmo ('ll'/'y' -> soft 'sh') and aspirated coda /s/.",
    },
}

_VOWELS_ES = set("aeiouáéíóúü")
_ACCENT_MAP = {"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ü": "u"}


def _clean_word(word: str) -> str:
    return re.sub(r"[^a-záéíóúüñA-ZÁÉÍÓÚÜÑ]", "", word.lower())


def _is_spanish_text(text: str) -> bool:
    t = text.lower()
    if any(ch in t for ch in "áéíóúñ¿¡"):
        return True
    es_markers = {"el", "la", "los", "las", "mi", "tu", "en", "de", "que", "y", "con", "por", "hoy", "noche", "cielo", "brilla", "corazon", "cantando", "voy", "luz", "amor", "alma", "siempre"}
    tokens = set(re.findall(r"[a-z]+", t))
    return len(tokens & es_markers) >= 1


def syllabify_word(word: str, language: str = "auto") -> List[Dict[str, Any]]:
    """Split a word into singing syllables with stress flags."""
    w = _clean_word(word)
    if not w:
        return []
    lang = ("es" if _is_spanish_text(w) else "en") if language == "auto" else language
    # Simple vowel-nucleus syllabifier preserving diphthongs and digraphs
    if lang == "es":
        clusters = re.findall(r"[^aeiouáéíóúü]*[aeiouáéíóúü]+(?:[^aeiouáéíóúü](?![aeiouáéíóúü]))?", w)
        if not clusters:
            clusters = [w]
        stress_idx = max(0, len(clusters) - 2) if w.endswith(("a", "e", "i", "o", "u", "n", "s")) else len(clusters) - 1
        for i, syl in enumerate(clusters):
            if any(ch in syl for ch in "áéíóú"):
                stress_idx = i
                break
    else:
        clusters = re.findall(r"[^aeiouy]*[aeiouy]+(?:[^aeiouy](?![aeiouy]))?", w)
        if not clusters:
            clusters = [w]
        stress_idx = 0
        if len(clusters) > 1 and clusters[-1] in ("e", "es", "ed") and len(clusters) == 2:
            clusters = [clusters[0] + clusters[1]]
            stress_idx = 0
    return [
        {"text": syl, "word": w, "language": lang, "stressed": (i == stress_idx), "index_in_word": i}
        for i, syl in enumerate(clusters)
    ]


def text_to_syllables(lyrics: str, language: str = "auto") -> List[Dict[str, Any]]:
    words = [w for w in re.split(r"[\s/,\-\n]+", lyrics.strip()) if _clean_word(w)]
    out: List[Dict[str, Any]] = []
    for wi, w in enumerate(words):
        lang = ("es" if _is_spanish_text(w) else "en") if language == "auto" else language
        for s in syllabify_word(w, language=lang):
            s["word_index"] = wi
            out.append(s)
    return out


def syllable_to_phonemes(
    syllable_text: str,
    *,
    language: str = "es",
    spanish_target: str = "latam_neutral",
    override: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Convert a single syllable to ordered phoneme keys in PHONEME_TARGETS."""
    ov = override or {}
    if ov.get("phonemes"):
        return [p for p in ov["phonemes"] if p in PHONEME_TARGETS]

    s = syllable_text.lower().strip()
    reg = SPANISH_REGIONAL_TARGETS.get(spanish_target, SPANISH_REGIONAL_TARGETS["latam_neutral"])
    if not s:
        return ["a"]

    # Common English singing pronunciation overrides for clean vowel clarity
    en_map = {
        "ri": ["r_tap", "a", "i"],
        "sing": ["s", "ih", "n"],
        "through": ["t", "r_tap", "u"],
        "the": ["d", "uh"],
        "night": ["n", "a", "i", "t"],
        "we": ["w", "i"],
        "find": ["f", "a", "i", "n", "d"],
        "light": ["l", "a", "i", "t"],
        "in": ["ih", "n"],
        "to": ["t", "u"],
        "rise": ["r_tap", "a", "i", "z"],
        "to": ["t", "u"],
        "my": ["m", "a", "i"],
        "heart": ["h", "ah", "r_tap", "t"],
        "sky": ["s", "k", "a", "i"],
    }
    if language == "en" and s in en_map:
        return en_map[s]

    force_roll_r = bool(ov.get("roll_r", False))
    force_vowel = ov.get("pure_vowel")

    phonemes: List[str] = []
    i = 0
    while i < len(s):
        ch = s[i]
        nxt = s[i + 1] if i + 1 < len(s) else ""
        if ch == "r" and nxt == "r":
            phonemes.append("r_roll")
            i += 2
            continue
        if ch == "l" and nxt == "l":
            phonemes.append(reg["ll_y_mode"] if language == "es" else "l")
            i += 2
            continue
        if ch == "c" and nxt == "h":
            phonemes.extend(["t", "sh"])
            i += 2
            continue
        if ch == "s" and nxt == "h":
            phonemes.append("sh")
            i += 2
            continue
        if ch == "q" and nxt == "u":
            phonemes.append("k")
            i += 2
            continue
        if ch == "ñ":
            phonemes.append("ny")
        elif ch == "r":
            if force_roll_r or (language == "es" and i == 0):
                phonemes.append("r_roll")
            else:
                phonemes.append("r_tap")
        elif ch == "y":
            phonemes.append(reg["ll_y_mode"] if (language == "es" and i == 0) else ("i" if i == len(s) - 1 else "y"))
        elif ch == "z":
            phonemes.append("s" if language == "es" else "z")
        elif ch == "j":
            phonemes.append("h" if language == "es" else "y")
        elif ch == "s":
            is_coda = (i == len(s) - 1) and language == "es"
            phonemes.append("h" if (is_coda and reg["s_aspiration"] >= 0.45) else "s")
        elif ch == "c":
            phonemes.append("s" if nxt in "eiéí" else "k")
        elif ch in "aeiouáéíóúü":
            base = _ACCENT_MAP.get(ch, ch)
            if force_vowel and force_vowel in ("a", "e", "i", "o", "u"):
                phonemes.append(force_vowel)
            else:
                phonemes.append(base)
        elif ch in PHONEME_TARGETS:
            phonemes.append(ch)
        elif ch == "x":
            phonemes.extend(["k", "s"])
        elif ch == "g":
            phonemes.append("h" if (language == "es" and nxt in "eiéí") else "g")
        i += 1

    # Ensure at least one sustained vowel nucleus
    if not any(PHONEME_TARGETS[p][10] == "vowel" for p in phonemes if p in PHONEME_TARGETS):
        phonemes.append(force_vowel if force_vowel in ("a", "e", "i", "o", "u") else "a")
    return phonemes
