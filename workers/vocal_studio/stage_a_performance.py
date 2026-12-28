"""Stage A — Expressive Performance & Guide Vocal Generator.

Synthesizes pitch-accurate, vowel-articulated bilingual (English + Latin American Spanish)
singing guides using a Rosenberg-style glottal source + 4-formant resonator bank + vibrato,
portamento, breathiness, rolled/tapped R, Ñ palatal-nasal, and unvoiced consonants.

Whisper-Small + RMVPE inside Stage B (Seed-VC 200M F0 44.1 kHz) consume these real formant
and F0 cues to transfer Matt's vocal identity cleanly onto any editable MIDI + lyric phrase.

Also exposes HONEST local availability probes for DiffSinger & ACE-Step 1.5 (never faked).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import signal

from vocal_studio.audio_utils import DEFAULT_VOCAL_SR, match_loudness, save_wav
from vocal_studio.bilingual_phonetics import (
    PHONEME_TARGETS,
    SPANISH_REGIONAL_TARGETS,
    syllable_to_phonemes,
    text_to_syllables,
)

DIFFSINGER_DIR = Path("/Users/mattpham/Audio-AI-Suite/01_Vocal_Processing/DiffSinger")
ACESTEP_HF_SNAP = Path.home() / ".cache" / "huggingface" / "hub" / "models--ACE-Step--Ace-Step1.5" / "snapshots"


def midi_to_hz(midi_note: float) -> float:
    return float(440.0 * (2.0 ** ((midi_note - 69.0) / 12.0)))


def probe_stage_a_engines() -> Dict[str, Any]:
    """Report honest readiness of every Stage A performance engine."""
    ds_ckpts = [
        p for p in (DIFFSINGER_DIR / "checkpoints").glob("**/*") if p.is_file() and p.name != ".gitkeep"
    ] if (DIFFSINGER_DIR / "checkpoints").exists() else []
    ace_snaps = [p for p in ACESTEP_HF_SNAP.glob("*/*") if p.is_file()] if ACESTEP_HF_SNAP.exists() else []
    return {
        "aether_articulatory_guide": {
            "status": "READY",
            "type": "OFFLINE-DSP",
            "sample_rate": DEFAULT_VOCAL_SR,
            "languages": ["en", "es-latam"],
            "note": "Always-available bilingual formant+glottal expressive MIDI/lyric guide singer feeding Seed-VC Stage B.",
        },
        "diffsinger": {
            "status": "READY" if ds_ckpts else "BLOCKED_MISSING_VOICEBANK",
            "type": "LOCAL-ML",
            "repo_exists": DIFFSINGER_DIR.exists(),
            "checkpoint_count": len(ds_ckpts),
            "note": (
                "DiffSinger repository exists on disk, but checkpoints/ contains no singing voicebank or vocoder weights."
                if not ds_ckpts
                else f"Found {len(ds_ckpts)} checkpoint file(s)."
            ),
        },
        "ace_step_1_5": {
            "status": "READY" if ace_snaps else "BLOCKED_MISSING_WEIGHTS",
            "type": "LOCAL-ML",
            "snapshot_file_count": len(ace_snaps),
            "note": (
                "ACE-Step 1.5 Hugging Face snapshot directory is empty offline."
                if not ace_snaps
                else f"Found {len(ace_snaps)} snapshot file(s)."
            ),
        },
    }


def align_lyrics_to_midi(
    midi_notes: List[Dict[str, Any]],
    lyrics: str,
    *,
    language: str = "auto",
    spanish_target: str = "latam_neutral",
    pronunciation_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Attach syllables and phoneme plans to MIDI notes."""
    syls = text_to_syllables(lyrics, language=language) if lyrics.strip() else []
    overrides = pronunciation_overrides or {}
    aligned: List[Dict[str, Any]] = []
    for idx, note in enumerate(midi_notes):
        n_copy = dict(note)
        explicit_lyric = str(n_copy.get("lyric", "")).strip()
        if explicit_lyric:
            s_lang = n_copy.get("language") or ("es" if language == "es" else "en" if language == "en" else "auto")
            if s_lang == "auto":
                s_lang = "es" if any(c in explicit_lyric.lower() for c in "áéíóúñ") else "en"
            syl_text = explicit_lyric
            stressed = bool(n_copy.get("stressed", idx % 2 == 0))
        elif syls:
            s_obj = syls[idx % len(syls)]
            syl_text = s_obj["text"]
            s_lang = s_obj["language"]
            stressed = s_obj["stressed"]
        else:
            syl_text = "la"
            s_lang = "es"
            stressed = (idx % 2 == 0)

        syl_id = str(n_copy.get("syllable_id") or f"syl_{idx:03d}")
        ov = overrides.get(syl_id) or overrides.get(syl_text.lower()) or n_copy.get("pronunciation_override") or {}
        ph = syllable_to_phonemes(syl_text, language=s_lang, spanish_target=spanish_target, override=ov)
        n_copy.update(
            {
                "syllable_id": syl_id,
                "lyric": syl_text,
                "language": s_lang,
                "stressed": stressed,
                "phonemes": ph,
                "pronunciation_override": ov,
            }
        )
        aligned.append(n_copy)
    return aligned


def render_guide_vocal(
    midi_notes: List[Dict[str, Any]],
    output_wav: str | Path,
    *,
    lyrics: str = "",
    language: str = "auto",
    spanish_target: str = "latam_neutral",
    pronunciation_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    sr: int = DEFAULT_VOCAL_SR,
    # Expressive singing parameters (driven by Emotional Controls!)
    vibrato_depth_cents: float = 18.0,
    vibrato_rate_hz: float = 5.4,
    vibrato_delay_ms: float = 140.0,
    breathiness: float = 0.08,
    power: float = 0.60,
    intimacy: float = 0.35,
    airiness: float = 0.20,
    consonant_clarity: float = 0.65,
    legato_glide_ms: float = 48.0,
    register_mode: str = "chest",  # chest | mixed | head | falsetto
    formant_scale: float = 1.0,
    breath_insert: bool = True,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Render an expressive bilingual articulatory singing guide WAV from MIDI + lyrics."""
    if not midi_notes:
        return {"ok": False, "error": "midi_notes cannot be empty"}

    rng = np.random.default_rng(seed)
    aligned = align_lyrics_to_midi(
        midi_notes,
        lyrics,
        language=language,
        spanish_target=spanish_target,
        pronunciation_overrides=pronunciation_overrides,
    )
    total_end_sec = max(float(n["end_sec"]) for n in aligned) + 0.18
    total_samples = max(sr // 2, int(total_end_sec * sr))
    f0_track = np.zeros(total_samples, dtype=np.float32)
    amp_env = np.zeros(total_samples, dtype=np.float32)
    voiced_env = np.zeros(total_samples, dtype=np.float32)
    noise_env = np.zeros(total_samples, dtype=np.float32)

    # Per-sample target formants (linearly smoothed across transitions)
    f_arr = np.zeros((4, total_samples), dtype=np.float32)
    b_arr = np.zeros((4, total_samples), dtype=np.float32)
    # Default neutral schwa so gaps aren't zero frequency
    for fi, fv in enumerate((500.0, 1500.0, 2500.0, 3400.0)):
        f_arr[fi, :] = fv * formant_scale
        b_arr[fi, :] = (95.0, 130.0, 180.0, 240.0)[fi]

    reg_cfg = SPANISH_REGIONAL_TARGETS.get(spanish_target, SPANISH_REGIONAL_TARGETS["latam_neutral"])
    r_trill_depth = float(reg_cfg.get("r_roll_depth", 0.72))

    # Spectral richness controlled by register + intimacy + power
    open_q = 0.62 if register_mode == "falsetto" else 0.50 if register_mode == "head" else 0.42
    open_q = float(np.clip(open_q + 0.14 * intimacy - 0.12 * power + 0.10 * airiness, 0.28, 0.72))
    breath_gain = float(np.clip(breathiness + 0.22 * airiness + 0.10 * intimacy + (0.14 if register_mode == "falsetto" else 0.0), 0.01, 0.55))

    prev_end_f0 = midi_to_hz(float(aligned[0]["pitch"]))
    prev_end_s = 0
    trill_mod = np.ones(total_samples, dtype=np.float32)

    for idx, note in enumerate(aligned):
        s0 = max(0, int(float(note["start_sec"]) * sr))
        s1 = min(total_samples, int(float(note["end_sec"]) * sr))
        dur_s = s1 - s0
        if dur_s < 64:
            continue
        base_f0 = midi_to_hz(float(note["pitch"]))
        vel = float(note.get("velocity", 0.82))
        stress_boost = 1.12 if note.get("stressed") else 0.94
        note_amp = float(np.clip((0.55 + 0.45 * vel) * (0.70 + 0.45 * power) * stress_boost, 0.18, 1.35))

        # Breath intake before phrase starts if gap > 0.25s
        if breath_insert and s0 - prev_end_s > int(0.22 * sr):
            b_len = min(int(0.14 * sr), s0 - prev_end_s)
            bs = s0 - b_len
            b_env = np.hanning(max(4, b_len)).astype(np.float32) * (0.04 + 0.08 * breath_gain)
            noise_env[bs:s0] = np.maximum(noise_env[bs:s0], b_env)

        # Continuous pitch contour with legato glide & delayed vibrato
        t_local = np.arange(dur_s, dtype=np.float32) / float(sr)
        if note.get("pitch_curve_hz"):
            pc = np.asarray(note["pitch_curve_hz"], dtype=np.float32)
            f0_note = np.interp(np.linspace(0.0, 1.0, dur_s), np.linspace(0.0, 1.0, pc.size), pc)
        else:
            glide_s = min(dur_s // 2, int((legato_glide_ms / 1000.0) * sr))
            f0_note = np.full(dur_s, base_f0, dtype=np.float32)
            if glide_s > 4 and idx > 0 and (s0 - prev_end_s) < int(0.16 * sr):
                alpha = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, glide_s, dtype=np.float32)))
                f0_note[:glide_s] = prev_end_f0 * (1.0 - alpha) + base_f0 * alpha
            # Delayed vibrato
            vd_s = vibrato_delay_ms / 1000.0
            n_vib_depth = float(note.get("vibrato_depth_cents", vibrato_depth_cents))
            n_vib_rate = float(note.get("vibrato_rate_hz", vibrato_rate_hz))
            if n_vib_depth > 0.1:
                vib_ramp = np.clip((t_local - vd_s) / 0.18, 0.0, 1.0)
                vib_cents = n_vib_depth * vib_ramp * np.sin(2.0 * np.pi * n_vib_rate * t_local)
                f0_note *= 2.0 ** (vib_cents / 1200.0)

        f0_track[s0:s1] = f0_note
        prev_end_f0 = float(f0_note[-1])
        prev_end_s = s1

        # Phrase note amplitude envelope
        att_len = min(dur_s // 4, int((0.022 + 0.025 * intimacy) * sr))
        rel_len = min(dur_s // 3, int(0.055 * sr))
        env = np.ones(dur_s, dtype=np.float32) * note_amp
        if att_len > 2:
            env[:att_len] *= np.linspace(0.05, 1.0, att_len, dtype=np.float32)
        if rel_len > 2:
            env[-rel_len:] *= np.linspace(1.0, 0.08, rel_len, dtype=np.float32)
        amp_env[s0:s1] = env

        # Allocate syllable duration across phoneme sequence (vowel holds most time!)
        ph_list = note["phonemes"]
        weights = []
        for p in ph_list:
            kind = PHONEME_TARGETS[p][10]
            if kind == "vowel":
                weights.append(4.2)
            elif kind in ("r_roll",):
                weights.append(0.95)
            elif kind in ("nasal", "palatal_nasal", "liquid", "glide"):
                weights.append(0.65)
            elif kind == "r_tap":
                weights.append(0.32)
            else:
                weights.append(0.45 * (0.75 + 0.50 * consonant_clarity))
        w_sum = sum(weights)
        cursor = s0
        for pi, p in enumerate(ph_list):
            p_info = PHONEME_TARGETS[p]
            p_len = (s1 - cursor) if (pi == len(ph_list) - 1) else max(16, int(round(dur_s * weights[pi] / w_sum)))
            p_end = min(s1, cursor + p_len)
            if p_end <= cursor:
                continue
            f_arr[0, cursor:p_end] = p_info[0] * formant_scale
            f_arr[1, cursor:p_end] = p_info[1] * formant_scale
            f_arr[2, cursor:p_end] = p_info[2] * formant_scale
            f_arr[3, cursor:p_end] = p_info[3] * formant_scale
            for bi in range(4):
                b_arr[bi, cursor:p_end] = p_info[4 + bi]
            voiced_env[cursor:p_end] = p_info[8]
            noise_env[cursor:p_end] = max(0.0, p_info[9] * (0.65 + 0.70 * consonant_clarity))

            if p == "r_roll":
                tt = np.arange(p_end - cursor, dtype=np.float32) / float(sr)
                # 26 Hz Spanish alveolar trill modulation
                trill_mod[cursor:p_end] = 1.0 - r_trill_depth * (0.5 + 0.5 * np.sin(2.0 * np.pi * 26.0 * tt))
            elif p == "r_tap":
                t_len = p_end - cursor
                dip = 1.0 - 0.55 * np.hanning(max(4, t_len)).astype(np.float32)
                trill_mod[cursor:p_end] = dip
            cursor = p_end

    # Smooth formant trajectories across phoneme boundaries (coarticulation!)
    win_len = max(5, int(0.018 * sr))
    kernel = np.hanning(win_len).astype(np.float32)
    kernel /= float(np.sum(kernel))
    for fi in range(4):
        f_arr[fi] = np.convolve(f_arr[fi], kernel, mode="same")
        b_arr[fi] = np.convolve(b_arr[fi], kernel, mode="same")

    # Fill silent F0 spans with last nonzero pitch to keep phase continuity
    nz = np.where(f0_track > 10.0)[0]
    if nz.size > 0:
        first_f0 = f0_track[nz[0]]
        f0_eff = f0_track.copy()
        last_v = first_f0
        for i in range(total_samples):
            if f0_eff[i] > 10.0:
                last_v = f0_eff[i]
            else:
                f0_eff[i] = last_v
    else:
        f0_eff = np.full(total_samples, 220.0, dtype=np.float32)

    phase = np.cumsum(2.0 * np.pi * f0_eff / float(sr)) % (2.0 * np.pi)
    # Rosenberg-like harmonic glottal source with spectral tilt shaped by open_quotient & power
    glottal = np.zeros(total_samples, dtype=np.float32)
    tilt = 1.05 + 0.85 * open_q - 0.35 * power
    max_harm = 18 if register_mode != "falsetto" else 9
    for h in range(1, max_harm + 1):
        weight = (1.0 / (h ** tilt)) * (1.0 if h < 10 else 0.7)
        glottal += weight * np.sin(h * phase)
    glottal *= 0.42

    # Unvoiced aspiration & consonant turbulence
    raw_noise = rng.normal(0.0, 0.38, size=total_samples).astype(np.float32)
    exc = (glottal * voiced_env + raw_noise * (noise_env + breath_gain * 0.25)) * amp_env * trill_mod

    # Time-varying parallel 4-formant resonator bank (chunked every 256 samples for crispness & speed)
    hop = 256
    out = np.zeros(total_samples, dtype=np.float32)
    gains = (1.00, 0.72, 0.38, 0.18)
    states = [np.zeros(2, dtype=np.float64) for _ in range(4)]
    for start in range(0, total_samples, hop):
        end = min(total_samples, start + hop)
        mid = (start + end) // 2
        seg = exc[start:end].astype(np.float64)
        acc = np.zeros_like(seg)
        for fi in range(4):
            freq = float(np.clip(f_arr[fi, mid], 120.0, sr * 0.44))
            bw = float(np.clip(b_arr[fi, mid], 40.0, 1200.0))
            r = math.exp(-math.pi * bw / sr)
            theta = 2.0 * math.pi * freq / sr
            b = np.array([1.0 - r], dtype=np.float64)
            a = np.array([1.0, -2.0 * r * math.cos(theta), r * r], dtype=np.float64)
            y_seg, states[fi] = signal.lfilter(b, a, seg, zi=states[fi])
            acc += gains[fi] * y_seg
        out[start:end] = acc.astype(np.float32)

    # Gentle high-pass (70 Hz) to remove sub-rumble + air shelf for naturalness
    b_hp, a_hp = signal.butter(2, 70.0 / (sr * 0.5), btype="highpass")
    out = signal.lfilter(b_hp, a_hp, out).astype(np.float32)
    # Mix a touch of high-frequency sibilant/air direct path when noise_env spikes
    out += raw_noise * np.clip(noise_env - 0.18, 0.0, 1.0) * amp_env * 0.35

    out, _, lufs = match_loudness(out, sr, target_lufs=-18.0, peak_ceiling_db=-2.0)
    saved = save_wav(output_wav, out, sr, subtype="PCM_24")
    return {
        "ok": True,
        "engine": "aether_articulatory_formant_guide_v1",
        "type": "OFFLINE-DSP",
        "output_wav": str(saved),
        "sample_rate": sr,
        "duration_sec": round(float(out.size / sr), 4),
        "lufs": lufs,
        "note_count": len(aligned),
        "aligned_notes": aligned,
        "spanish_target": spanish_target,
    }
