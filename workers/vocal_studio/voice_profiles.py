"""Create My Voice (Section 5) — Instant Zero-Shot Personal Voice Profile Manager.

Implements the complete 7-step flow:
1. Record or import 10–30s (or extended >30s / multi-reference) clean voice audio.
2. Analyze quality (silence, clipping, noise floor, SNR, duration).
3. Create versioned zero-shot profile (NEVER labeled as completed fine-tuning!).
4. Render original short English singing demonstration via real Seed-VC.
5. Render original short Spanish singing demonstration via real Seed-VC.
6. Produce loudness-matched source vs converted A/B comparison bundle.
7. Keep, replace reference, advance to Training Lab, or safely delete entire profile.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from vocal_studio import PROFILES_DIR
from vocal_studio.audio_utils import (
    DEFAULT_VOCAL_SR,
    analyze_recording_quality,
    assert_authorized_audio_path,
    load_mono,
    match_loudness,
    save_wav,
    sha256_file,
)
from vocal_studio.seed_vc_client import SeedVCClient, get_seed_vc_client


def _slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return s or f"voice_{int(time.time())}"


def _profile_dir(profile_id: str) -> Path:
    return PROFILES_DIR / _slug(profile_id)


def list_profiles() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not PROFILES_DIR.exists():
        return items
    for d in sorted(PROFILES_DIR.iterdir()):
        meta_p = d / "profile.json"
        if meta_p.exists():
            try:
                items.append(json.loads(meta_p.read_text(encoding="utf-8")))
            except Exception:
                continue
    return items


def get_profile(profile_id: str) -> Optional[Dict[str, Any]]:
    p = _profile_dir(profile_id) / "profile.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_profile_meta(meta: Dict[str, Any]) -> Path:
    pdir = _profile_dir(meta["profile_id"])
    pdir.mkdir(parents=True, exist_ok=True)
    meta_p = pdir / "profile.json"
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_p


def create_zero_shot_profile(
    display_name: str,
    reference_wavs: List[str | Path],
    *,
    profile_id: Optional[str] = None,
    spanish_target: str = "latam_neutral",
    render_demos: bool = True,
    diffusion_steps: int = 25,
    client: Optional[SeedVCClient] = None,
) -> Dict[str, Any]:
    """Run the 7-step 'Create My Voice' instant zero-shot onboarding workflow."""
    if not reference_wavs:
        return {"ok": False, "error": "At least one clean reference recording is required."}

    pid = _slug(profile_id or f"{display_name}_{int(time.time()) % 100000}")
    pdir = _profile_dir(pid)
    refs_dir = pdir / "references"
    demos_dir = pdir / "demos"
    adapters_dir = pdir / "adapters"
    refs_dir.mkdir(parents=True, exist_ok=True)
    demos_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir.mkdir(parents=True, exist_ok=True)

    # Step 1 & 2: Copy immutable dry references & analyze quality
    stored_refs: List[str] = []
    ref_reports: List[Dict[str, Any]] = []
    total_dur = 0.0
    for idx, src in enumerate(reference_wavs):
        src_p = assert_authorized_audio_path(src)
        dst = refs_dir / f"ref_{idx + 1:02d}.wav"
        shutil.copy2(src_p, dst)
        q = analyze_recording_quality(dst)
        q["path"] = str(dst)
        q["sha256"] = sha256_file(dst)
        stored_refs.append(str(dst))
        ref_reports.append(q)
        total_dur += float(q.get("duration_sec", 0.0))

    # Step 3: Extract 192-d CAMPPlus embedding + F0 stats via real offline Seed-VC
    svc = client or get_seed_vc_client()
    emb_path = pdir / "campplus_embedding.npy"
    emb_res = svc.extract_embedding(stored_refs, output_embedding_npy=emb_path, device="mps")
    if not emb_res.get("ok"):
        return {"ok": False, "error": emb_res.get("error", "Embedding extraction failed")}

    # Build loudness-matched reference audition clip
    ref_audio, _ = load_mono(stored_refs[0], target_sr=DEFAULT_VOCAL_SR)
    ref_matched, _, ref_lufs = match_loudness(ref_audio, DEFAULT_VOCAL_SR, target_lufs=-18.0)
    ref_matched_path = demos_dir / "source_reference_matched.wav"
    save_wav(ref_matched_path, ref_matched, DEFAULT_VOCAL_SR)

    demos: Dict[str, Any] = {
        "source_reference_matched_wav": str(ref_matched_path),
        "source_reference_lufs": ref_lufs,
    }

    # Step 4, 5 & 6: Original short English & Spanish singing demos through real Seed-VC
    if render_demos:
        from vocal_studio.stage_a_performance import render_guide_vocal

        en_lyrics = "Rising through the night we find the light"
        en_midi = [
            {"pitch": 58, "start_sec": 0.00, "end_sec": 0.42, "lyric": "Ri", "velocity": 0.85},
            {"pitch": 60, "start_sec": 0.42, "end_sec": 0.80, "lyric": "sing", "velocity": 0.82},
            {"pitch": 62, "start_sec": 0.80, "end_sec": 1.15, "lyric": "through", "velocity": 0.80},
            {"pitch": 65, "start_sec": 1.15, "end_sec": 1.55, "lyric": "the", "velocity": 0.78},
            {"pitch": 67, "start_sec": 1.55, "end_sec": 2.15, "lyric": "night", "velocity": 0.90},
        ]
        es_lyrics = "Brilla el cielo hoy cantando voy"
        es_midi = [
            {"pitch": 58, "start_sec": 0.00, "end_sec": 0.38, "lyric": "Bri", "velocity": 0.85},
            {"pitch": 60, "start_sec": 0.38, "end_sec": 0.72, "lyric": "lla el", "velocity": 0.80},
            {"pitch": 63, "start_sec": 0.72, "end_sec": 1.15, "lyric": "cie", "velocity": 0.88},
            {"pitch": 65, "start_sec": 1.15, "end_sec": 1.52, "lyric": "lo", "velocity": 0.82},
            {"pitch": 62, "start_sec": 1.52, "end_sec": 2.10, "lyric": "hoy", "velocity": 0.88},
        ]

        for lang, text, notes in (("en", en_lyrics, en_midi), ("es", es_lyrics, es_midi)):
            guide_path = demos_dir / f"demo_{lang}_guide.wav"
            conv_raw_path = demos_dir / f"demo_{lang}_converted_raw.wav"
            conv_matched_path = demos_dir / f"demo_{lang}_converted.wav"
            guide_meta = render_guide_vocal(
                notes,
                guide_path,
                language=lang,
                spanish_target=spanish_target,
                sr=DEFAULT_VOCAL_SR,
            )
            conv_res = svc.convert(
                guide_path,
                stored_refs,
                conv_raw_path,
                device="mps",
                diffusion_steps=diffusion_steps,
                auto_f0_adjust=True,
                inference_cfg_rate=0.72,
            )
            if conv_res.get("ok"):
                cm_audio, _ = load_mono(conv_raw_path, target_sr=DEFAULT_VOCAL_SR)
                cm_out, g_db, c_lufs = match_loudness(cm_audio, DEFAULT_VOCAL_SR, target_lufs=-18.0)
                save_wav(conv_matched_path, cm_out, DEFAULT_VOCAL_SR)
                demos[lang] = {
                    "lyrics": text,
                    "guide_wav": str(guide_path),
                    "guide_engine": guide_meta.get("engine"),
                    "converted_wav": str(conv_matched_path),
                    "converted_lufs": c_lufs,
                    "gain_match_db": g_db,
                    "seed_vc_engine": conv_res.get("engine"),
                    "device": conv_res.get("device"),
                    "diffusion_steps": conv_res.get("diffusion_steps"),
                    "rtf": conv_res.get("rtf"),
                    "campplus_cosine_similarity": conv_res.get("campplus_cosine_similarity"),
                    "f0_rmse_cents": conv_res.get("f0_rmse_cents"),
                }
            else:
                demos[lang] = {"ok": False, "error": conv_res.get("error")}

    meta: Dict[str, Any] = {
        "profile_id": pid,
        "display_name": display_name,
        "version": 1,
        "profile_type": "zero_shot_conditioning",
        "is_fine_tuned": False,
        "type_label": "Zero-Shot Voice Profile (NOT fine-tuned)",
        "created_at": time.time(),
        "spanish_target": spanish_target,
        "reference_wavs": stored_refs,
        "selected_reference_indices": list(range(len(stored_refs))),
        "reference_quality": ref_reports,
        "total_reference_duration_sec": round(total_dur, 3),
        "supports_multi_reference": True,
        "embedding_npy": str(emb_path),
        "embedding_dim": emb_res.get("embedding_dim", 192),
        "f0_stats": emb_res.get("f0_stats", {}),
        "active_adapter_path": None,
        "adapter_versions": [],
        "demos": demos,
        "status": "ready_zero_shot",
        "privacy": "100% local private voice data — never uploaded",
    }
    save_profile_meta(meta)
    return {"ok": True, "profile": meta}


def replace_profile_references(
    profile_id: str,
    new_reference_wavs: List[str | Path],
    client: Optional[SeedVCClient] = None,
) -> Dict[str, Any]:
    meta = get_profile(profile_id)
    if meta is None:
        return {"ok": False, "error": f"Profile '{profile_id}' not found"}
    pdir = _profile_dir(profile_id)
    refs_dir = pdir / "references"
    shutil.rmtree(refs_dir, ignore_errors=True)
    refs_dir.mkdir(parents=True, exist_ok=True)
    stored: List[str] = []
    q_reports: List[Dict[str, Any]] = []
    total_dur = 0.0
    for idx, src in enumerate(new_reference_wavs):
        src_p = assert_authorized_audio_path(src)
        dst = refs_dir / f"ref_{idx + 1:02d}.wav"
        shutil.copy2(src_p, dst)
        q = analyze_recording_quality(dst)
        q["path"] = str(dst)
        stored.append(str(dst))
        q_reports.append(q)
        total_dur += float(q.get("duration_sec", 0.0))

    svc = client or get_seed_vc_client()
    emb_res = svc.extract_embedding(stored, output_embedding_npy=pdir / "campplus_embedding.npy")
    if not emb_res.get("ok"):
        return {"ok": False, "error": emb_res.get("error")}
    meta["reference_wavs"] = stored
    meta["selected_reference_indices"] = list(range(len(stored)))
    meta["reference_quality"] = q_reports
    meta["total_reference_duration_sec"] = round(total_dur, 3)
    meta["f0_stats"] = emb_res.get("f0_stats", {})
    meta["version"] = int(meta.get("version", 1)) + 1
    save_profile_meta(meta)
    return {"ok": True, "profile": meta}


def select_profile_references(profile_id: str, indices: List[int]) -> Dict[str, Any]:
    meta = get_profile(profile_id)
    if meta is None:
        return {"ok": False, "error": f"Profile '{profile_id}' not found"}
    n = len(meta.get("reference_wavs", []))
    valid = [i for i in indices if 0 <= i < n]
    if not valid:
        return {"ok": False, "error": "Select at least one valid reference index"}
    meta["selected_reference_indices"] = valid
    save_profile_meta(meta)
    return {"ok": True, "profile": meta}


def get_active_reference_wavs(profile_id: str) -> List[str]:
    meta = get_profile(profile_id)
    if not meta:
        return []
    refs = meta.get("reference_wavs", [])
    idxs = meta.get("selected_reference_indices") or list(range(len(refs)))
    selected = [refs[i] for i in idxs if 0 <= i < len(refs) and Path(refs[i]).exists()]
    return selected or [r for r in refs if Path(r).exists()]


def delete_profile(profile_id: str) -> Dict[str, Any]:
    """Safely and completely delete a voice profile, dataset copies, adapters, and derived demos."""
    pdir = _profile_dir(profile_id)
    if not pdir.exists():
        return {"ok": False, "error": f"Profile '{profile_id}' not found"}
    # Ensure path is strictly inside PROFILES_DIR
    resolved = pdir.resolve()
    if PROFILES_DIR.resolve() not in resolved.parents:
        return {"ok": False, "error": "Refusing unsafe deletion outside PROFILES_DIR"}
    shutil.rmtree(resolved)
    return {"ok": True, "deleted_profile_id": _slug(profile_id), "removed_path": str(resolved)}


def synthesize_original_voice_reference(
    output_wav: str | Path,
    *,
    duration_sec: float = 12.0,
    base_f0_hz: float = 152.0,
    sr: int = DEFAULT_VOCAL_SR,
    seed: int = 2026,
) -> Path:
    """Create a 100% original synthetic multi-vowel voice fixture for automated tests (never commercial/celebrity)."""
    rng = np.random.default_rng(seed)
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Slow prosodic pitch contour cycling around a baritone/tenor speaking center
    f0 = (
        base_f0_hz
        + 18.0 * np.sin(2 * np.pi * 0.45 * t)
        + 11.0 * np.sin(2 * np.pi * 1.15 * t + 0.7)
        + 3.5 * np.sin(2 * np.pi * 5.2 * t)
    ).astype(np.float32)
    phase = np.cumsum(2.0 * np.pi * f0 / float(sr)) % (2.0 * np.pi)
    # Warm Rosenberg-like glottal waveform
    glottal = (
        0.55 * np.sin(phase)
        + 0.30 * np.sin(2 * phase + 0.2)
        + 0.17 * np.sin(3 * phase - 0.1)
        + 0.10 * np.sin(4 * phase)
        + 0.06 * np.sin(5 * phase)
        + 0.03 * np.sin(6 * phase)
    ).astype(np.float32)
    breath = rng.normal(0.0, 0.015, size=n).astype(np.float32)
    source = glottal + breath

    # Cycle across pure vowel formants (A, E, I, O, U) in natural phrase envelopes
    vowels = [
        (710, 1120, 2480),
        (510, 1820, 2500),
        (285, 2240, 2980),
        (555, 860, 2410),
        (310, 880, 2250),
    ]
    from scipy import signal

    out = np.zeros(n, dtype=np.float32)
    seg_len = int(0.85 * sr)
    for start in range(0, n, seg_len):
        end = min(n, start + seg_len)
        seg = source[start:end]
        f1, f2, f3 = vowels[(start // seg_len) % len(vowels)]
        # Slight natural speaker-specific warmth scaling (~0.95)
        y = np.zeros_like(seg)
        for freq, bw, gain in ((f1 * 0.95, 85.0, 1.0), (f2 * 0.96, 120.0, 0.65), (f3 * 0.98, 170.0, 0.30)):
            r = np.exp(-np.pi * bw / sr)
            theta = 2.0 * np.pi * freq / sr
            b = np.array([1.0 - r], dtype=np.float64)
            a = np.array([1.0, -2.0 * r * np.cos(theta), r * r], dtype=np.float64)
            y += gain * signal.lfilter(b, a, seg).astype(np.float32)
        env = np.hanning(max(4, end - start)).astype(np.float32) ** 0.35
        # Short phrase pause every 4th vowel
        if ((start // seg_len) % 4) == 3:
            env[int(env.size * 0.72) :] *= np.linspace(1.0, 0.05, env.size - int(env.size * 0.72), dtype=np.float32)
        out[start:end] = y * env

    out, _, _ = match_loudness(out, sr, target_lufs=-18.0, peak_ceiling_db=-3.0)
    return save_wav(output_wav, out, sr, subtype="PCM_24")
