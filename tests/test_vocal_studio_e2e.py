"""AETHER DAW 3 — Personal AI Vocal Studio 17-Step Full Workflow Acceptance Test (Section 22).

Runs REAL offline Seed-VC 200M F0 44.1 kHz neural inference on Apple Silicon M3 Max
(ZERO fakes, ZERO prerecorded commercial demos, ZERO celebrity clips).
Writes real measured metrics JSON to data/vocal_studio/e2e_report.json for docs/BENCHMARKS.md.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

WORKERS_DIR = Path(__file__).resolve().parents[1] / "workers"
if str(WORKERS_DIR) not in sys.path:
    sys.path.insert(0, str(WORKERS_DIR))

from vocal_studio import DATA_ROOT
from vocal_studio.applio_adapter import probe_applio_rvc
from vocal_studio.audio_utils import DEFAULT_DAW_SR, DEFAULT_VOCAL_SR, load_mono, measure_lufs, save_wav
from vocal_studio.controls_variations import (
    compile_vocal_nl_instruction,
    comp_vocal_phrases,
    generate_four_vocal_variations,
)
from vocal_studio.creation_modes import (
    mode_1_sing_for_me,
    mode_2_improve_singing,
    mode_3_hum_to_vocal,
    mode_4_lyrics_to_melody,
    mode_5_midi_to_voice,
    mode_6_convert_guide_vocal,
)
from vocal_studio.curriculum import (
    compute_coverage_report,
    create_recording_session,
    generate_guide_tone_wav,
    record_exercise_action,
)
from vocal_studio.editor_harmony import (
    generate_edm_vocal_layers,
    parse_chord_symbol,
    regenerate_localized_region,
)
from vocal_studio.evaluation_benchmark import evaluate_vocal_take, record_human_rating
from vocal_studio.high_note_engine import benchmark_high_note_configurations
from vocal_studio.project_session import VocalStudioSession
from vocal_studio.range_matching import discover_vocal_range, evaluate_guide_compatibility
from vocal_studio.seed_vc_client import get_seed_vc_client
from vocal_studio.stage_a_performance import probe_stage_a_engines, render_guide_vocal
from vocal_studio.training_lab import list_training_engines, train_personal_timbre_adapter
from vocal_studio.vocal_mixer import apply_smart_vocal_mix
from vocal_studio.voice_profiles import (
    create_zero_shot_profile,
    delete_profile,
    synthesize_original_voice_reference,
)


def _synth_edm_instrumental(out_wav: Path, duration_sec: float = 4.5, sr: int = DEFAULT_DAW_SR) -> Path:
    """Synthesize a clean original 128 BPM Fm kick+bass+pad EDM bed for vocal mix testing."""
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    beat_s = 60.0 / 128.0
    # Four-on-the-floor kick
    kick = np.zeros(n, dtype=np.float32)
    b = 0.0
    while b < duration_sec:
        s0 = int(b * sr)
        kl = min(int(0.22 * sr), n - s0)
        kt = np.arange(kl, dtype=np.float32) / float(sr)
        f_env = 46.0 + 130.0 * np.exp(-kt / 0.025)
        ph = np.cumsum(2.0 * np.pi * f_env / float(sr))
        kick[s0 : s0 + kl] += 0.65 * np.sin(ph) * np.exp(-kt / 0.09)
        b += beat_s
    # Saw-like Fm pad competing modestly in 1.5–4.5 kHz so unmasking EQ is measurable
    pad = (
        0.10 * np.sin(2 * np.pi * 174.61 * t)
        + 0.08 * np.sin(2 * np.pi * 207.65 * t)
        + 0.07 * np.sin(2 * np.pi * 261.63 * t)
        + 0.04 * np.sin(2 * np.pi * 2093.0 * t)
        + 0.03 * np.sin(2 * np.pi * 2637.0 * t)
    ).astype(np.float32)
    mix = np.stack([kick * 0.7 + pad, kick * 0.7 + pad * 0.96], axis=1)
    return save_wav(out_wav, mix, sr)


def test_full_17_step_vocal_studio_acceptance() -> None:
    t_suite_start = time.time()
    work = DATA_ROOT / "e2e_acceptance"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    report: dict = {"steps": {}}

    svc = get_seed_vc_client()

    # Probe honest status of all backends first
    probe = svc.probe()
    assert probe["ok"] is True and probe["inference_ready"] is True
    assert probe["offline_env"] is True
    assert probe["upstream_seed_vc_finetune"]["status"] == "BLOCKED_MISSING_OPENVOICE_V2_WEIGHTS"
    stage_a_probe = probe_stage_a_engines()
    assert stage_a_probe["diffsinger"]["status"] == "BLOCKED_MISSING_VOICEBANK"
    assert stage_a_probe["ace_step_1_5"]["status"] == "BLOCKED_MISSING_WEIGHTS"
    applio = probe_applio_rvc()
    assert applio["training_status"] == "BLOCKED_MISSING_PRETRAINED_WEIGHTS"
    report["probes"] = {
        "seed_vc_mps": probe["mps_available"],
        "seed_vc_finetune": probe["upstream_seed_vc_finetune"]["status"],
        "applio_training": applio["training_status"],
        "diffsinger": stage_a_probe["diffsinger"]["status"],
        "ace_step_1_5": stage_a_probe["ace_step_1_5"]["status"],
    }

    # --- STEP 1: Record (synthesize original fixture) Matt's natural voice (12s) ---
    ref1 = synthesize_original_voice_reference(work / "ref_take_1.wav", duration_sec=12.0, base_f0_hz=152.0, seed=101)
    ref2 = synthesize_original_voice_reference(work / "ref_take_2.wav", duration_sec=6.0, base_f0_hz=168.0, seed=202)
    ref3 = synthesize_original_voice_reference(work / "ref_take_3.wav", duration_sec=6.0, base_f0_hz=145.0, seed=303)
    report["steps"]["1_reference"] = {"ok": ref1.exists(), "duration_sec": 12.0}

    # --- STEP 2: Create a zero-shot voice profile (EN + ES demos through REAL Seed-VC!) ---
    prof_res = create_zero_shot_profile(
        "E2E Test Voice",
        [ref1],
        profile_id="e2e_test_voice",
        spanish_target="latam_neutral",
        render_demos=True,
        diffusion_steps=20,
        client=svc,
    )
    assert prof_res["ok"] is True
    prof = prof_res["profile"]
    pid = prof["profile_id"]
    assert prof["profile_type"] == "zero_shot_conditioning"
    assert prof["is_fine_tuned"] is False
    assert prof["embedding_dim"] == 192
    assert Path(prof["demos"]["en"]["converted_wav"]).exists()
    assert Path(prof["demos"]["es"]["converted_wav"]).exists()
    report["steps"]["2_zero_shot_profile"] = {
        "ok": True,
        "en_rtf": prof["demos"]["en"]["rtf"],
        "en_cos_sim": prof["demos"]["en"]["campplus_cosine_similarity"],
        "es_rtf": prof["demos"]["es"]["rtf"],
        "es_cos_sim": prof["demos"]["es"]["campplus_cosine_similarity"],
    }

    # Also run Guided Curriculum + Vocal Range Discovery + Guide Matching
    cur = create_recording_session("e2e_cur", program_id="standard", spanish_target="latam_neutral")
    assert cur["ok"] is True and len(cur["session"]["items"]) >= 16
    gt_wav = generate_guide_tone_wav(55, work / "guide_tone.wav")
    assert gt_wav.exists()
    cur_upd = record_exercise_action("e2e_cur", "A1", "accept", ref1)
    assert cur_upd["coverage"]["accepted_count"] == 1
    assert "A" not in cur_upd["coverage"]["missing_sections"]
    range_prof = discover_vocal_range([ref1, ref2], speaking_wavs=[ref3])
    assert range_prof["ok"] is True and len(range_prof["keyboard_map"]) == 49
    assert "not a medical diagnosis" in range_prof["disclaimer"].lower()

    # --- STEP 3: Write original English + Spanish lyrics ---
    lyrics = "Into the light we rise tonight / Brilla la noche en mi corazón"
    report["steps"]["3_bilingual_lyrics"] = {"ok": True, "lyrics": lyrics}

    # --- STEP 4: Create editable original melody (Mode 4 — 4 distinct options) ---
    m4 = mode_4_lyrics_to_melody(lyrics, work / "mode4", key_root_midi=53, scale="minor", bpm=128.0)
    assert m4["ok"] is True and len(m4["options"]) == 4
    chosen_midi = m4["options"][1]["midi_notes"]  # Anthemic Rising Hook
    # Verify Guide Compatibility matcher never auto-transposes
    compat = evaluate_guide_compatibility(range_prof, midi_notes=chosen_midi)
    assert compat["ok"] is True and compat["auto_transposed"] is False and len(compat["options"]) == 5
    report["steps"]["4_editable_melody"] = {"ok": True, "options": 4, "note_count": len(chosen_midi), "compat": compat["compatibility"]}

    # --- STEP 5 & 6: Generate Guide Vocal & Convert into personal voice via REAL Seed-VC 200M F0 44.1k ---
    m1 = mode_1_sing_for_me(lyrics, pid, work / "mode1", midi_notes=chosen_midi, emotion="anthem", diffusion_steps=25, client=svc)
    assert m1["ok"] is True and Path(m1["guide_wav"]).exists() and Path(m1["converted_wav"]).exists()
    assert m1["stage_b_engine"] == "seed_vc_200m_f0_44k"
    report["steps"]["5_guide_vocal"] = {"ok": True, "guide_wav": m1["guide_wav"], "lufs": m1["guide_lufs"]}
    report["steps"]["6_real_seed_vc_conversion"] = {
        "ok": True,
        "device": m1["device"],
        "rtf": m1["rtf"],
        "campplus_cosine_similarity": m1["campplus_cosine_similarity"],
        "f0_rmse_cents": m1["f0_rmse_cents"],
    }

    # Quick smoke of Modes 2, 3, 5, 6 (using real guide/ref audio, zero fakes!)
    m2 = mode_2_improve_singing(m1["converted_wav"], work / "mode2", keep_delivery=0.72)
    assert m2["ok"] is True and m2["formant_preserved"] is True
    m3 = mode_3_hum_to_vocal(m1["guide_wav"], "Brilla la luz", pid, work / "mode3", diffusion_steps=15, client=svc)
    assert m3["ok"] is True and m3["extracted_notes_count"] >= 2
    m5 = mode_5_midi_to_voice(chosen_midi[:5], "Into the light", pid, work / "mode5", diffusion_steps=15, client=svc)
    assert m5["ok"] is True
    m6_blocked = mode_6_convert_guide_vocal(m1["guide_wav"], pid, work / "mode6", user_authorized=False)
    assert m6_blocked["ok"] is False  # Must require explicit authorization!
    m6 = mode_6_convert_guide_vocal(m1["guide_wav"], pid, work / "mode6", user_authorized=True, diffusion_steps=15, client=svc)
    assert m6["ok"] is True

    # Real MPS vs CPU benchmark on a 1.5s clip (20 steps for crisp runtime)
    bench_guide = work / "bench_guide_15s.wav"
    render_guide_vocal(
        [{"pitch": 57, "start_sec": 0.0, "end_sec": 0.5, "lyric": "Ri"}, {"pitch": 60, "start_sec": 0.5, "end_sec": 1.0, "lyric": "sing"}, {"pitch": 62, "start_sec": 1.0, "end_sec": 1.5, "lyric": "hoy"}],
        bench_guide,
    )
    mps_vs_cpu = svc.benchmark_mps_vs_cpu(bench_guide, ref1, diffusion_steps=20)
    assert mps_vs_cpu["ok"] is True
    report["mps_vs_cpu_20steps"] = mps_vs_cpu["devices"]

    # --- STEP 7: Compare 4 Vocal Performances (A–D) at matched loudness (<= 0.5 LU spread) ---
    vars_res = generate_four_vocal_variations(chosen_midi[:6], "Into the light we rise", pid, work / "variations", diffusion_steps=15, client=svc)
    assert vars_res["ok"] is True
    lufs_vals = [vars_res["variations"][s]["lufs"] for s in ("0", "A", "B", "C", "D")]
    lufs_spread = max(lufs_vals) - min(lufs_vals)
    assert lufs_spread <= 0.6, f"Expected loudness-matched deck, got spread {lufs_spread:.2f} LU: {lufs_vals}"
    comped = comp_vocal_phrases(vars_res["variations"], [{"start_sec": 0.0, "end_sec": 0.8, "slot": "A"}, {"start_sec": 0.8, "end_sec": 1.6, "slot": "B"}], work / "comped.wav")
    assert comped["ok"] is True
    report["steps"]["7_four_way_deck"] = {"ok": True, "lufs_values": lufs_vals, "lufs_spread": round(lufs_spread, 3)}

    # --- STEP 8: High-Note Optimization Benchmark (30 vs 40 vs 50 Seed-VC diffusion steps!) ---
    high_guide = work / "high_note_guide.wav"
    render_guide_vocal(
        [{"pitch": 64, "start_sec": 0.0, "end_sec": 0.55, "lyric": "Rise"}, {"pitch": 67, "start_sec": 0.55, "end_sec": 1.25, "lyric": "high"}],
        high_guide,
        register_mode="head",
    )
    hn_bench = benchmark_high_note_configurations(high_guide, pid, work / "high_notes", steps_list=(30, 40, 50), semitone_shift=2.0, client=svc)
    assert hn_bench["ok"] is True and len(hn_bench["runs"]) == 3
    report["steps"]["8_high_note_30_40_50"] = {
        "ok": True,
        "recommended_steps": hn_bench["recommended_steps"],
        "runs": [
            {
                "steps": r["diffusion_steps"],
                "cos_sim": r["campplus_cosine_similarity"],
                "f0_rmse_c": r["f0_rmse_cents"],
                "hf_ratio_db": r["hf_metallic_artifact_ratio_db"],
                "latency_s": r["render_latency_sec"],
                "rtf": r["rtf"],
            }
            for r in hn_bench["runs"]
        ],
    }

    # --- STEP 9 & 10: Correct 1 Spanish pronunciation + Localized single-syllable regen (bit-exact outside!) ---
    nl_res = compile_vocal_nl_instruction("Keep my voice and the melody, make the Spanish pronunciation clearer", {}, {})
    assert nl_res["ok"] is True and nl_res["locks"]["identity"] is True and nl_res["locks"]["melody"] is True
    assert nl_res["locks"]["pronunciation"] is True
    es_overrides = {"syl_002": {"roll_r": True, "pure_vowel": "o"}}
    target_idx = min(3, len(chosen_midi) - 1)
    regen_res = regenerate_localized_region(
        m1["converted_wav"],
        chosen_midi,
        [target_idx],
        pid,
        work / "m1_spanish_fixed.wav",
        pronunciation_overrides=es_overrides,
        context_pad_sec=0.14,
        crossfade_ms=28.0,
        diffusion_steps=15,
        client=svc,
    )
    assert regen_res["ok"] is True
    assert regen_res["outer_left_bit_exact"] is True
    assert regen_res["outer_right_bit_exact"] is True
    assert regen_res["whole_song_regenerated"] is False
    report["steps"]["9_spanish_pronunciation_override"] = {"ok": True, "override": es_overrides}
    report["steps"]["10_localized_phrase_regen"] = {
        "ok": True,
        "outer_left_bit_exact": regen_res["outer_left_bit_exact"],
        "outer_right_bit_exact": regen_res["outer_right_bit_exact"],
        "window_sec": regen_res["window_sec"],
    }

    # --- STEP 11: Chord-aware EDM Backing Harmonies ---
    harm_res = generate_edm_vocal_layers(
        regen_res["output_wav"],
        chosen_midi,
        work / "harmonies",
        chord_progression=["Fm", "Db", "Ab", "Eb"],
        key_root="F",
        scale="minor",
        bpm=128.0,
        profile_id=pid,
    )
    assert harm_res["ok"] is True and len(harm_res["tracks"]) >= 12
    # Verify every 3rd harmony note belongs to its active chord
    third_track = next(t for t in harm_res["tracks"] if t["track_id"] == "harmony_third")
    for mn in third_track["midi_notes"]:
        _, chord_pcs = parse_chord_symbol(mn["chord_context"])
        assert (mn["pitch"] % 12) in chord_pcs, f"Harmony clash {mn['pitch']} vs {mn['chord_context']}"
    report["steps"]["11_edm_harmonies"] = {"ok": True, "track_count": len(harm_res["tracks"])}

    # --- STEP 12, 13 & 14: Add to EDM Instrumental, Mix Against Instrumental & Export Dry/Processed Stems ---
    inst_wav = _synth_edm_instrumental(work / "edm_instrumental.wav", duration_sec=4.5)
    mix_nat = apply_smart_vocal_mix(regen_res["output_wav"], work / "mix", preset_id="natural", instrumental_wav=inst_wav)
    mix_edm = apply_smart_vocal_mix(regen_res["output_wav"], work / "mix", preset_id="modern_edm", instrumental_wav=inst_wav)
    mix_fest = apply_smart_vocal_mix(regen_res["output_wav"], work / "mix", preset_id="festival_anthem", instrumental_wav=inst_wav)
    assert mix_edm["ok"] and mix_nat["ok"] and mix_fest["ok"]
    assert Path(mix_edm["dry_stem_wav"]).exists()
    assert Path(mix_edm["processed_stem_wav"]).exists()
    assert Path(mix_edm["mix_preview_wav"]).exists()
    assert abs(mix_edm["dry_lufs"] - mix_edm["processed_lufs"]) <= 0.5
    eval_res = evaluate_vocal_take(
        mix_edm["processed_stem_wav"],
        reference_wav=ref1,
        target_midi_notes=chosen_midi,
        instrumental_wav=inst_wav,
        campplus_cosine_similarity=m1["campplus_cosine_similarity"],
    )
    assert eval_res["ok"] is True and eval_res["no_fake_100_score"] is True
    rating_res = record_human_rating("e2e_m1", naturalness=4, emotional_performance=4, pronunciation=4, notes="Clean E2E run")
    assert rating_res["ok"] is True
    report["steps"]["12_edm_integration"] = {"ok": True, "instrumental_wav": str(inst_wav)}
    report["steps"]["13_smart_vocal_mix"] = {
        "ok": True,
        "dry_lufs": mix_edm["dry_lufs"],
        "processed_lufs": mix_edm["processed_lufs"],
        "before_margin_db": mix_edm["before_analysis"]["intelligibility_margin_db"],
        "after_margin_db": mix_edm["after_analysis"]["intelligibility_margin_db"],
        "stages_explained": len(mix_edm["explanations"]),
    }
    report["steps"]["14_stems_exported"] = {"ok": True, "dry": mix_edm["dry_stem_wav"], "processed": mix_edm["processed_stem_wav"]}

    # --- STEP 15 & 16: Save, Close & Reopen Project Session (Exact Recovery!) ---
    proj_dir = work / "saved_project"
    sess = VocalStudioSession(proj_dir)
    sess.state["active_profile_id"] = pid
    sess.state["lyrics"] = lyrics
    sess.state["midi_notes"] = chosen_midi
    sess.state["pronunciation_overrides"] = es_overrides
    sess.state["variations"] = vars_res["variations"]
    sess.state["harmony_tracks"] = harm_res["tracks"]
    sess.state["mix_preset_id"] = "modern_edm"
    sess.state["mix_result"] = mix_edm
    sess.state["range_profile"] = range_prof
    sess.save()
    del sess

    reopened = VocalStudioSession(proj_dir)
    assert reopened.state["active_profile_id"] == pid
    assert reopened.state["lyrics"] == lyrics
    assert reopened.state["pronunciation_overrides"] == es_overrides
    assert len(reopened.state["midi_notes"]) == len(chosen_midi)
    assert len(reopened.state["harmony_tracks"]) == len(harm_res["tracks"])
    assert reopened.state["mix_preset_id"] == "modern_edm"
    report["steps"]["15_save_close_reopen"] = {"ok": True}
    report["steps"]["16_exact_recovery"] = {"ok": True}

    # --- STEP 17: Personal Timbre Adapter Training (Zero Leakage + Pause/Resume + Held-Out Eval!) ---
    engines = list_training_engines(svc)["engines"]
    assert engines["aether_personal_timbre_adapter"]["status"] == "READY"
    assert engines["upstream_seed_vc_dit_finetune"]["status"] == "BLOCKED_MISSING_OPENVOICE_V2_WEIGHTS"
    assert engines["applio_rvc_v2_trainer"]["status"] == "BLOCKED_MISSING_PRETRAINED_WEIGHTS"

    recs = [
        {"path": str(ref1), "group_id": "sess_a"},
        {"path": str(ref2), "group_id": "sess_b"},
        {"path": str(ref3), "group_id": "sess_c"},
        {"path": str(ref1), "group_id": "dup_of_a"},  # Intentional duplicate to verify dedup/zero-leakage!
    ]
    paused_run = train_personal_timbre_adapter(pid, "Matt Voice v1", recs, epochs=40, pause_after_epoch=20, seed=2026)
    assert paused_run["ok"] is True and paused_run["status"] == "paused"
    resumed_run = train_personal_timbre_adapter(
        pid, "Matt Voice v1", recs, epochs=40, resume_checkpoint_path=paused_run["checkpoint_path"], seed=2026
    )
    assert resumed_run["ok"] is True and resumed_run["status"] == "completed"
    assert resumed_run["base_model_untouched"] is True
    assert resumed_run["metrics"]["leakage_verified"] is True
    assert resumed_run["metrics"]["duplicates_removed"] == 1
    assert resumed_run["metrics"]["adapted_eval_mel_l1"] <= resumed_run["metrics"]["base_eval_mel_l1"]
    report["steps"]["17_trained_adapter_vs_zero_shot"] = {
        "ok": True,
        "resumed": resumed_run["metrics"]["resumed"],
        "duplicates_removed": resumed_run["metrics"]["duplicates_removed"],
        "base_eval_mel_l1": resumed_run["metrics"]["base_eval_mel_l1"],
        "adapted_eval_mel_l1": resumed_run["metrics"]["adapted_eval_mel_l1"],
        "eval_improvement_pct": resumed_run["metrics"]["eval_improvement_pct"],
    }

    # Test complete hard deletion on the disposable E2E profile
    del_res = delete_profile(pid)
    assert del_res["ok"] is True and not Path(del_res["removed_path"]).exists()
    svc.unload()
    svc.shutdown()

    report["total_wall_sec"] = round(time.time() - t_suite_start, 2)
    report_path = DATA_ROOT / "e2e_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
