"""Unified JSON CLI dispatcher for AETHER DAW 3 Personal AI Vocal Studio.

Invoked asynchronously off the CoreAudio thread by `app/macos_main.mm` (AETHER.app).
Also directly callable from scripts & automated tests.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

WORKERS_DIR = Path(__file__).resolve().parents[1]
if str(WORKERS_DIR) not in sys.path:
    sys.path.insert(0, str(WORKERS_DIR))

from vocal_studio.applio_adapter import probe_applio_rvc
from vocal_studio.bilingual_phonetics import SPANISH_REGIONAL_TARGETS
from vocal_studio.controls_variations import (
    CONTROL_METADATA,
    compile_vocal_nl_instruction,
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
from vocal_studio.curriculum import EXERCISES, PROGRAMS, create_recording_session, record_exercise_action
from vocal_studio.editor_harmony import generate_edm_vocal_layers, regenerate_localized_region
from vocal_studio.evaluation_benchmark import evaluate_vocal_take, record_human_rating
from vocal_studio.high_note_engine import benchmark_high_note_configurations, process_high_note_passage
from vocal_studio.project_session import VocalStudioSession, get_default_session
from vocal_studio.range_matching import discover_vocal_range, evaluate_guide_compatibility
from vocal_studio.seed_vc_client import get_seed_vc_client
from vocal_studio.stage_a_performance import probe_stage_a_engines
from vocal_studio.training_lab import list_training_engines, train_personal_timbre_adapter
from vocal_studio.vocal_mixer import MIX_PRESETS, apply_smart_vocal_mix
from vocal_studio.voice_profiles import (
    create_zero_shot_profile,
    delete_profile,
    list_profiles,
    synthesize_original_voice_reference,
)


def dispatch(cmd: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    proj_dir = payload.get("project_dir")
    sess = VocalStudioSession(proj_dir) if proj_dir else get_default_session()

    if cmd == "status":
        svc = get_seed_vc_client()
        svc_probe = svc.probe()
        return {
            "ok": True,
            "seed_vc": svc_probe,
            "stage_a": probe_stage_a_engines(),
            "applio": probe_applio_rvc(),
            "training_engines": list_training_engines(svc)["engines"],
            "profiles": list_profiles(),
            "session": sess.state,
            "controls_meta": CONTROL_METADATA,
            "spanish_targets": SPANISH_REGIONAL_TARGETS,
            "mix_presets": list(MIX_PRESETS.values()),
            "programs": list(PROGRAMS.values()),
            "exercise_count": len(EXERCISES),
        }

    if cmd == "list_profiles":
        return {"ok": True, "profiles": list_profiles()}

    if cmd == "create_profile_demo":
        # Create a 100% original synthetic reference when testing without mic input
        ref_out = sess.project_dir / "synthetic_voice_ref.wav"
        synthesize_original_voice_reference(ref_out, duration_sec=float(payload.get("duration_sec", 11.0)))
        res = create_zero_shot_profile(
            payload.get("display_name", "Matt Demo Voice"),
            [ref_out],
            spanish_target=payload.get("spanish_target", "latam_neutral"),
            render_demos=bool(payload.get("render_demos", True)),
            diffusion_steps=int(payload.get("diffusion_steps", 20)),
        )
        if res.get("ok"):
            sess.state["active_profile_id"] = res["profile"]["profile_id"]
            sess.save()
        return res

    if cmd == "create_profile":
        res = create_zero_shot_profile(
            payload.get("display_name", "Matt Voice"),
            payload.get("reference_wavs", []),
            spanish_target=payload.get("spanish_target", "latam_neutral"),
            render_demos=bool(payload.get("render_demos", True)),
        )
        if res.get("ok"):
            sess.state["active_profile_id"] = res["profile"]["profile_id"]
            sess.save()
        return res

    if cmd == "delete_profile":
        return delete_profile(str(payload["profile_id"]))

    if cmd == "mode4_melody":
        lyrics = payload.get("lyrics") or sess.state["lyrics"]
        res = mode_4_lyrics_to_melody(
            lyrics,
            sess.project_dir / "melodies",
            bpm=float(payload.get("bpm", sess.state["bpm"])),
            spanish_target=payload.get("spanish_target", sess.state["spanish_target"]),
        )
        if res.get("ok"):
            sess.snapshot_undo("generate_melody")
            sess.state["lyrics"] = lyrics
            sess.state["midi_notes"] = res["options"][1]["midi_notes"]
            sess.save()
        return res

    if cmd == "mode1_sing":
        pid = payload.get("profile_id") or sess.state.get("active_profile_id")
        if not pid:
            return {"ok": False, "error": "Create or select a voice profile first."}
        res = mode_1_sing_for_me(
            payload.get("lyrics") or sess.state["lyrics"],
            pid,
            sess.project_dir / "renders",
            midi_notes=payload.get("midi_notes") or sess.state.get("midi_notes") or None,
            emotion=payload.get("emotion", "anthem"),
            spanish_target=payload.get("spanish_target", sess.state["spanish_target"]),
            pronunciation_overrides=sess.state.get("pronunciation_overrides"),
            diffusion_steps=int(payload.get("diffusion_steps", 25)),
        )
        if res.get("ok"):
            sess.state["midi_notes"] = res["midi_notes"]
            sess.state.setdefault("takes", []).append(res)
            sess.save()
        return res

    if cmd == "nl_edit":
        res = compile_vocal_nl_instruction(
            payload.get("instruction", ""),
            sess.state["controls"],
            sess.state["locks"],
        )
        if res.get("ok"):
            sess.snapshot_undo(f"nl:{payload.get('instruction', '')[:24]}")
            sess.state["controls"] = res["after_controls"]
            sess.state["locks"] = res["locks"]
            sess.save()
        return res

    if cmd == "generate_variations":
        pid = payload.get("profile_id") or sess.state.get("active_profile_id")
        if not pid:
            return {"ok": False, "error": "Create or select a voice profile first."}
        notes = payload.get("midi_notes") or sess.state.get("midi_notes")
        if not notes:
            m4 = mode_4_lyrics_to_melody(sess.state["lyrics"], sess.project_dir / "melodies")
            notes = m4["options"][1]["midi_notes"]
            sess.state["midi_notes"] = notes
        res = generate_four_vocal_variations(
            notes,
            sess.state["lyrics"],
            pid,
            sess.project_dir / "variations",
            spanish_target=sess.state["spanish_target"],
            pronunciation_overrides=sess.state.get("pronunciation_overrides"),
            locks=sess.state["locks"],
            diffusion_steps=int(payload.get("diffusion_steps", 20)),
        )
        if res.get("ok"):
            sess.state["variations"] = res["variations"]
            sess.save()
        return res

    if cmd == "generate_harmonies":
        lead = payload.get("lead_wav")
        if not lead:
            takes = sess.state.get("takes", [])
            lead = takes[-1]["converted_wav"] if takes else None
        if not lead:
            return {"ok": False, "error": "Generate or select a lead vocal first."}
        res = generate_edm_vocal_layers(
            lead,
            sess.state.get("midi_notes", []),
            sess.project_dir / "harmonies",
            chord_progression=sess.state.get("chord_progression", ["Fm", "Db", "Ab", "Eb"]),
            bpm=float(sess.state.get("bpm", 128.0)),
            profile_id=sess.state.get("active_profile_id"),
        )
        if res.get("ok"):
            sess.state["harmony_tracks"] = res["tracks"]
            sess.save()
        return res

    if cmd == "mix_vocal":
        lead = payload.get("vocal_wav")
        if not lead:
            takes = sess.state.get("takes", [])
            lead = takes[-1]["converted_wav"] if takes else None
        if not lead:
            return {"ok": False, "error": "Generate or select a lead vocal first."}
        preset = payload.get("preset_id", sess.state.get("mix_preset_id", "modern_edm"))
        res = apply_smart_vocal_mix(
            lead,
            sess.project_dir / "mix",
            preset_id=preset,
            instrumental_wav=payload.get("instrumental_wav") or sess.state.get("instrumental_wav"),
            bpm=float(sess.state.get("bpm", 128.0)),
        )
        if res.get("ok"):
            sess.state["mix_preset_id"] = preset
            sess.state["mix_result"] = res
            sess.save()
        return res

    if cmd == "curriculum_create":
        return create_recording_session(
            payload.get("session_id", "matt_bilingual_session"),
            program_id=payload.get("program_id", "standard"),
            spanish_target=payload.get("spanish_target", sess.state["spanish_target"]),
        )

    if cmd == "discover_range":
        res = discover_vocal_range(payload.get("singing_wavs", []), payload.get("speaking_wavs"))
        if res.get("ok"):
            sess.state["range_profile"] = res
            sess.save()
        return res

    if cmd == "rate_take":
        return record_human_rating(
            str(payload.get("take_id", "latest")),
            naturalness=int(payload.get("naturalness", 4)),
            emotional_performance=int(payload.get("emotional_performance", 4)),
            pronunciation=int(payload.get("pronunciation", 4)),
            notes=str(payload.get("notes", "")),
        )

    if cmd == "undo":
        return sess.undo()

    return {"ok": False, "error": f"Unknown vocalStudio command: {cmd}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmd", required=True)
    parser.add_argument("--payload-json", default="{}")
    args = parser.parse_args()
    try:
        payload = json.loads(args.payload_json)
        res = dispatch(args.cmd, payload)
    except Exception as exc:
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(res) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
