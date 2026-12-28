"""Isolated Python worker tests for AETHER DAW 3 (Gates 7 & 8)."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

WORKERS_DIR = Path(__file__).resolve().parent.parent / "workers"
sys.path.insert(0, str(WORKERS_DIR))

import analysis_worker
import director_worker
import lab_learn_worker
from supervisor import WorkerSupervisor


def test_supervisor_ram_soft_cap_and_stop_ai() -> None:
    sup = WorkerSupervisor(total_ram_gb=128.0, soft_cap_fraction=0.60)
    assert sup.ram_soft_cap_gb == 76.8
    assert sup.reserve_model("llm_a", 22.0)["ok"] is True
    # Must refuse a second heavy model concurrently
    assert sup.can_load_model("gen_b", 16.0)["ok"] is False
    # Auto-pause training during playback
    sup.playback_or_recording_active = True
    assert sup.can_run_training() is False
    # Stop AI bumps epoch without touching playback
    stop = sup.stop_ai()
    assert stop["stopped"] is True and stop["playback_untouched"] is True


def test_shared_intent_schema_v1_validation() -> None:
    valid = {
        "version": 1,
        "request_id": "preview-42",
        "base_revision": 41,
        "mode": "preview",
        "scope": {"from_bar": 33, "end_bar_exclusive": 49},
        "read_only_tracks": ["kick01", "vocal01"],
        "actions": [
            {"op": "add_ducker", "track": "bass02", "detector": "kick01", "max_reduction_db": 4.0},
            {"op": "set_macro", "track": "lead04", "name": "brightness", "normalized_delta": 0.12},
        ],
        "limits": {"candidate_count": 4, "max_refinements": 2},
    }
    assert director_worker.validate_intent_envelope(valid, current_revision=41)["ok"] is True
    # Stale revision rejected
    assert director_worker.validate_intent_envelope(valid, current_revision=42)["error_code"] == "stale_revision"
    # Protected track violation rejected
    bad_prot = {**valid, "actions": [{"op": "set_macro", "track": "kick01", "name": "brightness", "normalized_delta": 0.2}]}
    assert director_worker.validate_intent_envelope(bad_prot, current_revision=41)["error_code"] == "protected_track_violation"
    # Unknown field rejected
    bad_extra = {**valid, "exec_shell": "rm -rf /"}
    assert director_worker.validate_intent_envelope(bad_extra, current_revision=41)["ok"] is False


def test_song_plan_and_onset_precision_recall() -> None:
    plan = director_worker.generate_editable_song_plan()
    assert len(plan["sections"]) == 8
    assert plan["mode"] == "editable_first"

    sr = 48000
    sig = np.zeros(sr * 2, dtype=np.float64)
    gt = [0.0, 0.5, 1.0, 1.5]
    for t0 in gt:
        idx = int(t0 * sr)
        tt = np.arange(int(0.15 * sr)) / sr
        sig[idx : idx + tt.size] += 0.8 * np.sin(2 * np.pi * 110.0 * tt) * np.exp(-tt / 0.04)
    det = analysis_worker.extract_onsets_and_midi(sig, sr)
    scores = analysis_worker.evaluate_onset_precision_recall(det["onsets_sec"], gt, tolerance_sec=0.05)
    assert scores["f1"] >= 0.75


def test_sample_retrieval_benchmark() -> None:
    b = analysis_worker.benchmark_sample_retrieval()
    assert b["ok"] is True
    assert b["corpus_size"] == 24
    assert b["recall_at_5"] >= 0.75


def test_lab_pytorch_cnn_zero_leakage_and_learn_catalog() -> None:
    res = lab_learn_worker.run_clipping_experiment(epochs=10, seed=2026)
    assert res["ok"] is True
    assert res["leakage_verified"] is True
    assert res["cnn_accuracy"] >= 0.65
    cat = lab_learn_worker.get_learn_and_career()
    assert len(cat["units"]) == 6
    assert len(cat["career_roles"]) == 11
    assert len(cat["assignments"]) == 3
