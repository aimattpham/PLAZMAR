"""Persistent Vocal Studio Project Session (Save, Close, Reopen & Exact Recovery)."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from vocal_studio import SESSIONS_DIR
from vocal_studio.controls_variations import DEFAULT_CONTROLS


class VocalStudioSession:
    def __init__(self, project_dir: str | Path) -> None:
        self.project_dir = Path(project_dir)
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.project_dir / "vocal_studio_state.json"
        self.state: Dict[str, Any] = self._default_state()
        if self.state_file.exists():
            self.load()

    def _default_state(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "project_dir": str(self.project_dir),
            "bpm": 128.0,
            "key_root": "F",
            "scale": "minor",
            "chord_progression": ["Fm", "Db", "Ab", "Eb"],
            "active_profile_id": None,
            "creation_mode": "sing_it_for_me",
            "spanish_target": "latam_neutral",
            "lyrics": "Into the light we rise tonight / Brilla la noche en mi corazón",
            "midi_notes": [],
            "pronunciation_overrides": {},
            "controls": copy.deepcopy(DEFAULT_CONTROLS),
            "locks": {"melody": False, "words": True, "timing": False, "pronunciation": False, "identity": True},
            "active_deck_slot": "0",
            "variations": {},
            "takes": [],
            "harmony_tracks": [],
            "range_profile": None,
            "mix_preset_id": "modern_edm",
            "mix_result": None,
            "instrumental_wav": None,
            "undo_stack": [],
            "updated_at": time.time(),
        }

    def snapshot_undo(self, reason: str = "edit") -> None:
        snap = {
            "reason": reason,
            "controls": copy.deepcopy(self.state["controls"]),
            "locks": copy.deepcopy(self.state["locks"]),
            "lyrics": self.state["lyrics"],
            "midi_notes": copy.deepcopy(self.state["midi_notes"]),
            "pronunciation_overrides": copy.deepcopy(self.state["pronunciation_overrides"]),
            "mix_preset_id": self.state["mix_preset_id"],
        }
        stack = self.state.setdefault("undo_stack", [])
        stack.append(snap)
        if len(stack) > 32:
            del stack[0]

    def undo(self) -> Dict[str, Any]:
        stack = self.state.get("undo_stack", [])
        if not stack:
            return {"ok": False, "error": "Nothing to undo"}
        snap = stack.pop()
        for k in ("controls", "locks", "lyrics", "midi_notes", "pronunciation_overrides", "mix_preset_id"):
            if k in snap:
                self.state[k] = snap[k]
        self.save()
        return {"ok": True, "undid": snap.get("reason"), "state": self.state}

    def save(self) -> Path:
        self.state["updated_at"] = time.time()
        tmp = self.state_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        tmp.replace(self.state_file)
        return self.state_file

    def load(self) -> Dict[str, Any]:
        self.state = json.loads(self.state_file.read_text(encoding="utf-8"))
        return self.state


def get_default_session() -> VocalStudioSession:
    return VocalStudioSession(SESSIONS_DIR / "default_project")
