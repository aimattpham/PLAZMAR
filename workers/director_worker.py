"""Gate 4 & 7 Director & Intent Contract v1 validator (shared Pydantic schema matching C++ domain/intent_schema.hpp)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class IntentActionV1(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["set_macro", "add_ducker", "lock_group", "select_recipe", "set_eq", "add_track", "generate_notes"]
    track: str = ""
    detector: str = ""
    name: str = ""
    max_reduction_db: Optional[float] = Field(default=None, ge=0.0, le=24.0)
    normalized_delta: Optional[float] = Field(default=None, ge=-1.0, le=1.0)


class IntentScopeV1(BaseModel):
    model_config = ConfigDict(extra="forbid")
    from_bar: int = Field(ge=1)
    end_bar_exclusive: int = Field(gt=1)


class IntentLimitsV1(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_count: int = Field(default=4, ge=1, le=8)
    max_refinements: int = Field(default=2, ge=0, le=4)


class IntentEnvelopeV1(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = 1
    request_id: str = Field(min_length=1)
    base_revision: int = Field(ge=0)
    mode: Literal["explain", "preview", "commit"] = "preview"
    scope: IntentScopeV1
    read_only_tracks: List[str] = Field(default_factory=list)
    actions: List[IntentActionV1] = Field(default_factory=list)
    limits: IntentLimitsV1 = Field(default_factory=IntentLimitsV1)


def validate_intent_envelope(raw: Dict[str, Any], current_revision: int) -> Dict[str, Any]:
    try:
        env = IntentEnvelopeV1.model_validate(raw)
    except Exception as exc:
        return {"ok": False, "error_code": "schema_invalid", "error_message": str(exc)}
    if env.base_revision != current_revision:
        return {"ok": False, "error_code": "stale_revision", "error_message": f"Expected rev {current_revision}, got {env.base_revision}."}
    if env.scope.end_bar_exclusive <= env.scope.from_bar:
        return {"ok": False, "error_code": "invalid_bar_range", "error_message": "end_bar_exclusive must exceed from_bar."}
    locked = set(env.read_only_tracks)
    for act in env.actions:
        if act.track and act.track in locked:
            return {"ok": False, "error_code": "protected_track_violation", "error_message": f"Track '{act.track}' is read-only."}
        if act.op == "add_ducker" and act.detector and act.detector == act.track:
            return {"ok": False, "error_code": "sidechain_cycle", "error_message": "Self-sidechain cycle rejected."}
    return {"ok": True, "envelope": env.model_dump()}


def generate_editable_song_plan(style: str = "melodic_techno", bpm: float = 128.0, key: str = "F minor") -> Dict[str, Any]:
    """Editable-first 8-section SongPlan with divergent Energy & Tension curves."""
    sections = [
        {"name": "Intro", "bars": 16, "energy": 0.25, "tension": 0.20, "cue": "only hats + airy pad"},
        {"name": "Lift", "bars": 16, "energy": 0.55, "tension": 0.60, "cue": "open filter, introduce motif"},
        {"name": "Tension", "bars": 8, "energy": 0.65, "tension": 0.92, "cue": "snare roll + high-pass bass"},
        {"name": "Fakeout", "bars": 4, "energy": 0.12, "tension": 0.96, "cue": "cut reverb before impact"},
        {"name": "Drop", "bars": 16, "energy": 0.95, "tension": 0.30, "cue": "full kick + mono sub + lead"},
        {"name": "Breakdown", "bars": 16, "energy": 0.35, "tension": 0.55, "cue": "keep vocal motif + pad"},
        {"name": "Second Drop", "bars": 16, "energy": 0.98, "tension": 0.25, "cue": "brighter lead + garage bounce"},
        {"name": "Outro", "bars": 16, "energy": 0.20, "tension": 0.10, "cue": "DJ mix-out drums"},
    ]
    return {
        "mode": "editable_first",
        "style": style,
        "bpm": bpm,
        "key": key,
        "meter": "4/4",
        "sections": sections,
        "voice_led_harmonies": [
            {"id": "h1", "chords": ["Fm", "Db", "Ab", "Eb"], "cue": "Euphoric anthem lift"},
            {"id": "h2", "chords": ["Fm", "Eb", "Db", "C7"], "cue": "Dark hypnotic tension"},
            {"id": "h3", "chords": ["Fm", "Ab", "Bbm", "Eb"], "cue": "Bittersweet driving nostalgia"},
        ],
    }
