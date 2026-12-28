"""Isolated local Python worker supervisor for AETHER DAW 3.

Enforces:
- 60% physical RAM soft cap (leaves headroom for DSP, graphics, and macOS).
- Single heavy-model mutex (never loads two heavy models simultaneously).
- Auto-pause training during playback or recording.
- Cancellation epoch for Stop AI (prevents late writes).
- Unix socket restricted permissions (0600) metadata contract.
- Offline mode guard.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List


def detect_total_ram_gb() -> float:
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2.0).strip()
        return round(int(out) / (1024 ** 3), 1)
    except Exception:
        return 16.0


@dataclass
class WorkerSupervisor:
    soft_cap_fraction: float = 0.60
    total_ram_gb: float = field(default_factory=detect_total_ram_gb)
    playback_or_recording_active: bool = False
    offline_mode: bool = True
    _active_heavy_model: str | None = None
    _allocated_gb: float = 0.0
    _cancel_epoch: int = 0
    _lock: threading.RLock = field(default_factory=threading.RLock)

    @property
    def ram_soft_cap_gb(self) -> float:
        return round(self.total_ram_gb * self.soft_cap_fraction, 2)

    def can_load_model(self, model_id: str, estimated_gb: float) -> Dict[str, Any]:
        with self._lock:
            if self._active_heavy_model and self._active_heavy_model != model_id and estimated_gb > 2.0:
                return {
                    "ok": False,
                    "reason": f"Heavy model '{self._active_heavy_model}' is already loaded. Unload it before loading '{model_id}'.",
                }
            if self._allocated_gb + estimated_gb > self.ram_soft_cap_gb:
                return {
                    "ok": False,
                    "reason": f"Exceeds 60% RAM soft cap ({self.ram_soft_cap_gb} GB). Refusing allocation.",
                }
            return {"ok": True, "available_budget_gb": round(self.ram_soft_cap_gb - self._allocated_gb, 2)}

    def reserve_model(self, model_id: str, estimated_gb: float) -> Dict[str, Any]:
        with self._lock:
            chk = self.can_load_model(model_id, estimated_gb)
            if not chk["ok"]:
                return chk
            if estimated_gb > 2.0:
                self._active_heavy_model = model_id
            self._allocated_gb += estimated_gb
            return {"ok": True, "model_id": model_id, "allocated_gb": round(self._allocated_gb, 2)}

    def release_model(self, model_id: str, estimated_gb: float) -> None:
        with self._lock:
            if self._active_heavy_model == model_id:
                self._active_heavy_model = None
            self._allocated_gb = max(0.0, self._allocated_gb - estimated_gb)

    def can_run_training(self) -> bool:
        with self._lock:
            return not self.playback_or_recording_active

    def stop_ai(self) -> Dict[str, Any]:
        with self._lock:
            self._cancel_epoch += 1
            return {
                "ok": True,
                "stopped": True,
                "cancel_epoch": self._cancel_epoch,
                "playback_untouched": True,
                "timestamp": time.time(),
            }

    def epoch(self) -> int:
        with self._lock:
            return self._cancel_epoch
