"""Thread-safe out-of-process client for the GPLv3 Seed-VC 200M F0 44.1 kHz daemon.

Integrates with workers/supervisor.py for:
- Lazy model loading & automatic idle unloading
- 60% physical RAM soft cap & single heavy-model reservation (~3.5 GB)
- Stop AI cancellation epoch (never touches real-time playback)
- SHA256 render cache under data/vocal_studio/cache/renders/
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

WORKERS_DIR = Path(__file__).resolve().parents[1]
if str(WORKERS_DIR) not in sys.path:
    sys.path.insert(0, str(WORKERS_DIR))

from supervisor import WorkerSupervisor
from vocal_studio import CACHE_DIR, TMP_DIR
from vocal_studio.audio_utils import assert_authorized_audio_path, sha256_file

SEED_VC_PYTHON = Path("/Users/mattpham/local-ai/seed-vc/.venv/bin/python")
SEED_VC_SCRIPT = Path(__file__).resolve().parent / "seed_vc_subprocess.py"
MODEL_ID = "seed_vc_200m_f0_44k"
ESTIMATED_RAM_GB = 3.6


class SeedVCClient:
    def __init__(self, supervisor: Optional[WorkerSupervisor] = None, idle_timeout_sec: float = 180.0) -> None:
        self.supervisor = supervisor or WorkerSupervisor()
        self.idle_timeout_sec = idle_timeout_sec
        self._proc: Optional[subprocess.Popen[str]] = None
        self._lock = threading.RLock()
        self._last_used = 0.0

    def available(self) -> bool:
        return SEED_VC_PYTHON.exists() and SEED_VC_SCRIPT.exists()

    def _start_daemon_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        self._proc = subprocess.Popen(
            [str(SEED_VC_PYTHON), str(SEED_VC_SCRIPT), "--stdio-daemon", "--idle-timeout-sec", str(self.idle_timeout_sec)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )

    def _call(self, req: Dict[str, Any], timeout_sec: float = 180.0, use_supervisor_slot: bool = False) -> Dict[str, Any]:
        if not self.available():
            return {"ok": False, "error": f"Seed-VC Python runtime not found at {SEED_VC_PYTHON}"}

        epoch_at_start = self.supervisor.epoch()
        reserved = False
        if use_supervisor_slot:
            rsv = self.supervisor.reserve_model(MODEL_ID, ESTIMATED_RAM_GB)
            if not rsv["ok"]:
                return {"ok": False, "error": rsv["reason"]}
            reserved = True

        try:
            with self._lock:
                self._start_daemon_locked()
                assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                self._proc.stdin.write(json.dumps(req) + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
                self._last_used = time.time()
                if not line:
                    self.shutdown()
                    return {"ok": False, "error": "Seed-VC subprocess exited unexpectedly"}
                res = json.loads(line)
            if self.supervisor.epoch() != epoch_at_start:
                return {"ok": False, "canceled": True, "error": "Job canceled by Stop AI (late result discarded)"}
            return res
        except Exception as exc:
            self.shutdown()
            return {"ok": False, "error": f"SeedVCClient error: {type(exc).__name__}: {exc}"}
        finally:
            if reserved and use_supervisor_slot:
                self.supervisor.release_model(MODEL_ID, ESTIMATED_RAM_GB)

    def probe(self) -> Dict[str, Any]:
        return self._call({"cmd": "probe"}, use_supervisor_slot=False)

    def extract_embedding(
        self,
        reference_wavs: List[str | Path],
        output_embedding_npy: Optional[str | Path] = None,
        device: str = "mps",
    ) -> Dict[str, Any]:
        safe_refs = [str(assert_authorized_audio_path(p)) for p in reference_wavs]
        return self._call(
            {
                "cmd": "extract_embedding",
                "reference_wavs": safe_refs,
                "output_embedding_npy": str(output_embedding_npy) if output_embedding_npy else None,
                "device": device,
            },
            use_supervisor_slot=True,
        )

    def convert(
        self,
        source_wav: str | Path,
        reference_wavs: List[str | Path],
        output_wav: str | Path,
        *,
        device: str = "mps",
        diffusion_steps: int = 30,
        length_adjust: float = 1.0,
        inference_cfg_rate: float = 0.7,
        auto_f0_adjust: bool = False,
        semi_tone_shift: float = 0.0,
        f0_curve_override_hz: Optional[List[float]] = None,
        personal_adapter_path: Optional[str | Path] = None,
        save_mel_pair_pt: Optional[str | Path] = None,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        src_p = assert_authorized_audio_path(source_wav)
        ref_ps = [assert_authorized_audio_path(r) for r in reference_wavs]
        out_p = Path(output_wav)
        out_p.parent.mkdir(parents=True, exist_ok=True)

        # Deterministic SHA256 cache key
        cache_key_obj = {
            "src": sha256_file(src_p, 2_000_000),
            "refs": [sha256_file(r, 2_000_000) for r in ref_ps],
            "dev": device,
            "steps": diffusion_steps,
            "len": round(length_adjust, 4),
            "cfg": round(inference_cfg_rate, 4),
            "auto_f0": auto_f0_adjust,
            "shift": round(semi_tone_shift, 4),
            "f0_ov_len": len(f0_curve_override_hz) if f0_curve_override_hz else 0,
            "adapter": sha256_file(personal_adapter_path, 2_000_000) if (personal_adapter_path and Path(personal_adapter_path).exists()) else "",
        }
        cache_hash = hashlib.sha256(json.dumps(cache_key_obj, sort_keys=True).encode()).hexdigest()[:24]
        cached_wav = CACHE_DIR / f"svc_{cache_hash}.wav"
        cached_meta = CACHE_DIR / f"svc_{cache_hash}.json"

        if use_cache and not save_mel_pair_pt and cached_wav.exists() and cached_meta.exists():
            shutil.copy2(cached_wav, out_p)
            meta = json.loads(cached_meta.read_text(encoding="utf-8"))
            meta["output_wav"] = str(out_p)
            meta["cache_hit"] = True
            return meta

        req = {
            "cmd": "convert",
            "source_wav": str(src_p),
            "reference_wavs": [str(r) for r in ref_ps],
            "output_wav": str(out_p),
            "device": device,
            "diffusion_steps": int(diffusion_steps),
            "length_adjust": float(length_adjust),
            "inference_cfg_rate": float(inference_cfg_rate),
            "auto_f0_adjust": bool(auto_f0_adjust),
            "semi_tone_shift": float(semi_tone_shift),
            "f0_curve_override_hz": f0_curve_override_hz,
            "personal_adapter_path": str(personal_adapter_path) if personal_adapter_path else None,
            "save_mel_pair_pt": str(save_mel_pair_pt) if save_mel_pair_pt else None,
        }
        res = self._call(req, use_supervisor_slot=True)
        if res.get("ok") and use_cache and Path(out_p).exists():
            shutil.copy2(out_p, cached_wav)
            meta_to_store = {k: v for k, v in res.items()}
            cached_meta.write_text(json.dumps(meta_to_store, indent=2), encoding="utf-8")
            res["cache_hit"] = False
        return res

    def unload(self) -> Dict[str, Any]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return {"ok": True, "already_unloaded": True}
            return self._call({"cmd": "unload"}, use_supervisor_slot=False)

    def shutdown(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            if proc is not None and proc.poll() is None:
                try:
                    if proc.stdin:
                        proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                        proc.stdin.flush()
                    proc.wait(timeout=4.0)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=2.0)

    def benchmark_mps_vs_cpu(self, source_wav: str | Path, ref_wav: str | Path, diffusion_steps: int = 30) -> Dict[str, Any]:
        """Measure actual Seed-VC inference latency, RTF & memory on MPS vs CPU separately."""
        results: Dict[str, Any] = {}
        for dev in ("mps", "cpu"):
            out_wav = TMP_DIR / f"bench_{dev}_{diffusion_steps}.wav"
            res = self.convert(
                source_wav,
                [ref_wav],
                out_wav,
                device=dev,
                diffusion_steps=diffusion_steps,
                use_cache=False,
            )
            results[dev] = {
                "ok": res.get("ok", False),
                "device": res.get("device"),
                "duration_sec": res.get("duration_sec"),
                "load_sec": res.get("load_sec"),
                "inference_sec": res.get("inference_sec"),
                "rtf": res.get("rtf"),
                "rss_mb": res.get("rss_mb"),
                "campplus_cosine_similarity": res.get("campplus_cosine_similarity"),
                "f0_rmse_cents": res.get("f0_rmse_cents"),
                "finite": res.get("finite"),
            }
            if out_wav.exists():
                out_wav.unlink()
        return {"ok": all(v.get("ok") for v in results.values()), "steps": diffusion_steps, "devices": results}


_GLOBAL_CLIENT: Optional[SeedVCClient] = None


def get_seed_vc_client() -> SeedVCClient:
    global _GLOBAL_CLIENT
    if _GLOBAL_CLIENT is None:
        _GLOBAL_CLIENT = SeedVCClient()
    return _GLOBAL_CLIENT
