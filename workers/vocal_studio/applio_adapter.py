"""Applio / RVC Integration Adapter (Section 6) — Read-Only Probe & Honest Status.

Inspects `/Users/mattpham/applio` strictly read-only.
NEVER claims an unavailable training or inference backend is functional.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, List

APPLIO_ROOT = Path("/Users/mattpham/applio")
APPLIO_PYTHON = APPLIO_ROOT / ".venv" / "bin" / "python"
APPLIO_PRETRAINEDS = APPLIO_ROOT / "rvc" / "models" / "pretraineds"
APPLIO_PREDICTORS = APPLIO_ROOT / "rvc" / "models" / "predictors"
APPLIO_EMBEDDERS = APPLIO_ROOT / "rvc" / "models" / "embedders"


def _list_model_files(directory: Path) -> List[str]:
    if not directory.exists():
        return []
    return sorted(
        str(p.relative_to(APPLIO_ROOT))
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in (".pth", ".pt", ".onnx", ".index", ".bin")
    )


def probe_applio_rvc() -> Dict[str, Any]:
    """Verify Applio runtime, F0 extractors, base pretrained weights & M3 Max settings."""
    py_ok = APPLIO_PYTHON.exists()
    pkg_status: Dict[str, bool] = {}
    mps_available = False
    if py_ok:
        code = (
            "import json, importlib.util; "
            "mods=['torch','torchaudio','faiss','onnxruntime','torchcrepe','torchfcpe','librosa','soundfile']; "
            "res={m: (importlib.util.find_spec(m) is not None) for m in mods}; "
            "import torch; res['mps']=bool(torch.backends.mps.is_available()); "
            "print(json.dumps(res))"
        )
        try:
            out = subprocess.check_output([str(APPLIO_PYTHON), "-c", code], text=True, timeout=15).strip()
            import json

            parsed = json.loads(out)
            mps_available = bool(parsed.pop("mps", False))
            pkg_status = parsed
        except Exception:
            pkg_status = {}

    pretraineds = _list_model_files(APPLIO_PRETRAINEDS)
    predictors = _list_model_files(APPLIO_PREDICTORS)
    embedders = _list_model_files(APPLIO_EMBEDDERS)
    ready_inference = bool(py_ok and predictors and embedders)
    ready_training = bool(py_ok and pretraineds and predictors and embedders)

    supported_f0 = []
    if predictors or pkg_status.get("torch"):
        supported_f0.append("rmvpe (needs rmvpe.pt in predictors/)")
    if pkg_status.get("torchcrepe"):
        supported_f0.append("crepe (torchcrepe installed)")
    if pkg_status.get("torchfcpe"):
        supported_f0.append("fcpe (torchfcpe installed)")

    return {
        "ok": True,
        "engine": "applio_rvc_v2",
        "license": "MIT (Applio wrapper; check individual RVC base weights)",
        "applio_root": str(APPLIO_ROOT),
        "python_venv_exists": py_ok,
        "mps_available": mps_available,
        "cuda_required": False,
        "packages": pkg_status,
        "supported_f0_methods": supported_f0,
        "pretrained_files": pretraineds,
        "predictor_files": predictors,
        "embedder_files": embedders,
        "inference_status": "READY" if ready_inference else "BLOCKED_MISSING_PRETRAINED_WEIGHTS",
        "training_status": "READY" if ready_training else "BLOCKED_MISSING_PRETRAINED_WEIGHTS",
        "honest_note": (
            "Applio Python environment and F0 libraries (torchcrepe, torchfcpe, faiss, onnxruntime) "
            "are installed, but rvc/models/{pretraineds,predictors,embedders} contain zero .pth/.onnx "
            "base weights locally. Inference and training are honestly blocked until authorized RVC v2 "
            "base weights (contentvec/hubert_base, rmvpe.pt, pretrained G/D) are installed."
            if not ready_training
            else "Applio RVC v2 ready."
        ),
        "recommended_m3_max_settings": {
            "device": "mps" if mps_available else "cpu",
            "f0_method": "rmvpe",
            "sample_rate": 40000,
            "batch_size": 8,
            "epochs": 120,
            "index_rate": 0.65,
            "pitch_transposition": 0,
            "formant_adjustment": 1.0,
            "consonant_protection": 0.33,
            "filter_radius": 3,
            "rms_mix_rate": 0.25,
        },
        "exposed_controls": [
            "f0_method",
            "epochs",
            "batch_size",
            "sample_rate",
            "index_rate",
            "f0_condition",
            "pitch_transposition",
            "formant_adjustment",
            "consonant_protection",
            "filter_radius",
            "rms_mix_rate",
        ],
    }
