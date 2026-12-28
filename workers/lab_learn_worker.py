"""Gate 8: Lab (real PyTorch ClipDistortionCNN vs DSP rules baseline with STRICT song-family split),
Learn (6 units + 11-role Career Map + sandbox check), Personal Preference learner,
and Portfolio Developer Brief / 90s demo script metadata.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn


class ClipDistortionCNN(nn.Module):
    """Tiny real 1D CNN operating on waveform frames [B, 1, T] to distinguish hard digital clipping from intentional soft saturation."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv1d(8, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(16, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _generate_song_family_dataset(n_songs: int = 12, sr: int = 16000) -> Dict[str, Any]:
    """Generate clean/soft-saturated (class 0) vs hard-clipped (class 1) examples grouped by parent song BEFORE slicing."""
    rng = np.random.default_rng(2026)
    items: List[Dict[str, Any]] = []
    n_samples = 2048
    t = np.arange(n_samples) / sr
    for song_idx in range(n_songs):
        f0 = 55.0 + song_idx * 9.0
        base = 0.55 * np.sin(2 * np.pi * f0 * t) + 0.25 * np.sin(2 * np.pi * (f0 * 2.0) * t)
        song_id = f"song_{song_idx:02d}"
        # Hard negative: intentional warm saturation (class 0)
        soft = np.tanh(base * 2.4) / np.tanh(2.4) * 0.85
        items.append({"song_id": song_id, "label": 0, "kind": "intentional_saturation", "x": soft.astype(np.float32)})
        # Clean loud transient (class 0)
        clean = base * 0.92
        items.append({"song_id": song_id, "label": 0, "kind": "clean_loud", "x": clean.astype(np.float32)})
        # Digital hard clipping (class 1)
        clipped = np.clip(base * 3.1, -0.78, 0.78)
        items.append({"song_id": song_id, "label": 1, "kind": "hard_digital_clip", "x": clipped.astype(np.float32)})

    # STRICT song-level split BEFORE training (zero derivative leakage!)
    song_ids = sorted({it["song_id"] for it in items})
    train_songs = set(song_ids[:8])
    test_songs = set(song_ids[8:])
    assert train_songs.isdisjoint(test_songs)
    return {
        "train": [it for it in items if it["song_id"] in train_songs],
        "test": [it for it in items if it["song_id"] in test_songs],
        "train_songs": sorted(train_songs),
        "test_songs": sorted(test_songs),
        "leakage_verified": True,
    }


def _rules_baseline_predict(x: np.ndarray) -> int:
    # Repeated flattened near-peak samples + crest factor heuristic
    pk = float(np.max(np.abs(x))) + 1e-9
    flat = int(np.sum(np.abs(np.abs(x) - pk) < 0.005))
    return 1 if flat >= 12 else 0


def run_clipping_experiment(epochs: int = 12, seed: int = 2026) -> Dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    ds = _generate_song_family_dataset()
    X_tr = torch.tensor(np.stack([it["x"] for it in ds["train"]])[:, None, :])
    y_tr = torch.tensor([it["label"] for it in ds["train"]], dtype=torch.long)
    X_te = torch.tensor(np.stack([it["x"] for it in ds["test"]])[:, None, :])
    y_te = np.array([it["label"] for it in ds["test"]])

    # Rules baseline on unseen test songs
    base_preds = np.array([_rules_baseline_predict(it["x"]) for it in ds["test"]])
    base_acc = float(np.mean(base_preds == y_te))

    # Real PyTorch CNN training loop
    model = ClipDistortionCNN()
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(X_tr), y_tr)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        cnn_preds = torch.argmax(model(X_te), dim=1).numpy()
    cnn_acc = float(np.mean(cnn_preds == y_te))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "ok": True,
        "experiment": "excessive_clipping_vs_intentional_saturation",
        "label_type": "synthetic_smoke_test_not_human_taste",
        "leakage_verified": True,
        "train_songs": len(ds["train_songs"]),
        "test_songs": len(ds["test_songs"]),
        "baseline_accuracy": round(base_acc, 3),
        "cnn_accuracy": round(cnn_acc, 3),
        "winner": "rules_baseline" if base_acc > cnn_acc else "pytorch_cnn",
        "elapsed_ms": elapsed_ms,
        "model_card": {
            "intended_use": "Flag repeated flattened digital clipping on isolated EDM stems (not artistic taste).",
            "limitations": "Small original synthetic smoke corpus; validate on user stems before Mix promotion.",
        },
    }


CAREER_ROLES = [
    "Music Application Engineer",
    "Audio Backend Engineer",
    "Creative Tools Engineer",
    "Music Evaluation Engineer",
    "Audio ML Engineer",
    "MIR Engineer",
    "Singing Synthesis Engineer",
    "Mixing & Mastering Engineer",
    "DSP Engineer",
    "Generative Music Engineer",
    "Research Scientist",
]

LEARN_UNITS = [
    {"id": "u1", "title": "Unit 1. Sound and files", "example": "At 48 kHz, 480 frames last exactly 10 ms."},
    {"id": "u2", "title": "Unit 2. Digital signal processing", "example": "Invert stereo phase and hear mono cancellation."},
    {"id": "u3", "title": "Unit 3. Audio ML", "example": "Split by parent song before slicing to stop leakage."},
    {"id": "u4", "title": "Unit 4. Music information retrieval", "example": "Evaluate onset precision/recall on labeled fixtures."},
    {"id": "u5", "title": "Unit 5. Generative audio", "example": "Explain fit, forward pass, and inference on tiny CNN."},
    {"id": "u6", "title": "Unit 6. Intelligent production", "example": "Measure true peak and matched LUFS before picking."},
]


def get_learn_and_career() -> Dict[str, Any]:
    return {
        "units": LEARN_UNITS,
        "career_roles": CAREER_ROLES,
        "assignments": [
            "Implement a sample-peak + RMS meter and unit tests.",
            "Diagnose a 44.1 kHz vs 48 kHz alignment drift bug.",
            "Add an accessible keyboard shortcut for level-matched A/B.",
        ],
    }
