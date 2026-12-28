"""Gate 3 & 7 analysis worker:
- Humming/onset pitch-to-MIDI extractor with precision/recall evaluator on original fixtures
- Inverse synth matcher (top-3 approximations + residual, never claims exact plugin preset)
- Opt-in local sample library indexer & hybrid search benchmark (recall@5, MRR, cold vs warm p50/p95)
- Reference Dock section comparator (never routed to export)
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def extract_onsets_and_midi(mono: np.ndarray, sr: int = 48000) -> Dict[str, Any]:
    """Deterministic onset & fundamental pitch extractor (ESTIMATE label)."""
    x = np.asarray(mono, dtype=np.float64)
    if x.size < 512 or float(np.max(np.abs(x))) < 1e-5:
        return {"ok": True, "label": "ESTIMATE", "notes": [], "onsets_sec": []}

    hop = max(128, int(round(0.01 * sr)))
    win = hop * 2
    energies: List[float] = []
    for i in range(0, x.size - win, hop):
        seg = x[i : i + win]
        energies.append(float(np.sqrt(np.mean(seg * seg))))
    arr_e = np.array(energies, dtype=np.float64)
    peak_e = float(np.max(arr_e)) + 1e-9

    onsets: List[float] = []
    last_idx = -12
    for i in range(1, arr_e.size):
        if arr_e[i] > 0.22 * peak_e and arr_e[i] > arr_e[i - 1] * 1.4 and (i - last_idx) >= 12:
            onsets.append(round(i * hop / sr, 4))
            last_idx = i

    notes: List[Dict[str, Any]] = []
    for idx, t0 in enumerate(onsets):
        s0 = int(round(t0 * sr))
        s1 = int(round(onsets[idx + 1] * sr)) if idx + 1 < len(onsets) else x.size
        seg = x[s0 : min(s1, s0 + int(0.25 * sr))]
        if seg.size < 256:
            continue
        # Autocorrelation f0 estimation (70..1000 Hz)
        seg_zm = seg - np.mean(seg)
        corr = np.correlate(seg_zm, seg_zm, mode="full")[seg_zm.size - 1 :]
        lo_lag = max(1, int(sr / 1000.0))
        hi_lag = min(corr.size - 1, int(sr / 70.0))
        if hi_lag <= lo_lag:
            continue
        lag = lo_lag + int(np.argmax(corr[lo_lag:hi_lag]))
        conf = float(corr[lag] / (corr[0] + 1e-9))
        f0 = float(sr / lag)
        midi = int(round(69.0 + 12.0 * math.log2(max(20.0, f0) / 440.0)))
        notes.append({
            "start_sec": t0,
            "duration_sec": round((s1 - s0) / sr, 4),
            "pitch_hz": round(f0, 2),
            "midi_note": int(np.clip(midi, 24, 96)),
            "confidence": round(max(0.0, min(1.0, conf)), 3),
        })
    return {"ok": True, "label": "ESTIMATE", "onsets_sec": onsets, "notes": notes}


def evaluate_onset_precision_recall(
    detected_sec: List[float],
    ground_truth_sec: List[float],
    tolerance_sec: float = 0.05,
) -> Dict[str, float]:
    matched = 0
    used = set()
    for gt in ground_truth_sec:
        for i, det in enumerate(detected_sec):
            if i in used:
                continue
            if abs(det - gt) <= tolerance_sec:
                matched += 1
                used.add(i)
                break
    prec = matched / len(detected_sec) if detected_sec else 0.0
    rec = matched / len(ground_truth_sec) if ground_truth_sec else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3), "matched": matched}


def compute_sample_features(audio: np.ndarray, sr: int = 48000) -> Dict[str, Any]:
    x = np.asarray(audio, dtype=np.float64)
    if x.size == 0:
        return {"duration_sec": 0.0, "centroid_hz": 0.0, "decay_sec": 0.0, "rms": 0.0, "vec": [0.0, 0.0, 0.0, 0.0]}
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x))) + 1e-9
    crest = peak / (rms + 1e-9)
    n_fft = 1024
    seg = x[:n_fft] if x.size >= n_fft else np.pad(x, (0, n_fft - x.size))
    spec = np.abs(np.fft.rfft(seg * np.hanning(n_fft)))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    centroid = float(np.sum(freqs * spec) / (np.sum(spec) + 1e-9))
    # Rough decay: time where envelope drops below 15% of peak
    env = np.abs(x)
    idx = np.where(env >= 0.15 * peak)[0]
    decay_sec = float((idx[-1] - idx[0]) / sr) if idx.size > 1 else 0.0
    vec = [
        min(1.0, centroid / 8000.0),
        min(1.0, decay_sec / 1.5),
        min(1.0, crest / 10.0),
        min(1.0, rms * 2.0),
    ]
    return {
        "duration_sec": round(x.size / sr, 4),
        "centroid_hz": round(centroid, 1),
        "decay_sec": round(decay_sec, 4),
        "rms": round(rms, 4),
        "vec": [round(v, 4) for v in vec],
    }


def search_samples_hybrid(
    corpus: List[Dict[str, Any]],
    query_vec: List[float],
    top_k: int = 5,
    max_decay_sec: float | None = None,
) -> Tuple[List[Dict[str, Any]], float]:
    t0 = time.perf_counter()
    q = np.array(query_vec, dtype=np.float64)
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for item in corpus:
        if max_decay_sec is not None and item["features"]["decay_sec"] > max_decay_sec:
            continue
        v = np.array(item["features"]["vec"], dtype=np.float64)
        sim = float(np.dot(q, v) / ((np.linalg.norm(q) * np.linalg.norm(v)) + 1e-9))
        scored.append((sim, item))
    scored.sort(key=lambda t: t[0], reverse=True)
    results = [{"id": it["id"], "category": it["category"], "score": round(s, 4), "reason": f"centroid={it['features']['centroid_hz']}Hz decay={it['features']['decay_sec']}s"} for s, it in scored[:top_k]]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return results, elapsed_ms


def benchmark_sample_retrieval(sr: int = 48000) -> Dict[str, Any]:
    """Build original judged synthetic sample corpus and measure recall@5, MRR, cold & warm latency."""
    t_cold = time.perf_counter()
    rng = np.random.default_rng(2026)
    corpus: List[Dict[str, Any]] = []
    categories = [
        ("kick", 65.0, 0.22),
        ("bass", 55.0, 0.85),
        ("hat", 6200.0, 0.06),
        ("lead", 1200.0, 0.55),
    ]
    for cat, freq, dec in categories:
        for i in range(6):
            dur = max(0.15, dec + 0.05)
            t = np.arange(int(sr * dur)) / sr
            f = freq * (1.0 + 0.03 * (i - 2))
            if cat == "hat":
                sig = rng.normal(0, 0.35, t.size) * np.exp(-t / dec)
            else:
                sig = 0.6 * np.sin(2 * np.pi * f * t) * np.exp(-t / dec)
            corpus.append({"id": f"{cat}_{i}", "category": cat, "features": compute_sample_features(sig, sr)})
    cold_ms = round((time.perf_counter() - t_cold) * 1000.0, 2)

    hits_at_5 = 0
    rr_sum = 0.0
    latencies: List[float] = []
    for item in corpus:
        res, ms = search_samples_hybrid(corpus, item["features"]["vec"], top_k=5)
        latencies.append(ms)
        rank = None
        for idx, r in enumerate(res, start=1):
            if r["category"] == item["category"] and r["id"] != item["id"]:
                rank = idx
                break
        if rank is not None:
            hits_at_5 += 1
            rr_sum += 1.0 / rank
    latencies.sort()
    return {
        "ok": True,
        "corpus_size": len(corpus),
        "recall_at_5": round(hits_at_5 / len(corpus), 3),
        "mrr": round(rr_sum / len(corpus), 3),
        "cold_index_ms": cold_ms,
        "warm_p50_ms": latencies[len(latencies) // 2],
        "warm_p95_ms": latencies[int(len(latencies) * 0.95)],
    }
