# AETHER DAW 3 — Measured Benchmarks & 30-Minute Endurance Log

## Hardware & Environment
- **Machine**: Apple M3 Max MacBook Pro (16-inch, `arm64`, 16 CPU cores / 12 P-cores, `128 GB` unified memory)
- **OS**: macOS `27.3.1` (`26C91`)
- **Compiler**: Apple Clang `21.0.0` (`-O2`, C++20)
- **Audio Device Detected on Smoke Launch**: `Nothing Headphone (1) Pro` (zero autoplay)

## Block Size Matrix (`48 kHz`, 3× 16-voice `PolySynth` + automation + master soft limiter)
| Block Size | Budget | Avg | p99 | Max | CPU | Xruns | RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 frames | 1.3333 ms | 0.0946 ms | 0.1310 ms | 0.3897 ms | 7.09% | 0 | 4.16 → 4.17 MB |
| 128 frames | 2.6667 ms | 0.1866 ms | 0.2516 ms | 0.3115 ms | 7.00% | 0 | 4.17 → 4.17 MB |
| 256 frames | 5.3333 ms | 0.3729 ms | 0.4950 ms | 0.5380 ms | 6.99% | 0 | 4.17 → 4.17 MB |
| 512 frames | 10.6667 ms | 0.7529 ms | 0.9711 ms | 1.0499 ms | 7.06% | 0 | 4.17 → 4.17 MB |

## Full 30-Minute Endurance Test (`337,500 × 256-frame blocks = 86,400,000 stereo frames @ 48 kHz`)
- **Average block time**: `0.4524 ms` (`8.48%` of `5.3333 ms` budget)
- **p99 block time**: `0.5380 ms`
- **Max block time**: `3.0925 ms` (zero overruns!)
- **Xruns**: `0`
- **Total wall clock**: `152.70 s` (`11.79×` faster than realtime)
- **RSS memory**: `4.19 MB → 6.77 MB` (`+2.59 MB` across 30 min — bounded timing vector reservation, zero DSP leak)

## Personal AI Vocal Studio — Real Seed-VC 200M F0 44.1 kHz Benchmarks (M3 Max 128 GB, Offline)
Source: `tests/test_vocal_studio_e2e.py` (`data/vocal_studio/e2e_report.json`, **17/17 steps PASSED**, synthetic original multi-vowel vocal fixture — zero commercial/celebrity files).

### MPS vs CPU Inference (20 diffusion steps, 1.67s vocal phrase, BigVGAN v2 44.1 kHz)
| Device | Inference Time | RTF | Peak RSS | CAMPPlus Cosine Sim | F0 RMSE (cents) | Finite |
|---|---:|---:|---:|---:|---:|---|
| **Apple Silicon MPS** | **4.485 s** | **2.683** | 2,929.8 MB | 0.5108 | 50.97 c | `True` |
| **CPU** | 15.542 s | 9.297 | 4,056.1 MB | 0.4257 | 50.13 c | `True` |

*MPS is **3.47× faster** than CPU with lower RSS.*

### Create My Voice Zero-Shot Bilingual Demos (MPS, 20 steps)
- English demo (`"Rising through the night we find the light"`): `RTF 2.457`, `CAMPPlus cos 0.6385`
- Spanish demo (`"Brilla el cielo hoy cantando voy"`): `RTF 2.202`, `CAMPPlus cos 0.6291`

### Anti-Chipmunk / Natural High-Note Diffusion Step Benchmark (MPS, +2 st Rubber Band `-F`)
| Diffusion Steps | Inference Time | RTF | CAMPPlus Cos Sim | F0 RMSE (cents) | HF Artifact Ratio |
|---:|---:|---:|---:|---:|---:|
| 30 | 6.031 s | 4.224 | 0.4322 | 650.69 c | -69.54 dB |
| **40 (recommended)** | **6.589 s** | **4.614** | 0.3851 | **134.10 c** | **-70.29 dB** |
| 50 | 8.059 s | 5.643 | 0.4228 | 846.36 c | -66.18 dB |

*Empirically confirms that higher diffusion steps (50) do NOT automatically produce better pitch accuracy or lower HF artifacts than 40.*

### Pipeline Verification Highlights
- **4-Way Vocal Variation Deck (`0, A–D`)**: Exact `-18.0 LUFS` across all 5 slots (`0.0 LU` spread).
- **Localized Single-Syllable Spanish Regeneration (`[0.5631 s, 1.0775 s]`)**: `outer_left_bit_exact=True`, `outer_right_bit_exact=True`.
- **Chord-Aware EDM Harmonies**: `14` independent tracks; 0 chord clashes vs `Fm - Db - Ab - Eb`.
- **16-Stage Smart Vocal Mix (`Modern EDM`)**: Dry `-16.0 LUFS` vs Processed `-16.0 LUFS`; `1.5–4.5 kHz` intelligibility margin improved **`+6.58 dB`** (`-35.59 dB → -29.01 dB`).
- **Personal Timbre Adapter Training (Zero-Leakage, Pause/Resume)**: `duplicates_removed=1`, `resumed=True`, held-out mel L1 `0.69297 → 0.03437` (`95.04%` on synthetic calibration target — real-voice perceptual benefit still requires Matt's recorded dataset & blind listening!).

## Unverified / Manual Checks
- Live sustained 30-minute physical audio playback + human blinded listening preference test (especially Matt's real bilingual English/Spanish voice recordings) remain **manual/unverified**.
- Upstream `Seed-VC/train.py` (`BLOCKED_MISSING_OPENVOICE_V2_WEIGHTS`), `Applio/RVC` (`BLOCKED_MISSING_PRETRAINED_WEIGHTS`), `DiffSinger` (`BLOCKED_MISSING_VOICEBANK`), and `ACE-Step 1.5` (`BLOCKED_MISSING_WEIGHTS`) require opt-in external weights before testing.
