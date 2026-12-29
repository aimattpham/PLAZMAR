# PLAZMAR — Native C++20 Real-Time Audio Engine & AI-Assisted DAW

Standalone, private macOS digital audio workstation built around a **single native C++20 CoreAudio engine**, lock-free real-time audio path, prompt-to-editable-sound synthesis, XY Morph Orb, isolated plugin hosting, local offline **Seed-VC 200M F0 44.1 kHz Personal AI Vocal Studio**, and a loopback HTTP + SSE **dual-view live sync bridge** (`127.0.0.1:41937`).

- **Zero required subscriptions**, **zero paid cloud APIs**, **zero autoplay**, **zero WebAudio playback** inside the native app.
- Optimized for Apple Silicon (**M3 Max, 128 GB unified memory, macOS arm64**).

## Architecture

```mermaid
flowchart LR
  subgraph Views["Dual Live-Synced Views (Single UI Source: app/ui/)"]
    WK["Standalone AETHER.app (WKWebView)"]
    EMB["Embedded MvttGPT AI DAW Studio (iframe)"]
  end

  subgraph Bridge["Loopback Sync Bridge (127.0.0.1:41937)"]
    HTTP["POST /api/cmd · GET /api/state · GET /ui/*"]
    SSE["GET /api/events (SSE telemetry + stateSync)"]
  end

  subgraph RT["Native C++20 CoreAudio Engine (Real-Time Safe)"]
    HAL["CoreAudioHal (48 kHz / 256f)"]
    SYN["16-Voice PolySynth + MorphOrb"]
    VBUF["Atomic StereoBuffer Vocal Preview"]
    TR["TransportClock + 4-Way Deck + PDC Graph"]
  end

  subgraph OffThread["Isolated Off-Thread Workers"]
    PLG["aether_plugin_worker (POSIX shm_open)"]
    SVC["Seed-VC 200M F0 44.1k (GPLv3 subprocess)"]
    PY["Vocal Studio / Curriculum / Mixer / Lab"]
  end

  WK <--> HTTP
  EMB <--> HTTP
  SSE --> WK
  SSE --> EMB
  HTTP --> RT
  PY --> VBUF
  SVC --> PY
  TR --> PLG
```

## Real Verified Benchmarks (Apple M3 Max, `arm64`, macOS `27.3.1`)

### CoreAudio Engine Block-Size Matrix (`48 kHz`, 3× 16-voice `PolySynth` + automation + master limiter)
| Block Size | Budget | Avg | p99 | Max | CPU | Xruns |
|---:|---:|---:|---:|---:|---:|---:|
| 64 frames | 1.3333 ms | 0.0946 ms | 0.1310 ms | 0.3897 ms | 7.09% | 0 |
| 128 frames | 2.6667 ms | 0.1866 ms | 0.2516 ms | 0.3115 ms | 7.00% | 0 |
| 256 frames | 5.3333 ms | 0.3729 ms | 0.4950 ms | 0.5380 ms | 6.99% | 0 |
| 512 frames | 10.6667 ms | 0.7529 ms | 0.9711 ms | 1.0499 ms | 7.06% | 0 |

### 30-Minute Endurance Run (`337,500 × 256-frame blocks = 86,400,000 stereo frames @ 48 kHz`)
- **Avg block time**: `0.4524 ms` (`8.48%` of `5.3333 ms` budget) · **p99**: `0.5380 ms` · **Max**: `3.0925 ms`
- **Xruns**: `0` · **Wall clock**: `152.70 s` (`11.79×` realtime) · **RSS**: `4.19 MB → 6.77 MB`

### Personal AI Vocal Studio (`Seed-VC 200M F0 44.1 kHz` + BigVGAN v2, Offline)
- **MPS vs CPU (20 diffusion steps, 1.67 s clip)**: MPS **`4.485 s` (`RTF 2.683`, `2,929.8 MB` RSS)** vs CPU `15.542 s` (`RTF 9.297`, `4,056.1 MB` RSS) — **3.47× faster on MPS**.
- **High-Note Step Ablation (30 / 40 / 50 steps, +2 st Rubber Band `-F`)**: Empirical best **40 steps** (`F0 RMSE 134.10 c`, `HF ratio -70.29 dB`, `RTF 4.614`).
- **4-Way Vocal Deck (`0, A–D`)**: Exact `-18.0 LUFS` across all 5 slots (`0.0 LU` spread).
- **Localized Single-Syllable Spanish Regen**: Bit-exact outer preservation (`outer_left_bit_exact=true`, `outer_right_bit_exact=true`).
- **16-Stage Smart Vocal Mix (`Modern EDM`)**: `+6.58 dB` presence margin (`1.5–4.5 kHz`, loudness-matched `-16.0 LUFS`).

## Verified Test Gates
- `test_gates_0_to_2` — **PASS** (calibration tone, LUFS, formats, prompt-to-4-candidates, locks, SQLite WAL undo/redo/branches, crash-recoverable recorder, 512f PDC, cycle rejection)
- `test_gates_3_to_6` — **PASS** (16 recipes, Morph Orb, Drum Lab, Euclidean, `[33,49)` = 1,440,000f, 4-Way Deck, float bypass identity, `-1.0 dBTP` limiter, custom DSP graph, DAWproject XML, Ableton handoff, POSIX `shm_open` worker surviving `SIGKILL`)
- `tests/test_workers.py` — **5/5 PASS** (60% RAM cap, Stop AI epoch, shared `v1` Intent Schema, onset precision/recall, sample retrieval, PyTorch CNN zero-leakage)
- `tests/test_vocal_studio_e2e.py` — **17/17 Steps PASS** (real offline Seed-VC inference)

## Build, Test & Launch
```bash
bash scripts/setup_mac.sh --check   # Read-only toolchain, audio device & cache check
bash scripts/build.sh               # Build arm64 C++20 engine + ad-hoc signed build/AETHER.app
bash scripts/test.sh                # Run native Gates 0–6, scanner, Python workers & 17-step Vocal Studio E2E
bash scripts/run.sh                 # Launch standalone AETHER.app (zero autoplay)
bash scripts/run.sh --smoke         # Headless smoke verification
bash scripts/benchmark.sh           # 30-minute endurance benchmark
```

### Dual-View Sync Bridge Endpoints (`127.0.0.1:41937`)
- `GET /api/health` — engine metadata, device, port, `ui_dir`, revision
- `GET /api/state` — full live snapshot (`active_recipe_id`, `patch`, `morph_xy`, `locks`, `playing`, `deck_slot`, `revision`)
- `POST /api/cmd` — unified command dispatcher shared with `WKWebView`
- `POST /api/window/focus` — pop out / focus the native `NSWindow` (even if started with `--headless`)
- `GET /api/events` — SSE stream (`stateSync`, `telemetry`, `candidates`, `vocalResult`, `toast`)
- `GET /ui/*` — live uncached UI assets served directly from `app/ui/`

## Repository Layout
- `app/` — `macos_main.mm`, `local_bridge_server.hpp`, `aether_cli.cpp`, `ui/`
- `domain/` — `musical_time`, `intent_schema`, `model_registry`, `project_store`
- `engine/` — `core/` (`hal_macos`, `audio_graph`, `transport`, `recorder`, `meters`, `audio_io`, `spsc_queue`), `instruments/` (`poly_synth`, `morph_orb`, `drum_pocket`), `effects/` (`dsp_blocks`, `custom_graph`)
- `host/` — `plugin_scanner.mm`, `plugin_worker.mm`, `plugin_protocol.hpp`
- `workers/` — `supervisor.py`, `analysis_worker.py`, `director_worker.py`, `lab_learn_worker.py`, `vocal_studio/`
- `docs/` — `STATUS.md`, `ARCHITECTURE.md`, `DECISIONS.md`, `LICENSES.md`, `BENCHMARKS.md`, `QUICKSTART.md`

## Honest Limitations
- `faust` compiler is absent locally (typed native DSP graph remains active).
- Optional external weights absent locally: `OpenVoiceV2`/`se_db.pt` (upstream Seed-VC `train.py`), `Applio/RVC` base `.pth`/`.onnx` weights, `DiffSinger` voicebank, `ACE-Step 1.5` snapshot.
- `Seed-VC` (GPL-3.0) runs strictly out-of-process; `Rubber Band 4.0.0` carries GPL-2.0/commercial terms. Review `docs/LICENSES.md` prior to distributing binaries.
- Live 30-minute physical-speaker playback and human blinded listening evaluations on Matt's recorded bilingual voice remain manual checks.
# PLAZMAR
