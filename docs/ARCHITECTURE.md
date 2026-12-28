# AETHER DAW 3 — System Architecture

## Core Principle: ONE Native Audio Engine
- All realtime synthesis, Morph Orb XY blending, transport, MIDI, recording, mixing, mastering, and offline renders execute inside the **single C++20 native engine** (`libaether_engine.a`).
- The macOS UI (`build/AETHER.app`, `NSApplication` + `WKWebView`) communicates with the in-process C++20 engine via `WKScriptMessageHandler` — **zero WebAudio playback**.

## Directory Boundaries
- `domain/` — Portable C++20 musical time (`960` PPQ ticks, piecewise tempo ramps & meter changes), versioned `v1` Intent Contract & offline prompt-to-sound compiler, SQLite WAL revision/branch store + DAWproject XML + Ableton handoff, and read-only local model registry.
- `engine/core/` — Lock-free `SpscQueue`, immutable `AtomicGraphSwapper` with topological sort & Plugin Delay Compensation (PDC), `TransportClock` (zero autoplay, 4-Way Live Variation Deck), crash-recoverable `ChunkRecorder` (monitor OFF default), BS.1770-4 / 4x true-peak `meters`, `libsndfile` + `ffmpeg` arg-array `audio_io` + Type 1 MIDI, and `CoreAudioHal`.
- `engine/instruments/` — 16-voice `PolySynth` (PolyBLEP + 2-op FM + mono sub + ZDF SVF + 8 macros + 16 original recipes + wavetable extractor), 4-corner `MorphOrb` + 6-family Patch Breeder + seeded Mutator, and `DrumLab` / `Euclidean` / `PocketLab`.
- `engine/effects/` — `dsp_blocks` (exact float bypass identity, kick/bass overlap + 3 reversible fixes, mono-sub stereo width, 4x true-peak limiter) and `custom_graph` (allowlisted typed neuro-comb FX + 9-test safety verifier).
- `host/` — Out-of-process `aether_plugin_scanner` (AU / VST3 arch check / CLAP) and `aether_plugin_worker` (POSIX `shm_open` isolated audio worker surviving `SIGKILL`).
- `workers/` — Isolated offline Python 3.12 runtime (`workers/.venv`): `supervisor.py` (60% RAM soft cap, single heavy-model mutex, auto-pause training, Stop AI epoch), `analysis_worker.py`, `director_worker.py`, `lab_learn_worker.py`, and `vocal_studio/` (Two-Stage SVC: Stage A articulatory bilingual guide + Stage B out-of-process GPLv3 Seed-VC 200M F0 44.1 kHz daemon via `/Users/mattpham/local-ai/seed-vc/.venv/bin/python`, 6 creation modes, curriculum, range discovery, guide matching, Applio probe, personal timbre adapter trainer, high-note engine, 12 emotion controls, localized bit-exact regen, chord-aware EDM harmonies, 16-stage vocal mixer, and persistent session recovery).
- `app/` — Native `macos_main.mm` shell (including lock-free atomic `VocalPreviewBuffer` for zero-WebAudio CoreAudio auditioning & async off-thread `vocalStudio` CLI dispatch), `aether_cli.cpp`, and machined obsidian `app/ui/` (integrated 4-zone Stage 5 Personal AI Vocal Studio).
