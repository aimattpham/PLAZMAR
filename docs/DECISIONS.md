# AETHER DAW 3 — Engineering Decisions Log

## ADR-001: Single Native C++20 Engine + First-Party macOS Frameworks (No JUCE 8 Vendoring)
- **Date**: 2026-12-28
- **Decision**: Build `engine/` and `domain/` in portable C++20 (`CMake 4.5.1`, `Apple Clang++ 21.0.0`), paired with native macOS frameworks (`CoreAudio`, `AudioToolbox`/`AudioUnit`, `CoreMIDI`, `Accelerate`, `AppKit`, `WebKit`). Dynamically link preinstalled Homebrew `libsndfile 1.2.2`, `rubberband 4.0.0`, and system `sqlite3`.
- **Why**: JUCE 8 is not preinstalled locally and moved to AGPLv3 (not GPLv3) / paid commercial licensing. Using first-party macOS frameworks + portable C++20 keeps zero paid fees, zero multi-GB fetches, zero license ambiguity on JUCE 8, and maintains ONE authoritative realtime audio engine with zero WebAudio playback.
- **Revisit trigger**: Only if cross-platform Windows/Linux GUI packaging is requested later.

## ADR-002: Out-of-Process Plugin Scanner & Isolated Audio Worker
- **Decision**: Implement `aether_plugin_scanner` (disposable child process for AU, VST3 arch inspection, and CLAP descriptor scan) and `aether_plugin_worker` (POSIX `shm_open` shared-memory audio bridge with watchdog).
- **Why**: An isolated scanner alone does not protect live playback. If a hosted plugin crashes (`SIGKILL` / `SIGSEGV`), the main DAW transport keeps running and smoothly crossfades to delay-compensated dry (FX) or silence (instruments).

## ADR-003: FAUST Compiler Not Preinstalled → Safe Typed Native DSP Graph
- **Decision**: Implement the full typed custom DSP graph builder (with 9-test offline safety verifier, cycle/nonfinite/runaway-gain rejection, and isolated worker execution with dry/silence fallback). Leave optional external `faust` compilation explicitly disabled and reported as unavailable.
- **Why**: Spec prohibits auto-installing toolchains and requires falling back to the safe native graph when FAUST/WASM isolation is absent.

## ADR-004: Zero-Touch Read-Only Model Cache Reuse
- **Decision**: Never download, modify, move, or claim ownership of `~/.cache/huggingface/hub`, `~/models`, or `~/Audio-AI-Suite`. Report incomplete snapshots (`ACE-Step 1.5` has empty `snapshots/`) honestly as `UNAVAILABLE`.
- **Why**: Respects Matt's disk, privacy, and licensing boundaries.
