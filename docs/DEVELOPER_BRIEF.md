# AETHER DAW 3 — Developer Brief & 90-Second Demo Script

## Overview
AETHER DAW 3 is a standalone native macOS arm64 C++20 DAW built specifically for Matt Pham (MVTT PHVM), featuring zero external subscriptions, strict realtime safety (zero allocations/locks/I/O on the CoreAudio callback), an out-of-process POSIX shared-memory plugin worker, and an isolated offline Python ML/analysis runtime.

## 90-Second Demo Script
- **0:00–0:15**: Open `AETHER.app`, show zero autoplay, click **Generate 4 Options** on `"tight dark pluck, short tail, wider above the bass"`.
- **0:15–0:45**: Hold **A / F / G** on the keyboard, sweep the luminous **XY Morph Orb**, lock **Envelope**, ask `"more glassy, same length"` and prove locked attack/release stayed identical.
- **0:45–1:05**: Switch to **Arrange** (divergent Energy cyan / Tension violet curves) and trigger **4-Way Deck** slots `0 / 1 / 2` aligned to bar phase.
- **1:05–1:20**: Click **Export** to write 24-bit WAV + Type 1 MIDI, then show the Ableton bar-1 handoff manifest and DAWproject XML roundtrip.
- **1:20–1:30**: Run `scripts/test.sh` proving `SIGKILL` plugin worker survival, `<= 0.2 LU` level match, and note the honest limitation (`faust` CLI and neural singing voicebank are optional/uninstalled).

## Three Unrevealed Engineering Assignments (Answers Hidden Until Asked)
1. Implement a sample-peak + RMS meter in C++20 with unit tests for silence, full-scale sine, and NaN rejection.
2. Diagnose and fix a 44.1 kHz vs 48 kHz sample-rate alignment drift bug across a 10-minute bounce.
3. Add an accessible keyboard shortcut for attenuation-only level-matched A/B audition with screen-reader label support.
