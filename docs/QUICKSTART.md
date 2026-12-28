# AETHER DAW 3 — 5-Minute Musician Quickstart

## Launch
```bash
bash "/Users/mattpham/Desktop/AI Apps/AetherDAW/scripts/run.sh"
```
*(Zero autoplay. Zero login. Zero subscriptions. Zero internet required.)*

## Create Your First Sound in Under 5 Clicks
1. Open `AETHER.app` — you land directly on **Sound Sculptor** with the prompt bar pre-filled: `"tight dark pluck, short tail, wider above the bass"`.
2. Click **Generate 4 Options** — AETHER builds **Close**, **Contrasting**, **Bold**, and **Experimental** patches on the real native CoreAudio synth.
3. Hold any typing key (**A S D F G H J K**) and drag the **XY Morph Orb** or **Energy / Snap / Space / Movement** knobs to hear it evolve live.
4. Click **Envelope** under **Locks**, type `"more glassy, same length"`, and press **Enter** — the harmonic shimmer increases while your locked attack and release stay untouched.
5. Click **Export** in the top bar to write aligned 24-bit WAV + Type 1 MIDI to `~/Documents/AETHER_DAW_Sessions/export_latest/`.

## Safety Controls
- **Space**: Play / Pause (outside text entry)
- **Escape** or **PANIC**: Immediately release stuck MIDI notes and silence output
- **STOP AI**: Cancels pending AI plans without stopping your music
- **Quit**: `Cmd+Q` closes cleanly and releases CoreAudio immediately

## Personal AI Vocal Studio (Stage 5 — `Vocals`)
1. Switch to **5 · Vocals** on the left rail (100% offline, local Seed-VC 200M F0 44.1 kHz on M3 Max MPS).
2. Click **1. Create My Voice** to build a local zero-shot voice profile (with original English + Spanish singing demos), or use the **Bilingual Curriculum** (`Quick Start`, `Standard`, `Advanced`) to record your own dry takes.
3. Edit English, Spanish, or bilingual lyrics and click **3. Create Melody** (4 original contours) → **4. Generate Singing** to render and audition directly through native CoreAudio (zero WebAudio!).
4. Use **Render A–D** in the bottom **4-Way Deck** to compare loudness-matched performances (`-18.0 LUFS`), **Apply** natural-language tweaks (e.g. `"Make the Spanish pronunciation clearer"`), and click **Natural / Modern EDM / Festival** to audition the 16-stage non-destructive vocal mix.
5. Check **Backend Diagnostics** in the left rail for honest availability status of optional engines (`Applio/RVC`, `DiffSinger`, `ACE-Step 1.5`, upstream `Seed-VC` full fine-tune).

## Troubleshooting
- Run `bash scripts/setup_mac.sh --check` for read-only diagnostics of hardware, compilers, audio devices, plugins, and caches.
- Run `bash scripts/test.sh` to re-verify all native and Python checks.
