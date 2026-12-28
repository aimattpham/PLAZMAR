#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:---check}"

echo "================================================================"
echo "AETHER DAW 3 — macOS Host & Isolated Setup ($MODE)"
echo "Workspace: $ROOT_DIR"
echo "================================================================"

echo "--- Hardware & OS ---"
sw_vers
echo "Arch: $(uname -m)"
MEM_BYTES="$(sysctl -n hw.memsize)"
MEM_GB="$((MEM_BYTES / 1024 / 1024 / 1024))"
echo "Unified Memory: ${MEM_GB} GB"
echo "CPU Cores: $(sysctl -n hw.ncpu) (Perf: $(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo '?'))"
df -h "$ROOT_DIR" | tail -n 1

echo "--- Toolchains ---"
for tool in clang++ cmake make swiftc pkg-config uv python3 ffmpeg sqlite3; do
  if command -v "$tool" >/dev/null 2>&1; then
    VER="$("$tool" --version 2>&1 | sed -n '1p' || true)"
    echo "  [OK] $tool -> $VER"
  else
    echo "  [MISSING] $tool"
  fi
done
if command -v faust >/dev/null 2>&1; then
  echo "  [OK] faust -> $(faust --version 2>&1 | head -n 1)"
else
  echo "  [OPTIONAL/MISSING] faust compiler not installed (safe native DSP graph stays active)"
fi

echo "--- Native Audio Libraries ---"
for lib in sndfile rubberband samplerate; do
  if pkg-config --exists "$lib" 2>/dev/null; then
    echo "  [OK] $lib $(pkg-config --modversion "$lib")"
  else
    echo "  [MISSING] $lib"
  fi
done

echo "--- Audio Devices (Read-Only) ---"
system_profiler SPAudioDataType 2>/dev/null | grep -E "Default (Input|Output)|SampleRate:|Output Channels:|Input Channels:|Manufacturer:" | head -n 30 || true

echo "--- Installed Audio Plugins (Read-Only Counts) ---"
echo "  AU (.component): $(ls /Library/Audio/Plug-Ins/Components 2>/dev/null | wc -l | tr -d ' ') system, $(ls "$HOME/Library/Audio/Plug-Ins/Components" 2>/dev/null | wc -l | tr -d ' ') user"
echo "  VST3 (.vst3):    $(ls /Library/Audio/Plug-Ins/VST3 2>/dev/null | wc -l | tr -d ' ') system, $(ls "$HOME/Library/Audio/Plug-Ins/VST3" 2>/dev/null | wc -l | tr -d ' ') user"
echo "  CLAP (.clap):    $(ls /Library/Audio/Plug-Ins/CLAP 2>/dev/null | wc -l | tr -d ' ') system, $(ls "$HOME/Library/Audio/Plug-Ins/CLAP" 2>/dev/null | wc -l | tr -d ' ') user"

echo "--- Read-Only Model Cache Inventory ---"
echo "  HF_HOME: ${HF_HOME:-unset}"
if [[ -d "$HOME/.cache/huggingface/hub" ]]; then
  for d in "$HOME/.cache/huggingface/hub"/models--*; do
    [[ -d "$d" ]] || continue
    SZ="$(du -sh "$d" 2>/dev/null | awk '{print $1}' || echo '?')"
    SNAP_COUNT="$(find "$d/snapshots" -mindepth 1 -maxdepth 1 2>/dev/null | wc -l | tr -d ' ' || echo '0')"
    echo "  - $(basename "$d") (snapshots=$SNAP_COUNT, disk=$SZ)"
  done
else
  echo "  (no ~/.cache/huggingface/hub)"
fi
if [[ -d "$HOME/models" ]]; then
  echo "  ~/models entries: $(ls "$HOME/models" 2>/dev/null | tr '\n' ' ')"
fi

if [[ "$MODE" == "--check" ]]; then
  echo "--- Check Complete (Zero external files modified) ---"
  exit 0
fi

if [[ "$MODE" == "--setup-workers" ]]; then
  echo "--- Setting up isolated offline Python runtime in workers/.venv ---"
  if [[ ! -d "$ROOT_DIR/workers/.venv" ]]; then
    uv venv "$ROOT_DIR/workers/.venv" --python /opt/homebrew/bin/python3.12
  fi
  uv pip install --offline --python "$ROOT_DIR/workers/.venv/bin/python" \
    numpy scipy soundfile librosa pydantic pytest torch || {
      echo "[WARN] Full offline wheel set unavailable; installing core offline subset..."
      uv pip install --offline --python "$ROOT_DIR/workers/.venv/bin/python" \
        numpy scipy soundfile pydantic pytest
    }
  echo "[OK] Isolated worker environment ready at $ROOT_DIR/workers/.venv"
  exit 0
fi

echo "Usage: $0 [--check | --setup-workers]"
exit 1
