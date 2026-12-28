#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_BIN="$ROOT_DIR/build/AETHER.app/Contents/MacOS/AETHER"

if [[ "${1:-}" == "--smoke" ]]; then
  exec "$APP_BIN" --smoke
fi

echo "[AETHER DAW 3] Launching $ROOT_DIR/build/AETHER.app"
open "$ROOT_DIR/build/AETHER.app"
