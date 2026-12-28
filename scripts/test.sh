#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT_DIR/build"

echo "=== Running AETHER DAW 3 Native Tests (Gates 0–6) ==="
"$BUILD_DIR/test_gates_0_to_2"
(cd "$ROOT_DIR" && "$BUILD_DIR/test_gates_3_to_6")

echo "=== Running Out-of-Process Plugin Scanner Smoke ==="
"$BUILD_DIR/aether_plugin_scanner" --all | head -c 500
echo ""

if [[ -x "$ROOT_DIR/workers/.venv/bin/pytest" ]]; then
  echo "=== Running Isolated Python Worker Tests (Gates 7–8) ==="
  "$ROOT_DIR/workers/.venv/bin/pytest" "$ROOT_DIR/tests/test_workers.py" -v
  if [[ -f "$ROOT_DIR/tests/test_vocal_studio_e2e.py" ]]; then
    echo "=== Running Personal AI Vocal Studio 17-Step Real-Model E2E Tests ==="
    "$ROOT_DIR/workers/.venv/bin/pytest" "$ROOT_DIR/tests/test_vocal_studio_e2e.py" -v -s
  fi
fi

echo "=== ALL AETHER DAW 3 TESTS PASSED ==="
