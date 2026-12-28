#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT_DIR/build"

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
echo "=== Building AETHER DAW 3 (arm64 C++20 Native Engine + AETHER.app) ==="
cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j 8

# Package native macOS bundle: build/AETHER.app
APP_DIR="$BUILD_DIR/AETHER.app"
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources/ui"
cp "$BUILD_DIR/aether_app" "$APP_DIR/Contents/MacOS/AETHER"
cp "$ROOT_DIR/app/ui/"* "$APP_DIR/Contents/Resources/ui/"
cp "$BUILD_DIR/aether_plugin_scanner" "$APP_DIR/Contents/MacOS/"
cp "$BUILD_DIR/aether_plugin_worker" "$APP_DIR/Contents/MacOS/"

cat > "$APP_DIR/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>AETHER</string>
  <key>CFBundleDisplayName</key><string>AETHER DAW 3</string>
  <key>CFBundleExecutable</key><string>AETHER</string>
  <key>CFBundleIdentifier</key><string>com.mattpham.aetherdaw3</string>
  <key>CFBundleVersion</key><string>1.0.0</string>
  <key>CFBundleShortVersionString</key><string>1.0.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSMicrophoneUsageDescription</key><string>AETHER DAW 3 records private vocal/hum takes locally only when you press Record.</string>
</dict>
</plist>
PLIST

codesign --force --deep --sign - "$APP_DIR"
codesign --verify --deep --strict "$APP_DIR"
echo "[OK] Built & ad-hoc signed: $APP_DIR"
