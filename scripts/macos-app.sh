#!/usr/bin/env bash
# Builds localhand.app (the desktop window) and puts it in ~/Applications.
# The app asks for the microphone once, under its own name.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release --features desktop --bin localhand-desktop
app="${1:-$HOME/Applications}/localhand.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
cp target/release/localhand-desktop "$app/Contents/MacOS/localhand"
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>localhand</string>
  <key>CFBundleDisplayName</key><string>localhand</string>
  <key>CFBundleIdentifier</key><string>com.github.arsaljamal.localhand</string>
  <key>CFBundleExecutable</key><string>localhand</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSUIElement</key><true/>
  <key>NSAppSleepDisabled</key><true/>
  <key>NSMicrophoneUsageDescription</key><string>localhand turns your speech into text on this Mac. The audio never leaves your computer.</string>
</dict>
</plist>
PLIST
# Ad-hoc signature so macOS keeps the microphone permission between launches.
codesign --force --sign - "$app" >/dev/null 2>&1 || true
echo "built $app"
