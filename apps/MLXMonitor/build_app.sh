#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$HOME/.local/share/inkling-mlx/MLXMonitor.app"
PLIST_PATH="$HOME/Library/LaunchAgents/local.inkling-mlx.monitor.plist"
LOG_PATH="$HOME/.local/share/inkling-mlx/monitor.log"

cd "$SCRIPT_DIR"
echo "[build] Compiling MLXMonitor (release)..."
swift build -c release

BIN_DIR="$(swift build -c release --show-bin-path)"
BIN_PATH="$BIN_DIR/MLXMonitor"
if [[ ! -x "$BIN_PATH" ]]; then
  echo "ERROR: release binary not found at $BIN_PATH" >&2
  exit 1
fi

echo "[package] Packaging $APP_DIR..."
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"
cp "$BIN_PATH" "$APP_DIR/Contents/MacOS/MLXMonitor"
chmod +x "$APP_DIR/Contents/MacOS/MLXMonitor"

cat > "$APP_DIR/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleDevelopmentRegion</key>
	<string>en</string>
	<key>CFBundleExecutable</key>
	<string>MLXMonitor</string>
	<key>CFBundleIdentifier</key>
	<string>local.inkling-mlx.monitor</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleName</key>
	<string>MLXMonitor</string>
	<key>CFBundlePackageType</key>
	<string>APPL</string>
	<key>CFBundleShortVersionString</key>
	<string>1.0</string>
	<key>CFBundleVersion</key>
	<string>1</string>
	<key>LSMinimumSystemVersion</key>
	<string>26.0</string>
	<key>LSUIElement</key>
	<true/>
	<key>NSHighResolutionCapable</key>
	<true/>
</dict>
</plist>
PLIST

codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || true

cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>local.inkling-mlx.monitor</string>
	<key>ProgramArguments</key>
	<array>
		<string>$APP_DIR/Contents/MacOS/MLXMonitor</string>
	</array>
	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<dict>
		<key>SuccessfulExit</key>
		<false/>
	</dict>
	<key>StandardOutPath</key>
	<string>$LOG_PATH</string>
	<key>StandardErrorPath</key>
	<string>$LOG_PATH</string>
	<key>ThrottleInterval</key>
	<integer>5</integer>
</dict>
</plist>
EOF

UID_NUM="$(id -u)"
if launchctl print "gui/$UID_NUM/local.inkling-mlx.monitor" >/dev/null 2>&1; then
  launchctl bootout "gui/$UID_NUM/local.inkling-mlx.monitor" >/dev/null 2>&1 || true
  for _ in 1 2 3 4 5 6; do
    launchctl print "gui/$UID_NUM/local.inkling-mlx.monitor" >/dev/null 2>&1 || break
    sleep 0.3
  done
fi
launchctl bootstrap "gui/$UID_NUM" "$PLIST_PATH"
launchctl kickstart -k "gui/$UID_NUM/local.inkling-mlx.monitor"
echo "[done] MLXMonitor installed & started via LaunchAgent local.inkling-mlx.monitor"
