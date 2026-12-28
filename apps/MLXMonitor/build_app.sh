#!/usr/bin/env bash
# Install a signed menu bar app. This script does not replace the worker or router.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
base="$HOME/.local/share/inkling-mlx"
label=local.inkling-mlx.monitor
domain="gui/$(id -u)"
plist="$HOME/Library/LaunchAgents/$label.plist"
destination=/Applications/MLXMonitor.app
register=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
mkdir -p "$base" "$(dirname "$plist")"
if [[ ! -w /Applications ]]; then
  echo 'This user needs write access to /Applications.' >&2
  exit 1
fi
if [[ -L "$destination" || -e "$destination" && "$(plutil -extract CFBundleIdentifier raw "$destination/Contents/Info.plist")" != "$label" ]]; then
  echo "Refusing to replace a different app at $destination" >&2
  exit 1
fi

swift build -c release
stage="$(mktemp -d /Applications/.MLXMonitor.XXXXXXXX)"
trap 'rm -rf "$stage"' EXIT
app="$stage/MLXMonitor.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
install -m 755 "$(swift build -c release --show-bin-path)/MLXMonitor" "$app/Contents/MacOS/MLXMonitor"
cp MLXMonitor.icns "$app/Contents/Resources/"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>CFBundleExecutable</key><string>MLXMonitor</string>
  <key>CFBundleIconFile</key><string>MLXMonitor.icns</string>
  <key>CFBundleIdentifier</key><string>$label</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundleName</key><string>MLXMonitor</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.1.0</string>
  <key>CFBundleVersion</key><string>$(git rev-list --count HEAD 2>/dev/null || echo 2)</string>
  <key>NSHumanReadableCopyright</key><string>© 2026 MLXMonitor contributors</string>
  <key>LSMinimumSystemVersion</key><string>26.0</string>
  <key>LSUIElement</key><true/>
  <key>LSMultipleInstancesProhibited</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
plutil -lint "$app/Contents/Info.plist"
identity="${MLX_MONITOR_SIGN_IDENTITY:-}"
if [[ -z "$identity" ]]; then
  identity="$(security find-identity -v -p codesigning | awk '/"Apple Development:/ && !found { print $2; found=1 }')"
fi
codesign --force --options runtime --timestamp=none --sign "${identity:--}" "$app"
codesign --verify --strict --deep "$app"

# Encode paths as property list strings, even if a home directory contains '&'.
/usr/bin/python3 - "$stage/agent.plist" "$label" "$destination" "$base" <<'PY'
import plistlib, sys
path, label, app, base = sys.argv[1:]
with open(path, 'wb') as f:
    plistlib.dump(dict(Label=label, ProgramArguments=[app + '/Contents/MacOS/MLXMonitor', '--login'],
                       RunAtLoad=True, KeepAlive=dict(SuccessfulExit=False), ThrottleInterval=5,
                       StandardOutPath=base + '/monitor.log', StandardErrorPath=base + '/monitor.log'), f)
PY
login=1
if launchctl print-disabled "$domain" | grep -Fq "\"$label\" => disabled"; then login=0; fi
if launchctl print "$domain/$label" >/dev/null 2>&1; then
  launchctl bootout "$domain/$label"
fi
for _ in {1..50}; do
  launchctl print "$domain/$label" >/dev/null 2>&1 || break
  sleep 0.1
done
# A manual launch can outlive an unloaded agent.
if pgrep -x MLXMonitor >/dev/null; then
  /usr/bin/osascript -e 'tell application id "local.inkling-mlx.monitor" to quit'
  for _ in {1..50}; do pgrep -x MLXMonitor >/dev/null || break; sleep 0.1; done
  if pgrep -x MLXMonitor >/dev/null; then echo 'Quit MLXMonitor first.' >&2; exit 1; fi
fi
if [[ -d "$destination" ]]; then mv "$destination" "$stage/previous"; fi
if ! mv "$app" "$destination"; then
  if [[ -d "$stage/previous" ]]; then mv "$stage/previous" "$destination"; fi
  exit 1
fi
install -m 644 "$stage/agent.plist" "$plist"
"$register" -f "$destination"
if [[ -d "$base/MLXMonitor.app" && ! -L "$base/MLXMonitor.app" ]]; then
  "$register" -u "$base/MLXMonitor.app" || true
  mv "$base/MLXMonitor.app" "$base/MLXMonitor.previous.$(date +%s)"
fi
if [[ "$login" == 1 ]]; then
  launchctl bootstrap "$domain" "$plist"
else
  open "$destination"
fi
for _ in {1..50}; do
  if pgrep -x MLXMonitor >/dev/null; then echo "[done] $destination"; exit 0; fi
  sleep 0.1
done
echo "MLXMonitor did not start. Check $base/monitor.log." >&2
exit 1
