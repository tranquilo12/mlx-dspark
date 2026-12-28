#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_BIN="$HOME/.local/share/inkling-mlx/bin/mlx-router.py"
VENV_PYTHON="$HOME/.local/share/inkling-mlx/venv/bin/python"
PLIST_PATH="$HOME/Library/LaunchAgents/local.inkling-mlx.router.plist"
LOG_PATH="$HOME/.local/share/inkling-mlx/router.log"

if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "ERROR: Python venv not found at $VENV_PYTHON" >&2
  exit 1
fi

mkdir -p "$(dirname "$INSTALL_BIN")"
cp "$SCRIPT_DIR/mlx_router.py" "$INSTALL_BIN"
cp "$SCRIPT_DIR/fan_control.py" "$(dirname "$INSTALL_BIN")/fan_control.py"
chmod +x "$INSTALL_BIN"

cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>local.inkling-mlx.router</string>
	<key>ProgramArguments</key>
	<array>
		<string>$VENV_PYTHON</string>
		<string>$INSTALL_BIN</string>
	</array>
	<key>EnvironmentVariables</key>
	<dict>
		<key>PYTHONUNBUFFERED</key>
		<string>1</string>
		<key>MLX_ROUTER_HOST</key>
		<string>127.0.0.1</string>
		<key>MLX_ROUTER_PORT</key>
		<string>18128</string>
	</dict>
	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<true/>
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
if launchctl print "gui/$UID_NUM/local.inkling-mlx.router" >/dev/null 2>&1; then
  launchctl bootout "gui/$UID_NUM/local.inkling-mlx.router" >/dev/null 2>&1 || true
  for _ in 1 2 3 4 5 6; do
    launchctl print "gui/$UID_NUM/local.inkling-mlx.router" >/dev/null 2>&1 || break
    sleep 0.3
  done
fi

launchctl bootstrap "gui/$UID_NUM" "$PLIST_PATH"

for _ in 1 2 3 4 5 6 7 8 9 10; do
  if curl -fsS http://127.0.0.1:18128/health >/dev/null 2>&1; then
    echo "[done] local.inkling-mlx.router listening on http://127.0.0.1:18128"
    exit 0
  fi
  sleep 0.25
done

echo "ERROR: router did not respond on :18128 in time; check $LOG_PATH" >&2
tail -n 30 "$LOG_PATH" 2>/dev/null || true
exit 1
