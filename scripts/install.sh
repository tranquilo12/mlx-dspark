#!/usr/bin/env bash
# Unified one-command installer for Inkling-2-Mini Turbo (Candidate C) + MLXMonitor Menu Bar UI
# Installs:
#   1. Isolated Python venv (~/.local/share/inkling-mlx/venv) with editable mlx-dspark
#   2. Native C++/Metal MegaMoE extension (_inkling_turbo_moe) compiled for your Apple Silicon GPU
#   3. LaunchAgent `local.inkling-mlx` (OpenAI + Anthropic server on 127.0.0.1:18129)
#   4. MLXMonitor.app (Liquid Glass two-tile + pure typographic menu bar UI) & `local.inkling-mlx.monitor`
#   5. Selective daily upstream upgrader (`mlx-dspark-upgrade`) & `local.inkling-mlx.upgrade` (04:15 AM)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_DIR="$HOME/.local/share/inkling-mlx"
VENV_DIR="$BASE_DIR/venv"
BIN_DIR="$BASE_DIR/bin"
LOCAL_BIN="$HOME/.local/bin"
LAUNCH_DIR="$HOME/Library/LaunchAgents"

MODEL="thinkingmachines/Inkling-2-Mini"
PORT="18129"
HOST="127.0.0.1"
CONTEXT_WINDOW="65536"
PREFIX_RUNGS="2048"
REASONING_EFFORT="high"
PRECISION="qvgo8"
INSTALL_UI=1
INSTALL_AUTO_UPGRADE=1
OFFLINE_FLAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --context-window) CONTEXT_WINDOW="$2"; shift 2 ;;
    --reasoning-effort) REASONING_EFFORT="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --no-ui) INSTALL_UI=0; shift ;;
    --no-auto-upgrade) INSTALL_AUTO_UPGRADE=0; shift ;;
    --offline) OFFLINE_FLAG="1"; shift ;;
    -h|--help)
      sed -n '2,12p' "$0"
      echo "Flags: --model REPO --port PORT --host HOST --precision qvgo8|head8|bf16 --reasoning-effort low|medium|high --no-ui --no-auto-upgrade --offline"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

echo "==> Installing mlx-dspark Turbo ($PRECISION) + MLXMonitor from $REPO_DIR"
mkdir -p "$BASE_DIR" "$BIN_DIR" "$LOCAL_BIN" "$LAUNCH_DIR"

# 1. Python venv + dependencies + editable install
if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: 'uv' is required (brew install uv, or curl -LsSf https://astral.sh/uv/install.sh | sh)." >&2
  exit 1
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "[1/5] Creating Python 3.13 virtualenv at $VENV_DIR..."
  uv venv --python 3.13 "$VENV_DIR"
else
  echo "[1/5] Reusing existing virtualenv at $VENV_DIR..."
fi

VENV_PY="$VENV_DIR/bin/python"
echo "[2/5] Installing editable mlx-dspark from $REPO_DIR..."
if "$VENV_PY" -c "import mlx, mlx_lm, mlx_vlm" >/dev/null 2>&1; then
  uv pip install --python "$VENV_PY" --no-deps -e "$REPO_DIR"
else
  uv pip install --python "$VENV_PY" -e "$REPO_DIR"
fi

# 2. Build native C++/Metal MegaMoE extension
echo "[3/5] Building native C++/Metal _inkling_turbo_moe extension..."
if ! command -v cmake >/dev/null 2>&1; then
  echo "WARNING: cmake not found (brew install cmake) — skipping native MegaMoE build (Python fused fallback active)." >&2
else
  "$VENV_PY" "$REPO_DIR/native/turbo_moe/build.py"
  "$VENV_PY" -c "import mlx.core as mx; print(mx.__version__)" > "$REPO_DIR/.mlx-version"
fi

# 3. Install LaunchAgent for local.inkling-mlx server
echo "[4/5] Configuring LaunchAgent local.inkling-mlx (http://$HOST:$PORT)..."
SERVER_PLIST="$LAUNCH_DIR/local.inkling-mlx.plist"
OFFLINE_XML=""
if [[ -n "$OFFLINE_FLAG" ]]; then
  OFFLINE_XML="		<key>HF_HUB_OFFLINE</key>
		<string>1</string>
		<key>TRANSFORMERS_OFFLINE</key>
		<string>1</string>"
fi

cat > "$SERVER_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>EnvironmentVariables</key>
	<dict>
$OFFLINE_XML
		<key>MLX_DSPARK_INKLING_TURBO</key>
		<string>1</string>
		<key>MLX_DSPARK_INKLING_TURBO_PRECISION</key>
		<string>$PRECISION</string>
		<key>MLX_DSPARK_SAMPLED_TREE</key>
		<string>1</string>
		<key>PYTHONUNBUFFERED</key>
		<string>1</string>
	</dict>
	<key>KeepAlive</key>
	<dict>
		<key>SuccessfulExit</key>
		<false/>
	</dict>
	<key>Label</key>
	<string>local.inkling-mlx</string>
	<key>ProgramArguments</key>
	<array>
		<string>$VENV_DIR/bin/mlx-dspark</string>
		<string>serve</string>
		<string>--model</string>
		<string>$MODEL</string>
		<string>--mode</string>
		<string>dflash</string>
		<string>--host</string>
		<string>$HOST</string>
		<string>--port</string>
		<string>$PORT</string>
		<string>--context-window</string>
		<string>$CONTEXT_WINDOW</string>
		<string>--prefix-cache-rungs</string>
		<string>$PREFIX_RUNGS</string>
		<string>--max-batch</string>
		<string>1</string>
		<string>--reasoning-effort</string>
		<string>$REASONING_EFFORT</string>
	</array>
	<key>RunAtLoad</key>
	<true/>
	<key>StandardErrorPath</key>
	<string>$BASE_DIR/server.log</string>
	<key>StandardOutPath</key>
	<string>$BASE_DIR/server.log</string>
	<key>ThrottleInterval</key>
	<integer>30</integer>
	<key>WorkingDirectory</key>
	<string>$BASE_DIR</string>
</dict>
</plist>
EOF
cp -f "$SERVER_PLIST" "$BASE_DIR/local.inkling-mlx.plist"

UID_NUM="$(id -u)"
launchctl bootout "gui/$UID_NUM/local.inkling-mlx" >/dev/null 2>&1 || true
launchctl bootstrap "gui/$UID_NUM" "$SERVER_PLIST"
launchctl enable "gui/$UID_NUM/local.inkling-mlx"
launchctl kickstart -k "gui/$UID_NUM/local.inkling-mlx"

# 4. Install selective upgrader CLI + optional daily LaunchAgent
cat > "$BIN_DIR/mlx-dspark-upgrade" <<EOF
#!/usr/bin/env bash
exec python3 "$REPO_DIR/scripts/selective_upstream_sync.py" --repo "$REPO_DIR" "\$@"
EOF
chmod +x "$BIN_DIR/mlx-dspark-upgrade"
ln -sf "$BIN_DIR/mlx-dspark-upgrade" "$LOCAL_BIN/mlx-dspark-upgrade"

if [[ "$INSTALL_AUTO_UPGRADE" -eq 1 ]]; then
  UPGRADE_PLIST="$LAUNCH_DIR/local.inkling-mlx.upgrade.plist"
  cat > "$UPGRADE_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>local.inkling-mlx.upgrade</string>
	<key>EnvironmentVariables</key>
	<dict>
		<key>PATH</key>
		<string>/opt/homebrew/bin:/usr/local/bin:$LOCAL_BIN:/usr/bin:/bin:/usr/sbin:/sbin</string>
		<key>PYTHONUNBUFFERED</key>
		<string>1</string>
	</dict>
	<key>ProgramArguments</key>
	<array>
		<string>$BIN_DIR/mlx-dspark-upgrade</string>
		<string>--apply</string>
	</array>
	<key>StartCalendarInterval</key>
	<dict>
		<key>Hour</key>
		<integer>4</integer>
		<key>Minute</key>
		<integer>15</integer>
	</dict>
	<key>RunAtLoad</key>
	<false/>
	<key>StandardOutPath</key>
	<string>$BASE_DIR/upgrade-launchd.log</string>
	<key>StandardErrorPath</key>
	<string>$BASE_DIR/upgrade-launchd.log</string>
	<key>WorkingDirectory</key>
	<string>$BASE_DIR</string>
</dict>
</plist>
EOF
  cp -f "$UPGRADE_PLIST" "$BASE_DIR/local.inkling-mlx.upgrade.plist"
  launchctl bootout "gui/$UID_NUM/local.inkling-mlx.upgrade" >/dev/null 2>&1 || true
  launchctl bootstrap "gui/$UID_NUM" "$UPGRADE_PLIST"
  launchctl enable "gui/$UID_NUM/local.inkling-mlx.upgrade"
fi

# 5. Build & install MLXMonitor menu bar UI
if [[ "$INSTALL_UI" -eq 1 ]]; then
  MACOS_MAJOR="$(sw_vers -productVersion | cut -d. -f1)"
  if command -v swift >/dev/null 2>&1 && [[ "$MACOS_MAJOR" -ge 26 ]]; then
    echo "[5/5] Building & installing MLXMonitor menu bar app..."
    "$REPO_DIR/apps/MLXMonitor/build_app.sh"
  else
    echo "[5/5] Skipping MLXMonitor UI (requires Swift 6.2+ & macOS 26 Liquid Glass SDK; detected macOS $(sw_vers -productVersion))."
  fi
else
  echo "[5/5] Skipping MLXMonitor UI (--no-ui)."
fi

echo ""
echo "==> Done! Server loading in background at http://$HOST:$PORT"
echo "    Health  : curl -s http://$HOST:$PORT/health | python3 -m json.tool"
echo "    Upgrade : mlx-dspark-upgrade --status"
