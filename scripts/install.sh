#!/usr/bin/env bash
# Unified one-command installer for Inkling-2-Mini Turbo v3 + Pool Router + MLXMonitor Menu Bar UI
# Installs:
#   1. Isolated Python 3.13 venv (~/.local/share/inkling-mlx/venv) with editable mlx-dspark
#   2. Native C++/Metal MegaMoE extension (_inkling_turbo_moe) compiled for your Apple Silicon GPU
#   3. LaunchAgent `local.inkling-mlx` (OpenAI + Anthropic server on 127.0.0.1:18129)
#   4. LaunchAgent `local.inkling-mlx.router` (Pool router & T3/Pi sync on 127.0.0.1:18128)
#   5. MLXMonitor.app (Liquid Glass menu bar HUD) & `local.inkling-mlx.monitor`
#   6. CLI tools (`mlx-dspark-doctor`, `mlx-dspark-upgrade`) & optional daily 04:15 upstream sync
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
CTX_EXPLICIT=0
PREFIX_RUNGS="2048"
REASONING_EFFORT="high"
PRECISION="qvgo8"
INSTALL_UI=1
INSTALL_ROUTER=1
INSTALL_AUTO_UPGRADE=1
VERIFY_AFTER=0
WAIT_TIMEOUT="900"
OFFLINE_FLAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --context-window) CONTEXT_WINDOW="$2"; CTX_EXPLICIT=1; shift 2 ;;
    --reasoning-effort) REASONING_EFFORT="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --no-ui) INSTALL_UI=0; shift ;;
    --no-router) INSTALL_ROUTER=0; shift ;;
    --no-auto-upgrade) INSTALL_AUTO_UPGRADE=0; shift ;;
    --verify|--wait) VERIFY_AFTER=1; shift ;;
    --wait-timeout) WAIT_TIMEOUT="$2"; shift 2 ;;
    --offline) OFFLINE_FLAG="1"; shift ;;
    -h|--help)
      sed -n '2,10p' "$0"
      echo "Flags: --model REPO --port PORT --host HOST --precision qvgo8|head8|bf16 --reasoning-effort low|medium|high --no-ui --no-router --no-auto-upgrade --verify --offline"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

if [[ "$CTX_EXPLICIT" -eq 0 && "$MODEL" == *[Qq]wen4* ]]; then
  CONTEXT_WINDOW="32768"
  PREFIX_RUNGS="4096"
fi

echo "==> Installing mlx-dspark Turbo ($PRECISION) + Router + MLXMonitor from $REPO_DIR"
mkdir -p "$BASE_DIR" "$BIN_DIR" "$LOCAL_BIN" "$LAUNCH_DIR"

# 1. Python venv + dependencies + editable install
if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: 'uv' is required (brew install uv, or run ./scripts/quickstart.sh to auto-install)." >&2
  exit 1
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "[1/6] Creating Python 3.13 virtualenv at $VENV_DIR..."
  uv venv --python 3.13 "$VENV_DIR"
else
  echo "[1/6] Reusing existing virtualenv at $VENV_DIR..."
fi

VENV_PY="$VENV_DIR/bin/python"
QWEN4_MLX_LM_PIN="git+https://github.com/ml-explore/mlx-lm.git@7b35ab57159442082a64f0a8282ea61b4940cd17"
echo "[2/6] Installing editable mlx-dspark from $REPO_DIR..."
if "$VENV_PY" -c "import mlx, mlx_lm, mlx_lm.models.qwen4_exp, mlx_vlm, nanobind" >/dev/null 2>&1; then
  uv pip install --python "$VENV_PY" --no-deps -e "$REPO_DIR"
else
  if [[ -n "$OFFLINE_FLAG" ]]; then
    echo "ERROR: --offline set, but venv is missing required packages (mlx_lm.models.qwen4_exp or nanobind)." >&2
    exit 1
  fi
  uv pip install --python "$VENV_PY" "mlx-lm @ $QWEN4_MLX_LM_PIN" nanobind
  uv pip install --python "$VENV_PY" -e "$REPO_DIR"
fi

# 2. Build native C++/Metal extensions (Inkling MegaMoE + Qwen4 Turbo M3-OFF)
echo "[3/6] Building native C++/Metal _inkling_turbo_moe and _qwen4_turbo extensions..."
if ! command -v cmake >/dev/null 2>&1; then
  echo "WARNING: cmake not found (brew install cmake) — skipping native builds (Python fallback active)." >&2
else
  "$VENV_PY" "$REPO_DIR/native/turbo_moe/build.py"
  "$VENV_PY" "$REPO_DIR/native/qwen4_turbo/build.py"
  "$VENV_PY" -c "import mlx.core as mx; print(mx.__version__)" > "$REPO_DIR/.mlx-version"
  "$VENV_PY" -c "import mlx_lm.models.qwen4_exp, mlx_dspark._inkling_turbo_moe as m, mlx_dspark.qwen4.native._qwen4_turbo as q; assert not hasattr(q, 'qsa_sparse_forward'); print('NATIVE_IMPORTS_OK', hasattr(m, 'TurboMoELayer'), hasattr(q, 'TurboMoEHCLayer'))"
fi

# 3. Install LaunchAgent for local.inkling-mlx server (wait cleanly for GPU teardown)
echo "[4/6] Configuring LaunchAgent local.inkling-mlx (http://$HOST:$PORT · $MODEL)..."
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
if launchctl print "gui/$UID_NUM/local.inkling-mlx" >/dev/null 2>&1; then
  launchctl bootout "gui/$UID_NUM/local.inkling-mlx" >/dev/null 2>&1 || true
  # Wait for large Metal allocations to tear down (avoids macOS launchctl bootstrap error 5)
  for _ in $(seq 1 30); do
    launchctl print "gui/$UID_NUM/local.inkling-mlx" >/dev/null 2>&1 || break
    sleep 0.5
  done
fi
launchctl bootstrap "gui/$UID_NUM" "$SERVER_PLIST"
launchctl enable "gui/$UID_NUM/local.inkling-mlx"
# RunAtLoad starts the worker once.

# 4. Install CLI wrappers (mlx-dspark-upgrade, mlx-dspark-doctor) + optional daily upgrader
cat > "$BIN_DIR/mlx-dspark-upgrade" <<EOF
#!/usr/bin/env bash
exec python3 "$REPO_DIR/scripts/selective_upstream_sync.py" --repo "$REPO_DIR" "\$@"
EOF
chmod +x "$BIN_DIR/mlx-dspark-upgrade"
ln -sf "$BIN_DIR/mlx-dspark-upgrade" "$LOCAL_BIN/mlx-dspark-upgrade"

cat > "$BIN_DIR/mlx-dspark-doctor" <<EOF
#!/usr/bin/env bash
exec "$VENV_PY" "$REPO_DIR/scripts/doctor.py" "\$@"
EOF
chmod +x "$BIN_DIR/mlx-dspark-doctor"
ln -sf "$BIN_DIR/mlx-dspark-doctor" "$LOCAL_BIN/mlx-dspark-doctor"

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

# 5. Install & start local pool router (:18128)
if [[ "$INSTALL_ROUTER" -eq 1 ]]; then
  echo "[5/6] Installing & starting local pool router (http://127.0.0.1:18128)..."
  "$REPO_DIR/apps/MLXMonitor/router/install_router.sh"
else
  echo "[5/6] Skipping pool router (--no-router)."
fi

# 6. Build & install MLXMonitor menu bar UI
if [[ "$INSTALL_UI" -eq 1 ]]; then
  MACOS_MAJOR="$(sw_vers -productVersion | cut -d. -f1)"
  if command -v swift >/dev/null 2>&1 && [[ "$MACOS_MAJOR" -ge 26 ]]; then
    echo "[6/6] Building & installing MLXMonitor menu bar app..."
    "$REPO_DIR/apps/MLXMonitor/build_app.sh"
  else
    echo "[6/6] Skipping MLXMonitor UI (requires Swift 6.2+ & macOS 26 Liquid Glass SDK; detected macOS $(sw_vers -productVersion))."
  fi
else
  echo "[6/6] Skipping MLXMonitor UI (--no-ui)."
fi

if [[ "$VERIFY_AFTER" -eq 1 ]]; then
  echo ""
  echo "==> Waiting for model download & warmup, then running live validation..."
  "$VENV_PY" "$REPO_DIR/scripts/doctor.py" --worker-url "http://$HOST:$PORT" --wait "$WAIT_TIMEOUT"
else
  echo ""
  echo "==> Done! Server loading in background at http://$HOST:$PORT (router at http://127.0.0.1:18128)"
  echo "    Validate : mlx-dspark-doctor --wait 600"
  echo "    Health   : curl -s http://$HOST:$PORT/health | python3 -m json.tool"
  echo "    Upgrade  : mlx-dspark-upgrade --status"
fi
