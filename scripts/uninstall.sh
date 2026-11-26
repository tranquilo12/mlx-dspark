#!/usr/bin/env bash
# Cleanly stop and remove LaunchAgents installed by scripts/install.sh.
# Pass --purge to also remove ~/.local/share/inkling-mlx (venv, logs, MLXMonitor.app).
set -euo pipefail

UID_NUM="$(id -u)"
LAUNCH_DIR="$HOME/Library/LaunchAgents"
BASE_DIR="$HOME/.local/share/inkling-mlx"

for label in local.inkling-mlx.monitor local.inkling-mlx.upgrade local.inkling-mlx; do
  launchctl bootout "gui/$UID_NUM/$label" >/dev/null 2>&1 || true
  rm -f "$LAUNCH_DIR/$label.plist"
done
rm -f "$HOME/.local/bin/mlx-dspark-upgrade"
echo "Stopped and removed LaunchAgents (local.inkling-mlx, monitor, upgrade)."

if [[ "${1:-}" == "--purge" ]]; then
  rm -rf "$BASE_DIR"
  echo "Removed $BASE_DIR."
else
  echo "Kept $BASE_DIR (re-run with --purge to delete venv, logs, and MLXMonitor.app)."
fi
