#!/usr/bin/env bash
# Cleanly stop and remove LaunchAgents installed by scripts/install.sh.
# --purge also removes the local environment, logs and installed app.
set -euo pipefail

UID_NUM="$(id -u)"
LAUNCH_DIR="$HOME/Library/LaunchAgents"
BASE_DIR="$HOME/.local/share/inkling-mlx"

for label in local.inkling-mlx.monitor local.inkling-mlx.router local.inkling-mlx.upgrade local.inkling-mlx; do
  launchctl bootout "gui/$UID_NUM/$label" >/dev/null 2>&1 || true
  rm -f "$LAUNCH_DIR/$label.plist"
done
rm -f "$HOME/.local/bin/mlx-dspark-upgrade"
rm -f "$HOME/.local/bin/mlx-dspark-doctor"
echo "Stopped and removed LaunchAgents (local.inkling-mlx, router, monitor, upgrade)."

if [[ "${1:-}" == "--purge" ]]; then
  app=/Applications/MLXMonitor.app
  if [[ -d "$app" && ! -L "$app" ]] &&
     [[ "$(plutil -extract CFBundleIdentifier raw "$app/Contents/Info.plist")" == local.inkling-mlx.monitor ]] &&
     codesign --verify --strict "$app"; then
    /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -u "$app" || true
    rm -rf "$app"
  fi
  rm -rf "$BASE_DIR"
  echo "Removed $BASE_DIR."
else
  echo "Kept $BASE_DIR (re-run with --purge to delete venv, logs, and MLXMonitor.app)."
fi
