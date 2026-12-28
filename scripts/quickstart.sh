#!/usr/bin/env bash
# Zero-prerequisite MacBook quickstart for tranquilo12/mlx-dspark (Turbo v3 + Router + MLXMonitor)
#
# Run directly on a fresh Apple Silicon MacBook:
#   curl -fsSL https://raw.githubusercontent.com/tranquilo12/mlx-dspark/main/scripts/quickstart.sh | bash
#
# Non-interactive example:
#   curl -fsSL https://raw.githubusercontent.com/tranquilo12/mlx-dspark/main/scripts/quickstart.sh | bash -s -- --yes
set -euo pipefail

REPO_URL="${MLX_DSPARK_REPO_URL:-https://github.com/tranquilo12/mlx-dspark.git}"
DEFAULT_CLONE_DIR="$HOME/.local/share/inkling-mlx/src/mlx-dspark"

MODEL=""
PRECISION="qvgo8"
AUTO_YES=0
OFFLINE_FLAG=""
NO_UI=0
NO_ROUTER=0
NO_VERIFY=0
NO_AUTO_UPGRADE=0
WAIT_TIMEOUT="1200"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    -y|--yes) AUTO_YES=1; shift ;;
    --offline) OFFLINE_FLAG="--offline"; shift ;;
    --no-ui) NO_UI=1; shift ;;
    --no-router) NO_ROUTER=1; shift ;;
    --no-verify) NO_VERIFY=1; shift ;;
    --no-auto-upgrade) NO_AUTO_UPGRADE=1; shift ;;
    --wait-timeout) WAIT_TIMEOUT="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: quickstart.sh [--model REPO] [--precision qvgo8|head8|bf16] [--yes] [--offline] [--no-ui] [--no-router] [--no-verify]"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

echo ""
echo "mlx-dspark · Apple Silicon Local Quickstart"
echo "────────────────────────────────────────────────────────────────────────"

# 1. Verify macOS + Apple Silicon
if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "ERROR: mlx-dspark requires an Apple Silicon Mac (Darwin arm64). Detected $(uname -s) $(uname -m)." >&2
  exit 1
fi

MACOS_VER="$(sw_vers -productVersion)"
MACOS_MAJOR="$(echo "$MACOS_VER" | cut -d. -f1)"
CHIP_NAME="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"
MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
MEM_GB="$(( MEM_BYTES / 1073741824 ))"

echo "  Hardware : $CHIP_NAME · ${MEM_GB} GB unified memory · macOS $MACOS_VER"

# 2. Check Xcode Command Line Tools (needed for git, swift, cmake C++/Metal build)
if ! xcode-select -p >/dev/null 2>&1; then
  echo ""
  echo "Xcode Command Line Tools are required to compile native Metal kernels and MLXMonitor."
  echo "Run: xcode-select --install"
  echo "Then re-run this quickstart script once installation finishes."
  exit 1
fi

# 3. Ensure PATH includes Homebrew and ~/.local/bin
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"

# 4. Ensure uv is installed
if ! command -v uv >/dev/null 2>&1; then
  echo "  Prereq   : Installing uv (Python environment manager)..."
  if command -v brew >/dev/null 2>&1; then
    brew install uv
  else
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  fi
fi

# 5. Ensure cmake is installed (for native C++/Metal MegaMoE v3)
if ! command -v cmake >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "  Prereq   : Installing cmake via Homebrew for native Metal MegaMoE..."
    brew install cmake
  else
    echo "  Prereq   : cmake not found (Homebrew absent) — installer will use fused Python Metal fallback."
  fi
fi

# 6. Locate or clone mlx-dspark repository
REPO_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
  CANDIDATE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  if [[ -f "$CANDIDATE/pyproject.toml" && -d "$CANDIDATE/src/mlx_dspark" ]]; then
    REPO_DIR="$CANDIDATE"
  fi
fi

if [[ -z "$REPO_DIR" ]]; then
  if [[ -d "$DEFAULT_CLONE_DIR/.git" ]]; then
    REPO_DIR="$DEFAULT_CLONE_DIR"
    echo "  Repo     : Reusing existing checkout at $REPO_DIR"
  else
    echo "  Repo     : Cloning $REPO_URL → $DEFAULT_CLONE_DIR"
    mkdir -p "$(dirname "$DEFAULT_CLONE_DIR")"
    git clone "$REPO_URL" "$DEFAULT_CLONE_DIR"
    REPO_DIR="$DEFAULT_CLONE_DIR"
  fi
else
  echo "  Repo     : Using local checkout at $REPO_DIR"
fi

# 7. RAM-aware model selection
if [[ -z "$MODEL" ]]; then
  if [[ "$MEM_GB" -ge 32 ]]; then
    DEFAULT_MODEL="thinkingmachines/Inkling-2-Mini"
  elif [[ "$MEM_GB" -ge 24 ]]; then
    DEFAULT_MODEL="mlx-community/Qwen3-14B-8bit"
  else
    DEFAULT_MODEL="mlx-community/Qwen3-8B-8bit"
  fi

  if [[ "$AUTO_YES" -eq 0 && -r /dev/tty ]]; then
    echo ""
    echo "Select a starting model (detected ${MEM_GB} GB unified memory):"
    if [[ "$MEM_GB" -ge 32 ]]; then
      echo "  [1] thinkingmachines/Inkling-2-Mini           (~21 GB · Turbo v3 qvgo8 + DFlash 2 · Recommended)"
      echo "  [2] OpenUncensored/Inkling-2-Mini-Uncensored  (~21 GB · Abliterated · Turbo v3 + DFlash 2)"
      echo "  [3] mlx-community/Qwen3-14B-8bit              (~15 GB · DFlash 2)"
      echo "  [4] mlx-community/Qwen3-8B-8bit               (~9 GB  · DFlash 2)"
      if [[ "$MEM_GB" -ge 64 ]]; then
        echo "  [5] orcarouter/Qwen4-35B-A3B-abliterated-MLX  (~46 GB · 48 GiB slot · M3-OFF Turbo + DFlash 2)"
      fi
    else
      echo "  NOTE: Inkling-2-Mini needs ~21 GB active RAM (recommended on 32 GB+ Macs)."
      echo "  [1] mlx-community/Qwen3-8B-8bit               (~9 GB  · DFlash 2 · Recommended for ${MEM_GB} GB)"
      echo "  [2] mlx-community/Qwen3-14B-8bit              (~15 GB · DFlash 2 · 24 GB+ Macs)"
      echo "  [3] thinkingmachines/Inkling-2-Mini           (~21 GB · May swap on ${MEM_GB} GB)"
      echo "  [4] OpenUncensored/Inkling-2-Mini-Uncensored  (~21 GB · May swap on ${MEM_GB} GB)"
    fi
    if [[ "$MEM_GB" -ge 64 ]]; then
      printf "Choice [1-5, or paste any HF org/repo] (default 1): " > /dev/tty
    else
      printf "Choice [1-4, or paste any HF org/repo] (default 1): " > /dev/tty
    fi
    IFS= read -r CHOICE < /dev/tty || CHOICE=""
    CHOICE="$(echo "$CHOICE" | xargs)"
    if [[ "$MEM_GB" -ge 32 ]]; then
      case "$CHOICE" in
        ""|"1") MODEL="thinkingmachines/Inkling-2-Mini" ;;
        "2") MODEL="OpenUncensored/Inkling-2-Mini-Uncensored" ;;
        "3") MODEL="mlx-community/Qwen3-14B-8bit" ;;
        "4") MODEL="mlx-community/Qwen3-8B-8bit" ;;
        "5")
          if [[ "$MEM_GB" -ge 64 ]]; then
            MODEL="orcarouter/Qwen4-35B-A3B-abliterated-MLX"
          else
            MODEL="$DEFAULT_MODEL"
          fi
          ;;
        */*) MODEL="$CHOICE" ;;
        *) MODEL="$DEFAULT_MODEL" ;;
      esac
    else
      case "$CHOICE" in
        ""|"1") MODEL="mlx-community/Qwen3-8B-8bit" ;;
        "2") MODEL="mlx-community/Qwen3-14B-8bit" ;;
        "3") MODEL="thinkingmachines/Inkling-2-Mini" ;;
        "4") MODEL="OpenUncensored/Inkling-2-Mini-Uncensored" ;;
        */*) MODEL="$CHOICE" ;;
        *) MODEL="$DEFAULT_MODEL" ;;
      esac
    fi
  else
    MODEL="$DEFAULT_MODEL"
  fi
fi

echo "  Model    : $MODEL (precision=$PRECISION)"
echo "────────────────────────────────────────────────────────────────────────"
echo ""

INSTALL_ARGS=(--model "$MODEL" --precision "$PRECISION" --wait-timeout "$WAIT_TIMEOUT")
[[ -n "$OFFLINE_FLAG" ]] && INSTALL_ARGS+=("$OFFLINE_FLAG")
[[ "$NO_UI" -eq 1 ]] && INSTALL_ARGS+=(--no-ui)
[[ "$NO_ROUTER" -eq 1 ]] && INSTALL_ARGS+=(--no-router)
[[ "$NO_AUTO_UPGRADE" -eq 1 ]] && INSTALL_ARGS+=(--no-auto-upgrade)
[[ "$NO_VERIFY" -eq 0 ]] && INSTALL_ARGS+=(--verify)

"$REPO_DIR/scripts/install.sh" "${INSTALL_ARGS[@]}"

MODEL_ID="${MODEL##*/}"
echo ""
echo "Ready! Quick ways to use your local server:"
printf '  • Claude Code : model=%q; ANTHROPIC_BASE_URL=http://127.0.0.1:18128 ANTHROPIC_AUTH_TOKEN=mlx-dspark ANTHROPIC_MODEL="$model" ANTHROPIC_DEFAULT_OPUS_MODEL="$model" ANTHROPIC_DEFAULT_SONNET_MODEL="$model" ANTHROPIC_DEFAULT_HAIKU_MODEL="$model" ANTHROPIC_DEFAULT_FABLE_MODEL="$model" claude\n' "$MODEL_ID"
echo "  • OpenAI API  : http://127.0.0.1:18128/v1  (model: $MODEL_ID)"
echo "  • Re-verify   : mlx-dspark-doctor"
if [[ "$MACOS_MAJOR" -ge 26 && "$NO_UI" -eq 0 ]]; then
  echo "  • Menu bar UI : Open /Applications/MLXMonitor.app. Click the MLX readout in your macOS menu bar to verify, copy snippets, or switch models."
fi
echo ""
