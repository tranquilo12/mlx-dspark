# mlx-dspark — Agent Instructions

This file gives coding agents (Claude Code, T3 Code, Codex, Cursor, etc.) the exact, portable procedures to install, run, switch models, verify, and safely maintain **`tranquilo12/mlx-dspark`** on any Apple Silicon MacBook.

---

## 1. Architecture & Script Map

| Role | Path / Service | Purpose |
| :--- | :--- | :--- |
| **Zero-prereq MacBook kickstart** | `scripts/quickstart.sh` | Checks Apple Silicon, RAM, Xcode CLT, `uv`, and `cmake`; offers a RAM-aware model picker; runs `install.sh --verify`. |
| **Unified installer** | `scripts/install.sh` | Creates `$HOME/.local/share/inkling-mlx/venv`, builds native `_inkling_turbo_moe`, installs `local.inkling-mlx` (`:18129`), `local.inkling-mlx.router` (`:18128`), `MLXMonitor.app` (`local.inkling-mlx.monitor`), `mlx-dspark-doctor`, and optional daily upgrader. |
| **Live health & inference gate** | `scripts/doctor.py` (`mlx-dspark-doctor`) | Verifies hardware/MLX ABI, `:18129/health` Turbo v3 invariants, `:18128/health` router, `MLXMonitor.app`, and runs a live streaming smoke test reporting `tok/s` and TTFT. |
| **Native macOS Menu Bar UI** | `apps/MLXMonitor/` → `/Applications/MLXMonitor.app` | SwiftUI + AppKit Liquid Glass HUD (macOS 26+) with live TPS trace, draft pips, GPU/RAM telemetry, one-click Verify, inline Model Switcher, `+ Parallel` spawning, and query snippet copy. |
| **UI-only build/restart** | `apps/MLXMonitor/build_app.sh` | Rebuilds, packages, signs, and restarts `MLXMonitor.app` without touching the inference worker. |
| **Pool router & T3/Pi sync** | `apps/MLXMonitor/router/install_router.sh` (`:18128`) | Auto-discovers `:18129–:18160` workers, routes OpenAI & Anthropic `/v1/*` APIs with prefix-cache stickiness, syncs `$HOME/.local/share/inkling-t3/agent/models.json`, and guards multi-replica fans. |
| **Selective upstream sync** | `scripts/selective_upstream_sync.py` (`mlx-dspark-upgrade`) | Worktree-isolated daily sync from `ARahim3/mlx-dspark` governed by `.local-upgrade-policy.json`. |
| **Clean uninstall** | `scripts/uninstall.sh` | Stops and removes LaunchAgents; pass `--purge` to also delete `$HOME/.local/share/inkling-mlx`. |

> **Do not install or look for alternative UIs** (`apps/MacApp`, LM Studio, Ollama, Unsloth Studio) unless the user explicitly asks for them. This repository's native macOS HUD is `apps/MLXMonitor/`.

---

## 2. First-Time MacBook Setup

1. Check Unified Memory (`sysctl -n hw.memsize`):
   - **`>= 32 GB`**: `thinkingmachines/Inkling-2-Mini` (base) or `OpenUncensored/Inkling-2-Mini-Uncensored` (abliterated) — both require `~21 GB` active RAM and run the full Turbo v3 (`qvgo8` + `MegaMoE v3` + `DFlash 2` + `49k` empirical FR-Spec) stack.
   - **`16–24 GB`**: recommend `mlx-community/Qwen3-8B-8bit` (`~9 GB`) or `mlx-community/Qwen3-14B-8bit` (`~15 GB`) to avoid swap thrashing.
2. Run the unified quickstart or installer:
   ```bash
   # Interactive zero-prereq setup (installs uv/cmake if needed, picks model, verifies live)
   ./scripts/quickstart.sh

   # Non-interactive setup for a specific checkpoint (add --offline once cached)
   ./scripts/install.sh --model thinkingmachines/Inkling-2-Mini --verify
   ```
3. Never point `mlx-dspark` at `.gguf` checkpoints — it loads native `safetensors`/MLX checkpoints only.

---

## 3. Switching Models Safely

- **Temporary / live hot-swap (keeps port `:18129` alive):** Use the Model Switcher drawer in `MLXMonitor.app` or `POST http://127.0.0.1:18129/admin/load` with `{"model": "<org/repo>", "mode": "dflash"}`.
- **Persistent LaunchAgent switch:** `scripts/install.sh` automatically runs `launchctl bootout` and waits for the GPU worker to exit cleanly before bootstrapping the updated plist (avoiding macOS `launchctl bootstrap` error 5):
  ```bash
  ./scripts/install.sh --model OpenUncensored/Inkling-2-Mini-Uncensored --verify
  ```

---

## 4. Verification Checklist (Required Before Reporting Ready)

Run `mlx-dspark-doctor` (or `python3 scripts/doctor.py`) and confirm all required checks pass:

```bash
python3 scripts/doctor.py
```

This validates:
1. Apple Silicon runtime, `mlx` version, and native `_inkling_turbo_moe` build.
2. `http://127.0.0.1:18129/health` reports `"status": "ok"`, expected `"model"`, `"mode": "dflash"`, and (for Inkling-2-Mini) `"turbo": {"enabled": true, "precision": "qvgo8", "mega_moe_v3": true, "frspec_v": 49152}`.
3. `http://127.0.0.1:18128/health` reports `"status": "ok"`, `"ready_backends" >= 1`, and `/v1/models` lists the active model.
4. `MLXMonitor.app` is running (macOS 26+; skipped cleanly on older macOS).
5. One live streaming `POST http://127.0.0.1:18128/v1/chat/completions` returns valid tokens with measured `tok/s` and TTFT.

For T3 Code / T3-Voice integration, the router automatically updates `$HOME/.local/share/inkling-t3/agent/models.json` once `:18129/health` reports `"status": "ok"`.

---

## 5. Development & Upstream Sync Guardrails

- **Clean tree rule:** Keep the repository working tree clean when done — `local.inkling-mlx.upgrade` (`selective_upstream_sync.py`) refuses to run against dirty trees.
- **Protected hot-path files:** Never silently overwrite `protected_hotpath_files` or break `required_invariants` declared in `.local-upgrade-policy.json`. Any kernel or quantization change on Inkling-2-Mini must clear the 4-tier quality gate in `tranquilo12/TPSExperiments`.
- **Tests to run after modifying scripts, policy, router, or `MLXMonitor`:**
  ```bash
  PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
  "$PY" -m unittest tests/test_selective_sync.py tests/test_doctor.py -v
  PYTHONPATH="apps/MLXMonitor/router" "$PY" -m unittest apps/MLXMonitor/router/test_fan_control.py -v
  (cd apps/MLXMonitor && swift test && swift build -c release)
  ```
