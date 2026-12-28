# MLXMonitor and mlx-dspark

Run a language model on Apple silicon. Use MLXMonitor in the Mac menu bar to switch models, check memory use and control the local server.
The pool router sends requests to a ready worker for the requested model.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mlxmonitor-showcase-dark.png">
    <img src="docs/assets/mlxmonitor-showcase-light.png" width="360" alt="MLXMonitor shows a Qwen4 worker, GPU load, memory, cache and one ready router slot.">
  </picture>
  <img src="docs/assets/mlxmonitor-live.gif" width="360" alt="The Qwen4 decode rate, draft acceptance and GPU trace change during a local request.">
</p>

The native panel captures show live Qwen4 telemetry on an M3 Max. For repeatable measurements, see [Verified benchmarks](#verified-benchmarks).

## Quick start

Use an Apple silicon Mac with the Xcode command-line tools.
The Liquid Glass app requires macOS 26 or later, Swift 6.2 or later and write access to `/Applications`.
Install CMake for both native extensions. The setup script can install CMake through Homebrew.

Run this command in Terminal to download the repository and select a model.

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/tranquilo12/mlx-dspark/main/scripts/quickstart.sh)
```

From an existing checkout, run `./scripts/quickstart.sh` instead.
The script installs `uv` if necessary and selects a default model for the available memory.
The first start downloads the model and drafter. Keep the checkout in place because the Python installation uses it.

The installer builds the Metal extensions and installs the worker, router and menu bar LaunchAgents.
It also schedules [daily updates](#selective-upstream-sync). Use `--no-auto-upgrade` to omit that step.
The final check sends a short local request through the router.

### Select the default model

Choose one command from the repository root. The installer uses this model at each worker restart.

```bash
# Inkling-2-Mini with Turbo v3. Use a Mac with at least 32 GB.
./scripts/install.sh --model thinkingmachines/Inkling-2-Mini --verify

# Qwen4 with native C++ and Metal kernels. The quick start offers this option from 64 GB.
./scripts/install.sh --model orcarouter/Qwen4-35B-A3B-abliterated-MLX --verify
```

Inkling uses MegaMoE v3, the `qvgo8` precision preset and DFlash 2.
Qwen4 uses a mixed 4/8-bit target, the RadixArk DFlash 2 drafter and a 32K context in a 48 GiB slot.
The Qwen4 port uses the M3-OFF configuration without the sparse QSA kernel.

## MLXMonitor

Open **MLXMonitor** from Applications or Spotlight. You can also use Terminal.

```bash
open /Applications/MLXMonitor.app
```

The app has a menu bar readout and no Dock icon. A manual launch opens the panel and starts the installed services if necessary.
The login agent starts the app with the panel closed.

- Select **Detailed** to check the active model, tokens per second, draft acceptance, KV cache and memory use.
- Use **Start**, **Stop** or **Restart** on the **Server** or **Router** row. The router row shows the ready worker count.
- Select the shield to test a worker. Use the switch arrows to change its model for this session.
- Select **+ Parallel** to add a replica if memory permits. The router discovers workers on ports 18129 through 18160.
- Open **Settings** for **Launch at Login**, logs, **Router Status** and **Run Doctor**. The login switch controls the menu bar app only.

To update only the app, run `./apps/MLXMonitor/build_app.sh`.
The script uses a local Apple Development identity when available. Set `MLX_MONITOR_SIGN_IDENTITY` to select one.
Without an identity, the script uses an ad hoc signature for local use.

## Running Models and Clients

Point clients at the **Pool Router (`http://127.0.0.1:18128`)** so requests automatically track active models, warm prefix caches, and parallel replicas.

### Supported Models

| Model | Hugging Face Repo | Active RAM | Turbo v3 + DFlash 2 | Notes |
| :--- | :--- | ---: | :---: | :--- |
| **Inkling-2-Mini (Base)** | `thinkingmachines/Inkling-2-Mini` | `~21 GB` | Yes | Default installed by `install.sh`; auto-pairs with `incoai/Inkling-2-Mini-DFlash2` |
| **Inkling-2-Mini (Abliterated)** | `OpenUncensored/Inkling-2-Mini-Uncensored` | `~21 GB` | Yes | Identical native `modelopt` layout (`1,244` tensors); runs full Turbo v3 + `DFlash 2` |
| **Qwen4-35B-A3B** | `orcarouter/Qwen4-35B-A3B-abliterated-MLX` | 48 GiB slot | Qwen4 Turbo + DFlash 2 | `RadixArk/Qwen4-35B-A3B-Dflash2` |
| **Other MLX Registry Models** | e.g. `mlx-community/Qwen3.8-27B-4bit`, `mlx-community/Qwen3-14B-8bit`, `mlx-community/gemma-4-12B-it-8bit`, `LiquidAI/LFM2.5-8B-A1B-MLX-bf16` | Varies | Auto-paired drafter | Auto-resolves DFlash 2 / DSpark drafters from [`src/mlx_dspark/load.py`](src/mlx_dspark/load.py) (`safetensors`/MLX only — not GGUF) |

### Switching Models Cleanly

- **Live hot-swap (keeps `:18129` alive):** Open the **Switch Model** drawer inside `MLXMonitor.app` (`arrow.left.arrow.right`) to switch or download models with live progress.
- **Persistent LaunchAgent switch:** `./scripts/install.sh` automatically waits for the old GPU process to unload before starting the new model:

```bash
# Example: switch to the abliterated Inkling-2-Mini checkpoint (add --offline once cached)
./scripts/install.sh --model OpenUncensored/Inkling-2-Mini-Uncensored --verify
```

### Connect Your Client

#### `curl` (OpenAI Chat Completions · Streaming)

```bash
curl http://127.0.0.1:18128/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Mini",
    "messages": [{"role": "user", "content": "Explain why keeping K in BF16 prevents attention routing flips."}],
    "stream": true
  }'
```

*(Check `curl -s http://127.0.0.1:18128/v1/models` if you loaded another checkpoint such as `Inkling-2-Mini-Uncensored`.)*

#### Python (`openai` SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18128/v1", api_key="local")
stream = client.chat.completions.create(
    model="Inkling-2-Mini",
    messages=[{"role": "user", "content": "Write a minimal Metal reduction kernel."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

#### Claude Code (Native Anthropic `/v1/messages` API)

```bash
model=Inkling-2-Mini
ANTHROPIC_BASE_URL=http://127.0.0.1:18128 ANTHROPIC_AUTH_TOKEN=mlx-dspark \
  ANTHROPIC_MODEL="$model" ANTHROPIC_DEFAULT_OPUS_MODEL="$model" \
  ANTHROPIC_DEFAULT_SONNET_MODEL="$model" ANTHROPIC_DEFAULT_HAIKU_MODEL="$model" \
  ANTHROPIC_DEFAULT_FABLE_MODEL="$model" claude
```

Set `model` to an ID from `/v1/models`. The router returns HTTP 503 if no ready worker serves the requested model.
Use `Inkling-2-Mini@18130` to select a specific worker. A retry can use another replica of the same checkpoint only for requests without a port.

#### T3 Code / T3-Voice (`Inkling Local`)

Once `local.inkling-mlx.router` is running on `:18128`, it automatically updates `~/.local/share/inkling-t3/agent/models.json` with every ready model ID so `inkling-local/<model-id>` appears immediately in T3 Code and T3-Voice.

### Runtime Environment Overrides

Toggle precision or features without reinstalling (set inside `~/Library/LaunchAgents/local.inkling-mlx.plist` and restart `local.inkling-mlx`):

| Variable | Values | Effect |
| :--- | :--- | :--- |
| `MLX_DSPARK_INKLING_TURBO` | `1` (default) / `0` | Enable or disable Turbo Metal kernels and `MegaMoESConvOp v3` |
| `MLX_DSPARK_INKLING_TURBO_PRECISION` | `qvgo8` (default) / `head8` / `bf16` | Select Candidate C (`qvgo8`), Candidate B (`head8`), or strict released `bf16` |
| `MLX_DSPARK_SAMPLED_TREE` | `1` (default) / `0` | Enable or disable lossless One-Sync GPU Sampled Tree at `T > 0` |

---

## Verified Benchmarks

### Qwen4-35B-A3B

On 26 December 2026, the [model registry](docs/data/models.json) recorded five paired blocks per workload on an M3 Max with 128 GB.
Across five workloads, the pooled decode rate rose from **42.09 to 100.72 tokens/s**.
Experiment 20 reported a paired speedup of **2.32×** with an interval of **2.12–2.56×**.
These rates measure token generation. They exclude the time to load the model.

### Inkling-2-Mini

Measured on **Apple M3 Max** (16-core CPU, 40-core GPU, 128 GB unified memory, AC power, quiet host) with `thinkingmachines/Inkling-2-Mini` + `incoai/Inkling-2-Mini-DFlash2` (`256`-token 4-prompt mean). Full raw runs, 3-part SHA-256-locked papers, and an interactive 3D Metal kernel explorer live in [`tranquilo12/TPSExperiments`](https://github.com/tranquilo12/TPSExperiments).

| Configuration | `T = 0` Mean | `T = 0` Chat | `T = 1` Mean | Round Time (`T = 0`) | 4-Tier Quality Gate (vs Stock `bf16`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Unsloth GGUF (`llama.cpp b12629` + `ngram-mod`) | `29.82 tok/s` | — | `26.48 tok/s` | — | Reference GGUF |
| Stock MLX (`bf16`, no drafter) | `30.20 tok/s` | — | `30.21 tok/s` | `33.13 ms` | Exact baseline |
| Fused Metal + DFlash 2 (upstream `v0.21.3` `bf16`) | `96.52 tok/s` | `70.8 tok/s` | `80.69 tok/s` | `45.92 ms` | Tiers 1–3 PASS (`20/22` Tier 4) |
| **Turbo v1 · Candidate C** (`qvgo8` + MegaMoE + Tree) | `105.98 tok/s` | `84.63 tok/s` | `92.48 tok/s` | `40.39 ms` | **4/4 PASS** (`KL=0.00239`, `0` large, `22/22` T4) |
| **Turbo v3 (`qvgo8` + MegaMoE v3 + D-Cut)** | **`113.05 tok/s`** | **`93.82 tok/s`** | **`105.60 tok/s`** | **`35.48 ms`** | **4/4 PASS** (`KL≤0.00242`, `PPL≤0.262%`, `22/22` T4) |
| **+ `49k` Empirical FR-Spec Shortlist (Default)** | **`+1.74%`** | **`+5.37%` ext `T=1`** | **`[+1.17%, +2.30%]` ABBA** | `−25%` sub-head | **PASS** (`92.68%` vs `76.60%` chat top-16 match) |

> **Why `k_proj` stays BF16 (`qvgo8`):** Quantizing attention keys (`k_proj`) to 8-bit spiked position-4 KL divergence by `14.9×` and flipped next-token choices. Keeping `K`, `R`, and `Sink` in BF16 while packing `Q, V, Gate, O` at 8-bit `gs32` delivers the bandwidth win while passing all 4 quality tiers (`22/22`).

---

## Selective Upstream Sync

Both GitHub Actions ([`.github/workflows/upstream-sync.yml`](.github/workflows/upstream-sync.yml), daily at `03:30 UTC`) and the local CLI (`mlx-dspark-upgrade`, daily LaunchAgent at `04:15`) share [`.local-upgrade-policy.json`](.local-upgrade-policy.json) and [`scripts/selective_upstream_sync.py`](scripts/selective_upstream_sync.py). Each commit from `ARahim3/mlx-dspark` is evaluated in an isolated temporary Git worktree: safe runtime commits are imported automatically, while commits touching protected Turbo hot-path kernels or locally owned files are skipped cleanly for review.

```bash
mlx-dspark-upgrade --check                     # Dry-run triage of new upstream commits
mlx-dspark-upgrade --apply                     # Apply safe upstream commits + verify + restart
mlx-dspark-upgrade --inspect <SHA>             # Inspect any SKIP_HOTPATH / SKIP_CONFLICT commit
mlx-dspark-upgrade --apply --allow-commit SHA  # Explicitly opt in after reviewing
mlx-dspark-upgrade --status                    # Branch, MLX ABI, sync history, live /health
mlx-dspark-upgrade --rollback                  # Atomic rollback to latest backup/pre-upgrade-* tag
mlx-dspark-upgrade --rebuild-native            # Rebuild _inkling_turbo_moe after an MLX update
```

### Live Local Paths (After Installation)

| Role | Path / Endpoint |
| :--- | :--- |
| Isolated Python venv (editable install) | `~/.local/share/inkling-mlx/venv` |
| Native Menu Bar App | `/Applications/MLXMonitor.app` (`local.inkling-mlx.monitor`) |
| LaunchAgents | `~/Library/LaunchAgents/local.inkling-mlx{,.router,.monitor,.upgrade}.plist` |
| Pool Router (OpenAI + Anthropic APIs) | `http://127.0.0.1:18128` (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/messages`) |
| Primary & Parallel Workers | `http://127.0.0.1:18129` (primary) · `http://127.0.0.1:18130+` (parallel) |
| Logs | `~/.local/share/inkling-mlx/{server,router,monitor,upgrade-launchd}.log` |

---

## Troubleshooting

Check the worker, router, app and a streaming request.

```bash
~/.local/bin/mlx-dspark-doctor --wait 600
curl -fsS http://127.0.0.1:18129/health
curl -fsS http://127.0.0.1:18128/health
curl -fsS http://127.0.0.1:18128/v1/models
```

Wait for the worker to report `ok` and the router to report at least one ready backend.
If a model fails to load, check `~/.local/share/inkling-mlx/server.log`.
For Qwen4, check that the target and drafter downloads both contain their configuration files.
Run the installer online again if either download lacks files.

<details>
<summary><strong><code>MLXMonitor.app</code> was skipped during install</strong></summary>

`MLXMonitor.app` targets the macOS 26 Liquid Glass SDK (`Swift 6.2+`). On macOS 15 or earlier, `install.sh` skips the UI cleanly while installing the full Turbo v3 server and native Metal kernels.

</details>

<details>
<summary><strong><code>launchctl bootstrap</code> error 5 when switching models</strong></summary>

Large GPU processes can take 1–2 seconds to release unified memory after `launchctl bootout`. Wait until `launchctl print "gui/$(id -u)/local.inkling-mlx"` exits non-zero before re-running `./scripts/install.sh` (see [Switching Models Cleanly](#switching-models-cleanly)).

</details>

<details>
<summary><strong><code>cmake not found</code> warning during install</strong></summary>

Install CMake via `brew install cmake` and run `mlx-dspark-upgrade --rebuild-native` (or re-run `./scripts/install.sh`) to compile `_inkling_turbo_moe`. Without CMake, the fused Python Metal fallback remains active automatically.

</details>

<details>
<summary><strong><code>+ Parallel</code> button is disabled in <code>MLXMonitor</code></strong></summary>

Spawning a parallel replica requires at least **`26 GB` of free unified memory** and **`Normal` macOS memory pressure**. Close memory-heavy apps or eject unused models to enable parallel spawning.

</details>

<details>
<summary><strong><code>mlx-dspark-upgrade</code> refuses to run</strong></summary>

The selective upgrader expects a clean Git working tree before evaluating upstream commits. Check `git status` and commit or stash any local modifications first.

</details>

---

## Uninstall

Run `./scripts/uninstall.sh` to remove the worker, router, monitor and update agents.
This command keeps the app, Python environment and logs.
Use `./scripts/uninstall.sh --purge` to remove these files too. The model caches remain separate.

## Research, Papers & Credits

- **Research Archive, 3-Part Monograph & 3D Kernel Explorer:** [`tranquilo12/TPSExperiments`](https://github.com/tranquilo12/TPSExperiments)
- **Upstream Base & License:** Built directly on [`ARahim3/mlx-dspark`](https://github.com/ARahim3/mlx-dspark) (MIT License — see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
