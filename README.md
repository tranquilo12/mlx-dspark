# mlx-dspark (Inkling-2-Mini Turbo + MLXMonitor Edition)

A performance-focused fork of [`ARahim3/mlx-dspark`](https://github.com/ARahim3/mlx-dspark) for Apple Silicon that bundles:

1. **Candidate C Turbo Kernels & Native C++/Metal `MegaMoESConvOp`** (`src/mlx_dspark/inkling_turbo.py`, `native/turbo_moe/`)
   - Single-primitive MLX C++/Metal `MegaMoESConvOp` sharing one L2-resident 726 KB scratch `MTL::Buffer` across all 48 Inkling-2-Mini layer visits (100% bit-exact to `inkling_fused`, `max_abs = 0.0` across `M=1, 4, 8` and tree verify).
   - Lossless Metal fusion suite (`fused_kv_sconv_head_prep`, `q_split` `fuse_qrsg`, `batched_ctrl_norm_3`, `lazy_sink_kv`, `PACKED_MIN_KEYS = 64`) plus DFlash 2 grouped-conv & single-pass K/V fusion (`4.39 → 3.98 ms`).
   - Precision-gated weight layout (`qvgo8` default): `lm_head` affine 8-bit `gs64` (shared between target and DFlash 2 drafter, saving 521 MB RAM) + `q/v/gate/o_proj` affine 8-bit `gs32`, keeping `k_proj` in `bf16` to eliminate routing flips.
2. **Mathematically Lossless ONE-SYNC GPU Sampled Tree (`T > 0`)** (`src/mlx_dspark/tree_sampling.py`)
   - Adaptive without-replacement Sequoia tree built inside `@mx.compile`, overlapped with verify graph construction via `mx.async_eval`, and verified via sparse 512-byte `[W, K]` residual tracking (`N=7`, `max_branch=3`, `branch_alpha=0.72`, `proposal_temp_scale=0.85`).
   - Verified zero distribution bias via Monte Carlo (`χ² = 32.36` on `df = 31`) and 12-rollout stock-NLL non-inferiority (`z = 0.05`).
3. **MLXMonitor Native macOS Menu Bar UI** (`apps/MLXMonitor/`)
   - Pure SwiftUI + Liquid Glass two-tile popover & pure typographic (`M3`) menu bar readout (`MLX 19G`, `2× 38G`, live `t/s`, active/queued request counts, memory pressure, and background weight-loading progress via `/health` + `/metrics`).
4. **Intelligent Selective Upstream Sync** (`.github/workflows/upstream-sync.yml`, `scripts/selective_upstream_sync.py`, `.local-upgrade-policy.json`)
   - Runs automatically every day both in **GitHub Actions** and optionally via local macOS **LaunchAgent** (`local.inkling-mlx.upgrade`).
   - Evaluates upstream commits from `ARahim3/mlx-dspark` one-by-one in an isolated temporary Git worktree, automatically importing safe non-conflicting changes while skipping commits that touch protected Inkling hot-path kernels or conflict with local Turbo/UI hooks.

---

## Verified Performance & Quality (Apple M3 Max, 128 GB)

Measured on `thinkingmachines/Inkling-2-Mini` + `incoai/Inkling-2-Mini-DFlash2` (256 tokens, quiet host):

| Configuration | `T = 0.0` Mean (tok/s) | `T = 0.0` Chat Prose | `T = 1.0` 3-Seed Mean (tok/s) | Round Latency (`T=0`) | 4-Tier Quality Gate (vs Stock `bf16`) |
|---|---|---|---|---|---|
| Upstream Baseline (`v0.21.3`, `bf16`) | `97.9` | `70.8` | `82.6` (chain) | `45.2 ms` | Baseline (`20/22` Tier 4) |
| **Candidate A** (`bf16` + Turbo + Tree) | `100.2` | `72.0` | `86.4` (tree) | `43.3 ms` | **4/4 PASS** (`bit-exact`, `21/22` Tier 4) |
| **Candidate B** (`head8` + Turbo + Tree) | `102.9` | `76.2` | `87.5` (tree) | `41.7 ms` | **4/4 PASS** (`+0.00pp` token-force, `21/22`) |
| **Candidate C** (`qvgo8` + Turbo + Tree, **default**) | **`108.4`** | **`85.3`** | **`92.8`** (tree) | **`39.3 ms`** | **4/4 PASS** (`0` large events, **`22/22`** Tier 4) |

---

## One-Command Install (Server + MLXMonitor UI + Daily Auto-Sync)

Requires Apple Silicon macOS, [`uv`](https://docs.astral.sh/uv/), and `cmake` (`brew install uv cmake`). `MLXMonitor.app` requires macOS 26+ (Swift 6.2 Liquid Glass SDK); on older macOS versions the installer skips the UI cleanly and installs the server.

```sh
git clone https://github.com/tranquilo12/mlx-dspark.git ~/.local/share/inkling-mlx/src/mlx-dspark
cd ~/.local/share/inkling-mlx/src/mlx-dspark
./scripts/install.sh
```

Useful installer flags:
- `--precision qvgo8|head8|bf16` — choose Candidate C (default), B, or strictly released `bf16` (A)
- `--no-ui` — install the server only without `MLXMonitor.app`
- `--no-auto-upgrade` — skip installing the daily 04:15 AM selective upgrade LaunchAgent
- `--offline` — set `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` on the LaunchAgent (when weights are already cached)
- `--port 18129 --model thinkingmachines/Inkling-2-Mini` — override port or model

Once running:
```sh
curl -s http://127.0.0.1:18129/health | python3 -m json.tool
```

### Runtime Environment Overrides
Toggle precision or features without reinstalling (set in `~/Library/LaunchAgents/local.inkling-mlx.plist`):
- `MLX_DSPARK_INKLING_TURBO_PRECISION=qvgo8|head8|bf16`
- `MLX_DSPARK_INKLING_TURBO=1|0`
- `MLX_DSPARK_SAMPLED_TREE=1|0`

---

## Selective Upstream Upgrades

Both the GitHub Action (`.github/workflows/upstream-sync.yml`, daily at 03:30 UTC) and the local CLI (`mlx-dspark-upgrade`) share `.local-upgrade-policy.json` and `scripts/selective_upstream_sync.py`:

```sh
mlx-dspark-upgrade --check                     # Dry-run triage of new upstream commits
mlx-dspark-upgrade --apply                     # Apply safe upstream commits + verify + restart
mlx-dspark-upgrade --inspect <SHA>             # Inspect any SKIP_HOTPATH / SKIP_CONFLICT commit
mlx-dspark-upgrade --apply --allow-commit SHA  # Explicitly opt in after reviewing
mlx-dspark-upgrade --status                    # Branch, MLX ABI, sync history, live /health
mlx-dspark-upgrade --rollback                  # Atomic rollback to latest backup/pre-upgrade-* tag
mlx-dspark-upgrade --rebuild-native            # Rebuild _inkling_turbo_moe after an MLX update
```

### Uninstall
```sh
./scripts/uninstall.sh          # Stops & removes LaunchAgents (keeps venv/logs)
./scripts/uninstall.sh --purge  # Also removes ~/.local/share/inkling-mlx
```

---

## Credits & License
Built directly on [`ARahim3/mlx-dspark`](https://github.com/ARahim3/mlx-dspark) (MIT License — see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
