"""Unit tests for the selective upstream sync engine and local Turbo + MLXMonitor invariants."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_sync_module():
    spec = importlib.util.spec_from_file_location(
        "selective_upstream_sync",
        REPO_ROOT / "scripts" / "selective_upstream_sync.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SYNC = _load_sync_module()


class TestSelectiveSyncPolicy(unittest.TestCase):
    def setUp(self):
        self.policy = SYNC.load_policy(REPO_ROOT)

    def test_required_invariants_hold_on_repo(self):
        failures = SYNC.check_invariants(REPO_ROOT, self.policy)
        self.assertEqual(failures, [], f"Local hook invariants broken: {failures}")

    def test_classify_owned_paths_skipped(self):
        for path in (
            "src/mlx_dspark/inkling_turbo.py",
            "src/mlx_dspark/tree_sampling.py",
            "native/turbo_moe/bridge.cpp",
            "apps/MLXMonitor/Sources/MLXMonitor/StatusBarView.swift",
            "scripts/install.sh",
            ".github/workflows/docs.yml",
            "README.md",
        ):
            dec, _ = SYNC.classify_commit(
                "abcdef1234567890",
                [path],
                self.policy,
                allow_commits=set(),
                include_hotpath=False,
                include_non_runtime=False,
            )
            self.assertEqual(dec, "SKIP_OWNED", f"Expected SKIP_OWNED for {path}, got {dec}")

    def test_classify_protected_hotpath_skipped(self):
        for path in (
            "src/mlx_dspark/inkling_fused.py",
            "src/mlx_dspark/inkling_kernels.py",
            "src/mlx_dspark/inkling_cache.py",
            "src/mlx_dspark/dflash_model.py",
            "src/mlx_dspark/skinny_qmm.py",
        ):
            dec, _ = SYNC.classify_commit(
                "1234567890abcdef",
                [path],
                self.policy,
                allow_commits=set(),
                include_hotpath=False,
                include_non_runtime=False,
            )
            self.assertEqual(dec, "SKIP_HOTPATH", f"Expected SKIP_HOTPATH for {path}, got {dec}")

    def test_classify_explicit_allow_overrides_hotpath(self):
        dec, _ = SYNC.classify_commit(
            "6793828abcdef1234",
            ["src/mlx_dspark/inkling_kernels.py"],
            self.policy,
            allow_commits={"6793828"},
            include_hotpath=False,
            include_non_runtime=False,
        )
        self.assertEqual(dec, "TRY_ISOLATED")

    def test_classify_shared_hook_tested(self):
        dec, _ = SYNC.classify_commit(
            "aaaabbbbccccdddd",
            ["src/mlx_dspark/server.py"],
            self.policy,
            allow_commits=set(),
            include_hotpath=False,
            include_non_runtime=False,
        )
        self.assertEqual(dec, "TRY_SHARED")

    def test_classify_isolated_runtime_safe(self):
        dec, _ = SYNC.classify_commit(
            "eeeeffff00001111",
            ["src/mlx_dspark/anthropic_api.py", "src/mlx_dspark/telemetry.py"],
            self.policy,
            allow_commits=set(),
            include_hotpath=False,
            include_non_runtime=False,
        )
        self.assertEqual(dec, "TRY_ISOLATED")

    def test_classify_non_runtime_skipped(self):
        dec, _ = SYNC.classify_commit(
            "2222333344445555",
            ["docs/content/start/mac-app.md", "Casks/mlx-dspark.rb"],
            self.policy,
            allow_commits=set(),
            include_hotpath=False,
            include_non_runtime=False,
        )
        self.assertEqual(dec, "SKIP_NON_RUNTIME")

    def test_end_to_end_isolated_cherry_pick_in_temp_repo(self):
        with tempfile.TemporaryDirectory(prefix="test-selective-sync-") as td:
            root = Path(td)
            upstream = root / "upstream"
            local = root / "local"
            upstream.mkdir()

            def g(repo, *args):
                return subprocess.run(
                    ["git", *args], cwd=repo, check=True, text=True, capture_output=True
                )

            g(upstream, "init", "-b", "main")
            g(upstream, "config", "user.name", "Test")
            g(upstream, "config", "user.email", "test@example.com")

            (upstream / "src" / "mlx_dspark").mkdir(parents=True)
            (upstream / "src" / "mlx_dspark" / "telemetry.py").write_text("X = 1\n")
            (upstream / "src" / "mlx_dspark" / "inkling_fused.py").write_text("FUSED = 1\n")
            (upstream / "src" / "mlx_dspark" / "server.py").write_text("HEAD = 1\n\n\nHOOK = 0\n")
            g(upstream, "add", ".")
            g(upstream, "commit", "-m", "base")
            g(upstream, "tag", "v0.21.3")

            # Clone into local and add local policy + hook
            g(root, "clone", str(upstream), str(local))
            g(local, "remote", "rename", "origin", "upstream")
            g(local, "config", "user.name", "Test")
            g(local, "config", "user.email", "test@example.com")
            (local / "src" / "mlx_dspark" / "server.py").write_text("HEAD = 1\n\n\nHOOK = 'LOCAL_TURBO'\n")
            policy = {
                "schema_version": 2,
                "upstream_remote": "upstream",
                "upstream_url": str(upstream),
                "upstream_branch": "main",
                "base_tag": "v0.21.3",
                "local_branch": "main",
                "runtime_prefix": "src/mlx_dspark/",
                "owned_paths": [".local-upgrade-policy.json"],
                "protected_hotpath_files": ["src/mlx_dspark/inkling_fused.py"],
                "shared_hook_files": ["src/mlx_dspark/server.py"],
                "required_invariants": {"src/mlx_dspark/server.py": ["LOCAL_TURBO"]},
                "health_url": "http://127.0.0.1:18129/health",
                "metrics_url": "http://127.0.0.1:18129/metrics",
                "launchd_label": "local.inkling-mlx",
            }
            (local / ".local-upgrade-policy.json").write_text(json.dumps(policy))
            g(local, "add", ".")
            g(local, "commit", "-m", "local: add turbo hook")

            # Add 3 upstream commits: safe isolated, conflicting hook, protected hotpath
            (upstream / "src" / "mlx_dspark" / "telemetry.py").write_text("X = 2\n")
            g(upstream, "commit", "-am", "upstream: safe telemetry fix")

            (upstream / "src" / "mlx_dspark" / "server.py").write_text("HEAD = 1\n\n\nHOOK = 'CONFLICT'\n")
            g(upstream, "commit", "-am", "upstream: conflicting hook edit")

            (upstream / "src" / "mlx_dspark" / "inkling_fused.py").write_text("FUSED = 2\n")
            g(upstream, "commit", "-am", "upstream: hotpath change")

            out_json = root / "res.json"
            rc = SYNC.cmd_upgrade(
                local,
                policy,
                Path(sys.executable),
                apply=True,
                ci_mode=True,
                target_ref="upstream/main",
                allow_commits=set(),
                include_hotpath=False,
                include_non_runtime=False,
                no_restart=True,
                state_path=None,
                log_path=None,
                summary_path=None,
                json_out=out_json,
            )
            self.assertEqual(rc, 0)
            res = json.loads(out_json.read_text())
            self.assertTrue(res["changed"])
            self.assertEqual(len(res["accepted"]), 1)
            statuses = {r["subject"]: r["status"] for r in res["results"]}
            self.assertEqual(statuses["upstream: safe telemetry fix"], "ACCEPT")
            self.assertEqual(statuses["upstream: conflicting hook edit"], "SKIP_CONFLICT")
            self.assertEqual(statuses["upstream: hotpath change"], "SKIP_HOTPATH")
            # Confirm local file states
            self.assertEqual((local / "src" / "mlx_dspark" / "telemetry.py").read_text(), "X = 2\n")
            self.assertIn("LOCAL_TURBO", (local / "src" / "mlx_dspark" / "server.py").read_text())
            self.assertEqual((local / "src" / "mlx_dspark" / "inkling_fused.py").read_text(), "FUSED = 1\n")


if __name__ == "__main__":
    unittest.main()
