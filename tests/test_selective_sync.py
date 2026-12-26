"""Unit tests for the selective upstream sync engine and local Turbo + MLXMonitor invariants."""

from __future__ import annotations

import importlib.util
import json
import plistlib
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import call, patch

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


class TestWorkerConfiguration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name)
        self.enterContext(patch.object(Path, "home", return_value=home))
        self.policy = SYNC.load_policy(REPO_ROOT)
        self.plist = home / "Library/LaunchAgents" / (self.policy["launchd_label"] + ".plist")
        self.plist.parent.mkdir(parents=True)
        self.upgrade = self.enterContext(patch.object(SYNC, "cmd_upgrade", return_value=0))
        self.status = self.enterContext(patch.object(SYNC, "cmd_status", return_value=0))
        self.rollback = self.enterContext(patch.object(SYNC, "cmd_rollback", return_value=0))

    def launch_agent(self, host="127.0.0.2", port="19999"):
        return {
            "Label": self.policy["launchd_label"],
            "ProgramArguments": [
                "/bin/mlx-dspark", "serve", "--model", "mlx-community/Qwen3-8B-8bit",
                "--mode", "dflash", "--host", host, "--port", port, "--max-batch", "1",
            ],
        }

    def invoke(self, *options):
        with patch.object(sys, "argv", ["sync", *options]):
            return SYNC.main()

    def test_local_operations_use_the_installed_worker(self):
        self.plist.write_bytes(plistlib.dumps(self.launch_agent()))
        for option, command in (
            ("--apply", self.upgrade), ("--status", self.status), ("--rollback", self.rollback),
        ):
            with self.subTest(option=option):
                self.assertEqual(self.invoke(option), 0)
                policy = command.call_args.args[1]
                self.assertEqual(policy["metrics_url"], "http://127.0.0.2:19999/metrics")
                self.assertEqual(policy["health_url"], "http://127.0.0.2:19999/health")
                self.assertEqual(policy["expected_target"], "mlx-community/Qwen3-8B-8bit")

    def test_wildcard_binds_use_loopback_and_ipv6_uses_brackets(self):
        for host, address in (("0.0.0.0", "127.0.0.1"), ("::", "[::1]"), ("::2", "[::2]")):
            with self.subTest(host=host):
                self.plist.write_bytes(plistlib.dumps(self.launch_agent(host=host)))
                self.assertEqual(self.invoke("--apply"), 0)
                policy = self.upgrade.call_args.args[1]
                self.assertEqual(policy["health_url"], f"http://{address}:19999/health")

    def test_missing_or_invalid_worker_config_blocks_restart(self):
        for data in (
            None, b"invalid", plistlib.dumps({}),
            plistlib.dumps(self.launch_agent(port="65536")),
            plistlib.dumps(self.launch_agent(host="127.0.0.1/path")),
            plistlib.dumps(self.launch_agent() | {"Label": "another"}),
        ):
            with self.subTest(data=data), patch.object(sys, "stderr"):
                if data is not None:
                    self.plist.write_bytes(data)
                self.assertNotEqual(self.invoke("--apply"), 0)
                self.assertNotEqual(self.invoke("--rollback"), 0)
                self.upgrade.assert_not_called()
                self.rollback.assert_not_called()

    def test_status_defaults_and_non_restart_paths_do_not_require_a_worker(self):
        self.assertEqual(self.invoke("--status"), 0)
        self.assertEqual(self.status.call_args.args[1], self.policy)
        self.plist.write_bytes(b"invalid")
        for options in (("--apply", "--ci"), ("--apply", "--no-restart"), ("--check",)):
            with self.subTest(options=options):
                self.assertEqual(self.invoke(*options), 0)
                self.assertEqual(self.upgrade.call_args.args[1], self.policy)


class TestWorkerIdle(unittest.TestCase):
    def setUp(self):
        self.policy = SYNC.load_policy(REPO_ROOT)
        self.idle = {"active_requests": 0, "queued_requests": 0}

    def test_request_failures_never_prove_idle(self):
        http_error = urllib.error.HTTPError(self.policy["metrics_url"], 503, "busy", {}, None)
        for error in (TimeoutError(), http_error):
            with self.subTest(error=error), patch.object(SYNC.urllib.request, "urlopen", side_effect=error):
                self.assertFalse(SYNC.wait_until_idle(self.policy)[0])
        with patch.object(SYNC.urllib.request, "urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = b"{"
            self.assertFalse(SYNC.wait_until_idle(self.policy)[0])

    def test_requires_both_nonnegative_integer_counts(self):
        for metrics in (
            None, [], {}, {"active_requests": 0}, {"queued_requests": 0},
            *(self.idle | {key: value} for key in self.idle
              for value in (None, False, 0.1, "0", -1)),
        ):
            with (
                self.subTest(metrics=metrics),
                patch.object(SYNC, "fetch_json", return_value=metrics),
            ):
                self.assertFalse(SYNC.wait_until_idle(self.policy, max_wait_s=1)[0])

    def test_no_wait_still_checks_for_in_flight_or_queued_requests(self):
        for key in self.idle:
            with self.subTest(key=key), patch.object(SYNC, "fetch_json", return_value=self.idle | {key: 1}):
                self.assertFalse(SYNC.wait_until_idle(self.policy, max_wait_s=0)[0])
        with patch.object(SYNC, "fetch_json", return_value=self.idle) as fetch:
            self.assertTrue(SYNC.wait_until_idle(self.policy, max_wait_s=0)[0])
            fetch.assert_called_once_with(self.policy["metrics_url"], timeout=3.0)

    def test_waits_for_active_and_queued_requests_to_finish(self):
        responses = [self.idle | {"active_requests": 1}, self.idle | {"queued_requests": 1}, self.idle]
        with patch.object(SYNC, "fetch_json", side_effect=responses) as fetch, patch.object(SYNC.time, "sleep"):
            self.assertTrue(SYNC.wait_until_idle(self.policy)[0])
            self.assertEqual(fetch.call_count, 3)


class TestWorkerRestart(unittest.TestCase):
    def setUp(self):
        self.policy = SYNC.load_policy(REPO_ROOT) | {
            "expected_target": "mlx-community/Qwen3-8B-8bit",
            "health_url": "http://127.0.0.2:19999/health",
            "metrics_url": "http://127.0.0.2:19999/metrics",
        }
        self.launch = self.enterContext(patch.object(SYNC, "run"))
        self.launch.return_value.returncode = 0
        self.fetch = self.enterContext(patch.object(SYNC, "fetch_json"))
        self.enterContext(patch.object(SYNC.time, "sleep"))
        self.health = {
            "status": "ok", "model": "Qwen3-8B-8bit", "target": self.policy["expected_target"],
            "mode": "dflash", "turbo": None,
        }
        self.metrics = {"active_requests": 0, "queued_requests": 0}
        self.turbo = {"enabled": True, "mega_moe": True, "drafter_turbo": True}

    def test_healthy_qwen_needs_no_inkling_flags(self):
        self.fetch.side_effect = [{"status": "loading"}, self.health, self.metrics]
        ok, detail = SYNC.restart_and_verify_server(self.policy)
        self.assertTrue(ok, detail)
        self.launch.assert_called_once()
        self.assertEqual(self.fetch.call_args_list, [
            call(self.policy["health_url"]), call(self.policy["health_url"]),
            call(self.policy["metrics_url"]),
        ])

    def test_wrong_or_missing_model_fails_even_with_turbo(self):
        for mismatch in (
            {"model": "Other"}, {"model": None}, {"target": "other/Qwen3-8B-8bit"}, {"target": None},
        ):
            with self.subTest(mismatch=mismatch):
                self.fetch.side_effect = [self.health | {"turbo": self.turbo} | mismatch, self.metrics]
                self.assertFalse(SYNC.restart_and_verify_server(self.policy)[0])

    def test_no_restart_without_expected_target(self):
        del self.policy["expected_target"]
        self.fetch.side_effect = [self.health, self.metrics]
        self.assertFalse(SYNC.restart_and_verify_server(self.policy)[0])
        self.launch.assert_not_called()

    def test_inkling_base_variant_and_local_copy_keep_turbo_checks(self):
        for target in ("thinkingmachines/Inkling-2-Mini", "OpenUncensored/Inkling-2-Mini-Uncensored", "/tmp/renamed"):
            self.policy["expected_target"] = target
            health = self.health | {
                "target": target, "model": Path(target).name, "target_bits_supported": target == "/tmp/renamed",
            }
            with self.subTest(target=target):
                self.fetch.side_effect = [health | {"turbo": self.turbo}, self.metrics]
                self.assertTrue(SYNC.restart_and_verify_server(self.policy)[0])
                for key in self.turbo:
                    self.fetch.side_effect = [health | {"turbo": self.turbo | {key: False}}, self.metrics]
                    self.assertFalse(SYNC.restart_and_verify_server(self.policy)[0])
                self.fetch.side_effect = [health, self.metrics]
                self.assertFalse(SYNC.restart_and_verify_server(self.policy)[0])

    def test_metrics_must_still_report_both_counts_after_restart(self):
        for metrics in (None, {"active_requests": 0}, self.metrics | {"queued_requests": False}):
            with self.subTest(metrics=metrics):
                self.fetch.side_effect = [self.health | {"turbo": self.turbo}, metrics]
                self.assertFalse(SYNC.restart_and_verify_server(self.policy)[0])


class TestManualRollback(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        self.policy = {"local_branch": "main"}
        self.restart = self.enterContext(patch.object(SYNC, "restart_and_verify_server", return_value=(True, "ok")))
        self.git("init", "-b", "main")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.com")
        self.tracked = self.repo / "tracked"
        self.restored = self.repo / "restored"
        self.tracked.write_text("old")
        self.restored.write_text("original")
        self.git("add", ".")
        self.git("commit", "-m", "old")
        self.git("tag", "backup/pre-upgrade-test")
        self.restored.unlink()
        self.tracked.write_text("current")
        self.git("commit", "-am", "new")
        self.head = self.git("rev-parse", "HEAD")

    def git(self, *args):
        return SYNC.git(self.repo, *args).stdout.strip()

    def assert_refused(self):
        branch = self.git("branch", "--show-current")
        status = self.git("status", "--porcelain", "--untracked-files=all")
        with patch.object(sys, "stderr"):
            result = SYNC.cmd_rollback(self.repo, self.policy, None, None)
        self.assertEqual(self.git("rev-parse", "HEAD"), self.head)
        self.assertEqual(self.git("branch", "--show-current"), branch)
        self.assertEqual(self.git("status", "--porcelain", "--untracked-files=all"), status)
        self.assertNotEqual(result, 0)
        self.restart.assert_not_called()

    def test_rollback_preserves_unstaged_edits_on_main(self):
        self.tracked.write_text("local")
        self.assert_refused()
        self.assertEqual(self.tracked.read_text(), "local")

    def test_rollback_preserves_staged_edits_before_checkout(self):
        self.git("switch", "-c", "work")
        self.tracked.write_text("staged")
        self.git("add", "tracked")
        self.assert_refused()
        self.assertEqual(self.git("show", ":tracked"), "staged")

    def test_rollback_preserves_untracked_files_even_if_status_hides_them(self):
        self.git("config", "status.showUntrackedFiles", "no")
        self.restored.write_text("untracked")
        self.assert_refused()
        self.assertEqual(self.restored.read_text(), "untracked")

    def test_rollback_protects_ignored_paths_in_the_backup(self):
        (self.repo / ".git/info/exclude").write_text("restored\n")
        self.restored.write_text("private")
        self.assert_refused()
        self.assertEqual(self.restored.read_text(), "private")

    def test_rollback_does_not_erase_an_edit_after_checkout(self):
        git = SYNC.git

        def edit_after_checkout(repo, *args, **kwargs):
            result = git(repo, *args, **kwargs)
            if args[0] == "checkout":
                self.tracked.write_text("late edit")
            return result

        with patch.object(SYNC, "git", side_effect=edit_after_checkout), patch.object(sys, "stderr"):
            result = SYNC.cmd_rollback(self.repo, self.policy, None, None)
        self.assertEqual(self.tracked.read_text(), "late edit")
        self.assertNotEqual(result, 0)
        self.assertEqual(self.git("rev-parse", "HEAD"), self.head)
        self.restart.assert_not_called()

    def test_clean_rollback_still_restores_the_tag(self):
        (self.repo / ".git/info/exclude").write_text("cache\n")
        (self.repo / "cache").write_text("unrelated")
        self.assertEqual(SYNC.cmd_rollback(self.repo, self.policy, None, None), 0)
        self.assertEqual(self.git("rev-parse", "HEAD"), self.git("rev-parse", "backup/pre-upgrade-test"))
        self.assertEqual(self.tracked.read_text(), "old")
        self.assertEqual(self.restored.read_text(), "original")
        self.assertEqual((self.repo / "cache").read_text(), "unrelated")
        self.restart.assert_called_once_with(self.policy)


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

    def test_hotpath_commit_already_folded_in_locally_is_subsumed(self):
        """2ebe3ed's case: a local lock commit carried an upstream hot-path change without an
        Upstream-Commit trailer, so the commit kept showing up as SKIP_HOTPATH."""
        with tempfile.TemporaryDirectory(prefix="test-selective-sync-sub-") as td:
            root = Path(td)
            upstream, local = root / "upstream", root / "local"
            upstream.mkdir()

            def g(repo, *args):
                return subprocess.run(
                    ["git", *args], cwd=repo, check=True, text=True, capture_output=True
                )

            g(upstream, "init", "-b", "main")
            g(upstream, "config", "user.name", "Test")
            g(upstream, "config", "user.email", "test@example.com")
            pkg = upstream / "src" / "mlx_dspark"
            pkg.mkdir(parents=True)
            (pkg / "multirow_attn.py").write_text("MAX_SG = 32\n")
            (pkg / "inkling_fused.py").write_text("FUSED = 1\n")
            (upstream / "tests").mkdir()
            (upstream / "tests" / "test_multirow_attn.py").write_text("T = 1\n")
            g(upstream, "add", ".")
            g(upstream, "commit", "-m", "base")
            g(upstream, "tag", "v0.21.3")

            g(root, "clone", str(upstream), str(local))
            g(local, "remote", "rename", "origin", "upstream")
            g(local, "config", "user.name", "Test")
            g(local, "config", "user.email", "test@example.com")
            policy = {
                "schema_version": 2,
                "upstream_remote": "upstream",
                "upstream_url": str(upstream),
                "upstream_branch": "main",
                "base_tag": "v0.21.3",
                "local_branch": "main",
                "runtime_prefix": "src/mlx_dspark/",
                "owned_paths": [".local-upgrade-policy.json"],
                "protected_hotpath_files": [
                    "src/mlx_dspark/multirow_attn.py", "src/mlx_dspark/inkling_fused.py"],
                "shared_hook_files": [],
                "required_invariants": {},
                "health_url": "http://127.0.0.1:18129/health",
                "metrics_url": "http://127.0.0.1:18129/metrics",
                "launchd_label": "local.inkling-mlx",
            }
            (local / ".local-upgrade-policy.json").write_text(json.dumps(policy))
            # the local lock commit folds in upstream's runtime change (no trailer), but its
            # test file differs by a line — only runtime blobs decide subsumption
            (local / "src" / "mlx_dspark" / "multirow_attn.py").write_text("MAX_SG = 14\n")
            (local / "tests" / "test_multirow_attn.py").write_text("T = 2  # local\n")
            g(local, "add", ".")
            g(local, "commit", "-m", "local: lock")

            (upstream / "src" / "mlx_dspark" / "multirow_attn.py").write_text("MAX_SG = 14\n")
            (upstream / "tests" / "test_multirow_attn.py").write_text("T = 2\n")
            g(upstream, "commit", "-am", "upstream: per-width thresholds")
            (upstream / "src" / "mlx_dspark" / "inkling_fused.py").write_text("FUSED = 2\n")
            g(upstream, "commit", "-am", "upstream: real hotpath change")

            state = root / "state.json"
            state.write_text(json.dumps({"applied": {}, "skipped": {}, "last_checked": None,
                                         "last_applied": None}))
            out_json = root / "res.json"
            rc = SYNC.cmd_upgrade(
                local, policy, Path(sys.executable), apply=True, ci_mode=True,
                target_ref="upstream/main", allow_commits=set(), include_hotpath=False,
                include_non_runtime=False, no_restart=True, state_path=state, log_path=None,
                summary_path=None, json_out=out_json,
            )
            self.assertEqual(rc, 0)
            results = json.loads(out_json.read_text())["results"]
            statuses = {r["subject"]: r["status"] for r in results}
            self.assertEqual(statuses["upstream: per-width thresholds"], "SUBSUMED")
            reasons = {r["subject"]: r["reason"] for r in results}
            self.assertIn("tests/test_multirow_attn.py", reasons["upstream: per-width thresholds"])
            self.assertEqual(statuses["upstream: real hotpath change"], "SKIP_HOTPATH")
            st = json.loads(state.read_text())
            sub_sha = g(upstream, "rev-parse", "HEAD~1").stdout.strip()
            self.assertTrue(st["applied"][sub_sha]["subsumed"])
            self.assertNotIn(sub_sha, st["skipped"])
            # nothing in the local tree moved
            self.assertEqual((local / "src" / "mlx_dspark" / "inkling_fused.py").read_text(), "FUSED = 1\n")


if __name__ == "__main__":
    unittest.main()
