#!/usr/bin/env python3
"""Intelligent selective upstream sync engine for mlx-dspark (shared by GitHub Actions & local macOS CLI).

Preserves ALL local upgrades (Candidate C Turbo kernels/MegaMoE/GPU sampled tree + MLXMonitor
menu bar UI & background-load hooks) and imports ONLY safe, non-conflicting upstream commits
from ARahim3/mlx-dspark.

Works in two modes seamlessly:
  - Local macOS mode (default): runs against the live repo, verifies native `_inkling_turbo_moe`
    ABI + isolated import smoke test, waits for idle `/metrics`, restarts LaunchAgent, and
    auto-rolls back on any `/health` regression.
  - CI / GitHub Actions mode (`--ci`): runs headless on Linux/macOS without Apple Silicon GPU
    or launchd; verifies invariants + `py_compile` + unit tests, emits a Markdown summary to
    `$GITHUB_STEP_SUMMARY` (or `--summary-file`), and leaves clean fast-forwarded commits ready
    for push or PR creation.
"""

from __future__ import annotations

import argparse
import glob
import http.client
import ipaddress
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from xml.parsers.expat import ExpatError

SCRIPT_REPO = Path(__file__).resolve().parents[1]
DEFAULT_BASE_DIR = Path.home() / ".local" / "share" / "inkling-mlx"
DEFAULT_VENV_PY = DEFAULT_BASE_DIR / "venv" / "bin" / "python"


def run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    check: bool = True,
    env: dict | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=check, env=env)


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return run(["git", *args], cwd=repo, check=check)


def load_policy(repo: Path) -> dict:
    return json.loads((repo / ".local-upgrade-policy.json").read_text())


def worker_policy(policy: dict, *, status_only: bool) -> dict:
    """Use the same worker for the idle check, restart verification and rollback."""
    label = policy["launchd_label"]
    path = Path.home() / "Library/LaunchAgents" / f"{label}.plist"
    try:
        with path.open("rb") as fp:
            agent = plistlib.load(fp)
    except FileNotFoundError:
        if status_only:
            return policy
        raise
    if not isinstance(agent, dict) or agent.get("Label") != label:
        raise ValueError(f"Expected LaunchAgent {label}")
    args = agent.get("ProgramArguments")
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args) or "serve" not in args:
        raise ValueError("Invalid worker ProgramArguments")

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--model")
    worker, _ = parser.parse_known_args(args[args.index("serve") + 1:])
    host = worker.host
    if not host or not worker.port or not 1 <= worker.port <= 65535:
        raise ValueError("Invalid worker host or port")
    if ":" in host:
        address = ipaddress.IPv6Address(host)
        host = "[::1]" if address.is_unspecified else f"[{address}]"
    elif host == "0.0.0.0":
        host = "127.0.0.1"
    elif not re.fullmatch(r"[a-zA-Z0-9._-]+", host):
        raise ValueError("Invalid worker host")
    if not worker.model or not worker.model.rstrip("/").strip():
        raise ValueError("Missing worker model")
    base = f"http://{host}:{worker.port}"
    return {
        **policy,
        "health_url": f"{base}/health",
        "metrics_url": f"{base}/metrics",
        "expected_target": worker.model.rstrip("/"),
    }


def load_state(state_path: Path) -> dict:
    if state_path.exists():
        return json.loads(state_path.read_text())
    return {"applied": {}, "skipped": {}, "last_checked": None, "last_applied": None}


def save_state(state_path: Path, state: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def log_line(log_path: Path | None, msg: str) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with log_path.open("a") as f:
        f.write(f"[{ts}] {msg}\n")


def commit_files(repo: Path, sha: str) -> list[str]:
    out = git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", sha).stdout.strip()
    return [line for line in out.splitlines() if line]


def commit_subject(repo: Path, sha: str) -> str:
    return git(repo, "show", "-s", "--format=%s", sha).stdout.strip()


def already_imported_shas(repo: Path, branch: str) -> set[str]:
    out = git(repo, "log", "--format=%B", branch).stdout
    found: set[str] = set()
    for line in out.splitlines():
        if line.startswith("Upstream-Commit: "):
            found.add(line.split(":", 1)[1].strip())
    return found


def runtime_subsumed(repo: Path, sha: str, files: list[str], runtime_prefix: str,
                     ref: str = "HEAD") -> bool:
    """True when every runtime file ``sha`` touches is already, at ``ref``, byte-identical to
    the blob ``sha`` produced (a file ``sha`` deleted must be absent at ``ref`` too).

    A local commit can fold in an upstream change without an ``Upstream-Commit:`` trailer
    (fcc1d88 carried 2ebe3ed's multirow_attn / calibrate / sdpa_split blobs). Such a commit is
    not "pending": applying it changes no runtime byte. Non-runtime files (tests, docs) are not
    compared; they never reach the live server."""
    runtime = [f for f in files if f.startswith(runtime_prefix)]
    if not runtime:
        return False
    for f in runtime:
        theirs = git(repo, "rev-parse", "-q", "--verify", f"{sha}:{f}", check=False)
        ours = git(repo, "rev-parse", "-q", "--verify", f"{ref}:{f}", check=False)
        if theirs.returncode != ours.returncode:
            return False
        if theirs.returncode == 0 and theirs.stdout.strip() != ours.stdout.strip():
            return False
    return True


def classify_commit(
    sha: str,
    files: list[str],
    policy: dict,
    *,
    allow_commits: set[str],
    include_hotpath: bool,
    include_non_runtime: bool,
) -> tuple[str, str]:
    runtime_prefix = policy["runtime_prefix"]
    owned = policy["owned_paths"]
    hotpath = set(policy["protected_hotpath_files"])
    shared = set(policy["shared_hook_files"])
    short = sha[:7]
    explicitly_allowed = (sha in allow_commits) or (short in allow_commits)

    owned_hits = [
        f for f in files
        if any(f == o or (o.endswith("/") and f.startswith(o)) for o in owned)
    ]
    if owned_hits and not explicitly_allowed:
        return "SKIP_OWNED", f"touches locally owned path(s): {', '.join(owned_hits)}"

    runtime_files = [f for f in files if f.startswith(runtime_prefix)]
    if not runtime_files:
        if include_non_runtime or explicitly_allowed:
            return "TRY_ISOLATED", "non-runtime commit explicitly included"
        preview = ", ".join(files[:3]) + ("..." if len(files) > 3 else "")
        return "SKIP_NON_RUNTIME", f"non-runtime only ({preview})"

    hot_hits = [f for f in runtime_files if f in hotpath]
    if hot_hits and not (include_hotpath or explicitly_allowed):
        return "SKIP_HOTPATH", f"touches protected hot-path file(s): {', '.join(hot_hits)}"

    shared_hits = [f for f in runtime_files if f in shared]
    if shared_hits:
        return "TRY_SHARED", f"touches shared hook file(s): {', '.join(shared_hits)}"

    return "TRY_ISOLATED", f"safe isolated runtime file(s): {', '.join(runtime_files[:3])}"


def check_invariants(wt: Path, policy: dict) -> list[str]:
    failures: list[str] = []
    for rel, needles in policy["required_invariants"].items():
        fp = wt / rel
        if not fp.exists():
            failures.append(f"missing required file: {rel}")
            continue
        text = fp.read_text()
        for needle in needles:
            if needle not in text:
                failures.append(f"{rel}: missing required hook/symbol `{needle}`")
    return failures


def verify_worktree(wt: Path, repo: Path, policy: dict, py_exe: Path, *, ci_mode: bool) -> tuple[bool, list[str]]:
    errors: list[str] = []

    # 1. Check all local invariants
    inv_errs = check_invariants(wt, policy)
    if inv_errs:
        return False, inv_errs

    # 2. Bytecode compile all Python files under src/mlx_dspark/ (incl. qwen4/)
    py_files = sorted((wt / "src" / "mlx_dspark").rglob("*.py"))
    comp = run([str(py_exe), "-m", "py_compile", *[str(p) for p in py_files]], check=False)
    if comp.returncode != 0:
        errors.append(f"py_compile failed:\n{comp.stderr.strip()}")
        return False, errors

    if ci_mode:
        # In headless CI (no Apple Silicon GPU), run our policy/invariant unit tests if present
        test_file = wt / "tests" / "test_selective_sync.py"
        if test_file.exists():
            res = run([str(py_exe), "-m", "unittest", str(test_file)], cwd=wt, check=False)
            if res.returncode != 0:
                errors.append(f"unit tests failed:\n{res.stdout}\n{res.stderr}".strip())
                return False, errors
        return True, []

    # 3. Local macOS mode: symlink compiled native .so & run real isolated import smoke test
    live_sos = glob.glob(str(repo / "src" / "mlx_dspark" / "_inkling_turbo_moe*.so"))
    if not live_sos:
        errors.append("missing compiled _inkling_turbo_moe*.so in live repo; run --rebuild-native")
        return False, errors
    wt_so = wt / "src" / "mlx_dspark" / Path(live_sos[0]).name
    if not wt_so.exists():
        wt_so.symlink_to(live_sos[0])
    q4_sos = glob.glob(str(repo / "src" / "mlx_dspark" / "qwen4" / "native" / "_qwen4_turbo*.so"))
    if q4_sos:
        wt_q4_so = wt / "src" / "mlx_dspark" / "qwen4" / "native" / Path(q4_sos[0]).name
        wt_q4_so.parent.mkdir(parents=True, exist_ok=True)
        if not wt_q4_so.exists():
            wt_q4_so.symlink_to(q4_sos[0])

    smoke = (
        "import mlx_dspark, mlx_dspark.inkling_turbo as T, mlx_dspark.tree_sampling as TS, "
        "mlx_dspark._inkling_turbo_moe as TM, mlx_dspark.qwen4 as Q4, "
        "mlx_dspark.target as TG, mlx_dspark.generate as G, mlx_dspark.server as S, mlx_dspark.cli as C; "
        "assert mlx_dspark.__file__.startswith(r'" + str(wt) + "'), mlx_dspark.__file__; "
        "assert T.turbo_enabled() and T.turbo_precision_mode() in ('qvgo8','head8','bf16'); "
        "assert hasattr(TM, 'TurboMoELayer') and hasattr(TS, 'device_sampled_tree'); "
        "assert hasattr(Q4, 'is_unrestricted_sampling'); "
        "print('SMOKE_OK', mlx_dspark.__file__)"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(wt / "src")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    res = run([str(py_exe), "-c", smoke], env=env, check=False)
    if res.returncode != 0 or "SMOKE_OK" not in res.stdout:
        errors.append(f"isolated import smoke test failed:\n{res.stdout}\n{res.stderr}".strip())
        return False, errors

    return True, []


def current_mlx_version(py_exe: Path) -> str:
    res = run([str(py_exe), "-c", "import mlx.core as mx; print(mx.__version__)"], check=False)
    return res.stdout.strip() if res.returncode == 0 else ""


def rebuild_native_extension(repo: Path, py_exe: Path) -> bool:
    builders = [repo / "native" / "turbo_moe" / "build.py"]
    q4_build = repo / "native" / "qwen4_turbo" / "build.py"
    if q4_build.exists():
        builders.append(q4_build)
    ver = current_mlx_version(py_exe)
    for build_py in builders:
        if not build_py.exists():
            print(f"ERROR: missing {build_py}", file=sys.stderr)
            return False
        print(f"Rebuilding {build_py.parent.name} against MLX {ver}...", flush=True)
        res = run([str(py_exe), str(build_py)], cwd=repo, check=False)
        if res.returncode != 0:
            print(res.stdout, file=sys.stderr)
            print(res.stderr, file=sys.stderr)
            return False
        print(res.stdout.strip(), flush=True)
    if ver:
        (repo / ".mlx-version").write_text(ver + "\n")
    return True


def fetch_json(url: str, timeout: float = 4.0) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            data = json.loads(r.read().decode())
            return data if isinstance(data, dict) else None
    except (OSError, ValueError, http.client.HTTPException):
        return None


def request_counts(metrics: dict | None) -> tuple[int, int] | None:
    if not isinstance(metrics, dict):
        return None
    counts = metrics.get("active_requests"), metrics.get("queued_requests")
    if not all(type(count) is int and count >= 0 for count in counts):
        return None
    return counts


def wait_until_idle(policy: dict, max_wait_s: float = 180.0) -> tuple[bool, str]:
    deadline = time.monotonic() + max_wait_s
    while True:
        counts = request_counts(fetch_json(policy["metrics_url"], timeout=3.0))
        if counts is None:
            return False, "Cannot verify active and queued requests from /metrics"
        active, queued = counts
        if active == 0 and queued == 0:
            return True, "idle (0 active, 0 queued)"
        if time.monotonic() >= deadline:
            return False, f"still busy after {max_wait_s:.0f}s (active={active}, queued={queued})"
        print(f"Waiting for in-flight request(s) to finish (active={active}, queued={queued})...", flush=True)
        time.sleep(3.0)


def ensure_upstream_remote(repo: Path, policy: dict) -> str:
    remote = policy["upstream_remote"]
    url = policy.get("upstream_url", "https://github.com/ARahim3/mlx-dspark.git")
    chk = git(repo, "remote", "get-url", remote, check=False)
    if chk.returncode != 0:
        git(repo, "remote", "add", remote, url)
    return remote


def fetch_upstream_safe(repo: Path, remote: str, retries: int = 2, wait_s: float = 15.0) -> tuple[bool, str]:
    res = None
    for attempt in range(1, retries + 1):
        res = git(repo, "fetch", remote, "--tags", "--prune", check=False)
        if res.returncode == 0:
            return True, "ok"
        if attempt < retries:
            time.sleep(wait_s)
    err = ((res.stderr if res else "") or (res.stdout if res else "")).strip()
    return False, err


def restart_and_verify_server(policy: dict, timeout_s: float = 90.0) -> tuple[bool, str]:
    expected = policy.get("expected_target")
    if not expected:
        return False, "Cannot verify a restart without the configured worker model"
    expected_id = expected.rsplit("/", 1)[-1]
    uid = os.getuid()
    label = policy["launchd_label"]
    res = run(["launchctl", "kickstart", "-k", f"gui/{uid}/{label}"], check=False)
    if res.returncode != 0:
        return False, f"launchctl kickstart failed: {res.stderr.strip()}"

    deadline = time.time() + timeout_s
    last_status = "unreachable"
    time.sleep(2.0)
    while time.time() < deadline:
        h = fetch_json(policy["health_url"])
        if h is not None:
            st = h.get("status")
            last_status = f"status={st} loading={h.get('loading')}"
            if st == "ok" and not h.get("loading"):
                target = h.get("target")
                if (h.get("model") != expected_id or not isinstance(target, str)
                        or target.rstrip("/") != expected):
                    return False, f"/health reports model={h.get('model')} target={target}, expected {expected}"
                # The worker also identifies local Inkling copies with a different directory name.
                if "inkling" in expected_id.lower() or h.get("target_bits_supported") is True:
                    turbo = h.get("turbo")
                    required = ("enabled", "mega_moe", "drafter_turbo")
                    if not isinstance(turbo, dict) or not all(turbo.get(k) is True for k in required):
                        return False, f"/health reports degraded turbo state: {turbo}"
                elif "qwen4" in expected_id.lower():
                    turbo = h.get("turbo")
                    if (
                        not isinstance(turbo, dict)
                        or turbo.get("enabled") is not True
                        or turbo.get("native_ext") is not True
                        or turbo.get("native_qsa") is not False
                        or turbo.get("width") != 6
                        or turbo.get("frspec_v") != 65536
                    ):
                        return False, f"/health reports degraded Qwen4 turbo state: {turbo}"
                if request_counts(fetch_json(policy["metrics_url"])) is None:
                    return False, "Invalid active or queued request count in /metrics"
                return True, f"healthy: model={expected_id}, turbo={h.get('turbo')}"
        time.sleep(2.0)
    return False, f"timed out after {timeout_s:.0f}s waiting for healthy server ({last_status})"


def _record_subsumed(state: dict, r: dict, now: str) -> None:
    """A subsumed commit is applied in content: move it out of ``skipped`` for good."""
    state["applied"][r["sha"]] = {"subject": r["subject"], "at": now, "subsumed": True}
    state["skipped"].pop(r["sha"], None)


def write_markdown_summary(
    summary_path: Path | None,
    *,
    ref: str,
    base_tag: str,
    results: list[dict],
    accepted: list[str],
    applied: bool,
) -> None:
    if summary_path is None:
        return
    lines = [
        "## Selective Upstream Sync Summary",
        "",
        f"- **Upstream range:** `{base_tag}..{ref}`",
        f"- **Mode:** `{'apply' if applied else 'check'}`",
        f"- **Accepted safe commits:** `{len(accepted)}`",
        f"- **Subsumed commits:** `{sum(r['status'] == 'SUBSUMED' for r in results)}`",
        f"- **Skipped commits:** `{sum(r['status'].startswith('SKIP_') for r in results)}`",
        "",
    ]
    if results:
        lines += [
            "| Commit | Decision | Subject | Reason |",
            "|---|---|---|---|",
        ]
        for r in results:
            subj = r["subject"].replace("|", "\\|")
            rsn = r["reason"].replace("|", "\\|")
            lines.append(f"| `{r['sha'][:7]}` | **{r['status']}** | {subj} | {rsn} |")
        lines.append("")
    else:
        lines.append("_No unseen upstream commits._\n")
    with summary_path.open("a") as f:
        f.write("\n".join(lines) + "\n")


def cmd_status(repo: Path, policy: dict, py_exe: Path, state_path: Path) -> int:
    state = load_state(state_path)
    branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    head = git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
    upstream_ref = f"{policy['upstream_remote']}/{policy['upstream_branch']}"
    up_res = git(repo, "rev-parse", "--short", upstream_ref, check=False)
    up_head = up_res.stdout.strip() if up_res.returncode == 0 else "unfetched"
    local_commits = git(repo, "log", "--oneline", f"{policy['base_tag']}..HEAD").stdout.strip().splitlines()
    tags = git(repo, "tag", "-l", "backup/pre-upgrade-*", "--sort=-creatordate").stdout.strip().splitlines()
    mlx_cur = current_mlx_version(py_exe) or "n/a"
    mlx_built = (repo / ".mlx-version").read_text().strip() if (repo / ".mlx-version").exists() else "unknown"
    health = fetch_json(policy["health_url"])

    print(f"Repo          : {repo}")
    print(f"Branch / HEAD : {branch} @ {head} (base {policy['base_tag']}, upstream {upstream_ref} @ {up_head})")
    print(f"MLX ABI       : installed={mlx_cur}, _inkling_turbo_moe built={mlx_built}")
    print(f"Local commits : {len(local_commits)} ahead of {policy['base_tag']}")
    for c in local_commits:
        print(f"  - {c}")
    print(f"Tracked sync  : applied={len(state['applied'])}, skipped={len(state['skipped'])}, last_checked={state.get('last_checked')}")
    if tags:
        print(f"Rollback tags : {', '.join(tags[:5])}")
    if health:
        print(f"Live /health  : status={health.get('status')}, turbo={health.get('turbo')}, target_bits={health.get('target_bits')}")
    else:
        print("Live /health  : unreachable")
    return 0


def cmd_inspect(repo: Path, sha: str, policy: dict) -> int:
    full = git(repo, "rev-parse", sha).stdout.strip()
    files = commit_files(repo, full)
    decision, reason = classify_commit(
        full, files, policy,
        allow_commits=set(), include_hotpath=False, include_non_runtime=False,
    )
    print(f"Commit   : {full}")
    print(f"Subject  : {commit_subject(repo, full)}")
    print(f"Policy   : {decision} — {reason}")
    print(f"Files    : {', '.join(files)}")
    print("-" * 72)
    print(git(repo, "show", "--stat", "--patch", full).stdout)
    return 0


def cmd_rollback(repo: Path, policy: dict, tag: str | None, log_path: Path | None) -> int:
    tags = git(repo, "tag", "-l", "backup/pre-upgrade-*", "--sort=-creatordate").stdout.strip().splitlines()
    target_tag = tag or (tags[0] if tags else None)
    if not target_tag:
        print("No backup/pre-upgrade-* tags found.", file=sys.stderr)
        return 1
    dirty = git(repo, "status", "--porcelain", "--untracked-files=normal").stdout.strip()
    if dirty:
        print(f"ERROR: Cannot roll back {repo} with uncommitted changes:\n{dirty}", file=sys.stderr)
        return 1
    print(f"Rolling back {policy['local_branch']} to {target_tag}...", flush=True)
    git(repo, "checkout", "--no-overwrite-ignore", policy["local_branch"])
    # Even reset --keep can overwrite ignored files that the backup tracks.
    added = git(repo, "diff", "--name-only", "-z", "--no-renames", "--diff-filter=A",
                "HEAD", target_tag, "--").stdout
    for name in added.split("\0"):
        if not name:
            continue
        path = Path(name)
        if os.path.lexists(repo / path) or any(
            (repo / parent).is_file() or (repo / parent).is_symlink() for parent in path.parents
        ):
            print(f"ERROR: Rollback can overwrite a local file at {name}", file=sys.stderr)
            return 1
    # Git must also protect edits that arrive after the status check.
    reset = git(repo, "reset", "--keep", target_tag, check=False)
    if reset.returncode:
        print(f"ERROR: Cannot roll back to {target_tag}: {reset.stderr.strip()}", file=sys.stderr)
        return 1
    ok, detail = restart_and_verify_server(policy)
    log_line(log_path, f"ROLLBACK to {target_tag}: ok={ok} ({detail})")
    print(f"Rollback complete: ok={ok} ({detail})")
    return 0 if ok else 1


def cmd_upgrade(
    repo: Path,
    policy: dict,
    py_exe: Path,
    *,
    apply: bool,
    ci_mode: bool,
    target_ref: str | None,
    allow_commits: set[str],
    include_hotpath: bool,
    include_non_runtime: bool,
    no_restart: bool,
    state_path: Path | None,
    log_path: Path | None,
    summary_path: Path | None,
    json_out: Path | None,
) -> int:
    state = load_state(state_path) if state_path else {"applied": {}, "skipped": {}}
    remote = ensure_upstream_remote(repo, policy)
    ref = target_ref or f"{remote}/{policy['upstream_branch']}"
    local_branch = policy["local_branch"]

    dirty = git(repo, "status", "--porcelain").stdout.strip()
    if dirty:
        print(f"ERROR: {repo} has uncommitted changes:\n{dirty}", file=sys.stderr)
        return 1

    print(f"Fetching {remote}...", flush=True)
    ok_fetch, fetch_err = fetch_upstream_safe(repo, remote, retries=1 if ci_mode else 2)
    if not ok_fetch:
        msg = f"SKIP_OFFLINE: could not reach {remote} ({fetch_err.splitlines()[0] if fetch_err else 'network error'})"
        print(msg, flush=True)
        log_line(log_path, msg)
        return 1 if ci_mode else 0

    base_tag = policy["base_tag"]
    imported = already_imported_shas(repo, local_branch)
    all_upstream = git(repo, "rev-list", "--reverse", f"{base_tag}..{ref}").stdout.strip().splitlines()
    pending = [sha for sha in all_upstream if sha not in imported]

    if not pending:
        print(f"Up to date: no unseen upstream commits in {base_tag}..{ref}.")
        if state_path:
            state["last_checked"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            save_state(state_path, state)
        log_line(log_path, f"CHECKED ({ref}): up to date (0 unseen commits)")
        write_markdown_summary(summary_path, ref=ref, base_tag=base_tag, results=[], accepted=[], applied=False)
        if json_out:
            json_out.write_text(json.dumps({"accepted": [], "results": [], "changed": False}, indent=2) + "\n")
        return 0

    print(f"Evaluating {len(pending)} upstream commit(s) in {base_tag}..{ref} inside an isolated worktree...\n", flush=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="mlx-dspark-upgrade-"))
    wt_dir = tmp_dir / "wt"
    temp_branch = f"tmp/upgrade-{int(time.time())}"
    results: list[dict] = []
    accepted_shas: list[str] = []

    try:
        git(repo, "worktree", "add", "-b", temp_branch, str(wt_dir), local_branch)

        for sha in pending:
            files = commit_files(repo, sha)
            subj = commit_subject(repo, sha)
            if runtime_subsumed(wt_dir, sha, files, policy["runtime_prefix"]):
                others = [f for f in files if not f.startswith(policy["runtime_prefix"])]
                reason = "runtime blobs already byte-identical in the local branch"
                if others:     # not compared, never imported: name them so a reviewer can look
                    reason += (f"; non-runtime files not compared: {', '.join(others[:3])}"
                               + ("..." if len(others) > 3 else ""))
                results.append({"sha": sha, "status": "SUBSUMED", "subject": subj, "reason": reason})
                continue
            decision, reason = classify_commit(
                sha, files, policy,
                allow_commits=allow_commits,
                include_hotpath=include_hotpath,
                include_non_runtime=include_non_runtime,
            )

            if decision.startswith("SKIP_"):
                results.append({"sha": sha, "status": decision, "subject": subj, "reason": reason})
                continue

            cp = git(wt_dir, "cherry-pick", "--no-commit", sha, check=False)
            if cp.returncode != 0:
                git(wt_dir, "cherry-pick", "--abort", check=False)
                git(wt_dir, "reset", "--hard", "HEAD")
                git(wt_dir, "clean", "-fd")
                results.append({
                    "sha": sha,
                    "status": "SKIP_CONFLICT",
                    "subject": subj,
                    "reason": f"merge conflict against local changes ({reason})",
                })
                continue

            inv_errs = check_invariants(wt_dir, policy)
            if inv_errs:
                git(wt_dir, "reset", "--hard", "HEAD")
                git(wt_dir, "clean", "-fd")
                results.append({
                    "sha": sha,
                    "status": "SKIP_INVARIANT",
                    "subject": subj,
                    "reason": f"would break local hook invariant: {inv_errs[0]}",
                })
                continue

            staged = git(wt_dir, "diff", "--cached", "--name-only").stdout.strip()
            if not staged:
                results.append({
                    "sha": sha,
                    "status": "SKIP_EMPTY",
                    "subject": subj,
                    "reason": "already subsumed by current tree",
                })
                continue

            msg = f"upstream({sha[:7]}): {subj}\n\nUpstream-Commit: {sha}\n"
            git(wt_dir, "commit", "-q", "-m", msg)
            accepted_shas.append(sha)
            results.append({"sha": sha, "status": "ACCEPT", "subject": subj, "reason": reason})

        print(f"{'SHA':9s} {'DECISION':18s} {'SUBJECT':50s} REASON")
        print("-" * 115)
        for r in results:
            print(f"{r['sha'][:7]:9s} {r['status']:18s} {r['subject'][:49]:50s} {r['reason']}")
        print()

        abi_needs_rebuild = False
        if not ci_mode:
            mlx_cur = current_mlx_version(py_exe)
            mlx_built = (repo / ".mlx-version").read_text().strip() if (repo / ".mlx-version").exists() else ""
            abi_needs_rebuild = bool(mlx_cur and mlx_built and mlx_built != mlx_cur)
            if abi_needs_rebuild:
                print(f"NOTE: MLX upgraded ({mlx_built} -> {mlx_cur}); _inkling_turbo_moe will be rebuilt.\n")

        if not accepted_shas and not abi_needs_rebuild:
            print("No safe runtime upstream commits to apply. All local upgrades remain untouched.")
            if apply and state_path:
                now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                state["last_checked"] = now
                for r in results:
                    if r["status"] == "SUBSUMED":
                        _record_subsumed(state, r, now)
                    elif r["status"].startswith("SKIP_"):
                        state["skipped"][r["sha"]] = {
                            "status": r["status"], "subject": r["subject"], "reason": r["reason"],
                        }
                save_state(state_path, state)
                log_line(log_path, f"CHECKED ({ref}): 0 safe to apply, {len(results)} skipped (live server untouched)")
            write_markdown_summary(summary_path, ref=ref, base_tag=base_tag, results=results, accepted=[], applied=False)
            if json_out:
                json_out.write_text(json.dumps({"accepted": [], "results": results, "changed": False}, indent=2) + "\n")
            return 0

        print("Running pre-promotion verification gate in isolated worktree...", flush=True)
        ok, errs = verify_worktree(wt_dir, repo, policy, py_exe, ci_mode=ci_mode)
        if not ok:
            print("VERIFICATION FAILED — aborting without modifying live branch:", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            log_line(log_path, f"VERIFICATION_FAILED ({ref}): {errs[0]}")
            return 2
        print("Verification gate PASSED.\n", flush=True)

        if not apply:
            print(f"DRY-RUN complete: {len(accepted_shas)} safe commit(s) ready. Re-run with `--apply` to promote.")
            write_markdown_summary(summary_path, ref=ref, base_tag=base_tag, results=results, accepted=accepted_shas, applied=False)
            if json_out:
                json_out.write_text(json.dumps({"accepted": accepted_shas, "results": results, "changed": False}, indent=2) + "\n")
            return 0

        if not ci_mode and not no_restart:
            idle_ok, idle_msg = wait_until_idle(policy, max_wait_s=180.0)
            if not idle_ok:
                print(f"DEFERRED: {idle_msg} — will retry on next run.", flush=True)
                log_line(log_path, f"DEFERRED ({ref}): {idle_msg}")
                return 0

        wt_head = git(wt_dir, "rev-parse", "HEAD").stdout.strip()
        backup_tag = f"backup/pre-upgrade-{time.strftime('%Y%m%d-%H%M%S')}"
        if not ci_mode:
            git(repo, "tag", backup_tag, local_branch)
            print(f"Created rollback tag: {backup_tag}", flush=True)

        git(repo, "worktree", "remove", "--force", str(wt_dir))
        git(repo, "checkout", "-q", local_branch)
        git(repo, "merge", "--ff-only", wt_head)
        git(repo, "branch", "-D", temp_branch)

        if abi_needs_rebuild and not rebuild_native_extension(repo, py_exe):
            print("Native rebuild failed — rolling back!", file=sys.stderr)
            git(repo, "reset", "--hard", backup_tag)
            return 3

        if not ci_mode and not no_restart:
            print("Restarting local.inkling-mlx and verifying live /health + /metrics...", flush=True)
            ok_live, detail = restart_and_verify_server(policy)
            if not ok_live:
                print(f"LIVE HEALTH GATE FAILED ({detail}) — auto-rolling back to {backup_tag}!", file=sys.stderr)
                git(repo, "reset", "--hard", backup_tag)
                rb_ok, rb_detail = restart_and_verify_server(policy)
                log_line(log_path, f"AUTO-ROLLBACK to {backup_tag} ({detail}); rollback ok={rb_ok} ({rb_detail})")
                return 4
            print(f"Live server verified: {detail}", flush=True)

        if state_path:
            now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            state["last_checked"] = now
            state["last_applied"] = now
            for r in results:
                if r["status"] == "ACCEPT":
                    state["applied"][r["sha"]] = {"subject": r["subject"], "at": now, "backup_tag": backup_tag}
                    state["skipped"].pop(r["sha"], None)
                elif r["status"] == "SUBSUMED":
                    _record_subsumed(state, r, now)
                elif r["status"].startswith("SKIP_"):
                    state["skipped"][r["sha"]] = {
                        "status": r["status"], "subject": r["subject"], "reason": r["reason"],
                    }
            save_state(state_path, state)
        log_line(log_path, f"APPLIED {len(accepted_shas)} safe commit(s) (skipped {len(results)-len(accepted_shas)})")
        write_markdown_summary(summary_path, ref=ref, base_tag=base_tag, results=results, accepted=accepted_shas, applied=True)
        if json_out:
            json_out.write_text(json.dumps({"accepted": accepted_shas, "results": results, "changed": True}, indent=2) + "\n")
        print(f"\nUpgrade complete: applied {len(accepted_shas)} safe commit(s).")
        return 0
    finally:
        if wt_dir.exists():
            git(repo, "worktree", "remove", "--force", str(wt_dir), check=False)
        git(repo, "branch", "-D", temp_branch, check=False)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Intelligent selective upstream sync for mlx-dspark")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Dry-run triage & verification (default)")
    mode.add_argument("--apply", action="store_true", help="Apply safe upstream commits & verify")
    mode.add_argument("--status", action="store_true", help="Show current local/upstream status")
    mode.add_argument("--inspect", metavar="SHA", help="Inspect a flagged upstream commit")
    mode.add_argument("--rollback", nargs="?", const="__LATEST__", help="Roll back to latest or specified backup tag")
    mode.add_argument("--rebuild-native", action="store_true", help="Rebuild _inkling_turbo_moe native extension")

    ap.add_argument("--repo", type=Path, default=SCRIPT_REPO, help="Path to local mlx-dspark git repo")
    ap.add_argument("--python", type=Path, default=None, help="Python executable for verification")
    ap.add_argument("--ci", action="store_true", help="Headless CI mode (skip GPU/native/launchd checks)")
    ap.add_argument("--ref", default=None, help="Upstream ref to evaluate (default: upstream/main)")
    ap.add_argument("--allow-commit", action="append", default=[], help="Explicitly opt in to a flagged SHA")
    ap.add_argument("--include-hotpath", action="store_true", help="Allow testing commits touching protected hot-path files")
    ap.add_argument("--include-non-runtime", action="store_true", help="Also import docs/README/MacApp commits")
    ap.add_argument("--no-restart", action="store_true", help="Do not restart local.inkling-mlx after --apply")
    ap.add_argument("--summary-file", type=Path, default=None, help="Write Markdown summary (defaults to $GITHUB_STEP_SUMMARY if set)")
    ap.add_argument("--json-out", type=Path, default=None, help="Write machine-readable JSON result")
    args = ap.parse_args()

    repo = args.repo.resolve()
    policy = load_policy(repo)
    if args.status or args.rollback is not None or (args.apply and not args.ci and not args.no_restart):
        try:
            policy = worker_policy(policy, status_only=args.status)
        except (OSError, ValueError, plistlib.InvalidFileException, ExpatError, argparse.ArgumentError) as exc:
            print(f"ERROR: Cannot read worker configuration: {exc}", file=sys.stderr)
            return 1
    py_exe = args.python or (Path(sys.executable) if args.ci else (DEFAULT_VENV_PY if DEFAULT_VENV_PY.exists() else Path(sys.executable)))
    state_path = None if args.ci else (DEFAULT_BASE_DIR / "upgrade-state.json")
    log_path = None if args.ci else (DEFAULT_BASE_DIR / "upgrade.log")
    summary_env = os.environ.get("GITHUB_STEP_SUMMARY")
    summary_path = args.summary_file or (Path(summary_env) if summary_env else None)

    if args.status:
        return cmd_status(repo, policy, py_exe, state_path or (DEFAULT_BASE_DIR / "upgrade-state.json"))
    if args.inspect:
        return cmd_inspect(repo, args.inspect, policy)
    if args.rollback is not None:
        return cmd_rollback(repo, policy, None if args.rollback == "__LATEST__" else args.rollback, log_path)
    if args.rebuild_native:
        return 0 if rebuild_native_extension(repo, py_exe) else 1

    return cmd_upgrade(
        repo,
        policy,
        py_exe,
        apply=bool(args.apply),
        ci_mode=bool(args.ci),
        target_ref=args.ref,
        allow_commits=set(args.allow_commit),
        include_hotpath=bool(args.include_hotpath),
        include_non_runtime=bool(args.include_non_runtime),
        no_restart=bool(args.no_restart),
        state_path=state_path,
        log_path=log_path,
        summary_path=summary_path,
        json_out=args.json_out,
    )


if __name__ == "__main__":
    raise SystemExit(main())
