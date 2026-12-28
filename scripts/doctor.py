#!/usr/bin/env python3
"""
mlx-dspark-doctor — End-to-end local Apple Silicon health & live inference validator.

Checks:
  1. Hardware & runtime environment (Apple Silicon, RAM, macOS, mlx & _inkling_turbo_moe ABI)
  2. Primary worker (:18129/health) — status="ok", mode, Turbo v3 invariants on Inkling-2-Mini
  3. Pool router (:18128/health & /v1/models) — ready_backends >= 1 & active model registration
  4. MLXMonitor.app menu bar HUD (macOS 26+; informational skip on older macOS)
  5. Live streaming smoke test via :18128/v1/chat/completions (TTFT, decode tok/s, tok/rd)

Exit codes:
  0 — all required checks passed
  1 — one or more required checks failed
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CheckResult:
    name: str
    status: str  # "pass" | "warn" | "fail" | "skip"
    summary: str
    details: dict[str, Any] = field(default_factory=dict)


def _http_json(url: str, timeout: float = 3.0) -> tuple[int, dict[str, Any] | None, str | None]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw), None
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:200]
        return exc.code, None, f"HTTP {exc.code}: {body}"
    except Exception as exc:  # noqa: BLE001
        return 0, None, str(exc)


def _format_gb(num_bytes: int | float | None) -> str:
    if not num_bytes or num_bytes <= 0:
        return "0.0 GB"
    return f"{num_bytes / (1024 ** 3):.1f} GB"


def _progress_line(health: dict[str, Any]) -> str:
    dl = health.get("download") or {}
    total = dl.get("bytes_total") or 0
    done = dl.get("bytes_done") or 0
    if total > 0:
        pct = min(100.0, (done / total) * 100.0)
        return f"downloading {_format_gb(done)} / {_format_gb(total)} ({pct:.0f}%)"
    prog = health.get("progress") or {}
    stage = prog.get("stage") or health.get("phase") or "loading"
    pct = prog.get("percent")
    detail = prog.get("detail") or ""
    if isinstance(pct, (int, float)):
        pct_str = f"{pct * 100:.0f}%"
        return f"{stage} {pct_str}" + (f" · {detail}" if detail else "")
    return f"{stage}" + (f" · {detail}" if detail else "")


def wait_for_worker_ready(
    worker_url: str,
    timeout_s: float = 900.0,
    poll_s: float = 1.5,
    quiet: bool = False,
) -> tuple[bool, dict[str, Any] | None, str | None]:
    """Poll :18129/health until status=='ok', printing live download/load progress."""
    deadline = time.monotonic() + timeout_s
    start = time.monotonic()
    last_msg = ""
    is_tty = sys.stdout.isatty() and not quiet

    while time.monotonic() < deadline:
        code, data, err = _http_json(f"{worker_url}/health", timeout=2.5)
        elapsed = int(time.monotonic() - start)
        if code == 200 and isinstance(data, dict):
            st = data.get("status")
            if st == "ok":
                if is_tty and last_msg:
                    sys.stdout.write("\r" + " " * min(100, len(last_msg) + 10) + "\r")
                    sys.stdout.flush()
                return True, data, None
            if st == "no_model" and data.get("error"):
                if is_tty:
                    sys.stdout.write("\n")
                return False, data, str(data["error"])
            msg = f"  [{elapsed:>3d}s] {_progress_line(data)}"
        else:
            msg = f"  [{elapsed:>3d}s] waiting for {worker_url} ({err or 'starting'})"

        if not quiet and msg != last_msg:
            if is_tty:
                sys.stdout.write("\r" + msg[:96].ljust(96))
                sys.stdout.flush()
            else:
                print(msg, flush=True)
            last_msg = msg
        time.sleep(poll_s)

    if is_tty and last_msg:
        sys.stdout.write("\n")
    return False, None, f"timed out after {int(timeout_s)}s waiting for {worker_url}/health"


def check_environment(venv_python: Path) -> CheckResult:
    arch = platform.machine()
    mac_ver = platform.mac_ver()[0] or "unknown"
    mem_gb = 0.0
    try:
        raw_mem = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        mem_gb = int(raw_mem) / (1024 ** 3)
    except Exception:  # noqa: BLE001
        pass

    details: dict[str, Any] = {"arch": arch, "macos": mac_ver, "memory_gb": round(mem_gb, 1)}
    if arch != "arm64":
        return CheckResult("Hardware & Runtime", "fail", f"Expected Apple Silicon arm64, found {arch}", details)

    if not venv_python.exists():
        return CheckResult("Hardware & Runtime", "warn", f"macOS {mac_ver} · {mem_gb:.0f} GB (venv not found at {venv_python})", details)

    probe = (
        "import importlib.util, json, mlx.core as mx; "
        "out={'mlx': mx.__version__, 'mega_moe_native': False, 'qwen4_turbo_native': False, 'qwen4_exp': importlib.util.find_spec('mlx_lm.models.qwen4_exp') is not None, 'qwen4_qsa_stripped': True}; "
        "exec('try:\\n import mlx_dspark._inkling_turbo_moe\\n out[\"mega_moe_native\"]=True\\nexcept Exception:\\n pass'); "
        "exec('try:\\n import mlx_dspark.qwen4.native._qwen4_turbo as q\\n out[\"qwen4_turbo_native\"]=True\\n out[\"qwen4_qsa_stripped\"]=not hasattr(q, \"qsa_sparse_forward\")\\nexcept Exception:\\n pass'); "
        "print(json.dumps(out))"
    )
    try:
        out = subprocess.check_output([str(venv_python), "-c", probe], text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
        info = json.loads(out)
        details.update(info)
        mlx_v = info.get("mlx", "?")
        native = bool(info.get("mega_moe_native"))
        q4_native = bool(info.get("qwen4_turbo_native"))
        q4_exp = bool(info.get("qwen4_exp"))
        native_str = "native MegaMoE OK" if native else "Python fused fallback (install cmake for native MegaMoE)"
        q4_str = f" · Qwen4 Turbo {'OK' if q4_native else 'missing'}" + (" (qwen4_exp OK)" if q4_exp else " (qwen4_exp missing)")
        status = "pass" if (native and q4_native and q4_exp and info.get("qwen4_qsa_stripped", True)) else "warn"
        return CheckResult(
            "Hardware & Runtime",
            status,
            f"Apple Silicon · macOS {mac_ver} · {mem_gb:.0f} GB · mlx {mlx_v} · {native_str}{q4_str}",
            details,
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult("Hardware & Runtime", "warn", f"macOS {mac_ver} · {mem_gb:.0f} GB (runtime probe error: {exc})", details)


def evaluate_worker_health(
    health: dict[str, Any] | None,
    err: str | None = None,
    worker_url: str = "http://127.0.0.1:18129",
) -> CheckResult:
    if not health:
        return CheckResult("Primary Worker", "fail", f"Unreachable at {worker_url} ({err or 'no response'})")

    status_str = str(health.get("status") or "unknown")
    if status_str != "ok":
        return CheckResult("Primary Worker", "fail", f"Status is {status_str!r} ({_progress_line(health)})", {"health": health})

    model = str(health.get("model") or "unknown")
    target = str(health.get("target") or "")
    mode = str(health.get("mode") or "unknown")
    turbo = health.get("turbo") or {}
    is_inkling = "inkling" in model.lower() or "inkling" in target.lower()
    is_qwen4 = (
        "qwen4" in model.lower()
        or "qwen4" in target.lower()
        or turbo.get("family") == "qwen4_moe"
    )

    details: dict[str, Any] = {
        "model": model,
        "mode": mode,
        "drafter": health.get("drafter"),
        "context_window": health.get("context_window"),
        "max_input_tokens": health.get("max_input_tokens"),
        "max_output_tokens": health.get("max_output_tokens"),
        "slot_gib": health.get("slot_gib"),
        "fallback_reason": health.get("fallback_reason") or turbo.get("fallback_reason"),
        "turbo": turbo,
    }

    if is_qwen4:
        issues: list[str] = []
        if turbo.get("enabled") is not True:
            issues.append("turbo.enabled=false")
        if turbo.get("native_ext") is not True:
            issues.append("native_ext=false")
        if turbo.get("native_qsa") is not False:
            issues.append(f"native_qsa={turbo.get('native_qsa')}")
        if mode == "dflash":
            if turbo.get("width") != 6:
                issues.append(f"width={turbo.get('width')}")
            if turbo.get("frspec_v") != 65536:
                issues.append(f"frspec_v={turbo.get('frspec_v')}")
            drafter_val = str(health.get("drafter") or "")
            if "qwen4" not in drafter_val.lower() or "dflash" not in drafter_val.lower():
                issues.append(f"drafter={drafter_val or 'missing'}")
        fb_reason = health.get("fallback_reason") or turbo.get("fallback_reason")
        if fb_reason:
            issues.append(f"fallback_reason={fb_reason}")
        if issues:
            return CheckResult(
                "Primary Worker",
                "warn",
                f"{model} ({mode}) active, but Qwen4 Turbo checks flagged: {', '.join(issues)}",
                details,
            )
        return CheckResult(
            "Primary Worker",
            "pass",
            f"{model} · {mode} · Qwen4 Turbo M3-OFF (width=6, {turbo.get('frspec_v')} FR-Spec, native OK)",
            details,
        )

    if is_inkling:
        missing = []
        if not turbo.get("enabled"):
            missing.append("turbo.enabled=false")
        if turbo.get("precision") not in ("qvgo8", "head8", "bf16"):
            missing.append(f"precision={turbo.get('precision')}")
        if not turbo.get("mega_moe_v3"):
            missing.append("mega_moe_v3=false")
        if turbo.get("frspec") and turbo.get("frspec_v") != 49152:
            missing.append(f"frspec_v={turbo.get('frspec_v')}")

        prec = turbo.get("precision", "?")
        fr_v = turbo.get("frspec_v", "off")
        if missing:
            return CheckResult(
                "Primary Worker",
                "warn",
                f"{model} ({mode}) active, but Turbo checks flagged: {', '.join(missing)}",
                details,
            )
        return CheckResult(
            "Primary Worker",
            "pass",
            f"{model} · {mode} · Turbo v3 ({prec}, MegaMoE v3, {fr_v} FR-Spec)",
            details,
        )

    return CheckResult("Primary Worker", "pass", f"{model} · mode={mode} · ready", details)


def evaluate_router_health(
    health: dict[str, Any] | None,
    models_payload: dict[str, Any] | None,
    expected_model: str | None = None,
    router_url: str = "http://127.0.0.1:18128",
) -> CheckResult:
    if not health:
        return CheckResult(
            "Pool Router",
            "fail",
            f"Unreachable at {router_url} (run ./apps/MLXMonitor/router/install_router.sh)",
        )

    ready = int(health.get("ready_backends") or 0)
    if health.get("status") != "ok" or ready < 1:
        return CheckResult("Pool Router", "fail", f"Router up on {router_url} but ready_backends={ready}", {"health": health})

    model_ids = [m.get("id") for m in (models_payload or {}).get("data", []) if isinstance(m, dict) and m.get("id")]
    if expected_model and expected_model not in model_ids:
        return CheckResult(
            "Pool Router",
            "warn",
            f"ready_backends={ready}, but {expected_model} not yet in /v1/models ({model_ids})",
            {"ready_backends": ready, "models": model_ids},
        )

    listed = ", ".join(model_ids) if model_ids else "none"
    return CheckResult(
        "Pool Router",
        "pass",
        f"{router_url} · {ready} ready backend(s) · models: {listed}",
        {"ready_backends": ready, "models": model_ids},
    )


def check_mlxmonitor() -> CheckResult:
    mac_ver = platform.mac_ver()[0]
    try:
        major = int(mac_ver.split(".")[0]) if mac_ver else 0
    except ValueError:
        major = 0

    try:
        out = subprocess.check_output(["pgrep", "-x", "MLXMonitor"], text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        out = ""

    if out:
        pid = out.splitlines()[0].split()[0]
        return CheckResult("MLXMonitor UI", "pass", f"Running (PID {pid}) · menu bar HUD active", {"pid": pid})
    if major and major < 26:
        return CheckResult("MLXMonitor UI", "skip", f"Skipped on macOS {mac_ver} (requires macOS 26+ Liquid Glass SDK)")
    return CheckResult("MLXMonitor UI", "warn", "Not running (build/start via ./apps/MLXMonitor/build_app.sh)")


def parse_sse_chat_chunks(lines: list[str]) -> tuple[str, int]:
    """Extract concatenated streamed text and chunk count from OpenAI SSE lines."""
    pieces: list[str] = []
    chunks = 0
    for raw in lines:
        line = raw.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        choices = obj.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        text = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
        if text:
            pieces.append(text)
            chunks += 1
    return "".join(pieces), chunks


def run_live_inference_smoke(
    endpoint_base: str,
    model_id: str,
    worker_url: str,
    max_tokens: int = 48,
    timeout: float = 45.0,
) -> CheckResult:
    """Send one short streaming chat completion and measure TTFT & live decode tok/s."""
    url = f"{endpoint_base.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model_id,
        "messages": [
            {"role": "user", "content": "Count from 1 to 12 separated by commas, with no extra commentary."}
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    sse_lines: list[str] = []
    completion_tokens: int | None = None

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return CheckResult("Live Inference", "fail", f"HTTP {resp.status} from {url}")
            for raw_bytes in resp:
                line = raw_bytes.decode("utf-8", errors="replace")
                sse_lines.append(line)
                s = line.strip()
                if s.startswith("data:") and s[5:].strip() not in ("", "[DONE]"):
                    try:
                        obj = json.loads(s[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    usage = obj.get("usage")
                    if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                        completion_tokens = usage["completion_tokens"]
                    choices = obj.get("choices") or []
                    if choices and first_tok_t is None:
                        delta = choices[0].get("delta") or {}
                        if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                            first_tok_t = time.perf_counter()
    except Exception as exc:  # noqa: BLE001
        return CheckResult("Live Inference", "fail", f"Streaming request failed: {exc}")

    t_end = time.perf_counter()
    text, chunks = parse_sse_chat_chunks(sse_lines)
    if not text.strip():
        return CheckResult("Live Inference", "fail", "Stream completed with empty output")

    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else ((t_end - t0) * 1000.0)
    decode_s = max(1e-3, t_end - (first_tok_t or t0))
    tok_count = completion_tokens if (completion_tokens and completion_tokens > 0) else max(1, chunks)
    decode_tps = (max(1, tok_count - 1) / decode_s) if first_tok_t and tok_count > 1 else (tok_count / max(1e-3, t_end - t0))

    # Pull server-recorded decode TPS & acceptance length from /metrics when available
    _, metrics, _ = _http_json(f"{worker_url}/metrics", timeout=2.0)
    server_tps = (metrics or {}).get("mean_decode_tokens_per_sec") or 0.0
    accept_len = (metrics or {}).get("mean_accept_len") or 0.0
    reported_tps = server_tps if server_tps > 0 else decode_tps

    accept_part = f" · {accept_len:.2f} tok/rd" if accept_len > 0 else ""
    summary = f"{reported_tps:.1f} tok/s{accept_part} · TTFT {ttft_ms:.0f} ms · {tok_count} tok verified"
    return CheckResult(
        "Live Inference",
        "pass",
        summary,
        {
            "endpoint": url,
            "model": model_id,
            "tokens": tok_count,
            "ttft_ms": round(ttft_ms, 1),
            "decode_tps": round(reported_tps, 2),
            "mean_accept_len": round(accept_len, 2) if accept_len else None,
            "sample_preview": text.strip().replace("\n", " ")[:72],
        },
    )


def run_doctor(
    worker_url: str = "http://127.0.0.1:18129",
    router_url: str = "http://127.0.0.1:18128",
    wait_s: float = 0.0,
    live: bool = True,
    max_tokens: int = 48,
    quiet: bool = False,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    venv_py = Path.home() / ".local/share/inkling-mlx/venv/bin/python"
    results.append(check_environment(venv_py))

    worker_health: dict[str, Any] | None = None
    worker_err: str | None = None
    if wait_s > 0:
        ok, worker_health, worker_err = wait_for_worker_ready(worker_url, timeout_s=wait_s, quiet=quiet)
        if not ok and worker_health is None:
            results.append(evaluate_worker_health(None, worker_err, worker_url))
        else:
            results.append(evaluate_worker_health(worker_health, worker_err, worker_url))
    else:
        _, worker_health, worker_err = _http_json(f"{worker_url}/health", timeout=2.5)
        results.append(evaluate_worker_health(worker_health, worker_err, worker_url))

    active_model = str((worker_health or {}).get("model") or "") or None

    # Allow router discovery loop (1.5s) one brief retry after fresh worker readiness
    _, router_health, _ = _http_json(f"{router_url}/health", timeout=2.5)
    _, router_models, _ = _http_json(f"{router_url}/v1/models", timeout=2.5)
    if router_health and int(router_health.get("ready_backends") or 0) < 1 and wait_s > 0:
        time.sleep(2.0)
        _, router_health, _ = _http_json(f"{router_url}/health", timeout=2.5)
        _, router_models, _ = _http_json(f"{router_url}/v1/models", timeout=2.5)

    router_res = evaluate_router_health(router_health, router_models, active_model, router_url)
    results.append(router_res)
    results.append(check_mlxmonitor())

    if live:
        if results[1].status == "fail" or not active_model:
            results.append(CheckResult("Live Inference", "skip", "Skipped because primary worker is not ready"))
        else:
            target_base = router_url if router_res.status == "pass" else worker_url
            results.append(run_live_inference_smoke(target_base, active_model, worker_url, max_tokens=max_tokens))

    return results


def _print_report(results: list[CheckResult]) -> None:
    icons = {"pass": "PASS", "warn": "WARN", "fail": "FAIL", "skip": "SKIP"}
    print("")
    print("mlx-dspark doctor")
    print("────────────────────────────────────────────────────────────────────────")
    for r in results:
        tag = icons.get(r.status, r.status.upper())
        print(f"  [{tag:4s}] {r.name:<19s}  {r.summary}")
    print("────────────────────────────────────────────────────────────────────────")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate local mlx-dspark server, router, UI, and live inference.")
    parser.add_argument("--worker-url", default="http://127.0.0.1:18129", help="Primary worker base URL")
    parser.add_argument("--router-url", default="http://127.0.0.1:18128", help="Pool router base URL")
    parser.add_argument("--wait", type=float, default=0.0, help="Wait up to N seconds for worker download/warmup")
    parser.add_argument("--no-live", action="store_true", help="Skip the live streaming inference smoke test")
    parser.add_argument("--max-tokens", type=int, default=48, help="Max tokens for the live smoke prompt")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print machine-readable JSON output")
    args = parser.parse_args(argv)

    results = run_doctor(
        worker_url=args.worker_url,
        router_url=args.router_url,
        wait_s=args.wait,
        live=not args.no_live,
        max_tokens=args.max_tokens,
        quiet=args.as_json,
    )

    has_fail = any(r.status == "fail" for r in results)
    if args.as_json:
        payload = {
            "ok": not has_fail,
            "checks": [
                {"name": r.name, "status": r.status, "summary": r.summary, "details": r.details}
                for r in results
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        _print_report(results)

    return 1 if has_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
