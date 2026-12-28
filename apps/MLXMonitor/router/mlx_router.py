#!/usr/bin/env python3
"""
Local parallel-aware MLX pool router for T3 Code / Pi / OpenAI / Anthropic clients.

Listens on 127.0.0.1:18128 (default) and dynamically routes requests across all
running `mlx-dspark serve` instances (:18129, :18130, :18131, ...):
  - Auto-discovers any user-owned `mlx-dspark serve` process on any port
  - Routes by requested model ID (supports multiple distinct models & N replicas each)
  - Least-busy + conversation prefix-cache-sticky scheduling so concurrent T3 threads
    fan out across parallel instances while multi-turn chats reuse prefix caches
  - True zero-buffering SSE streaming for OpenAI (/v1/chat/completions, /v1/responses)
    and Anthropic (/v1/messages) APIs
  - Automatically keeps ~/.local/share/inkling-t3/agent/models.json in sync with all
    currently deployed models so T3 Code's `Inkling Local` provider sees every model
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fan_control import FanControl
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

ROUTER_HOST = os.environ.get("MLX_ROUTER_HOST", "127.0.0.1")
ROUTER_PORT = int(os.environ.get("MLX_ROUTER_PORT", "18128"))
PI_MODELS_PATH = Path(
    os.environ.get(
        "MLX_ROUTER_PI_MODELS_JSON",
        str(Path.home() / ".local/share/inkling-t3/agent/models.json"),
    )
)
DISCOVERY_INTERVAL_S = float(os.environ.get("MLX_ROUTER_POLL_S", "1.5"))
SCAN_PORT_START = 18129
SCAN_PORT_END = 18160

HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


@dataclass
class Backend:
    port: int
    pid: int | None = None
    status: str = "unknown"
    model: str = ""
    target: str = ""
    mode: str = ""
    drafter: str | None = None
    precision: str | None = None
    context_window: int = 65536
    max_output_tokens: int = 32768
    supports_reasoning: bool = True
    max_batch: int = 1
    reported_active: int = 0
    reported_queued: int = 0
    in_flight: int = 0
    last_used: float = 0.0
    last_ok: float = 0.0
    consecutive_failures: int = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def is_ready(self) -> bool:
        return self.status == "ok" and bool(self.model) and self.consecutive_failures < 2

    @property
    def effective_load(self) -> int:
        return max(self.in_flight, self.reported_active) + self.reported_queued


class PoolState:
    def __init__(self) -> None:
        self.backends: dict[int, Backend] = {}
        self.sticky_affinity: dict[str, tuple[int, float]] = {}  # prefix_key -> (port, ts)
        self.known_models: dict[str, dict[str, Any]] = {}  # model_id -> metadata
        self.lock = asyncio.Lock()
        self.probe_client: httpx.AsyncClient | None = None
        self.proxy_client: httpx.AsyncClient | None = None
        self._rr_counter = 0

    def discover_candidate_ports(self) -> set[int]:
        """Find all ports from running `mlx-dspark serve` processes (owned by current UID)."""
        ports: set[int] = set()
        uid = os.getuid()
        try:
            out = subprocess.check_output(
                ["/bin/ps", "-u", str(uid), "-o", "pid=,command="],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
            )
            for line in out.splitlines():
                if ("mlx-dspark" in line or "mlx_dspark" in line) and " serve" in line:
                    m = re.search(r"--port(?:=|\s+)(\d+)", line)
                    if m:
                        p = int(m.group(1))
                        if p != ROUTER_PORT:
                            ports.add(p)
                    else:
                        ports.add(8080)
        except Exception:
            pass
        # Always probe primary default port + any already-tracked ports
        ports.add(18129)
        ports.update(self.backends.keys())
        return ports

    async def probe_port(self, port: int) -> tuple[int, dict[str, Any] | None]:
        assert self.probe_client is not None
        try:
            resp = await self.probe_client.get(f"http://127.0.0.1:{port}/health", timeout=0.9)
            if resp.status_code == 200:
                return port, resp.json()
        except Exception:
            pass
        return port, None

    async def refresh(self) -> None:
        ports = sorted(self.discover_candidate_ports())
        results = await asyncio.gather(*(self.probe_port(p) for p in ports))
        now = time.monotonic()

        async with self.lock:
            live_ports: set[int] = set()
            for port, health in results:
                if health is None:
                    existing = self.backends.get(port)
                    if existing and existing.in_flight == 0:
                        self.backends.pop(port, None)
                    elif existing:
                        existing.status = "offline"
                    continue

                live_ports.add(port)
                b = self.backends.get(port)
                if b is None:
                    b = Backend(port=port)
                    self.backends[port] = b

                b.status = str(health.get("status") or "unknown")
                b.pid = health.get("pid")
                b.model = str(health.get("model") or "")
                b.target = str(health.get("target") or "")
                b.mode = str(health.get("mode") or "")
                b.drafter = health.get("drafter")
                turbo = health.get("turbo") or {}
                b.precision = turbo.get("precision") if isinstance(turbo, dict) else None
                b.context_window = int(health.get("context_window") or 65536)
                b.max_output_tokens = int(health.get("max_output_tokens") or 32768)
                b.supports_reasoning = bool(health.get("supports_reasoning_effort", True))
                b.max_batch = max(1, int(health.get("max_batch") or 1))
                b.reported_active = max(0, int(health.get("active_requests") or 0))
                b.reported_queued = max(0, int(health.get("queued_requests") or 0))
                if b.status == "ok":
                    b.last_ok = now
                    b.consecutive_failures = 0

            # Drop vanished ports with no active streams
            for p in list(self.backends.keys()):
                if p not in live_ports and self.backends[p].in_flight == 0:
                    self.backends.pop(p, None)

            # Prune stale sticky entries (> 30 min, vanished, or no longer ready after unload/swap)
            cutoff = now - 1800.0
            self.sticky_affinity = {
                k: v
                for k, v in self.sticky_affinity.items()
                if v[1] >= cutoff and v[0] in self.backends and self.backends[v[0]].is_ready
            }

            # Update known deployed models catalog (never clear during brief loading restarts,
            # but clear stale routes when every backend is explicitly unloaded/no_model).
            ready_by_model: dict[str, list[Backend]] = {}
            for b in sorted(self.backends.values(), key=lambda x: x.port):
                if b.is_ready:
                    ready_by_model.setdefault(b.model, []).append(b)

            if ready_by_model:
                new_known: dict[str, dict[str, Any]] = {}
                for model_id, group in ready_by_model.items():
                    rep = group[0]
                    new_known[model_id] = {
                        "id": model_id,
                        "mode": rep.mode or "dflash",
                        "precision": rep.precision,
                        "context_window": max(x.context_window for x in group),
                        "max_output_tokens": max(x.max_output_tokens for x in group),
                        "reasoning": any(x.supports_reasoning for x in group),
                        "replicas": len(group),
                        "ports": [x.port for x in group],
                    }
                self.known_models = new_known
                self._sync_pi_models_json_locked()
            elif self.backends and all(b.status == "no_model" for b in self.backends.values()):
                self.known_models = {}

    def _sync_pi_models_json_locked(self) -> None:
        if not self.known_models:
            return
        models_list: list[dict[str, Any]] = []
        for model_id in sorted(self.known_models.keys()):
            info = self.known_models[model_id]
            mode_tag = (info.get("mode") or "mlx").upper()
            display = f"{model_id} (MLX {mode_tag} · Auto Pool)"
            entry: dict[str, Any] = {
                "id": model_id,
                "name": display,
                "reasoning": bool(info.get("reasoning", True)),
                "input": ["text"],
                "contextWindow": int(info.get("context_window") or 65536),
                "maxTokens": int(info.get("max_output_tokens") or 32768),
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                "compat": {
                    "thinkingFormat": "openai",
                    "supportsReasoningEffort": bool(info.get("reasoning", True)),
                },
            }
            models_list.append(entry)

        managed = {
            "baseUrl": f"http://{ROUTER_HOST}:{ROUTER_PORT}/v1",
            "api": "openai-completions",
            "apiKey": "mlx-dspark",
            "models": models_list,
        }
        try:
            path = PI_MODELS_PATH.resolve()
            try:
                original = path.read_text(encoding="utf-8")
            except FileNotFoundError:
                original = None
            doc = json.loads(original) if original is not None else {}
            if not isinstance(doc, dict) or not isinstance(doc.setdefault("providers", {}), dict):
                raise ValueError("Expected a JSON object with a providers object")
            local = doc["providers"].setdefault("inkling-local", {})
            if not isinstance(local, dict):
                raise ValueError("Expected an inkling-local object")
            if all(local.get(key) == value for key, value in managed.items()):
                return
            local.update(managed)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=".models.", suffix=".json", dir=path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(doc, f, indent=2)
                    f.write("\n")
                # Another client can edit the shared file while we prepare the update.
                if original is None:
                    os.link(tmp_path, path)
                elif path.read_text(encoding="utf-8") == original:
                    os.replace(tmp_path, path)
                else:
                    return
            finally:
                Path(tmp_path).unlink(missing_ok=True)
            print(
                f"[mlx-router] synced {PI_MODELS_PATH} with models: {[m['id'] for m in models_list]}",
                flush=True,
            )
        except (OSError, ValueError) as e:
            print(f"[mlx-router] warn: failed syncing {PI_MODELS_PATH}: {e}", file=sys.stderr, flush=True)

    async def acquire_backend(
        self,
        requested_model: str | None,
        prefix_key: str | None,
        exclude_ports: set[int] | None = None,
        *,
        retry_target: str | None = None,
        load_model: bool = False,
    ) -> tuple[Backend | None, str | None]:
        """Select the least-busy matching ready backend (preferring sticky prefix-cache affinity
        when that backend is free) and atomically increment `in_flight`."""
        exclude = exclude_ports or set()
        pinned_port: int | None = None
        clean_model = requested_model

        # Optional explicit port pin syntax: `Inkling-2-Mini@18130`
        if requested_model and "@" in requested_model:
            base, suffix = requested_model.rsplit("@", 1)
            if suffix.isdigit():
                pinned_port = int(suffix)
                clean_model = base

        async with self.lock:
            candidates = [
                b for b in self.backends.values()
                if b.is_ready and b.port not in exclude
                and (pinned_port is None or b.port == pinned_port)
                and (retry_target is None or (b.target or b.model) == retry_target)
            ]
            # /admin/load names a new checkpoint, not the currently loaded model.
            if clean_model and not load_model:
                want = clean_model.lower()
                exact = [b for b in candidates if b.model.lower() == want or b.target == clean_model]
                if not exact and want == "inkling-2-mini-atomicchat":
                    exact = [b for b in candidates if b.model.lower() == "inkling-2-mini"]
                candidates = exact

            if not candidates:
                return None, clean_model

            min_load = min(b.effective_load for b in candidates)
            least_busy = [b for b in candidates if b.effective_load == min_load]

            chosen: Backend | None = None
            if prefix_key and prefix_key in self.sticky_affinity:
                sticky_port, _ = self.sticky_affinity[prefix_key]
                for b in least_busy:
                    if b.port == sticky_port:
                        chosen = b
                        break

            if chosen is None:
                # Pick least-recently-used among least-busy replicas for clean fan-out
                least_busy.sort(key=lambda b: (b.last_used, b.port))
                chosen = least_busy[0]

            now = time.monotonic()
            chosen.in_flight += 1
            chosen.last_used = now
            if prefix_key:
                self.sticky_affinity[prefix_key] = (chosen.port, now)
            return chosen, chosen.model if requested_model and not load_model else clean_model

    async def release_backend(self, backend: Backend, failed: bool = False) -> None:
        async with self.lock:
            backend.in_flight = max(0, backend.in_flight - 1)
            if failed:
                backend.consecutive_failures += 1
            else:
                backend.consecutive_failures = 0


pool = PoolState()
fans = FanControl()


def compute_prefix_key(payload: dict[str, Any] | None) -> str | None:
    """Stable hash of (model + system prompt + first user turn) for prefix-cache affinity."""
    if not isinstance(payload, dict):
        return None
    parts: list[str] = [str(payload.get("model") or "")]
    sys_val = payload.get("system")
    if isinstance(sys_val, str):
        parts.append(sys_val[:512])
    elif isinstance(sys_val, list):
        parts.append(json.dumps(sys_val[:2], sort_keys=True)[:512])

    msgs = payload.get("messages")
    if isinstance(msgs, list) and msgs:
        for m in msgs[:3]:
            if isinstance(m, dict):
                role = str(m.get("role") or "")
                content = m.get("content")
                if isinstance(content, str):
                    parts.append(f"{role}:{content[:512]}")
                elif isinstance(content, list):
                    parts.append(f"{role}:{json.dumps(content[:2], sort_keys=True)[:512]}")
                if role == "user":
                    break
    if len(parts) <= 1:
        return None
    return hashlib.sha256("|".join(parts).encode("utf-8", errors="ignore")).hexdigest()[:20]


def filter_request_headers(headers: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() not in HOP_BY_HOP_HEADERS:
            out[k] = v
    return out


def filter_response_headers(headers: httpx.Headers, backend_port: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() not in HOP_BY_HOP_HEADERS:
            out[k] = v
    out["X-MLX-Backend-Port"] = str(backend_port)
    return out


async def handle_health(request: Request) -> JSONResponse:
    async with pool.lock:
        backends_list = [
            {
                "port": b.port,
                "pid": b.pid,
                "status": b.status,
                "model": b.model,
                "mode": b.mode,
                "precision": b.precision,
                "context_window": b.context_window,
                "in_flight": b.in_flight,
                "reported_active": b.reported_active,
                "ready": b.is_ready,
            }
            for b in sorted(pool.backends.values(), key=lambda x: x.port)
        ]
        ready_count = sum(1 for b in pool.backends.values() if b.is_ready)
        models = dict(pool.known_models)

    return JSONResponse(
        {
            "status": "ok" if ready_count > 0 else "no_backends",
            "router": "mlx-pool-router",
            "port": ROUTER_PORT,
            "ready_backends": ready_count,
            "fan_control": fans.status,
            "total_backends": len(backends_list),
            "models": models,
            "backends": backends_list,
        }
    )


async def handle_models(request: Request) -> JSONResponse:
    # Ensure fresh view if empty
    if not any(b.is_ready for b in pool.backends.values()):
        await pool.refresh()

    async with pool.lock:
        by_model: dict[str, list[Backend]] = {}
        for b in sorted(pool.backends.values(), key=lambda x: x.port):
            if b.is_ready:
                by_model.setdefault(b.model, []).append(b)

        now_ts = int(time.time())
        data = []
        for model_id, group in sorted(by_model.items()):
            rep = group[0]
            data.append(
                {
                    "id": model_id,
                    "object": "model",
                    "created": now_ts,
                    "owned_by": "mlx-dspark-pool",
                    "display_name": f"{model_id} (mlx-dspark {rep.mode} ×{len(group)})",
                    "x_mlx_pool": {
                        "replicas": len(group),
                        "ports": [b.port for b in group],
                        "mode": rep.mode,
                        "precision": rep.precision,
                        "context_window": max(b.context_window for b in group),
                    },
                }
            )
    return JSONResponse({"object": "list", "data": data})


async def proxy_request(request: Request) -> Response:
    assert pool.proxy_client is not None
    raw_body = await request.body()
    payload: dict[str, Any] | None = None
    requested_model: str | None = None
    if raw_body:
        try:
            parsed = json.loads(raw_body)
            if isinstance(parsed, dict):
                payload = parsed
                m = parsed.get("model")
                if "model" in parsed:
                    if not isinstance(m, str) or not m.strip():
                        return JSONResponse({"error": {"message": "Invalid model ID"}}, status_code=400)
                    requested_model = m.strip()
        except Exception:
            pass

    prefix_key = compute_prefix_key(payload)
    path = request.url.path
    query = request.url.query
    suffix = f"{path}?{query}" if query else path
    fwd_headers = filter_request_headers(request.headers)

    # Refresh immediately if no ready backend currently cached
    if not any(b.is_ready for b in pool.backends.values()):
        await pool.refresh()

    tried: set[int] = set()
    last_error: str = "no ready mlx-dspark backends available"

    retry_target = None
    load_model = path.rstrip("/") == "/admin/load"
    for _attempt in range(4):
        backend, clean_model = await pool.acquire_backend(
            requested_model, prefix_key, exclude_ports=tried,
            retry_target=retry_target, load_model=load_model,
        )
        if backend is None:
            break
        tried.add(backend.port)
        if not load_model:
            retry_target = backend.target or backend.model

        body_to_send = raw_body
        # Rewrite model if stripped `@port` or mapped alias to backend's actual model id
        if payload is not None and clean_model and clean_model != payload.get("model"):
            updated = dict(payload)
            updated["model"] = clean_model
            body_to_send = json.dumps(updated).encode("utf-8")

        target_url = f"{backend.base_url}{suffix}"
        upstream_req = pool.proxy_client.build_request(
            method=request.method,
            url=target_url,
            headers=fwd_headers,
            content=body_to_send,
        )

        try:
            upstream_resp = await pool.proxy_client.send(upstream_req, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError) as e:
            last_error = f"backend :{backend.port} unreachable: {e}"
            await pool.release_backend(backend, failed=True)
            continue
        except Exception as e:
            await pool.release_backend(backend, failed=True)
            return JSONResponse({"error": {"message": f"router error: {e}", "type": "server_error"}}, status_code=502)

        resp_headers = filter_response_headers(upstream_resp.headers, backend.port)
        media_type = upstream_resp.headers.get("content-type")

        async def stream_gen(resp: httpx.Response, b: Backend):
            failed = False
            try:
                async for chunk in resp.aiter_raw():
                    if chunk:
                        yield chunk
            except asyncio.CancelledError:
                raise
            except Exception:
                failed = True
                raise
            finally:
                try:
                    await resp.aclose()
                finally:
                    await pool.release_backend(b, failed=failed)

        return StreamingResponse(
            stream_gen(upstream_resp, backend),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=media_type,
        )

    return JSONResponse(
        {"error": {"message": last_error, "type": "service_unavailable"}},
        status_code=503,
    )


async def discovery_loop() -> None:
    while True:
        try:
            await pool.refresh()
        except Exception as e:
            print(f"[mlx-router] discovery error: {e}", file=sys.stderr, flush=True)
        await asyncio.sleep(DISCOVERY_INTERVAL_S)


async def fan_loop() -> None:
    while True:
        now = time.monotonic()
        async with pool.lock:
            loaded = sum(b.is_ready and now - b.last_ok < max(8, 3 * DISCOVERY_INTERVAL_S)
                         for b in pool.backends.values())
        await fans.update(loaded)
        await asyncio.sleep(2)


@asynccontextmanager
async def lifespan(_app: Starlette):
    pool.probe_client = httpx.AsyncClient(
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=8),
        timeout=httpx.Timeout(1.0),
    )
    pool.proxy_client = httpx.AsyncClient(
        limits=httpx.Limits(max_connections=128, max_keepalive_connections=32),
        timeout=httpx.Timeout(connect=5.0, read=None, write=60.0, pool=None),
    )
    await pool.refresh()
    task = asyncio.create_task(discovery_loop())
    cooling = asyncio.create_task(fan_loop())
    try:
        yield
    finally:
        cooling.cancel()
        await asyncio.gather(cooling, return_exceptions=True)
        await fans.update(0)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        if pool.probe_client:
            await pool.probe_client.aclose()
        if pool.proxy_client:
            await pool.proxy_client.aclose()


app = Starlette(
    routes=[
        Route("/health", handle_health, methods=["GET"]),
        Route("/v1/models", handle_models, methods=["GET"]),
        Route("/models", handle_models, methods=["GET"]),
        Route("/{path:path}", proxy_request, methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"]),
    ],
    lifespan=lifespan,
)


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=ROUTER_HOST,
        port=ROUTER_PORT,
        log_level="warning",
        access_log=False,
    )
