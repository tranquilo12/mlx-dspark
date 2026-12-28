"""Model-free unit tests for Qwen4-35B-A3B Turbo M3-OFF port into mlx-dspark."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

from mlx_dspark import diagnostics, load, prefix_cache, qwen4
from mlx_dspark.dflash_model import DFlashCtxWindow
from mlx_dspark.qwen4 import compat, native
from mlx_dspark.qwen4.spec_loop import _prefill_boundaries, qwen4_generate


class Qwen4RegistryAndResolutionTests(unittest.TestCase):
    def test_registry_entry_and_allow_patterns(self) -> None:
        mode, tgt, drf = load.resolve_mode("orcarouter/Qwen4-35B-A3B-abliterated-MLX", mode="auto")
        self.assertEqual(mode, "dflash")
        self.assertEqual(tgt, "orcarouter/Qwen4-35B-A3B-abliterated-MLX")
        self.assertEqual(drf, "RadixArk/Qwen4-35B-A3B-Dflash2")
        self.assertFalse(load.lookup_drafts_default(tgt))
        self.assertIsNone(load.snapshot_allow_patterns(drf))
        self.assertIsNone(load.snapshot_allow_patterns("other/Qwen4-35B-A3B"))
        self.assertEqual(
            load.snapshot_allow_patterns(tgt),
            ["Qwen4-35B-A3B-abliterated-MLX-43GB/*"],
        )

    def test_nested_checkpoint_resolution_and_registry_match(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nested = root / compat.QWEN4_NESTED_SUBDIR
            nested.mkdir()
            (nested / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen4_moe",
                        "text_config": {"model_type": "qwen4_moe_text", "vocab_size": 248320},
                    }
                )
            )
            (nested / "model-00001-of-00001.safetensors").write_bytes(b"")
            self.assertEqual(compat.resolve_nested_checkpoint(root), nested)
            self.assertTrue(load.is_mlx_model_dir(str(root)))
            self.assertEqual(load.local_dir(str(root)), str(nested))
            entry = load._registry_entry(str(root))
            self.assertIsNotNone(entry)
            self.assertEqual(entry["id"], "qwen4-35b-a3b")

    def test_verify_target_config_rejects_missing_shard_and_bad_eos(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
            (p / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "missing.safetensors"}})
            )
            with self.assertRaises(FileNotFoundError):
                compat.verify_qwen4_target_config(p)
            (p / "missing.safetensors").write_bytes(b"")
            (p / "generation_config.json").write_text(json.dumps({"eos_token_id": [1, 2]}))
            with self.assertRaises(ValueError):
                compat.verify_qwen4_target_config(p)

    def test_native_status_reports_qsa_stripped(self) -> None:
        info = native.status()
        if info["available"]:
            self.assertFalse(info["has_qsa_sparse_forward"])
            self.assertIsNone(info["error"])
            self.assertIsNotNone(info["build"])
        else:
            self.assertIsNotNone(info["error"])


class Qwen4AdmissionTests(unittest.TestCase):
    def test_byte_admission_matrix_64gb_and_128gb(self) -> None:
        GIB = diagnostics.GIB
        q4 = 48 * GIB
        ink = 24 * GIB

        # Single Qwen4 fits on 64 GiB (48 + 8 = 56 <= 64)
        res = diagnostics.evaluate_admission(
            physical_bytes=64 * GIB,
            free_bytes=60 * GIB,
            pressure="normal",
            swap_growth_bytes=0,
            active_slot_bytes=0,
            pending_slot_bytes=0,
            next_slot_bytes=q4,
        )
        self.assertTrue(res["admit"])
        self.assertEqual(res["remaining_slots"], 1)

        # Qwen4 + Inkling denied on 64 GiB (48 + 24 + 8 = 80 > 64)
        res_mixed_64 = diagnostics.evaluate_admission(
            physical_bytes=64 * GIB,
            free_bytes=60 * GIB,
            pressure="normal",
            swap_growth_bytes=0,
            active_slot_bytes=q4,
            pending_slot_bytes=0,
            next_slot_bytes=ink,
        )
        self.assertFalse(res_mixed_64["admit"])
        self.assertIn("exceeds_physical_ram", res_mixed_64["reason"])

        # Double Qwen4 allowed on 128 GiB (48 + 48 + 8 = 104 <= 128)
        res_dbl_128 = diagnostics.evaluate_admission(
            physical_bytes=128 * GIB,
            free_bytes=70 * GIB,
            pressure="normal",
            swap_growth_bytes=0,
            active_slot_bytes=q4,
            pending_slot_bytes=0,
            next_slot_bytes=q4,
        )
        self.assertTrue(res_dbl_128["admit"])

        # Pending launch consumes capacity and prevents double-booking
        res_pending = diagnostics.evaluate_admission(
            physical_bytes=128 * GIB,
            free_bytes=70 * GIB,
            pressure="normal",
            swap_growth_bytes=0,
            active_slot_bytes=q4,
            pending_slot_bytes=q4,
            next_slot_bytes=q4,
        )
        self.assertFalse(res_pending["admit"])

        # Warning, critical, swap growth, and stale readings all block
        for kwargs in (
            {"pressure": "warn"},
            {"pressure": "critical"},
            {"swap_growth_bytes": 1024},
            {"reading_stale": True},
        ):
            r = diagnostics.evaluate_admission(
                physical_bytes=128 * GIB,
                free_bytes=100 * GIB,
                pressure=kwargs.get("pressure", "normal"),
                swap_growth_bytes=kwargs.get("swap_growth_bytes", 0),
                active_slot_bytes=0,
                pending_slot_bytes=0,
                next_slot_bytes=q4,
                reading_stale=kwargs.get("reading_stale", False),
            )
            self.assertFalse(r["admit"], f"Expected block for {kwargs}")

    def test_model_inventory_qwen4_uses_slot_gib(self) -> None:
        rows_48 = {r["id"]: r for r in diagnostics.model_inventory(ram_gb=48.0)}
        rows_64 = {r["id"]: r for r in diagnostics.model_inventory(ram_gb=64.0)}
        self.assertEqual(rows_48["qwen4-35b-a3b"]["slot_gib"], 48)
        self.assertEqual(rows_48["qwen4-35b-a3b"]["max_input_tokens"], 32768)
        self.assertEqual(rows_48["qwen4-35b-a3b"]["max_output_tokens"], 4096)
        self.assertFalse(rows_48["qwen4-35b-a3b"]["fits"])
        self.assertTrue(rows_64["qwen4-35b-a3b"]["fits"])


class Qwen4PrefixCacheAndLoopContractTests(unittest.TestCase):
    def test_trim_target_recurses_into_cachelist(self) -> None:
        cl = CacheList(KVCache(), KVCache())
        k = mx.zeros((1, 2, 12, 4), dtype=mx.bfloat16)
        v = mx.zeros((1, 2, 12, 4), dtype=mx.bfloat16)
        cl.caches[0].update_and_fetch(k, v)
        cl.caches[1].update_and_fetch(k, v)
        prefix_cache._trim_target([cl], 5)
        self.assertEqual([c.offset for c in cl.caches], [5, 5])

    def test_fingerprint_invalidation_resets_slots(self) -> None:
        pc = prefix_cache.PrefixCache(
            lambda: [KVCache()],
            lambda: [DFlashCtxWindow(cap=16)],
            min_reuse=2,
            checkpoint=True,
            fingerprint="fp-v1",
        )
        c = [KVCache()]
        c[0].update_and_fetch(mx.zeros((1, 1, 4, 4)), mx.zeros((1, 1, 4, 4)))
        w = DFlashCtxWindow(cap=16)
        w.set(mx.zeros((1, 4, 4)), end=4)
        pc.checkpoint(c, [w], 4, [1, 2, 3, 4])
        self.assertEqual(len(pc._slots), 1)
        self.assertFalse(pc.invalidate_if_mismatch("fp-v1"))
        self.assertEqual(len(pc._slots), 1)
        self.assertTrue(pc.invalidate_if_mismatch("fp-v2"))
        self.assertEqual(len(pc._slots), 0)
        self.assertEqual(pc.info()["fingerprint"], "fp-v2")

    def test_unrestricted_sampling_fallback_and_callbacks(self) -> None:
        self.assertTrue(qwen4.is_unrestricted_sampling(0.8, 1.0, 0))
        self.assertTrue(qwen4.is_unrestricted_sampling(1.0, 1.0, 0))
        self.assertFalse(qwen4.is_unrestricted_sampling(0.0, 1.0, 0))
        self.assertFalse(qwen4.is_unrestricted_sampling(0.8, 0.95, 0))
        self.assertFalse(qwen4.is_unrestricted_sampling(0.8, 1.0, 20))

        class FakeRawModel:
            def __init__(self):
                self.vocab = 16
                self.step = 0

            def make_cache(self):
                return [ArraysCache(size=1)]

            def model(self, ids, cache):
                return mx.zeros((1, ids.shape[1], 4), dtype=mx.float32)

            def lm_head(self, h):
                out = mx.zeros((*h.shape[:-1], self.vocab), dtype=mx.float32)
                out[..., 5] = 10.0
                return out

            def __call__(self, ids, cache):
                self.step += 1
                tok = 248046 if self.step >= 3 else 6
                out = mx.zeros((1, ids.shape[1], self.vocab), dtype=mx.float32)
                if tok < self.vocab:
                    out[..., tok] = 10.0
                return out

        class FakeTok:
            eos_token_id = 248046

            def decode(self, ids):
                return "".join(f"<{i}>" for i in ids)

            def convert_tokens_to_ids(self, tok):
                return 248046 if tok == "<|im_end|>" else -1

        raw = FakeRawModel()
        wrapper = SimpleNamespace(
            model=raw,
            _qwen4=True,
            _qwen4_turbo=SimpleNamespace(_qsa_has_native=True),
            qwen4_turbo={"native_ext": True, "fallback_reason": None},
        )
        rounds = []
        chunks = []
        marks = []

        def on_round(**kw):
            rounds.append(kw)

        def on_prefill_chunk(pos):
            chunks.append(pos)

        def on_prefill(cache, ctx, pos):
            marks.append(pos)

        res = qwen4_generate(
            wrapper,
            FakeTok(),
            draft_bundle={"fast_draft": SimpleNamespace(window=2048)},
            prompt_ids=[1, 2, 3, 4],
            max_new_tokens=4,
            temperature=0.8,
            top_p=1.0,
            top_k=0,
            on_round=on_round,
            on_prefill=on_prefill,
            on_prefill_chunk=on_prefill_chunk,
            prefill_marks=[4],
        )
        self.assertEqual(
            wrapper.qwen4_turbo["fallback_reason"],
            "unrestricted_sampling_stock_fallback",
        )
        self.assertEqual(chunks, [4])
        self.assertEqual(marks, [4])
        self.assertGreaterEqual(len(rounds), 1)
        self.assertIn("drafted", rounds[0])
        self.assertIn("accepted", rounds[0])
        self.assertIn("committed", rounds[0])
        self.assertEqual(rounds[0]["source"], "plain")
        self.assertEqual(res.num_tokens, len(res.token_ids))
        self.assertEqual(res.prompt_tokens, 4)

    def test_prefill_boundaries_include_marks(self) -> None:
        self.assertEqual(_prefill_boundaries(0, 5000, [4096, 4998], 2048), [2048, 4096, 4998, 5000])
        self.assertEqual(_prefill_boundaries(100, 102, [102], 2048), [102])


class Qwen4PolicyInvariantsTests(unittest.TestCase):
    def test_no_tps_suite_imports_in_runtime_qwen4(self) -> None:
        pkg_dir = Path(qwen4.__file__).resolve().parent
        for py in pkg_dir.rglob("*.py"):
            src = py.read_text(encoding="utf-8")
            self.assertNotIn("tps_suite", src, f"Unexpected tps_suite import in {py}")


class Qwen4RouterTests(unittest.TestCase):
    def _load_router(self):
        router_dir = str(Path(__file__).resolve().parents[1] / "apps" / "MLXMonitor" / "router")
        if router_dir not in sys.path:
            sys.path.insert(0, router_dir)
        import mlx_router

        return mlx_router

    def test_multimodel_routing_affinity_models_json_and_unload_cleanup(self) -> None:
        import asyncio
        from unittest.mock import AsyncMock

        R = self._load_router()

        async def scenario() -> None:
            with tempfile.TemporaryDirectory() as td:
                models_json = Path(td) / "models.json"
                with patch.object(R, "PI_MODELS_PATH", models_json):
                    state = R.PoolState()
                    q4_health = {
                        "status": "ok",
                        "pid": 111,
                        "model": "Qwen4-35B-A3B-abliterated-MLX",
                        "target": "orcarouter/Qwen4-35B-A3B-abliterated-MLX",
                        "mode": "dflash",
                        "drafter": "RadixArk/Qwen4-35B-A3B-Dflash2",
                        "context_window": 32768,
                        "max_output_tokens": 4096,
                        "supports_reasoning_effort": True,
                        "max_batch": 1,
                        "active_requests": 0,
                        "queued_requests": 0,
                        "turbo": {"enabled": True, "precision": "bf16_4bit_moe"},
                    }
                    ink_health = {
                        "status": "ok",
                        "pid": 222,
                        "model": "Inkling-2-Mini-Uncensored",
                        "target": "OpenUncensored/Inkling-2-Mini-Uncensored",
                        "mode": "dflash",
                        "drafter": "incoai/Inkling-2-Mini-DFlash2",
                        "context_window": 65536,
                        "max_output_tokens": 32768,
                        "supports_reasoning_effort": True,
                        "max_batch": 1,
                        "active_requests": 0,
                        "queued_requests": 0,
                        "turbo": {"enabled": True, "precision": "qvgo8"},
                    }
                    state.discover_candidate_ports = lambda: {18129, 18130}
                    state.probe_port = AsyncMock(side_effect=[(18129, q4_health), (18130, ink_health)])
                    await state.refresh()

                    self.assertEqual(
                        set(state.known_models.keys()),
                        {"Qwen4-35B-A3B-abliterated-MLX", "Inkling-2-Mini-Uncensored"},
                    )
                    written = json.loads(models_json.read_text(encoding="utf-8"))
                    by_id = {m["id"]: m for m in written["providers"]["inkling-local"]["models"]}
                    self.assertEqual(by_id["Qwen4-35B-A3B-abliterated-MLX"]["contextWindow"], 32768)
                    self.assertEqual(by_id["Qwen4-35B-A3B-abliterated-MLX"]["maxTokens"], 4096)
                    self.assertEqual(by_id["Inkling-2-Mini-Uncensored"]["contextWindow"], 65536)
                    self.assertEqual(by_id["Inkling-2-Mini-Uncensored"]["maxTokens"], 32768)

                    # Model-specific routing + sticky prefix affinity
                    pk = R.compute_prefix_key(
                        {"model": "Qwen4-35B-A3B-abliterated-MLX", "messages": [{"role": "user", "content": "hello"}]}
                    )
                    b1, m1 = await state.acquire_backend("Qwen4-35B-A3B-abliterated-MLX", pk)
                    self.assertIsNotNone(b1)
                    self.assertEqual(b1.port, 18129)
                    self.assertEqual(m1, "Qwen4-35B-A3B-abliterated-MLX")
                    await state.release_backend(b1)
                    self.assertEqual(state.sticky_affinity[pk][0], 18129)

                    b2, m2 = await state.acquire_backend("Inkling-2-Mini-Uncensored", "ink-key")
                    self.assertIsNotNone(b2)
                    self.assertEqual(b2.port, 18130)
                    self.assertEqual(m2, "Inkling-2-Mini-Uncensored")
                    await state.release_backend(b2)

                    # Multi-turn /v1/models reflects both distinct models
                    with patch.object(R, "pool", state):
                        resp = await R.handle_models(None)
                        body = json.loads(resp.body.decode("utf-8"))
                        ids = {item["id"] for item in body["data"]}
                        self.assertEqual(ids, {"Qwen4-35B-A3B-abliterated-MLX", "Inkling-2-Mini-Uncensored"})

                    # Unload Qwen4 -> sticky affinity for :18129 pruned
                    state.probe_port = AsyncMock(
                        side_effect=[(18129, {"status": "no_model", "pid": 111}), (18130, ink_health)]
                    )
                    await state.refresh()
                    self.assertNotIn(pk, state.sticky_affinity)
                    self.assertEqual(set(state.known_models.keys()), {"Inkling-2-Mini-Uncensored"})

                    # Unload all -> known_models cleared
                    state.probe_port = AsyncMock(
                        side_effect=[
                            (18129, {"status": "no_model", "pid": 111}),
                            (18130, {"status": "no_model", "pid": 222}),
                        ]
                    )
                    await state.refresh()
                    self.assertEqual(state.known_models, {})
                    self.assertEqual(state.sticky_affinity, {})

        asyncio.run(scenario())


class Qwen4SwapAndBindTests(unittest.TestCase):
    def test_swap_clears_stale_model_bindings_only_when_model_changes(self):
        from mlx_dspark import server

        class FakeEngine:
            def __init__(self, model_id):
                self.model_id = model_id
                self.mode = "dflash"

            def close(self):
                pass

        holder = server.EngineHolder(
            FakeEngine("Qwen4-35B-A3B-abliterated-MLX"),
            load_kwargs={
                "model": "orcarouter/Qwen4-35B-A3B-abliterated-MLX",
                "drafter": "RadixArk/Qwen4-35B-A3B-Dflash2",
                "target": "old-target",
                "family": "qwen4_moe",
                "prefix_cache": True,
            },
        )
        seen = []
        orig_load = server.Engine.load
        orig_batch = server.maybe_batch_engine
        try:
            def capture(**kw):
                seen.append(dict(kw))
                return FakeEngine(kw["model"])

            server.Engine.load = staticmethod(capture)
            server.maybe_batch_engine = lambda e, b: e

            # Cross-model swap must clear drafter/target/family while keeping server flags.
            holder.swap(model="OpenUncensored/Inkling-2-Mini-Uncensored", mode="dflash")
            self.assertNotIn("drafter", seen[-1])
            self.assertNotIn("target", seen[-1])
            self.assertNotIn("family", seen[-1])
            self.assertTrue(seen[-1]["prefix_cache"])

            # Same-model reload keeps the startup drafter binding.
            holder.swap(model="orcarouter/Qwen4-35B-A3B-abliterated-MLX", mode="dflash")
            self.assertEqual(seen[-1]["drafter"], "RadixArk/Qwen4-35B-A3B-Dflash2")
            self.assertEqual(seen[-1]["target"], "old-target")
            self.assertEqual(seen[-1]["family"], "qwen4_moe")
        finally:
            server.Engine.load = orig_load
            server.maybe_batch_engine = orig_batch

    def test_drafter_bundle_bind_rejects_non_qwen4_target(self):
        from types import SimpleNamespace

        from mlx_dspark.qwen4.compat import Qwen4DrafterBundle

        bundle = Qwen4DrafterBundle(
            draft=SimpleNamespace(),
            raw_config={"dflash_config": {}},
            repo_or_path="dummy/repo",
        )
        non_qwen4 = SimpleNamespace(args=SimpleNamespace(model_type="inkling2"))
        with self.assertRaisesRegex(ValueError, "requires a Qwen4 target"):
            bundle.bind(non_qwen4)


if __name__ == "__main__":
    unittest.main()
