"""Model-free tests for the local MLX router."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import mlx_router as router


class ModelConfigTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "models.json"
        self.enterContext(patch.object(router, "PI_MODELS_PATH", self.path))
        self.pool = router.PoolState()
        self.pool.known_models = {"Inkling-2-Mini": {}}

    def test_sync_preserves_other_settings_and_refreshes_only_managed_fields(self):
        other = {"baseUrl": "https://example.com/v1", "models": [{"id": "remote"}]}
        doc = {
            "settings": {"theme": "light"},
            "providers": {
                "other": other,
                "inkling-local": {"headers": {"custom": "keep"}, "models": []},
            },
        }
        self.path.write_text(json.dumps(doc))
        self.pool._sync_pi_models_json_locked()
        updated = json.loads(self.path.read_text())
        self.assertEqual(updated["settings"], doc["settings"])
        self.assertEqual(updated["providers"]["other"], other)
        local = updated["providers"]["inkling-local"]
        self.assertEqual(local["headers"], {"custom": "keep"})
        self.assertEqual([model["id"] for model in local["models"]], ["Inkling-2-Mini"])

    def test_sync_leaves_invalid_configuration_intact(self):
        for data in (
            b"{",
            b"\xff",
            b"[]",
            b'{"providers":null}',
            b'{"providers":{"inkling-local":[]}}',
        ):
            with self.subTest(data=data):
                self.pool = router.PoolState()
                self.pool.known_models = {"Inkling-2-Mini": {}}
                self.path.write_bytes(data)
                self.pool._sync_pi_models_json_locked()
                self.assertEqual(self.path.read_bytes(), data)

    def test_sync_leaves_unreadable_file_intact(self):
        self.path.write_text('{"custom":true}')
        with patch.object(Path, "read_text", side_effect=PermissionError):
            self.pool._sync_pi_models_json_locked()
        self.assertEqual(self.path.read_text(), '{"custom":true}')

    def test_sync_does_not_overwrite_an_edit_during_serialization(self):
        self.path.write_text("{}")
        create_temp = tempfile.mkstemp

        def edit_file(**kwargs):
            self.path.write_text('{"custom":true}')
            return create_temp(**kwargs)

        with patch.object(tempfile, "mkstemp", side_effect=edit_file):
            self.pool._sync_pi_models_json_locked()
        self.assertEqual(self.path.read_text(), '{"custom":true}')
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_sync_creates_missing_file_and_skips_identical_write(self):
        self.pool._sync_pi_models_json_locked()
        before = self.path.stat()
        with patch.object(router.os, "replace") as replace:
            self.pool._sync_pi_models_json_locked()
            replace.assert_not_called()
        self.assertEqual(before.st_ino, self.path.stat().st_ino)
        self.assertIn("inkling-local", json.loads(self.path.read_text())["providers"])


class ModelRoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.pool = router.PoolState()
        self.enterContext(patch.object(router, "pool", self.pool))
        self.calls = []

    def worker(self, port, model):
        backend = router.Backend(port=port, status="ok", model=model)
        self.pool.backends[port] = backend

    async def post(self, model, path="/v1/chat/completions", fail=()):
        def send(request):
            self.calls.append((request.url.port, json.loads(request.content).get("model")))
            if request.url.port in fail:
                raise httpx.ConnectError("offline")
            return httpx.Response(200, stream=httpx.ByteStream(b"ok"))

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(send)) as proxy,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=router.app), base_url="http://router"
            ) as client,
        ):
            self.pool.proxy_client = proxy
            return await client.post(path, json={"model": model} if model is not None else {})

    async def test_unknown_and_partial_models_never_reach_a_worker(self):
        self.worker(18129, "Inkling-2-Mini-Uncensored")
        for model in ("Inkling-2-Mini", "inkling-2-mini-atomicchat", "other"):
            with self.subTest(model=model):
                self.assertEqual((await self.post(model)).status_code, 503)
        self.worker(18130, "Qwen3-8B-8bit")
        for model in ("Qwen", "other", "not/Qwen3-8B-8bit"):
            with self.subTest(model=model):
                self.assertEqual((await self.post(model)).status_code, 503)
        self.assertEqual(self.calls, [])

    async def test_invalid_explicit_model_cannot_select_any_worker(self):
        self.worker(18129, "A")
        for model in ("  ", 42, ["A"]):
            with self.subTest(model=model):
                self.assertEqual((await self.post(model)).status_code, 400)
        self.assertEqual(self.calls, [])

    async def test_legacy_alias_and_port_pin_forward_the_real_id(self):
        self.worker(18129, "Qwen3-8B-8bit")
        self.worker(18130, "Inkling-2-Mini")
        for model in ("inkling-2-mini-atomicchat", "inkling-2-mini@18130", "@18130"):
            self.assertEqual((await self.post(model)).status_code, 200)
        self.assertEqual(self.calls, [(18130, "Inkling-2-Mini")] * 3)
        for model in ("Inkling-2-Mini@18129", "Inkling-2-Mini@18131"):
            self.assertEqual((await self.post(model)).status_code, 503)

    async def test_retry_uses_only_replicas_of_the_selected_model(self):
        self.worker(18129, "Inkling-2-Mini")
        self.worker(18130, "Qwen3-8B-8bit")
        self.worker(18131, "Inkling-2-Mini")
        response = await self.post("Inkling-2-Mini", fail=(18129, 18131))
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.calls, [(18129, "Inkling-2-Mini"), (18131, "Inkling-2-Mini")])
        self.assertTrue(all(b.in_flight == 0 for b in self.pool.backends.values()))

    async def test_retry_can_reach_another_replica_unless_pinned(self):
        self.worker(18129, "A")
        self.worker(18130, "A")
        response = await self.post("A@18129", fail=(18129,))
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.calls, [(18129, "A")])
        response = await self.post("A", fail=(18130,))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.calls[1:], [(18130, "A"), (18129, "A")])

    async def test_discovery_matches_full_target_and_retry_respects_repository(self):
        with (
            patch.object(self.pool, "discover_candidate_ports", return_value={18129, 18130}),
            patch.object(
                self.pool,
                "probe_port",
                side_effect=[
                    (18129, {"status": "ok", "model": "same", "target": "org/same"}),
                    (18130, {"status": "ok", "model": "same", "target": "other/same"}),
                ],
            ),
            patch.object(self.pool, "_sync_pi_models_json_locked"),
        ):
            await self.pool.refresh()
        response = await self.post("org/same", fail=(18129,))
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.calls, [(18129, "same")])

    async def test_automatic_selection_stays_on_one_model_after_failure(self):
        self.worker(18129, "A")
        self.worker(18130, "B")
        response = await self.post(None, fail=(18129,))
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.calls, [(18129, None)])

    async def test_load_forwards_new_target_to_the_pinned_worker(self):
        self.worker(18129, "A")
        self.worker(18130, "B")
        response = await self.post("org/new@18130", path="/admin/load")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.calls, [(18130, "org/new")])
