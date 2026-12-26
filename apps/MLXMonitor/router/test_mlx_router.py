"""Model-free tests for the local MLX router."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
