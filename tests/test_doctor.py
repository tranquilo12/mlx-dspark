"""Unit tests for scripts/doctor.py (model-free, zero live server required)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest
from unittest.mock import patch

SCRIPT_PATH = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "doctor.py"
SPEC = importlib.util.spec_from_file_location("mlx_dspark_doctor", SCRIPT_PATH)
assert SPEC and SPEC.loader
doctor = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = doctor
SPEC.loader.exec_module(doctor)


class DoctorEvaluationTests(unittest.TestCase):
    def test_monitor_does_not_match_an_unrelated_command_line(self):
        def lookup(args, **kwargs):
            if args == ["pgrep", "-x", "MLXMonitor"]:
                raise doctor.subprocess.CalledProcessError(1, args)
            return "12345 /bin/sh -c cat apps/MLXMonitor/build_app.sh"

        with patch.object(doctor.subprocess, "check_output", side_effect=lookup), \
                patch.object(doctor.platform, "mac_ver", return_value=("26.0", "", "")):
            self.assertEqual(doctor.check_mlxmonitor().status, "warn")

    def test_inkling_turbo_v3_health_passes(self) -> None:
        health = {
            "status": "ok",
            "model": "Inkling-2-Mini-Uncensored",
            "target": "OpenUncensored/Inkling-2-Mini-Uncensored",
            "mode": "dflash",
            "turbo": {
                "enabled": True,
                "precision": "qvgo8",
                "mega_moe_v3": True,
                "frspec": True,
                "frspec_v": 49152,
            },
        }
        res = doctor.evaluate_worker_health(health)
        self.assertEqual(res.status, "pass")
        self.assertIn("Turbo v3", res.summary)
        self.assertIn("49152", res.summary)

    def test_inkling_missing_megamoe_warns(self) -> None:
        health = {
            "status": "ok",
            "model": "Inkling-2-Mini",
            "mode": "dflash",
            "turbo": {
                "enabled": True,
                "precision": "qvgo8",
                "mega_moe_v3": False,
                "frspec": True,
                "frspec_v": 49152,
            },
        }
        res = doctor.evaluate_worker_health(health)
        self.assertEqual(res.status, "warn")
        self.assertIn("mega_moe_v3=false", res.summary)

    def test_non_inkling_model_passes_without_turbo_flags(self) -> None:
        health = {"status": "ok", "model": "Qwen3-8B-8bit", "mode": "dflash", "turbo": None}
        res = doctor.evaluate_worker_health(health)
        self.assertEqual(res.status, "pass")
        self.assertIn("Qwen3-8B-8bit", res.summary)

    def test_loading_worker_fails_health_gate(self) -> None:
        health = {
            "status": "loading",
            "phase": "downloading",
            "download": {"bytes_done": 5 * 1024**3, "bytes_total": 20 * 1024**3},
        }
        res = doctor.evaluate_worker_health(health)
        self.assertEqual(res.status, "fail")
        self.assertIn("25%", res.summary)

    def test_router_health_pass_and_missing_model_warn(self) -> None:
        r_health = {"status": "ok", "ready_backends": 1}
        r_models = {"data": [{"id": "Inkling-2-Mini"}]}
        ok = doctor.evaluate_router_health(r_health, r_models, expected_model="Inkling-2-Mini")
        self.assertEqual(ok.status, "pass")

        warn = doctor.evaluate_router_health(r_health, r_models, expected_model="Other-Model")
        self.assertEqual(warn.status, "warn")

        down = doctor.evaluate_router_health(None, None)
        self.assertEqual(down.status, "fail")

    def test_parse_sse_chat_chunks(self) -> None:
        lines = [
            'data: {"choices":[{"delta":{"content":"1, 2"}}]}\n',
            'data: {"choices":[{"delta":{"content":", 3"}}]}\n',
            "data: [DONE]\n",
        ]
        text, chunks = doctor.parse_sse_chat_chunks(lines)
        self.assertEqual(text, "1, 2, 3")
        self.assertEqual(chunks, 2)

    def test_qwen4_turbo_m3_off_passes(self) -> None:
        health = {
            "status": "ok",
            "model": "Qwen4-35B-A3B-abliterated-MLX",
            "target": "orcarouter/Qwen4-35B-A3B-abliterated-MLX",
            "mode": "dflash",
            "drafter": "RadixArk/Qwen4-35B-A3B-Dflash2",
            "turbo": {
                "enabled": True,
                "family": "qwen4_moe",
                "kernel": "qwen4_turbo_m3_off",
                "native_ext": True,
                "native_qsa": False,
                "width": 6,
                "frspec_v": 65536,
            },
        }
        res = doctor.evaluate_worker_health(health)
        self.assertEqual(res.status, "pass")
        self.assertIn("M3-OFF", res.summary)
        self.assertIn("65536", res.summary)

    def test_qwen4_flags_qsa_fallback_and_missing_ext(self) -> None:
        base = {
            "status": "ok",
            "model": "Qwen4-35B-A3B-abliterated-MLX",
            "target": "orcarouter/Qwen4-35B-A3B-abliterated-MLX",
            "mode": "dflash",
            "drafter": "RadixArk/Qwen4-35B-A3B-Dflash2",
            "turbo": {
                "enabled": True,
                "family": "qwen4_moe",
                "native_ext": True,
                "native_qsa": False,
                "width": 6,
                "frspec_v": 65536,
            },
        }
        bad_qsa = dict(base, turbo={**base["turbo"], "native_qsa": True})
        self.assertEqual(doctor.evaluate_worker_health(bad_qsa).status, "warn")
        self.assertIn("native_qsa=True", doctor.evaluate_worker_health(bad_qsa).summary)

        fb = dict(base, fallback_reason="unrestricted_sampling_stock_fallback")
        self.assertEqual(doctor.evaluate_worker_health(fb).status, "warn")
        self.assertIn("fallback_reason=", doctor.evaluate_worker_health(fb).summary)

        no_ext = dict(base, turbo={**base["turbo"], "enabled": False, "native_ext": False})
        self.assertEqual(doctor.evaluate_worker_health(no_ext).status, "warn")
        self.assertIn("native_ext=false", doctor.evaluate_worker_health(no_ext).summary)


if __name__ == "__main__":
    unittest.main()
