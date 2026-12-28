"""Optional native C++/Metal primitive loader for Qwen4-35B-A3B."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sysconfig

_MOD = None
_TRIED = False
_LAST_ERROR: str | None = None


def last_load_error() -> str | None:
    """Return the diagnostic string from the last failed load attempt, if any."""
    return _LAST_ERROR


def status() -> dict:
    """Return structured load/ABI status for the compiled _qwen4_turbo extension."""
    mod = load_native()
    if mod is None:
        return {
            "available": False,
            "build": None,
            "has_qsa_sparse_forward": False,
            "error": _LAST_ERROR,
        }
    kb = getattr(mod, "kernel_build", None)
    build_id = kb() if callable(kb) else kb
    return {
        "available": True,
        "build": build_id,
        "has_qsa_sparse_forward": bool(hasattr(mod, "qsa_sparse_forward")),
        "error": None,
    }


def load_native():
    """Return the compiled _qwen4_turbo extension module, or None if unavailable."""
    global _MOD, _TRIED, _LAST_ERROR
    if _TRIED:
        return _MOD
    _TRIED = True
    here = Path(__file__).resolve().parent
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    candidates = [here / f"_qwen4_turbo{suffix}", *sorted(here.glob("_qwen4_turbo*.so"))]
    errors: list[str] = []
    for path in candidates:
        if not path.is_file():
            continue
        spec = importlib.util.spec_from_file_location(
            "mlx_dspark.qwen4.native._qwen4_turbo", path
        )
        if spec is None or spec.loader is None:
            errors.append(f"{path.name}: could not create import spec")
            continue
        try:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if not all(
                hasattr(mod, sym)
                for sym in ("TurboMoEHCLayer", "TurboHCLayer", "TurboGDNLayer")
            ):
                errors.append(f"{path.name}: missing expected Turbo primitive symbols")
                continue
            _MOD = mod
            _LAST_ERROR = None
            return _MOD
        except Exception as exc:  # noqa: BLE001 — surface clear diagnostic, allow stock fallback
            errors.append(f"{path.name}: {exc.__class__.__name__}: {exc}")
            continue
    _LAST_ERROR = "; ".join(errors) if errors else f"No _qwen4_turbo{suffix} built in {here}"
    return None
