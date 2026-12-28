"""Qwen4-35B-A3B checkpoint validation, nested-dir resolution, and pinned loaders."""

from __future__ import annotations

from importlib.util import find_spec
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from .dflash2 import DFlash2DraftModel
from .frspec import Shortlist
from .kernels.drafter_fast import FastDFlash2Draft

QWEN4_TARGET_REPO = "orcarouter/Qwen4-35B-A3B-abliterated-MLX"
QWEN4_TARGET_REVISION = "63990e58ce78c2362c87aa97c7dceefa2e0858ce"
QWEN4_DRAFTER_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
QWEN4_DRAFTER_REVISION = "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
QWEN4_MLX_LM_COMMIT = "7b35ab57159442082a64f0a8282ea61b4940cd17"
QWEN4_NESTED_SUBDIR = "Qwen4-35B-A3B-abliterated-MLX-43GB"
QWEN4_DEFAULT_WIDTH = 6
QWEN4_DEFAULT_MAX_DRAFT = 5
QWEN4_DEFAULT_FRS_SIZE = 65536
QWEN4_DEFAULT_CONTEXT = 32768
QWEN4_DEFAULT_MAX_OUTPUT = 4096
QWEN4_SLOT_GIB = 48

EOS_IDS = (248046, 248044)
VOCAB_SIZE = 248320
MASK_ID = 248077
REQUIRED_TAP_LAYERS = (19, 23, 27, 31, 35)


def is_qwen4_config(cfg: dict | None) -> bool:
    """Return True if a checkpoint config.json describes Qwen4 MoE text architecture."""
    if not isinstance(cfg, dict):
        return False
    mtype = str(cfg.get("model_type") or "")
    if mtype in ("qwen4_moe", "qwen4_exp", "qwen4_moe_text"):
        return True
    tc = cfg.get("text_config")
    if isinstance(tc, dict) and str(tc.get("model_type") or "") in (
        "qwen4_moe_text",
        "qwen4_exp",
    ):
        return True
    return False


def is_qwen4_target(model) -> bool:
    """Return True if an already-loaded MLX model is Qwen4-35B-A3B."""
    args = getattr(model, "args", None)
    text_args = getattr(args, "text", None)
    if getattr(text_args, "model_type", None) in ("qwen4_moe_text", "qwen4_exp"):
        return True
    return getattr(args, "model_type", None) in ("qwen4_moe", "qwen4_exp")


def resolve_nested_checkpoint(path: str | Path) -> Path:
    """Unwrap nested HF snapshot dir (e.g. Qwen4-35B-A3B-abliterated-MLX-43GB) if present."""
    p = Path(path)
    if (p / "config.json").is_file() and any(p.glob("*.safetensors")):
        return p
    nested = p / QWEN4_NESTED_SUBDIR
    if (nested / "config.json").is_file() and any(nested.glob("*.safetensors")):
        return nested
    if p.is_dir():
        for child in sorted(p.iterdir()):
            if child.is_dir() and (child / "config.json").is_file() and any(child.glob("*.safetensors")):
                try:
                    cfg = json.loads((child / "config.json").read_text())
                    if is_qwen4_config(cfg):
                        return child
                except (OSError, ValueError):
                    continue
    return p


def qwen4_runtime_gap() -> str | None:
    """Return an actionable diagnostic if the installed mlx-lm lacks qwen4_exp."""
    if find_spec("mlx_lm.models.qwen4_exp") is None:
        return (
            "this mlx-lm installation lacks mlx_lm.models.qwen4_exp required for "
            f"Qwen4-35B-A3B. Install the verified pin: "
            f"'mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@{QWEN4_MLX_LM_COMMIT}'."
        )
    return None


def verify_qwen4_target_config(path: Path) -> dict:
    """Verify target config.json, shard index, and sampling contract before loading."""
    cfg_path = path / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in Qwen4 checkpoint {path}")
    cfg = json.loads(cfg_path.read_text())
    if not is_qwen4_config(cfg):
        raise ValueError(f"{path}: config.json is not a qwen4_moe / qwen4_moe_text checkpoint")
    idx_path = path / "model.safetensors.index.json"
    if idx_path.is_file():
        index = json.loads(idx_path.read_text())
        wmap = index.get("weight_map") or {}
        if not wmap:
            raise ValueError(f"{path}: empty weight_map in model.safetensors.index.json")
        shards = sorted(set(wmap.values()))
        missing = [s for s in shards if not (path / s).is_file()]
        if missing:
            raise FileNotFoundError(f"{path}: missing checkpoint shard(s): {missing[:5]}")
    gen_path = path / "generation_config.json"
    if gen_path.is_file():
        generation = json.loads(gen_path.read_text())
        eos = generation.get("eos_token_id")
        if isinstance(eos, list) and tuple(int(x) for x in eos) != EOS_IDS:
            raise ValueError(f"{path}: unexpected eos_token_id {eos!r} (expected {EOS_IDS})")
    return cfg


def load_qwen4_target(path: str | Path):
    """Load and validate the pinned Qwen4-35B-A3B target checkpoint via mlx_lm."""
    gap = qwen4_runtime_gap()
    if gap is not None:
        raise RuntimeError(gap)
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        raise RuntimeError("Qwen4-35B-A3B requires the Apple Metal GPU")
    from mlx_lm.utils import load_model

    resolved = resolve_nested_checkpoint(path)
    verify_qwen4_target_config(resolved)
    model, _ = load_model(resolved)
    if not is_qwen4_target(model):
        raise ValueError(f"{resolved}: loaded model class is not qwen4_exp")
    if int(model.args.text.vocab_size) != VOCAB_SIZE:
        raise ValueError(
            f"{resolved}: unexpected vocab_size {model.args.text.vocab_size} (expected {VOCAB_SIZE})"
        )
    model.eval()
    return model


def validate_qwen4_drafter_config(config: dict) -> None:
    """Validate DFlash 2 drafter contract for Qwen4-35B-A3B (block 8, window 2048, rank 256, top-16)."""
    dc = config.get("dflash_config") or {}
    checks = [
        ("block_size", int(dc.get("block_size", 0)), 8),
        ("sliding_window", int(config.get("sliding_window", 0)), 2048),
        ("mask_token_id", int(dc.get("mask_token_id", 0)), MASK_ID),
        ("selector_rank", int(dc.get("selector_rank", 0)), 256),
        ("selector_top_k", int(dc.get("selector_top_k", 0)), 16),
    ]
    for name, got, expected in checks:
        if got != expected:
            raise ValueError(f"Qwen4 DFlash 2 drafter mismatch for {name}: got {got}, expected {expected}")
    taps = tuple(int(x) for x in (dc.get("target_layer_ids") or ()))
    if taps != REQUIRED_TAP_LAYERS:
        raise ValueError(
            f"Qwen4 DFlash 2 drafter target_layer_ids mismatch: got {taps}, expected {REQUIRED_TAP_LAYERS}"
        )


def load_qwen4_drafter(path: str | Path, target_model=None):
    """Load the pinned RadixArk Qwen4 DFlash 2 drafter strictly without implicit requantization."""
    p = Path(path)
    config = json.loads((p / "config.json").read_text())
    validate_qwen4_drafter_config(config)
    draft = DFlash2DraftModel(config)
    weights = mx.load(str(p / "model.safetensors"))
    for name in ("predecessor_codebook", "successor_codebook"):
        prefix = "candidate_selector." + name
        if prefix + ".weight" in weights:
            if any(prefix + ext in weights for ext in ("", ".scales", ".biases")):
                raise ValueError(f"Unexpected codebook format at {prefix}")
            weights[prefix] = weights.pop(prefix + ".weight")
        table = weights[prefix]
        if table.dtype != mx.bfloat16 or table.shape != (VOCAB_SIZE, 256):
            raise ValueError(f"Unexpected codebook dtype or shape at {prefix}: {table.dtype} {table.shape}")
    if quant := config.get("quantization"):
        nn.quantize(
            draft,
            group_size=quant["group_size"],
            bits=quant["bits"],
            mode=quant.get("mode", "affine"),
            class_predicate=lambda kp, m: hasattr(m, "to_quantized")
            and kp + ".scales" in weights,
        )
    draft.load_weights(list(weights.items()), strict=True)
    draft.eval()
    mx.eval(draft.parameters())
    if target_model is not None:
        draft.embed_tokens = target_model.model.embed_tokens
        draft.lm_head = target_model.lm_head
    return draft, config


def qwen4_tokenizer_path(target_path: str | Path) -> Path:
    resolved = resolve_nested_checkpoint(target_path)
    tok = resolved / "tokenizer.json"
    if not tok.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json in {resolved}")
    return tok


def is_unrestricted_sampling(temperature: float, top_p: float, top_k: int) -> bool:
    """opt-3a: fall back to stock m=1 decode on unrestricted sampling at any T > 0."""
    return float(temperature) > 0.0 and float(top_p) >= 1.0 and int(top_k) == 0


def default_cache_limit_bytes() -> int:
    return int(os.environ.get("MLX_DSPARK_QWEN4_CACHE_LIMIT_MB", "2048")) * 1024 * 1024


def load_qwen4_target_and_tokenizer(path: str | Path, *, trust_remote_code: bool = False):
    """Load and validate the pinned Qwen4-35B-A3B target model and tokenizer via mlx_lm."""
    gap = qwen4_runtime_gap()
    if gap is not None:
        raise RuntimeError(gap)
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        raise RuntimeError("Qwen4-35B-A3B requires the Apple Metal GPU")
    from mlx_lm import load as lm_load

    resolved = resolve_nested_checkpoint(path)
    verify_qwen4_target_config(resolved)
    model, tokenizer = lm_load(
        str(resolved),
        tokenizer_config={"trust_remote_code": trust_remote_code},
    )
    if not is_qwen4_target(model):
        raise ValueError(f"{resolved}: loaded model class is not qwen4_exp")
    if int(model.args.text.vocab_size) != VOCAB_SIZE:
        raise ValueError(
            f"{resolved}: unexpected vocab_size {model.args.text.vocab_size} (expected {VOCAB_SIZE})"
        )
    model.eval()
    model._qwen4_checkpoint_dir = str(resolved)
    return model, tokenizer


class Qwen4DrafterBundle:
    """Serving wrapper around Qwen4 DFlash 2 drafter + FastDFlash2Draft + FR-Spec shortlist."""

    def __init__(
        self,
        draft: DFlash2DraftModel,
        raw_config: dict,
        *,
        repo_or_path: str,
        shortlist_size: int = QWEN4_DEFAULT_FRS_SIZE,
    ):
        self.draft = draft
        self.raw_config = dict(raw_config)
        self.repo_or_path = str(repo_or_path)
        self.shortlist_size = int(shortlist_size)
        dc = raw_config.get("dflash_config") or {}
        self.config = SimpleNamespace(
            block_size=int(dc.get("block_size", 8)),
            target_layer_ids=tuple(int(x) for x in (dc.get("target_layer_ids") or REQUIRED_TAP_LAYERS)),
            mask_token_id=int(dc.get("mask_token_id", MASK_ID)),
            sliding_window=int(raw_config.get("sliding_window", 2048)),
            selector_rank=int(dc.get("selector_rank", 256)),
            selector_top_k=int(dc.get("selector_top_k", 16)),
            vocab_size=int(raw_config.get("vocab_size", VOCAB_SIZE)),
            raw=self.raw_config,
        )
        self.config_hash = hashlib.sha256(
            json.dumps(self.raw_config, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        self.fast_draft: FastDFlash2Draft | None = None
        self.shortlist: Shortlist | None = None
        self.embed_tokens = None
        self.lm_head = None

    def bind(self, target_model, tokenizer_path: str | Path | None = None) -> Qwen4DrafterBundle:
        """Bind target embeddings/head, compile FastDFlash2Draft, and build FR-Spec shortlist."""
        if (
            not is_qwen4_target(target_model)
            or not hasattr(getattr(target_model, "model", None), "embed_tokens")
            or not hasattr(target_model, "lm_head")
        ):
            raise ValueError(
                f"Qwen4DrafterBundle requires a Qwen4 target with model.embed_tokens and lm_head; "
                f"got {type(target_model).__name__}"
            )
        self.draft.embed_tokens = target_model.model.embed_tokens
        self.draft.lm_head = target_model.lm_head
        self.embed_tokens = self.draft.embed_tokens
        self.lm_head = self.draft.lm_head
        self.fast_draft = FastDFlash2Draft(self.draft)
        tok_path = tokenizer_path
        if tok_path is None:
            ckpt_dir = getattr(target_model, "_qwen4_checkpoint_dir", None)
            if ckpt_dir:
                tok_path = qwen4_tokenizer_path(ckpt_dir)
        if tok_path is not None:
            self.shortlist = Shortlist(tok_path, self.draft, size=self.shortlist_size)
        return self

    def make_ctx_cache(self):
        """Return a 1-slot DFlashCtxWindow carrying up to (window - 1) Tap A rows."""
        from ..dflash_model import DFlashCtxWindow

        return [DFlashCtxWindow(cap=max(1, self.config.sliding_window - 1))]

    def release_idle_state(self) -> None:
        """Release cached drafter ring buffers safely when idle under critical pressure."""
        if self.fast_draft is not None:
            self.fast_draft._ring_key = None
            self.fast_draft._ring_bufs = None
            self.fast_draft._ring_pos = 0

    def __getitem__(self, key: str):
        if key == "fast_draft":
            return self.fast_draft
        if key == "shortlist":
            return self.shortlist
        if key == "draft":
            return self.draft
        if key == "config":
            return self.raw_config
        raise KeyError(key)

    def get(self, key: str, default=None):
        try:
            return self[key]
        except KeyError:
            return default


def load_qwen4_drafter_bundle(
    path: str | Path,
    target_model=None,
    *,
    tokenizer_path: str | Path | None = None,
    shortlist_size: int = QWEN4_DEFAULT_FRS_SIZE,
) -> tuple[Qwen4DrafterBundle, dict]:
    """Load the pinned Qwen4 DFlash 2 drafter wrapped in Qwen4DrafterBundle."""
    draft, config = load_qwen4_drafter(path, target_model=None)
    bundle = Qwen4DrafterBundle(
        draft,
        config,
        repo_or_path=str(path),
        shortlist_size=shortlist_size,
    )
    if target_model is not None:
        bundle.bind(target_model, tokenizer_path=tokenizer_path)
    return bundle, config
