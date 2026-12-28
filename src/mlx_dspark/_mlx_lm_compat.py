"""mlx-lm helpers that moved in mlx-lm's "New models layout" (ml-explore/mlx-lm#2082).

mlx-lm main after v0.32.2 moved the shared building blocks out of ``mlx_lm.models``:
``models.rope_utils`` -> ``layers.rope``, ``models.activations`` -> ``layers.common``,
``models.gated_delta`` -> ``layers.recurrent``, the mask / SDPA helpers of ``models.base`` ->
``layers.attention`` (``create_ssm_mask`` -> ``layers.recurrent``), and ``models.qwen3.MLP`` ->
``models.qwen3.layers.MLP``. No aliases were left behind, so a plain ``from
mlx_lm.models.rope_utils import initialize_rope`` stops ``mlx_dspark.dflash_model`` (every
DFlash head, Inkling's included) from importing at all.

Import those names from here. Each one resolves on first use, the PRE-#2082 location first, so
an mlx-lm that still has it (0.32.2, the pinned stack) gets the very object it returns today;
only an mlx-lm without it falls through to the new location. Resolution is lazy (PEP 562), so
importing a name never imports a module the caller did not ask for (``gated_delta`` stays
behind the hybrid-target code paths that need it).
"""

from __future__ import annotations

from importlib import import_module

# name -> candidate (module, attribute) pairs, pre-#2082 location first
_WHERE: dict[str, tuple[tuple[str, str], ...]] = {
    "initialize_rope": (("mlx_lm.models.rope_utils", "initialize_rope"),
                        ("mlx_lm.layers.rope", "initialize_rope")),
    "swiglu": (("mlx_lm.models.activations", "swiglu"),
               ("mlx_lm.layers.common", "swiglu")),
    "create_causal_mask": (("mlx_lm.models.base", "create_causal_mask"),
                           ("mlx_lm.layers.attention", "create_causal_mask")),
    "create_attention_mask": (("mlx_lm.models.base", "create_attention_mask"),
                              ("mlx_lm.layers.attention", "create_attention_mask")),
    "scaled_dot_product_attention": (("mlx_lm.models.base", "scaled_dot_product_attention"),
                                     ("mlx_lm.layers.attention", "scaled_dot_product_attention")),
    "create_ssm_mask": (("mlx_lm.models.base", "create_ssm_mask"),
                        ("mlx_lm.layers.recurrent", "create_ssm_mask")),
    "compute_g": (("mlx_lm.models.gated_delta", "compute_g"),
                  ("mlx_lm.layers.recurrent", "compute_g")),
    "gated_delta_update": (("mlx_lm.models.gated_delta", "gated_delta_update"),
                           ("mlx_lm.layers.recurrent", "gated_delta_update")),
    "Qwen3MLP": (("mlx_lm.models.qwen3", "MLP"),
                 ("mlx_lm.models.qwen3.layers", "MLP")),
}

__all__ = sorted(_WHERE) + ["text_backbone"]


def text_backbone(inner):
    """Return the text stack (embed_tokens/layers/norm) inside an mlx-lm Model or wrapper.

    mlx-lm <= 0.32.2 exposes it directly at ``inner.model``; ml-explore/mlx-lm#2082 wraps
    ``qwen3_5`` one level deeper at ``inner.model.language_model``.
    """
    mm = inner.model
    if not hasattr(mm, "embed_tokens") and hasattr(mm, "language_model"):
        lm = mm.language_model
        if hasattr(lm, "embed_tokens"):
            return lm
        if hasattr(lm, "model") and hasattr(lm.model, "embed_tokens"):
            return lm.model
    return mm


def __getattr__(name: str):
    where = _WHERE.get(name)
    if where is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    errors = []
    for module, attr in where:
        try:
            value = getattr(import_module(module), attr)
        except (ImportError, AttributeError) as e:
            errors.append(f"{module}.{attr}: {e}")
            continue
        globals()[name] = value          # resolve once
        return value
    raise ImportError(f"this mlx-lm provides no {name!r} ({'; '.join(errors)})")
