"""Zero-hook fused Turbo runner and O(1) rollback state manager for Qwen4-35B-A3B."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.layers.attention import create_attention_mask, scaled_dot_product_attention
from mlx_lm.layers.recurrent import compute_g, create_ssm_mask, gated_delta_update, normalize_qk
from mlx_lm.models.cache import ArraysCache, CacheList

from .kernels.gdn_qsa import (
    gated_delta_packed_hist_metal,
    gdn_conv_silu_qknorm_metal,
)
from .kernels.hc import (
    gated_residual_from_normed,
    hc_inject_and_norm_metal,
    hc_inject_metal,
    hc_norm_metal,
)
from .kernels.moe import sparse_moe_fused
from .kernels.qmm8 import concat_quantized_linears
from .native import load_native


def _qmm8(x: mx.array, w: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
    return mx.quantized_matmul(
        x, w, scales, biases, transpose=True, group_size=64, bits=8, mode="affine"
    )


@mx.compile
def _gdn_post_conv_compiled(raw_conv: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    b, s, _ = raw_conv.shape
    conv_out = nn.silu(raw_conv)
    q, k, v = mx.split(conv_out, [2048, 4096], axis=-1)
    q = q.reshape(b, s, 16, 128)
    k = k.reshape(b, s, 16, 128)
    v = v.reshape(b, s, 32, 128)
    inv = 128.0**-0.5
    rms_eps = 1e-6 * inv * inv
    q = (inv * inv) * mx.fast.rms_norm(q, None, rms_eps)
    k = inv * mx.fast.rms_norm(k, None, rms_eps)
    return q, k, v


@mx.compile
def _gdn_gates_compiled(
    A_log: mx.array, a: mx.array, dt_bias: mx.array, b: mx.array
) -> tuple[mx.array, mx.array]:
    g = mx.exp(-mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias))
    beta = mx.sigmoid(b)
    return g, beta


@mx.compile
def _rms_norm_gated_compiled(x: mx.array, gate: mx.array, weight: mx.array) -> mx.array:
    out = mx.fast.rms_norm(x, weight, eps=1e-6)
    return (out * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype).reshape(
        x.shape[0], x.shape[1], -1
    )


@mx.compile
def _qsa_gate_compiled(sdpa_out: mx.array, gate: mx.array) -> mx.array:
    return sdpa_out.transpose(0, 2, 1, 3).reshape(gate.shape) * mx.sigmoid(gate)


@mx.compile
def _ple_gate_norm_compiled(
    kv: mx.array,
    h: mx.array,
    w_key: mx.array,
    w_query: mx.array,
    w_conv: mx.array,
) -> tuple[mx.array, mx.array]:
    b, s, _ = h.shape
    raw_k = kv[..., :8192]
    value = kv[..., 8192:10240]
    key = (
        mx.fast.rms_norm(raw_k.reshape(b, s, 4, 2048), None, eps=1e-6).reshape(b, s, 8192)
        * w_key
    ).reshape(b, s, 4, 2048)
    query = (
        mx.fast.rms_norm(h.reshape(b, s, 4, 2048), None, eps=1e-6).reshape(b, s, 8192)
        * w_query
    ).reshape(b, s, 4, 2048)
    gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(2048.0)
    gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    gated = (mx.sigmoid(gate) * value[..., None, :]).reshape(b, s, 8192)
    conv_x = (
        mx.fast.rms_norm(gated.reshape(b, s, 4, 2048), None, eps=1e-6).reshape(b, s, 8192)
        * w_conv
    )
    return gated, conv_x


_TOP_K_BLOCK = 4096


def _key_mask(tok: mx.array, valid: mx.array, kv_len: int) -> mx.array:
    b, s, _ = tok.shape
    tok = mx.where(valid, tok, kv_len)
    keep = mx.zeros((b, s, kv_len + 1), dtype=mx.bool_)
    return mx.put_along_axis(keep, tok, mx.array(True), axis=-1)[:, None, :, :kv_len]


@mx.compile
def _indexer_select_compiled(
    q: mx.array,
    block_keys: mx.array,
    n_complete: mx.array,
    cols: mx.array,
    q_ends: mx.array,
    r_ar: mx.array,
) -> tuple[mx.array, mx.array]:
    # Fast compiled path for single-block QSA scoring (n_blocks <= 4096, i.e., <= 65K ctx).
    b, _, s, hd = q.shape
    scores = q @ block_keys[:, None].astype(mx.float32).swapaxes(-1, -2)
    scores = mx.maximum(scores, 0).sum(axis=1) * (hd**-0.5)
    scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
    cols_b = mx.broadcast_to(cols, scores.shape)
    top = mx.argpartition(-scores, 127, axis=-1)[..., :128]
    top = mx.stop_gradient(top)
    best = mx.take_along_axis(scores, top, axis=-1)
    ids = mx.take_along_axis(cols_b, top, axis=-1)
    ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
    tok = (ids[..., None] * 16 + r_ar).reshape(b, s, -1)
    picked = mx.concatenate([best > -mx.inf, mx.ones((b, s, 1), mx.bool_)], axis=-1)
    valid = mx.repeat(picked, 16, axis=-1) & (tok <= q_ends)
    return tok, valid


def _indexer_from_qk(indexer, qk: mx.array, cache):
    """Execute QSAIndexer logic using precomputed index_qk_proj output."""
    b, s, _ = qk.shape
    r = indexer.compress_ratio
    split = indexer.n_heads * indexer.head_dim
    q = qk[..., :split].reshape(b, s, indexer.n_heads, indexer.head_dim)
    raw_k = qk[..., split:].reshape(b, s, indexer.head_dim)

    offset = cache.offset if cache is not None else 0
    pad = getattr(cache, "left_padding", None)
    if cache is not None:
        raw_k = indexer._update_cache(raw_k, cache, pad)
    kv_len = raw_k.shape[1]
    if kv_len <= indexer.token_budget:
        return None

    n_blocks = kv_len // r
    if cache is None:
        blocks = raw_k[:, : n_blocks * r].reshape(b, n_blocks, r, indexer.head_dim)
        block_keys = blocks.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
        block_keys = indexer.block_rope(indexer.k_layernorm(block_keys))
    elif pad is None:
        block_keys = cache.values[:, 0, r - 1 : n_blocks * r : r]
    else:
        ends = pad[:, None] + mx.arange(r - 1, n_blocks * r, r)
        ends = mx.minimum(ends, kv_len - 1)[..., None]
        block_keys = mx.take_along_axis(cache.values[:, 0], ends, axis=1)

    q = indexer.q_layernorm(q).transpose(0, 2, 1, 3)
    q = indexer.rope(q, offset=offset).astype(mx.float32)

    if isinstance(offset, int):
        n_complete = (offset + 1 + mx.arange(s)) // r
        all_visible = offset + 1 >= n_blocks * r
    else:
        q_pos = offset.reshape(-1, 1) + mx.arange(s)
        n_complete = mx.maximum(q_pos + 1, 0) // r
        all_visible = False
    n_complete = mx.broadcast_to(n_complete, (b, s))

    k = min(indexer.block_topk, n_blocks)
    if (
        pad is None
        and r == 16
        and k == 128
        and s <= 16
        and n_blocks <= _TOP_K_BLOCK
    ):
        tok, valid = _indexer_select_compiled(
            q,
            block_keys,
            n_complete,
            mx.arange(n_blocks),
            mx.arange(kv_len - s, kv_len)[:, None],
            mx.arange(16),
        )
        return mx.minimum(tok, kv_len - 1), mx.stop_gradient(valid)

    step = n_blocks if s <= 16 else max(_TOP_K_BLOCK, k)
    best = ids = None
    for s0 in range(0, n_blocks, step):
        kb = block_keys[:, s0 : s0 + step]
        if best is not None:
            kb = mx.depends(kb, best)
        scores = q @ kb[:, None].astype(mx.float32).swapaxes(-1, -2)
        scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(indexer.head_dim)
        cols = mx.arange(s0, s0 + kb.shape[1])
        if not all_visible:
            scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
        cols = mx.broadcast_to(cols, scores.shape)
        if best is not None:
            scores = mx.concatenate([best, scores], axis=-1)
            cols = mx.concatenate([ids, cols], axis=-1)
        top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
        top = mx.stop_gradient(top)
        best = mx.take_along_axis(scores, top, axis=-1)
        ids = mx.take_along_axis(cols, top, axis=-1)

    ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
    tok = (ids[..., None] * r + mx.arange(r)).reshape(b, s, -1)
    if pad is not None:
        tok = tok + pad[:, None, None]
    picked = mx.concatenate([best > -mx.inf, mx.ones((b, s, 1), mx.bool_)], axis=-1)
    valid = mx.repeat(picked, r, axis=-1) & (
        tok <= mx.arange(kv_len - s, kv_len)[:, None]
    )
    return mx.minimum(tok, kv_len - 1), mx.stop_gradient(valid)


def _ple_step_fused(ple, kv_packed, h: mx.array, ids: mx.array, cache):
    emb = ple.ple_embedding(ids, cache)
    if (
        kv_packed is not None
        and int(ple.hc) == 4
        and int(ple.d) == 2048
        and float(ple.norm_key.eps) == 1e-6
    ):
        kv = _qmm8(emb, *kv_packed)
        gated, conv_x = _ple_gate_norm_compiled(
            kv, h, ple.norm_key.weight, ple.norm_query.weight, ple.norm_conv.weight
        )
    else:
        key = ple.norm_key(ple.key_proj(emb))
        key = key.reshape(*key.shape[:-1], ple.hc, ple.d)
        value = ple.value_proj(emb)
        query = ple.norm_query(h)
        query = query.reshape(*query.shape[:-1], ple.hc, ple.d)
        gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(ple.d)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = mx.sigmoid(gate) * value[..., None, :]
        gated = gated.reshape(*gated.shape[:-2], -1)
        conv_x = ple.norm_conv(gated)
    out = gated + ple._short_conv(conv_x, cache)
    return out, (ids, conv_x)


class TurboTargetRunner:
    """Fused 40-layer Qwen4 target executor with zero-hook tap capture and O(1) rollback."""

    TAP_A_LAYERS = (20, 24, 28, 32, 36)

    def __init__(self, target):
        self.target = target
        self.layers = target.layers
        self.hc = target.model.hc
        self.first_attention = target.model.first_attention
        self.first_linear = target.model.first_linear
        self.qsa_sparse_min_kv = 2049
        self._zero_cstate = None
        self._zero_state = None
        self._qsa_dummy_depths = None
        self._qsa_dummy_anc = None
        self._qsa_dummy_partial_k = None
        self._qsa_has_native = False

        self._gdn_qkvz = {}
        self._qsa_qkv_idx = {}
        self._ple_kv = {}
        self._shared_gate_up = []
        self._moe_views = []
        self._moe_gate_f32 = []
        self._next_attn_norm_w = []
        self._mlp_hc_norm_w = []
        self._native_mod = load_native()
        self._native_attn_hc = []
        self._native_mlp_hc = []
        self._native_moe_hc = []
        self._native_gdn = {}
        self._native_final_hc = None

        n_layers = len(self.layers)
        for i, layer in enumerate(self.layers):
            if layer.ple is not None:
                ple = layer.ple
                if isinstance(ple.key_proj, nn.QuantizedLinear) and isinstance(
                    ple.value_proj, nn.QuantizedLinear
                ):
                    pw, ps, pb, _ = concat_quantized_linears([ple.key_proj, ple.value_proj])
                    self._ple_kv[i] = (pw, ps, pb)
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                w, s, b, _ = concat_quantized_linears([la.in_proj_qkv, la.in_proj_z])
                self._gdn_qkvz[i] = (w, s, b)
            else:
                sa = layer.self_attn
                w, s, b, _ = concat_quantized_linears(
                    [sa.q_proj, sa.k_proj, sa.v_proj, sa.indexer.index_qk_proj]
                )
                self._qsa_qkv_idx[i] = (w, s, b)
            se = layer.mlp.shared_expert
            sw, ss, sb, _ = concat_quantized_linears([se.gate_proj, se.up_proj])
            self._shared_gate_up.append((sw, ss, sb))
            sw_moe = layer.mlp.switch_mlp
            # 8 elements minimum: MLX passes slices under 8 elements as kernel constants.
            views = tuple(
                arr.reshape(-1)[:8]
                for lin in (sw_moe.gate_proj, sw_moe.up_proj, sw_moe.down_proj)
                for arr in (lin.weight, lin.scales, lin.biases)
            )
            mx.eval(*views)
            self._moe_views.append(views)
            if isinstance(layer.mlp.gate, nn.Linear):
                gf32 = layer.mlp.gate.weight.astype(mx.float32)
                mx.eval(gf32)
                self._moe_gate_f32.append(gf32)
            else:
                self._moe_gate_f32.append(None)

            self._mlp_hc_norm_w.append(layer.mlp_hyper_connection.hc_norm.weight)
            if i + 1 < n_layers:
                nxt = self.layers[i + 1]
                nxt_w = None if nxt.ple is not None else nxt.attn_hyper_connection.hc_norm.weight
            else:
                nxt_w = self.target.model.hyper_connection_mixer.hc_norm.weight
            self._next_attn_norm_w.append(nxt_w)

            if self._native_mod is not None:
                a_hc = layer.attn_hyper_connection
                m_hc = layer.mlp_hyper_connection
                self._native_attn_hc.append(
                    self._native_mod.TurboHCLayer(
                        True,
                        a_hc.hc_norm.weight,
                        a_hc.input_mix_weight_down.weight,
                        a_hc.input_mix_weight_down.scales,
                        a_hc.input_mix_weight_down.biases,
                        a_hc.input_mix_weight_up.weight,
                        a_hc.input_mix_weight_up.scales,
                        a_hc.input_mix_weight_up.biases,
                    )
                )
                self._native_mlp_hc.append(
                    self._native_mod.TurboHCLayer(
                        True,
                        m_hc.hc_norm.weight,
                        m_hc.input_mix_weight_down.weight,
                        m_hc.input_mix_weight_down.scales,
                        m_hc.input_mix_weight_down.biases,
                        m_hc.input_mix_weight_up.weight,
                        m_hc.input_mix_weight_up.scales,
                        m_hc.input_mix_weight_up.biases,
                    )
                )
                if layer.layer_type == "linear_attention":
                    la = layer.linear_attn
                    if (
                        la.key_dim == 2048
                        and la.n_k == 16
                        and la.dk == 128
                        and la.n_v == 32
                        and la.dv == 128
                        and float(la.norm.eps) == 1e-6
                        and isinstance(la.in_proj_b, nn.QuantizedLinear)
                        and isinstance(la.in_proj_a, nn.QuantizedLinear)
                        and isinstance(la.out_proj, nn.QuantizedLinear)
                    ):
                        baw, bas, bab, _ = concat_quantized_linears(
                            [la.in_proj_b, la.in_proj_a]
                        )
                        qw, qs, qb = self._gdn_qkvz[i]
                        self._native_gdn[i] = self._native_mod.TurboGDNLayer(
                            qw,
                            qs,
                            qb,
                            baw,
                            bas,
                            bab,
                            mx.contiguous(la.conv1d.weight.astype(mx.bfloat16)),
                            mx.contiguous(la.A_log.astype(mx.float32)),
                            mx.contiguous(la.dt_bias.astype(mx.bfloat16)),
                            mx.contiguous(la.norm.weight.astype(mx.bfloat16)),
                            la.out_proj.weight,
                            la.out_proj.scales,
                            la.out_proj.biases,
                        )
                self._native_moe_hc.append(
                    self._native_mod.TurboMoEHCLayer(
                        32,
                        self._moe_gate_f32[i],
                        layer.mlp.shared_expert_gate.weight,
                        sw_moe.gate_proj.weight,
                        sw_moe.gate_proj.scales,
                        sw_moe.gate_proj.biases,
                        sw_moe.up_proj.weight,
                        sw_moe.up_proj.scales,
                        sw_moe.up_proj.biases,
                        sw_moe.down_proj.weight,
                        sw_moe.down_proj.scales,
                        sw_moe.down_proj.biases,
                        sw,
                        ss,
                        sb,
                        se.down_proj.weight,
                        se.down_proj.scales,
                        se.down_proj.biases,
                        nxt_w,
                    )
                )
            else:
                self._native_attn_hc.append(None)
                self._native_mlp_hc.append(None)
                self._native_moe_hc.append(None)

        if self._native_mod is not None:
            # M3-OFF locked production policy (opt-1a): never activate Qwen4QSASparseOp.
            self._qsa_has_native = False
            f_hc = self.target.model.hyper_connection_mixer
            self._native_final_hc = self._native_mod.TurboHCLayer(
                False,
                f_hc.hc_norm.weight,
                f_hc.input_mix_weight_down.weight,
                f_hc.input_mix_weight_down.scales,
                f_hc.input_mix_weight_down.biases,
                f_hc.input_mix_weight_up.weight,
                f_hc.input_mix_weight_up.scales,
                f_hc.input_mix_weight_up.biases,
            )

        self._last_tap = None
        self._last_width = 0
        self._before = {}
        self._gdn_traces = {}
        self._ple_traces = {}
        self._qsa_raw_k = {}
        self._tree_mode = False
        self._tap_set = set(self.TAP_A_LAYERS)

    def _clear_traces(self):
        self._before.clear()
        self._gdn_traces.clear()
        self._ple_traces.clear()
        self._qsa_raw_k.clear()
        self._last_width = 0
        self._tree_mode = False

    def head(self, h: mx.array) -> mx.array:
        if self.target.args.text.tie_word_embeddings:
            return self.target.model.embed_tokens.as_linear(h)
        return self.target.lm_head(h)

    def pending_eval_arrays(self, cache: list) -> list[mx.array]:
        """Arrays to co-evaluate with verify logits so the full 40L graph runs in one command buffer."""
        out: list[mx.array] = []
        if self._last_tap is not None:
            out.append(self._last_tap)
        for c in cache:
            if isinstance(c, CacheList):
                for kv in c.caches:
                    if kv.keys is not None:
                        out.append(kv.keys)
                    if kv.values is not None:
                        out.append(kv.values)
            else:
                for arr in c.cache:
                    if arr is not None:
                        out.append(arr)
        for tr in self._gdn_traces.values():
            if tr[0] == "hist":
                out.append(tr[1])
                out.append(tr[2])
        for _, conv_x in self._ple_traces.values():
            out.append(conv_x)
        for rk in self._qsa_raw_k.values():
            out.append(rk)
        return out

    def detach_cache(self, cache: list) -> None:
        """Detach any sliced recurrent buffers once generation finishes."""
        copied: list[mx.array] = []
        for c in cache:
            if isinstance(c, ArraysCache):
                for j, arr in enumerate(c.cache):
                    if arr is not None:
                        c[j] = mx.contiguous(arr)
                        copied.append(c[j])
        if copied:
            mx.eval(*copied)

    def __call__(
        self,
        inputs: mx.array,
        cache: list,
        *,
        tap: str = "A",
        record_rollback: bool = False,
        row_mask: mx.array | None = None,
    ) -> mx.array:
        b, s = map(int, inputs.shape)
        if b != 1 or not (1 <= s <= 16) or cache is None:
            if tap not in ("A", "wrong"):
                raise ValueError(f"Unsupported tap {tap!r} for TurboTargetRunner")
            return self.target(inputs, cache)

        if tap not in ("A", "wrong"):
            raise ValueError(f"TurboTargetRunner supports tap 'A'/'wrong', got {tap!r}")

        self._clear_traces()
        self._last_width = s

        h = self.target.model.embed_tokens(inputs)
        if self._zero_cstate is None or self._zero_cstate.dtype != h.dtype:
            self._zero_cstate = mx.zeros((1, 3, 8192), dtype=h.dtype)
        if self._zero_state is None:
            self._zero_state = mx.zeros((1, 32, 128, 128), dtype=mx.float32)

        attn_cache = cache[self.first_attention]
        mask = create_attention_mask(
            h, cache=attn_cache[0] if attn_cache is not None else None
        )
        conv_mask = create_ssm_mask(h, cache=cache[self.first_linear])
        h = mx.tile(h, (1, 1, self.hc))
        tap_rows = {}
        normed = None

        for i, (layer, c) in enumerate(zip(self.layers, cache, strict=True)):
            if record_rollback:
                if isinstance(c, CacheList):
                    offsets = tuple(kv.offset for kv in c.caches)
                    if len(offsets) != 2 or offsets[0] != offsets[1]:
                        raise ValueError("QSA offsets disagree")
                    self._before[i] = offsets[0]
                else:
                    if (
                        not isinstance(c, ArraysCache)
                        or c.left_padding is not None
                        or c.lengths is not None
                    ):
                        raise ValueError("Expected single unpadded recurrent cache")
                    self._before[i] = tuple(c.cache)

            if layer.ple is not None:
                if conv_mask is None:
                    ple_out, ple_tr = _ple_step_fused(
                        layer.ple, self._ple_kv.get(i), h, inputs, c
                    )
                    if record_rollback:
                        self._ple_traces[i] = ple_tr
                    h = h + ple_out
                else:
                    h = h + layer.ple(h, inputs, c, mask=conv_mask)
                normed = None

            if normed is None:
                normed = hc_norm_metal(
                    h, layer.attn_hyper_connection.hc_norm.weight, hc=4, d=2048, eps=1e-6
                )
            nat_ahc = self._native_attn_hc[i]
            if nat_ahc is not None:
                x, inject = nat_ahc.forward(normed)
            else:
                x, inject = gated_residual_from_normed(layer.attn_hyper_connection, normed)
            if i in self._tap_set:
                tap_rows[i] = x

            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                nat_gdn = self._native_gdn.get(i)
                if nat_gdn is not None and conv_mask is None and not la.training:
                    prev_cstate = c[0] if c[0] is not None else self._zero_cstate
                    old_state = c[1] if c[1] is not None else self._zero_state
                    attn_out, next_cstate, st_out, conv_ring = nat_gdn.forward(
                        x, prev_cstate, old_state, record_rollback
                    )
                    c[0] = next_cstate
                    if record_rollback:
                        c[1] = st_out[-1:]
                        self._gdn_traces[i] = ("hist", conv_ring, st_out)
                    else:
                        c[1] = st_out
                    c.advance(s)
                else:
                    qw, qs, qb = self._gdn_qkvz[i]
                    qkvz = _qmm8(x, qw, qs, qb)
                    z = qkvz[..., 8192:12288].reshape(b, s, la.n_v, la.dv)
                    vb = la.in_proj_b(x)
                    va = la.in_proj_a(x)
                    prev_cstate = c[0] if c[0] is not None else self._zero_cstate
                    fast_gdn = (
                        conv_mask is None
                        and la.key_dim == 2048
                        and la.n_k == 16
                        and la.dk == 128
                        and la.n_v == 32
                        and la.dv == 128
                    )
                    if fast_gdn:
                        if record_rollback:
                            next_cstate, q, k, v, conv_ring = gdn_conv_silu_qknorm_metal(
                                prev_cstate,
                                qkvz,
                                la.conv1d.weight,
                                inv_scale=128.0**-0.5,
                                eps=1e-6,
                                mqkv_stride=12288,
                                return_conv_ring=True,
                            )
                        else:
                            next_cstate, q, k, v = gdn_conv_silu_qknorm_metal(
                                prev_cstate,
                                qkvz,
                                la.conv1d.weight,
                                inv_scale=128.0**-0.5,
                                eps=1e-6,
                                mqkv_stride=12288,
                                return_conv_ring=False,
                            )
                        c[0] = next_cstate
                        g_gate, beta = _gdn_gates_compiled(la.A_log, va, la.dt_bias, vb)
                        old_state = c[1] if c[1] is not None else self._zero_state
                        if record_rollback and not la.training and s <= 8:
                            out, state_hist = gated_delta_packed_hist_metal(
                                q, k, v, g_gate, beta, old_state
                            )
                            c[1] = state_hist[-1:]
                            self._gdn_traces[i] = ("hist", conv_ring, state_hist)
                        else:
                            out, state = gated_delta_update(
                                q,
                                k,
                                v,
                                a=va,
                                b=vb,
                                A_log=la.A_log,
                                dt_bias=la.dt_bias,
                                state=old_state,
                                mask=None,
                                use_kernel=not la.training,
                            )
                            c[1] = state
                            if record_rollback:
                                self._gdn_traces[i] = (
                                    "replay",
                                    conv_ring,
                                    q,
                                    k,
                                    v,
                                    va,
                                    vb,
                                    old_state,
                                )
                    else:
                        mixed_qkv = qkvz[..., :8192]
                        if conv_mask is not None:
                            mixed_qkv = mx.where(conv_mask[..., None], mixed_qkv, 0)
                        conv_input = mx.concatenate([prev_cstate, mixed_qkv], axis=1)
                        c[0] = mx.contiguous(conv_input[:, -(la.conv_kernel_size - 1) :])
                        raw_conv = la.conv1d(conv_input)
                        conv_out = nn.silu(raw_conv)
                        q, k, v = mx.split(
                            conv_out, [la.key_dim, 2 * la.key_dim], axis=-1
                        )
                        q = q.reshape(b, s, la.n_k, la.dk)
                        k = k.reshape(b, s, la.n_k, la.dk)
                        v = v.reshape(b, s, la.n_v, la.dv)
                        q, k = normalize_qk(q, k, inv_scale=la.dk**-0.5, eps=1e-6)
                        if record_rollback and conv_mask is None:
                            self._gdn_traces[i] = (
                                "replay",
                                conv_input,
                                q,
                                k,
                                v,
                                va,
                                vb,
                                c[1],
                            )
                        out, state = gated_delta_update(
                            q,
                            k,
                            v,
                            a=va,
                            b=vb,
                            A_log=la.A_log,
                            dt_bias=la.dt_bias,
                            state=c[1],
                            mask=conv_mask,
                            use_kernel=not la.training,
                        )
                        c[1] = state
                    c.advance(s)
                    if float(la.norm.eps) == 1e-6:
                        normed_out = _rms_norm_gated_compiled(out, z, la.norm.weight)
                    else:
                        normed_out = la.norm(out, gate=z).reshape(b, s, -1)
                    attn_out = la.out_proj(normed_out)
            else:
                sa = layer.self_attn
                kv_cache, idx_cache = c[0], c[1]
                if kv_cache.step < 1024:
                    kv_cache.step = 1024
                if idx_cache.step < 1024:
                    idx_cache.step = 1024
                offset = kv_cache.offset
                qw, qs, qb = self._qsa_qkv_idx[i]
                qkv_idx = _qmm8(x, qw, qs, qb)
                qg = qkv_idx[..., :8192]
                k = qkv_idx[..., 8192:8704]
                v = qkv_idx[..., 8704:9216]
                idx_qk = qkv_idx[..., 9216:9856]

                q, gate = mx.split(qg.reshape(b, s, sa.n_heads, -1), 2, axis=-1)
                gate = gate.reshape(b, s, -1)
                q = sa.rope(
                    sa.q_norm(q).transpose(0, 2, 1, 3), offset=offset
                )
                k = sa.rope(
                    sa.k_norm(k.reshape(b, s, sa.n_kv_heads, -1)).transpose(0, 2, 1, 3),
                    offset=offset,
                )
                v = v.reshape(b, s, sa.n_kv_heads, -1).transpose(0, 2, 1, 3)
                k, v = kv_cache.update_and_fetch(k, v)
                quantized = hasattr(kv_cache, "bits")
                kv_len = (k[0] if quantized else k).shape[2]
                idx = sa.indexer
                pad = getattr(idx_cache, "left_padding", None)
                use_native_qsa = (
                    self._qsa_has_native
                    and b == 1
                    and 1 <= s <= 16
                    and pad is None
                    and not quantized
                    and not sa.training
                    and sa.sparse_attention
                    and kv_len > idx.token_budget
                    and (kv_len // idx.compress_ratio) <= 16384
                    and q.dtype == mx.bfloat16
                    and sa.n_heads == 16
                    and sa.n_kv_heads == 2
                    and sa.head_dim == 256
                    and idx.compress_ratio == 4
                    and idx.block_topk == 512
                    and idx.n_heads == 4
                    and idx.head_dim == 128
                )
                if use_native_qsa:
                    split_idx = idx.n_heads * idx.head_dim
                    iq_raw = idx_qk[..., :split_idx].reshape(b, s, idx.n_heads, idx.head_dim)
                    raw_ik = idx_qk[..., split_idx:].reshape(b, s, idx.head_dim)
                    idx._update_cache(raw_ik, idx_cache, None)
                    iq = idx.rope(
                        idx.q_layernorm(iq_raw).transpose(0, 2, 1, 3), offset=offset
                    ).astype(mx.float32)
                    n_blocks = kv_len // 4
                    pos_ar = mx.arange(s, dtype=mx.int32)
                    n_complete = (offset + 1 + pos_ar) // 4
                    q_ends = offset + pos_ar
                    if self._qsa_dummy_depths is None:
                        self._qsa_dummy_depths = mx.zeros((16,), dtype=mx.int32)
                        self._qsa_dummy_anc = mx.zeros((16,), dtype=mx.uint16)
                        self._qsa_dummy_partial_k = mx.zeros((1, 2, 128), dtype=mx.bfloat16)
                    gated = self._native_mod.qsa_sparse_forward(
                        q,
                        gate,
                        kv_cache.keys,
                        kv_cache.values,
                        iq,
                        idx_cache.values,
                        n_complete,
                        q_ends,
                        self._qsa_dummy_depths[:s],
                        self._qsa_dummy_anc[:s],
                        self._qsa_dummy_partial_k,
                        kv_len,
                        offset,
                        n_blocks,
                        False,
                        False,
                        -1,
                    )
                    attn_out = sa.o_proj(gated)
                else:
                    selection = _indexer_from_qk(idx, idx_qk, idx_cache)
                    sparse = (
                        selection is not None
                        and sa.sparse_attention
                        and not sa.training
                        and not quantized
                        and (
                            s == 1
                            or (
                                b == 1
                                and (
                                    (s <= 8 and kv_len >= self.qsa_sparse_min_kv)
                                    or kv_len >= sa._min_context(q, k, v)
                                )
                            )
                        )
                    )
                    if sparse:
                        sdpa_out = sa._sparse_attention(
                            q, kv_cache.keys, kv_cache.values, *selection
                        )
                    else:
                        eff_mask = mask
                        if selection is not None:
                            eff_mask = _key_mask(*selection, kv_len)
                        else:
                            kv_cache.keys = mx.depends(
                                kv_cache.keys, (idx_cache.keys, idx_cache.values)
                            )
                        sdpa_out = scaled_dot_product_attention(
                            q, k, v, cache=kv_cache, scale=sa.scale, mask=eff_mask
                        )
                    gated = _qsa_gate_compiled(sdpa_out, gate)
                    attn_out = sa.o_proj(gated)

            nat_mhc = self._native_mlp_hc[i]
            if nat_mhc is not None:
                h, xm, inject_m = nat_mhc.forward_after_inject(h, attn_out, inject)
                h, normed = self._native_moe_hc[i].forward(xm, h, inject_m, row_mask)
            else:
                h, normed_m = hc_inject_and_norm_metal(
                    h, attn_out, inject, self._mlp_hc_norm_w[i]
                )
                xm, inject_m = gated_residual_from_normed(layer.mlp_hyper_connection, normed_m)
                moe_out = sparse_moe_fused(
                    layer.mlp,
                    xm,
                    shared_gate_up=self._shared_gate_up[i],
                    moe_views=self._moe_views[i],
                    gate_w_f32=self._moe_gate_f32[i],
                )
                nxt_w = self._next_attn_norm_w[i]
                if nxt_w is not None:
                    h, normed = hc_inject_and_norm_metal(h, moe_out, inject_m, nxt_w)
                else:
                    h = hc_inject_metal(h, moe_out, inject_m)
                    normed = None

        order = (
            reversed(self.TAP_A_LAYERS) if tap == "wrong" else self.TAP_A_LAYERS
        )
        self._last_tap = mx.concatenate([tap_rows[i] for i in order], axis=-1)
        if normed is None:
            normed = hc_norm_metal(
                h, self.target.model.hyper_connection_mixer.hc_norm.weight, hc=4, d=2048, eps=1e-6
            )
        if self._native_final_hc is not None:
            mixed_final, _ = self._native_final_hc.forward(normed)
        else:
            mixed_final = gated_residual_from_normed(
                self.target.model.hyper_connection_mixer, normed
            )
        return self.head(mixed_final)

    def take_tap(self, keep: int) -> mx.array:
        if self._last_tap is None:
            raise RuntimeError("No tap recorded in TurboTargetRunner")
        rows = self._last_tap[:, :keep]
        self._last_tap = None
        return rows

    def take_tap_path(self, path: list[int]) -> mx.array:
        if self._last_tap is None:
            raise RuntimeError("No tap recorded in TurboTargetRunner")
        if path == list(range(len(path))):
            rows = self._last_tap[:, : len(path)]
        else:
            rows = mx.take(self._last_tap, mx.array(path, dtype=mx.int32), axis=1)
        self._last_tap = None
        return rows

    @staticmethod
    def _rope_tree(x: mx.array, rope_mod, pos_arr: mx.array) -> mx.array:
        # x: [1, H, R, D], pos_arr: [R] int32 -> exact per-node RoPE via batch dim R, L=1.
        xr = x.transpose(2, 1, 0, 3)
        return rope_mod(xr, offset=pos_arr).transpose(2, 1, 0, 3)

    @staticmethod
    def _ple_tree_step(ple, kv_packed, h: mx.array, tree, cache):
        """Exact tree-aware PLE step with parent-indexed n-gram hash and dilated conv1d."""
        r_count = tree.size
        emb_mod = ple.ple_embedding
        n_ng = emb_mod.ngram_size
        eos = emb_mod.eos_token_id
        n_hist = n_ng - 1
        prev_arr = (
            (cache[3] ^ eos)
            if cache[3] is not None
            else mx.full((1, n_hist), eos, mx.int32)
        )
        mx.eval(prev_arr)
        prev_list = [int(v) for v in prev_arr[0].tolist()]

        hist_np = np.full((r_count, n_ng), eos, dtype=np.int64)
        for r in range(r_count):
            cur = r
            prev_ptr = n_hist - 1
            for col in range(n_ng - 1, -1, -1):
                if cur >= 0:
                    hist_np[r, col] = int(tree.token_ids[cur])
                    cur = tree.parent[cur]
                elif prev_ptr >= 0:
                    hist_np[r, col] = prev_list[prev_ptr]
                    prev_ptr -= 1
                else:
                    hist_np[r, col] = eos
        hist_mx = mx.array(hist_np, dtype=mx.int64)
        tokens = [hist_mx[:, n_ng - 1], hist_mx[:, n_ng - 2]]
        for s_off in range(2, n_ng):
            older = hist_mx[:, n_ng - 1 - s_off]
            tokens.append(mx.where(tokens[-1] == eos, eos, older))
        mixed = tokens[0] * emb_mod._mults[0]
        rows_list = []
        for s_off in range(1, n_ng):
            mixed = mx.bitwise_xor(mixed, tokens[s_off] * emb_mod._mults[s_off])
            lo = (s_off - 1) * emb_mod.heads_per_ngram
            rows_list.append(mixed[..., None] % emb_mod._sizes[lo : lo + emb_mod.heads_per_ngram])
        rows_idx = mx.concatenate(rows_list, axis=-1)[None]  # [1, R, ngram_heads]
        emb = mx.concatenate(
            [table(rows_idx[..., h_i]) for h_i, table in enumerate(emb_mod.ngram_embedding)],
            axis=-1,
        )
        if (
            kv_packed is not None
            and int(ple.hc) == 4
            and int(ple.d) == 2048
            and float(ple.norm_key.eps) == 1e-6
        ):
            kv = _qmm8(emb, *kv_packed)
            gated, conv_x = _ple_gate_norm_compiled(
                kv, h, ple.norm_key.weight, ple.norm_query.weight, ple.norm_conv.weight
            )
        else:
            key = ple.norm_key(ple.key_proj(emb))
            key = key.reshape(*key.shape[:-1], ple.hc, ple.d)
            value = ple.value_proj(emb)
            query = ple.norm_query(h)
            query = query.reshape(*query.shape[:-1], ple.hc, ple.d)
            gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(ple.d)
            gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
            gated = mx.sigmoid(gate) * value[..., None, :]
            gated = gated.reshape(*gated.shape[:-2], -1)
            conv_x = ple.norm_conv(gated)

        st_len = ple.short_conv_state_len
        k_sz = int(ple.conv1d.weight.shape[1])
        dilation = n_ng
        old_st = (
            cache[2]
            if cache[2] is not None
            else mx.zeros((1, st_len, conv_x.shape[-1]), dtype=conv_x.dtype)
        )
        conv_buf = mx.concatenate([old_st, conv_x], axis=1)[0]  # [st_len + R, 8192]
        conv_idx = mx.array(tree.ple_conv_indices(st_len, k_sz, dilation), dtype=mx.int32)
        gathered = mx.take(conv_buf, conv_idx, axis=0)  # [R, k_sz, 8192]
        cw = ple.conv1d.weight[..., 0].T  # [k_sz, 8192]
        raw_conv = (gathered.astype(mx.float32) * cw[None].astype(mx.float32)).sum(axis=1).astype(conv_x.dtype)[None]
        out = gated + nn.silu(raw_conv)
        ids_mx = mx.array([tree.token_ids], dtype=mx.int32)
        return out, (ids_mx, conv_x)

    def forward_tree(
        self,
        tree,
        cache: list,
        *,
        tap: str = "A",
        corrupt_anc_mask: bool = False,
        corrupt_parent: bool = False,
    ) -> mx.array:
        """Exact tree-mode 40-layer forward pass leaving idx_cache untouched until commit_path."""
        r_count = tree.size
        if not (1 <= r_count <= 16) or cache is None:
            raise ValueError(f"Unsupported tree size {r_count}")
        if tap not in ("A", "wrong"):
            raise ValueError(f"TurboTargetRunner supports tap 'A'/'wrong', got {tap!r}")

        self._clear_traces()
        self._last_width = r_count
        self._tree_mode = True

        inputs = mx.array([tree.token_ids], dtype=mx.int32)
        h = self.target.model.embed_tokens(inputs)
        if self._zero_cstate is None or self._zero_cstate.dtype != h.dtype:
            self._zero_cstate = mx.zeros((1, 3, 8192), dtype=h.dtype)
        if self._zero_state is None:
            self._zero_state = mx.zeros((1, 32, 128, 128), dtype=mx.float32)

        attn_cache = cache[self.first_attention]
        base_offset = int(attn_cache[0].offset)
        depths_list = tree.depth
        max_depth = tree.max_depth
        parent_list = list(tree.parent)
        if corrupt_parent and r_count >= 3:
            parent_list[r_count - 1] = max(0, parent_list[r_count - 1] - 1)
        parent_mx = mx.array(parent_list, dtype=mx.int32)
        conv_idx_mx = mx.array(tree.gdn_conv_indices(), dtype=mx.int32)
        depths_mx = mx.array(depths_list, dtype=mx.int32)
        pos_arr = mx.array([base_offset + d for d in depths_list], dtype=mx.int32)
        n_comp_mx = mx.array([(base_offset + d + 1) // 4 for d in depths_list], dtype=mx.int32)
        anc_list = list(tree.anc_mask)
        if corrupt_anc_mask and r_count >= 2:
            # Negative control: expose sibling/future node 1 to root or node 0's mask.
            anc_list[0] = anc_list[0] | (1 << (r_count - 1))
        anc_mx = mx.array(anc_list, dtype=mx.uint16)

        dense_mask_np = tree.dense_attn_mask(base_offset)
        if corrupt_anc_mask and r_count >= 2:
            dense_mask_np[0, 0, 0, base_offset + r_count - 1] = True
        dense_mask = mx.array(dense_mask_np)

        h = mx.tile(h, (1, 1, self.hc))
        tap_rows = {}
        normed = None

        # Precompute [R, 2, 4] gather indices for r=4 tree partial-block key pooling if crossing a boundary.
        base_blk = base_offset // 4
        n_pre = base_offset - 4 * base_blk
        has_tree_partial = (base_offset + max_depth + 1 > 2048) and (n_pre + max_depth + 1 >= 4)
        partial_idx_mx = None
        partial_rope_pos = None
        if has_tree_partial:
            zero_slot = n_pre + r_count
            pidx = np.full((r_count, 2, 4), zero_slot, dtype=np.int32)
            for r in range(r_count):
                anc_at_pos = {}
                cur = r
                while cur >= 0:
                    anc_at_pos[base_offset + depths_list[cur]] = cur
                    cur = tree.parent[cur]
                for b_off in (0, 1):
                    s_pos = 4 * (base_blk + b_off)
                    for o in range(4):
                        pos = s_pos + o
                        if 4 * base_blk <= pos < base_offset:
                            pidx[r, b_off, o] = pos - 4 * base_blk
                        elif pos in anc_at_pos:
                            pidx[r, b_off, o] = n_pre + anc_at_pos[pos]
            partial_idx_mx = mx.array(pidx, dtype=mx.int32)
            partial_rope_pos = mx.array(
                [4 * base_blk, 4 * (base_blk + 1)] * r_count, dtype=mx.int32
            )

        for i, (layer, c) in enumerate(zip(self.layers, cache, strict=True)):
            if isinstance(c, CacheList):
                offsets = tuple(kv.offset for kv in c.caches)
                if len(offsets) != 2 or offsets[0] != offsets[1] or offsets[0] != base_offset:
                    raise ValueError("QSA offsets disagree in forward_tree")
                self._before[i] = offsets[0]
            else:
                if (
                    not isinstance(c, ArraysCache)
                    or c.left_padding is not None
                    or c.lengths is not None
                ):
                    raise ValueError("Expected single unpadded recurrent cache in forward_tree")
                self._before[i] = tuple(c.cache)

            if layer.ple is not None:
                ple_out, ple_tr = self._ple_tree_step(layer.ple, self._ple_kv.get(i), h, tree, c)
                self._ple_traces[i] = ple_tr
                h = h + ple_out
                normed = None

            if normed is None:
                normed = hc_norm_metal(
                    h, layer.attn_hyper_connection.hc_norm.weight, hc=4, d=2048, eps=1e-6
                )
            nat_ahc = self._native_attn_hc[i]
            if nat_ahc is not None:
                x, inject = nat_ahc.forward(normed)
            else:
                x, inject = gated_residual_from_normed(layer.attn_hyper_connection, normed)
            if i in self._tap_set:
                tap_rows[i] = x

            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                nat_gdn = self._native_gdn.get(i)
                if nat_gdn is None:
                    raise RuntimeError(f"forward_tree requires native TurboGDNLayer at layer {i}")
                prev_cstate = c[0] if c[0] is not None else self._zero_cstate
                old_state = c[1] if c[1] is not None else self._zero_state
                attn_out, st_hist, conv_ring = nat_gdn.forward_tree(
                    x, prev_cstate, old_state, parent_mx, conv_idx_mx
                )
                self._gdn_traces[i] = ("tree_hist", conv_ring, st_hist, tree)
                c.advance(r_count)
            else:
                sa = layer.self_attn
                kv_cache, idx_cache = c[0], c[1]
                if kv_cache.step < 1024:
                    kv_cache.step = 1024
                if idx_cache.step < 1024:
                    idx_cache.step = 1024
                qw, qs, qb = self._qsa_qkv_idx[i]
                qkv_idx = _qmm8(x, qw, qs, qb)
                qg = qkv_idx[..., :8192]
                k = qkv_idx[..., 8192:8704]
                v = qkv_idx[..., 8704:9216]
                idx_qk = qkv_idx[..., 9216:9856]

                q, gate = mx.split(qg.reshape(1, r_count, sa.n_heads, -1), 2, axis=-1)
                gate = gate.reshape(1, r_count, -1)
                q = self._rope_tree(sa.q_norm(q).transpose(0, 2, 1, 3), sa.rope, pos_arr)
                k = self._rope_tree(
                    sa.k_norm(k.reshape(1, r_count, sa.n_kv_heads, -1)).transpose(0, 2, 1, 3),
                    sa.rope,
                    pos_arr,
                )
                v = v.reshape(1, r_count, sa.n_kv_heads, -1).transpose(0, 2, 1, 3)
                k, v = kv_cache.update_and_fetch(k, v)

                idx = sa.indexer
                split_idx = idx.n_heads * idx.head_dim
                iq_raw = idx_qk[..., :split_idx].reshape(1, r_count, idx.n_heads, idx.head_dim)
                raw_ik = idx_qk[..., split_idx:].reshape(1, r_count, idx.head_dim)
                # Keep idx_cache untouched until commit_path so aborted/rejected nodes never pollute it!
                self._qsa_raw_k[i] = raw_ik

                if (
                    self._qsa_has_native
                    and base_offset + max_depth + 1 > idx.token_budget
                    and (base_offset // 4) + 2 <= 16384
                    and q.dtype == mx.bfloat16
                ):
                    iq = self._rope_tree(
                        idx.q_layernorm(iq_raw).transpose(0, 2, 1, 3), idx.rope, pos_arr
                    ).astype(mx.float32)
                    max_nc = (base_offset + max_depth + 1) // 4
                    n_blocks = max(base_blk, max_nc)
                    if has_tree_partial:
                        z_row = mx.zeros((1, idx.head_dim), dtype=raw_ik.dtype)
                        pre_rows = (
                            idx_cache.keys[0, 0, 4 * base_blk : base_offset]
                            if n_pre > 0
                            else mx.zeros((0, idx.head_dim), dtype=raw_ik.dtype)
                        )
                        cat_buf = mx.concatenate([pre_rows, raw_ik[0], z_row], axis=0)
                        pooled = (
                            mx.take(cat_buf, partial_idx_mx, axis=0)
                            .astype(mx.float32)
                            .mean(axis=2)
                            .astype(raw_ik.dtype)
                        )  # [R, 2, 128]
                        normed_p = idx.k_layernorm(pooled).reshape(r_count * 2, 1, 1, idx.head_dim)
                        partial_k = idx.rope(normed_p, offset=partial_rope_pos).reshape(
                            r_count, 2, idx.head_dim
                        )
                    else:
                        if self._qsa_dummy_partial_k is None:
                            self._qsa_dummy_partial_k = mx.zeros((1, 2, 128), dtype=mx.bfloat16)
                        partial_k = self._qsa_dummy_partial_k
                    gated = self._native_mod.qsa_sparse_forward(
                        q,
                        gate,
                        kv_cache.keys,
                        kv_cache.values,
                        iq,
                        idx_cache.values,
                        n_comp_mx,
                        pos_arr,
                        depths_mx,
                        anc_mx,
                        partial_k,
                        base_offset + r_count,
                        base_offset,
                        n_blocks,
                        True,
                        has_tree_partial,
                        base_blk if has_tree_partial else -1,
                    )
                    attn_out = sa.o_proj(gated)
                else:
                    sdpa_out = scaled_dot_product_attention(
                        q, k, v, cache=kv_cache, scale=sa.scale, mask=dense_mask
                    )
                    gated = _qsa_gate_compiled(sdpa_out, gate)
                    attn_out = sa.o_proj(gated)

            nat_mhc = self._native_mlp_hc[i]
            if nat_mhc is not None:
                h, xm, inject_m = nat_mhc.forward_after_inject(h, attn_out, inject)
                h, normed = self._native_moe_hc[i].forward(xm, h, inject_m, None)
            else:
                h, normed_m = hc_inject_and_norm_metal(
                    h, attn_out, inject, self._mlp_hc_norm_w[i]
                )
                xm, inject_m = gated_residual_from_normed(layer.mlp_hyper_connection, normed_m)
                moe_out = sparse_moe_fused(
                    layer.mlp,
                    xm,
                    shared_gate_up=self._shared_gate_up[i],
                    moe_views=self._moe_views[i],
                    gate_w_f32=self._moe_gate_f32[i],
                )
                nxt_w = self._next_attn_norm_w[i]
                if nxt_w is not None:
                    h, normed = hc_inject_and_norm_metal(h, moe_out, inject_m, nxt_w)
                else:
                    h = hc_inject_metal(h, moe_out, inject_m)
                    normed = None

        order = reversed(self.TAP_A_LAYERS) if tap == "wrong" else self.TAP_A_LAYERS
        self._last_tap = mx.concatenate([tap_rows[i] for i in order], axis=-1)
        if normed is None:
            normed = hc_norm_metal(
                h, self.target.model.hyper_connection_mixer.hc_norm.weight, hc=4, d=2048, eps=1e-6
            )
        if self._native_final_hc is not None:
            mixed_final, _ = self._native_final_hc.forward(normed)
        else:
            mixed_final = gated_residual_from_normed(
                self.target.model.hyper_connection_mixer, normed
            )
        return self.head(mixed_final)

    def commit_path(
        self,
        cache: list,
        path: list[int],
        *,
        corrupt_gdn_offset: bool = False,
        skip_ple_rollback: bool = False,
        skip_qsa_trim: bool = False,
    ) -> None:
        """Commit an arbitrary winning root-to-node path from forward_tree in O(keep)."""
        width = self._last_width
        keep = len(path)
        if not self._tree_mode or not path or path[0] != 0 or not (1 <= keep <= width <= 16):
            raise ValueError(f"Invalid tree commit path {path!r} for width {width}")
        is_linear = path == list(range(keep))
        path_mx = mx.array(path, dtype=mx.int32)
        try:
            for i, c in enumerate(cache):
                old = self._before[i]
                if isinstance(c, CacheList):
                    kv_cache, idx_cache = c[0], c[1]
                    if kv_cache.offset != old + width:
                        raise ValueError("QSA kv offset mismatch in commit_path")
                    if not skip_qsa_trim:
                        if not is_linear:
                            pk = mx.take(kv_cache.keys[..., old : old + width, :], path_mx, axis=2)
                            pv = mx.take(kv_cache.values[..., old : old + width, :], path_mx, axis=2)
                            kv_cache.keys[..., old : old + keep, :] = pk
                            kv_cache.values[..., old : old + keep, :] = pv
                        if width - keep:
                            kv_cache.trim(width - keep)
                        raw_ik = self._qsa_raw_k[i]
                        win_ik = raw_ik[:, :keep, :] if is_linear else mx.take(raw_ik, path_mx, axis=1)
                        self.layers[i].self_attn.indexer._update_cache(win_ik, idx_cache, None)
                    continue

                c[0], c[1] = old[:2]
                if len(old) == 4 and not skip_ple_rollback:
                    c[2], c[3] = old[2:]
                    ids_full, conv_x_full = self._ple_traces[i]
                    ple = self.layers[i].ple
                    eos = ple.ple_embedding.eos_token_id
                    n_hist = ple.ple_embedding.ngram_size - 1
                    prev = (
                        (old[3] ^ eos)
                        if old[3] is not None
                        else mx.full((1, n_hist), eos, ids_full.dtype)
                    )
                    win_ids = ids_full[:, :keep] if is_linear else mx.take(ids_full, path_mx, axis=1)
                    hist = mx.concatenate([prev, win_ids], axis=1)
                    c[3] = mx.contiguous(hist[:, -n_hist:]) ^ eos
                    win_cx = conv_x_full[:, :keep] if is_linear else mx.take(conv_x_full, path_mx, axis=1)
                    n_conv = ple.short_conv_state_len
                    st = (
                        old[2]
                        if old[2] is not None
                        else mx.zeros((1, n_conv, win_cx.shape[-1]), dtype=win_cx.dtype)
                    )
                    full = mx.concatenate([st, win_cx], axis=1)
                    c[2] = mx.contiguous(full[:, -n_conv:])

                _, conv_ring, state_hist, _ = self._gdn_traces[i]
                last_node = path[-1]
                if corrupt_gdn_offset and width > 1:
                    last_node = max(0, last_node - 1) if last_node > 0 else 1
                c[1] = state_hist[last_node : last_node + 1]
                # Last 3 inputs along winning path in [CSTATE(0..2), QKVZ(3..3+R-1)].
                ring_ids = ([0, 1, 2] + [3 + p for p in path])[-3:]
                c[0] = mx.contiguous(mx.take(conv_ring, mx.array(ring_ids, dtype=mx.int32), axis=1))
        finally:
            self._clear_traces()

    def abort(self, cache: list) -> None:
        if not self._before:
            self._clear_traces()
            return
        for i, c in enumerate(cache):
            if i not in self._before:
                continue
            old = self._before[i]
            if isinstance(c, CacheList):
                for kv in c.caches:
                    if kv.offset > old:
                        kv.trim(kv.offset - old)
            else:
                c.cache = list(old)
        self._clear_traces()

    def commit(
        self,
        cache: list,
        keep: int,
        *,
        corrupt_gdn_offset: bool = False,
        skip_ple_rollback: bool = False,
        skip_qsa_trim: bool = False,
    ) -> None:
        width = self._last_width
        if not 1 <= keep <= width <= 16:
            raise ValueError("Invalid contiguous commit length")
        for i, c in enumerate(cache):
            if isinstance(c, CacheList) and any(
                k.offset != self._before[i] + width for k in c.caches
            ):
                raise ValueError("QSA verify width differs from transaction")
        rejected = width - keep
        try:
            if not rejected and not corrupt_gdn_offset:
                return
            for i, c in enumerate(cache):
                old = self._before[i]
                if isinstance(c, CacheList):
                    if not skip_qsa_trim and rejected and c.trim(rejected) != rejected:
                        raise RuntimeError("Incomplete QSA trim")
                    continue
                c[0], c[1] = old[:2]
                if len(old) == 4 and not skip_ple_rollback:
                    c[2], c[3] = old[2:]
                    ids, conv_x_full = self._ple_traces[i]
                    ple = self.layers[i].ple
                    eos = ple.ple_embedding.eos_token_id
                    n_hist = ple.ple_embedding.ngram_size - 1
                    prev = (
                        (old[3] ^ eos)
                        if old[3] is not None
                        else mx.full((ids.shape[0], n_hist), eos, ids.dtype)
                    )
                    hist = mx.concatenate([prev, ids[:, :keep]], axis=1)
                    c[3] = mx.contiguous(hist[:, -n_hist:]) ^ eos
                    conv_x = conv_x_full[:, :keep]
                    n_conv = ple.short_conv_state_len
                    st = (
                        old[2]
                        if old[2] is not None
                        else mx.zeros(
                            (conv_x.shape[0], n_conv, conv_x.shape[-1]),
                            dtype=conv_x.dtype,
                        )
                    )
                    full = mx.concatenate([st, conv_x], axis=1)
                    c[2] = mx.contiguous(full[:, -n_conv:])

                la = self.layers[i].linear_attn
                tr = self._gdn_traces[i]
                n = keep + int(corrupt_gdn_offset)
                n_keep = la.conv_kernel_size - 1
                if tr[0] == "hist":
                    _, conv_ring, state_hist = tr
                    if n <= width:
                        # Axis-0 slice of state_hist and axis-1 slice of (1, 3+s, 8192) conv_ring are already contiguous.
                        c[0] = conv_ring[:, n : n + n_keep]
                        c[1] = state_hist[n - 1 : n]
                    else:
                        c[0] = conv_ring[:, width : width + n_keep]
                        c[1] = state_hist[-1:]
                else:
                    _, conv_ring, q, k, v, va, vb, old_state = tr
                    c[0] = mx.contiguous(conv_ring[:, n : n + n_keep])
                    _, state = gated_delta_update(
                        q[:, :n],
                        k[:, :n],
                        v[:, :n],
                        a=va[:, :n],
                        b=vb[:, :n],
                        A_log=la.A_log,
                        dt_bias=la.dt_bias,
                        state=old_state,
                        mask=None,
                        use_kernel=not la.training,
                    )
                    c[1] = state
        finally:
            self._clear_traces()
