"""Fused Metal GroupedConv and batched-projection wrapper for DFlash 2."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import create_causal_mask

from .qmm8 import concat_quantized_linears
from .topk_fast import topk_exact_metal


@mx.compile
def _swiglu_compiled(g: mx.array, u: mx.array) -> mx.array:
    return nn.silu(g) * u

_GROUPED_CONV_SRC = r"""
  const int d = int(thread_position_in_grid.x);
  const int bn = int(thread_position_in_grid.y);
  const int pos = bn % N;
  const int g = d / GS;
  const int lim = min(pos + 1, TAPS);
  float acc = 0.0f;
  for (int i = 0; i < lim; ++i) {
    const float w = float(BK[size_t(i) * D + d])
                  + float(DELTA[(size_t(bn) * TAPS + i) * G + g]);
    // GroupedConv.convolve rounds the coefficient, product and each partial sum.
    const float term = float(TO(float(TO(w)) * float(X[size_t(bn - i) * D + d])));
    acc = float(TO(acc + term));
  }
  OUT[size_t(bn) * D + d] = TO(acc);
"""

_K_GCONV = None


def _gconv_kernel():
    global _K_GCONV
    if _K_GCONV is None:
        _K_GCONV = mx.fast.metal_kernel(
            name="qwen4_draft_grouped_conv",
            input_names=["X", "BK", "DELTA"],
            output_names=["OUT"],
            source=_GROUPED_CONV_SRC,
        )
    return _K_GCONV


def grouped_conv_metal(
    x: mx.array, base_kernel: mx.array, delta: mx.array, side: int
) -> mx.array:
    """Fused causal GroupedConv.convolve eliminating Python mx.pad shifts."""
    b, n, d = map(int, x.shape)
    taps = int(delta.shape[2])
    g = int(delta.shape[3])
    gs = d // g
    bk_side = mx.contiguous(base_kernel[side].reshape(taps, d))
    out = _gconv_kernel()(
        inputs=[x.reshape(b * n, d), bk_side, delta.reshape(b * n, taps, g)],
        template=[
            ("TO", x.dtype),
            ("N", n),
            ("D", d),
            ("TAPS", taps),
            ("G", g),
            ("GS", gs),
        ],
        grid=(d, b * n, 1),
        threadgroup=(min(256, d), 1, 1),
        output_shapes=[(b, n, d)],
        output_dtypes=[x.dtype],
    )[0]
    return out


class _PackedLinear:
    """Concatenated BF16 or 8-bit QuantizedLinear projections."""

    def __init__(self, linears):
        first = linears[0]
        self.quantized = isinstance(first, nn.QuantizedLinear)
        if self.quantized:
            self.weight, self.scales, self.biases, self.splits = (
                concat_quantized_linears(linears)
            )
        else:
            self.weight = mx.concatenate([m.weight for m in linears], axis=0)
            self.splits = tuple(int(m.weight.shape[0]) for m in linears)
            mx.eval(self.weight)

    def __call__(self, x: mx.array) -> list[mx.array]:
        if self.quantized:
            y = mx.quantized_matmul(
                x,
                self.weight,
                self.scales,
                self.biases,
                transpose=True,
                group_size=64,
                bits=8,
                mode="affine",
            )
        else:
            y = x @ self.weight.T
        offs = []
        cur = 0
        for s in self.splits[:-1]:
            cur += s
            offs.append(cur)
        return list(mx.split(y, offs, axis=-1))


class _LinearWrap:
    def __init__(self, mod):
        self.mod = mod
        self.quantized = isinstance(mod, nn.QuantizedLinear)

    def __call__(self, x: mx.array) -> mx.array:
        return self.mod(x)


def _eval_conv(conv_mod, x: mx.array):
    c = _LinearWrap(conv_mod.kernel_projection)(x).reshape(
        *x.shape[:-1], 2, conv_mod.taps, conv_mod.groups
    )
    out = grouped_conv_metal(x, conv_mod.base_kernel, c[..., 0, :, :], 0)
    return out, c[..., 1, :, :]


class _FastDraftLayer:
    def __init__(self, layer):
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.attention_conv = layer.attention_conv
        self.mlp_conv = layer.mlp_conv
        sa = layer.self_attn
        self.heads = sa.heads
        self.kv_heads = sa.kv_heads
        self.window = sa.window
        self.scale = sa.scale
        self.q_norm = sa.q_norm
        self.k_norm = sa.k_norm
        self.qkv = _PackedLinear([sa.q_proj, sa.k_proj, sa.v_proj])
        self.o_proj = _LinearWrap(sa.o_proj)
        self.kv_proj = _PackedLinear([sa.k_proj, sa.v_proj])
        self.gate_up = _PackedLinear([layer.mlp.gate_proj, layer.mlp.up_proj])
        self.down_proj = _LinearWrap(layer.mlp.down_proj)

    def kv(self, h: mx.array, rope, offset: int):
        b, n, _ = h.shape
        k, v = self.kv_proj(h)
        k = self.k_norm(k.reshape(b, n, self.kv_heads, -1))
        v = v.reshape(b, n, self.kv_heads, -1)
        return rope(k.swapaxes(1, 2), offset=offset), v.swapaxes(1, 2)

    def __call__(self, h: mx.array, rope, context, offset: int) -> mx.array:
        x, c1 = _eval_conv(self.attention_conv, self.input_layernorm(h))
        b, n, _ = x.shape
        q, k, v = self.qkv(x)
        q = rope(self.q_norm(q.reshape(b, n, self.heads, -1)).swapaxes(1, 2), offset=offset)
        k = rope(self.k_norm(k.reshape(b, n, self.kv_heads, -1)).swapaxes(1, 2), offset=offset)
        v = v.reshape(b, n, self.kv_heads, -1).swapaxes(1, 2)
        ck, cv = context
        mask = create_causal_mask(n, offset=ck.shape[2], window_size=self.window)
        attn_out = mx.fast.scaled_dot_product_attention(
            q,
            mx.concatenate([ck, k], axis=2),
            mx.concatenate([cv, v], axis=2),
            scale=self.scale,
            mask=mask,
        )
        attn_out = self.o_proj(attn_out.swapaxes(1, 2).reshape(b, n, -1))
        h = h + grouped_conv_metal(attn_out, self.attention_conv.base_kernel, c1, 1)

        xm, c2 = _eval_conv(self.mlp_conv, self.post_attention_layernorm(h))
        g, u = self.gate_up(xm)
        mlp_out = self.down_proj(_swiglu_compiled(g, u))
        return h + grouped_conv_metal(mlp_out, self.mlp_conv.base_kernel, c2, 1)


class FastDFlash2Draft:
    """Drop-in fast wrapper for DFlash2DraftModel using fused GroupedConv & batched GEMMs."""

    def __init__(self, base_draft):
        self.base = base_draft
        self.taps = base_draft.taps
        self.mask_token = base_draft.mask_token
        self.block_size = base_draft.block_size
        self.window = base_draft.window
        self.fc = _LinearWrap(base_draft.fc)
        self.hidden_norm = base_draft.hidden_norm
        self.norm = base_draft.norm
        self.rope = base_draft.rope
        self.candidate_selector = base_draft.candidate_selector
        self.embed_tokens = base_draft.embed_tokens
        self.lm_head = base_draft.lm_head
        self.fast_layers = [_FastDraftLayer(layer) for layer in base_draft.layers]
        self._ring_key = None
        self._ring_bufs = None
        self._ring_pos = 0
        self._ring_cap = self.window - 1
        self._ring_slack = 256

    def _alloc_ring(self, cache):
        """Copy an incoming list of (k, v) tensors into pre-allocated headroom buffers."""
        total = self._ring_cap + self._ring_slack
        bufs = []
        pos = int(cache[0][0].shape[2])
        for ck, cv in cache:
            b, h, l, d = map(int, ck.shape)
            kb = mx.zeros((b, h, total, d), dtype=ck.dtype)
            vb = mx.zeros((b, h, total, d), dtype=cv.dtype)
            kb[:, :, :l, :] = ck
            vb[:, :, :l, :] = cv
            bufs.append((kb, vb))
        self._ring_bufs = bufs
        self._ring_pos = pos

    def extend_context(self, cache, taps, end):
        cap = self._ring_cap
        taps = taps[:, -cap:]
        h = self.hidden_norm(self.fc(taps))
        add = int(h.shape[1])
        if cache is None or add >= cap:
            self._ring_key = None
            self._ring_bufs = None
            new = []
            for layer in self.fast_layers:
                kv = layer.kv(h, self.rope, end - add)
                new.append(tuple(mx.contiguous(a[:, :, -cap:]) for a in kv))
            return new

        if self._ring_bufs is None or self._ring_key != id(cache[0][0]):
            self._alloc_ring(cache)

        pos = self._ring_pos
        total = cap + self._ring_slack
        if pos + add + self.block_size > total:
            # Compact once every ~80 rounds instead of copying 40 MB every single round.
            start = max(0, pos - (cap - add))
            keep_len = pos - start
            for i, (kb, vb) in enumerate(self._ring_bufs):
                kb_new = mx.zeros_like(kb)
                vb_new = mx.zeros_like(vb)
                kb_new[:, :, :keep_len, :] = kb[:, :, start:pos, :]
                vb_new[:, :, :keep_len, :] = vb[:, :, start:pos, :]
                self._ring_bufs[i] = (kb_new, vb_new)
            pos = keep_len

        new_views = []
        new_pos = pos + add
        view_start = max(0, new_pos - cap)
        for i, layer in enumerate(self.fast_layers):
            nk, nv = layer.kv(h, self.rope, end - add)
            kb, vb = self._ring_bufs[i]
            kb[:, :, pos:new_pos, :] = nk
            vb[:, :, pos:new_pos, :] = nv
            new_views.append((kb[:, :, view_start:new_pos, :], vb[:, :, view_start:new_pos, :]))
        self._ring_pos = new_pos
        self._ring_key = id(new_views[0][0])
        return new_views

    def __call__(
        self,
        anchor,
        width,
        cache,
        offset,
        *,
        rng,
        temperature,
        top_p,
        top_k,
        shortlist=None,
    ):
        if not 2 <= width <= self.block_size:
            raise ValueError("Draft width must be in [2, 8]")
        ids = mx.concatenate(
            [anchor.reshape(1), mx.full((width - 1,), self.mask_token, mx.int32)]
        )
        h = self.embed_tokens(ids[None])
        use_ring = (
            self._ring_bufs is not None
            and cache is not None
            and len(cache) == len(self.fast_layers)
            and self._ring_key == id(cache[0][0])
            and self._ring_pos + width <= self._ring_cap + self._ring_slack
        )
        if use_ring:
            pos = self._ring_pos
            view_start = max(0, pos - self._ring_cap)
            for i, layer in enumerate(self.fast_layers):
                kb, vb = self._ring_bufs[i]
                x, c1 = _eval_conv(layer.attention_conv, layer.input_layernorm(h))
                b, n, _ = x.shape
                q, k, v = layer.qkv(x)
                q = self.rope(
                    layer.q_norm(q.reshape(b, n, layer.heads, -1)).swapaxes(1, 2),
                    offset=offset,
                )
                k = self.rope(
                    layer.k_norm(k.reshape(b, n, layer.kv_heads, -1)).swapaxes(1, 2),
                    offset=offset,
                )
                v = v.reshape(b, n, layer.kv_heads, -1).swapaxes(1, 2)
                kb[:, :, pos : pos + n, :] = k
                vb[:, :, pos : pos + n, :] = v
                mask = create_causal_mask(
                    n, offset=pos - view_start, window_size=layer.window
                )
                attn_out = mx.fast.scaled_dot_product_attention(
                    q,
                    kb[:, :, view_start : pos + n, :],
                    vb[:, :, view_start : pos + n, :],
                    scale=layer.scale,
                    mask=mask,
                )
                attn_out = layer.o_proj(attn_out.swapaxes(1, 2).reshape(b, n, -1))
                h = h + grouped_conv_metal(
                    attn_out, layer.attention_conv.base_kernel, c1, 1
                )
                xm, c2 = _eval_conv(
                    layer.mlp_conv, layer.post_attention_layernorm(h)
                )
                g, u = layer.gate_up(xm)
                mlp_out = layer.down_proj(_swiglu_compiled(g, u))
                h = h + grouped_conv_metal(
                    mlp_out, layer.mlp_conv.base_kernel, c2, 1
                )
        else:
            for layer, kv in zip(self.fast_layers, cache, strict=True):
                h = layer(h, self.rope, kv, offset)
        hidden = self.norm(h[:, 1:])[0]
        logits = (
            self.lm_head(hidden) if shortlist is None else shortlist.project(hidden)
        )
        k = self.candidate_selector.top_k
        indices, unary = topk_exact_metal(logits, k)
        ids = indices if shortlist is None else shortlist.ids[indices]
        return self.candidate_selector(
            hidden, ids, unary, anchor, temperature, top_p, top_k, rng
        )

    def propose_tree(
        self,
        anchor,
        max_depth: int,
        cache,
        offset: int,
        *,
        shortlist=None,
    ):
        """Single-pass DFlash 2 forward returning ``(ids [D, K], scores [D, K, K])`` for tree expansion."""
        width = min(self.block_size, int(max_depth) + 1)
        if not 2 <= width <= self.block_size:
            raise ValueError(f"Tree draft width must be in [2, {self.block_size}], got {width}")
        ids_in = mx.concatenate(
            [anchor.reshape(1), mx.full((width - 1,), self.mask_token, mx.int32)]
        )
        h = self.embed_tokens(ids_in[None])
        use_ring = (
            self._ring_bufs is not None
            and cache is not None
            and len(cache) == len(self.fast_layers)
            and self._ring_key == id(cache[0][0])
            and self._ring_pos + width <= self._ring_cap + self._ring_slack
        )
        if use_ring:
            pos = self._ring_pos
            view_start = max(0, pos - self._ring_cap)
            for i, layer in enumerate(self.fast_layers):
                kb, vb = self._ring_bufs[i]
                x, c1 = _eval_conv(layer.attention_conv, layer.input_layernorm(h))
                b, n, _ = x.shape
                q, k_t, v = layer.qkv(x)
                q = self.rope(
                    layer.q_norm(q.reshape(b, n, layer.heads, -1)).swapaxes(1, 2),
                    offset=offset,
                )
                k_t = self.rope(
                    layer.k_norm(k_t.reshape(b, n, layer.kv_heads, -1)).swapaxes(1, 2),
                    offset=offset,
                )
                v = v.reshape(b, n, layer.kv_heads, -1).swapaxes(1, 2)
                kb[:, :, pos : pos + n, :] = k_t
                vb[:, :, pos : pos + n, :] = v
                mask = create_causal_mask(
                    n, offset=pos - view_start, window_size=layer.window
                )
                attn_out = mx.fast.scaled_dot_product_attention(
                    q,
                    kb[:, :, view_start : pos + n, :],
                    vb[:, :, view_start : pos + n, :],
                    scale=layer.scale,
                    mask=mask,
                )
                attn_out = layer.o_proj(attn_out.swapaxes(1, 2).reshape(b, n, -1))
                h = h + grouped_conv_metal(
                    attn_out, layer.attention_conv.base_kernel, c1, 1
                )
                xm, c2 = _eval_conv(
                    layer.mlp_conv, layer.post_attention_layernorm(h)
                )
                g, u = layer.gate_up(xm)
                mlp_out = layer.down_proj(_swiglu_compiled(g, u))
                h = h + grouped_conv_metal(
                    mlp_out, layer.mlp_conv.base_kernel, c2, 1
                )
        else:
            for layer, kv in zip(self.fast_layers, cache, strict=True):
                h = layer(h, self.rope, kv, offset)
        hidden = self.norm(h[:, 1:])[0]
        logits = (
            self.lm_head(hidden) if shortlist is None else shortlist.project(hidden)
        )
        k = self.candidate_selector.top_k
        indices, unary = topk_exact_metal(logits, k)
        ids = indices if shortlist is None else shortlist.ids[indices]
        sel = self.candidate_selector
        previous = mx.concatenate([mx.broadcast_to(anchor, ids[:1].shape), ids[:-1]])
        pre = sel.predecessor_codebook[previous] * sel.hidden_projection(hidden)[:, None, :]
        transitions = pre @ sel.successor_codebook[ids].swapaxes(1, 2)
        scores = unary[:, None, :].astype(mx.float32) + transitions.astype(mx.float32)
        mx.eval(ids, scores)
        return ids, scores
