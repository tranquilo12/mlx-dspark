"""Causal Qwen4 DFlash 2 backbone and conditional selector. See NOTICE."""

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import create_causal_mask
from mlx_lm.layers.rope import initialize_rope
from mlx_lm.models.qwen3.layers import MLP

from .sampling import probabilities, sample_probs


class GroupedConv(nn.Module):
    def __init__(self, dim, taps, group_size):
        super().__init__()
        self.groups = dim // group_size
        self.group_size = group_size
        self.taps = taps
        self.base_kernel = mx.zeros((2, taps, dim))
        self.kernel_projection = nn.Linear(dim, 2 * taps * self.groups, bias=False)

    def convolve(self, x, delta, side):
        b, n, dim = x.shape
        grouped = x.reshape(b, n, self.groups, self.group_size)
        coeff = (
            self.base_kernel[side].reshape(self.taps, self.groups, self.group_size)
            + delta[..., None]
        )
        out = coeff[:, :, 0] * grouped
        for i in range(1, min(n, self.taps)):
            shifted = mx.pad(grouped[:, :-i], [(0, 0), (i, 0), (0, 0), (0, 0)])
            out = out + coeff[:, :, i] * shifted
        return out.reshape(b, n, dim)

    def prepare(self, x):
        c = self.kernel_projection(x).reshape(*x.shape[:-1], 2, self.taps, self.groups)
        return self.convolve(x, c[..., 0, :, :], 0), c[..., 1, :, :]


class DraftAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h, d = cfg["hidden_size"], cfg["head_dim"]
        self.heads = cfg["num_attention_heads"]
        self.kv_heads = cfg["num_key_value_heads"]
        self.window = cfg["sliding_window"]
        self.scale = d**-0.5
        self.q_proj = nn.Linear(h, self.heads * d, bias=False)
        self.k_proj = nn.Linear(h, self.kv_heads * d, bias=False)
        self.v_proj = nn.Linear(h, self.kv_heads * d, bias=False)
        self.o_proj = nn.Linear(self.heads * d, h, bias=False)
        self.q_norm = nn.RMSNorm(d, eps=cfg["rms_norm_eps"])
        self.k_norm = nn.RMSNorm(d, eps=cfg["rms_norm_eps"])

    def kv(self, h, rope, offset):
        b, n, _ = h.shape
        k = self.k_norm(self.k_proj(h).reshape(b, n, self.kv_heads, -1))
        v = self.v_proj(h).reshape(b, n, self.kv_heads, -1)
        return rope(k.swapaxes(1, 2), offset=offset), v.swapaxes(1, 2)

    def __call__(self, h, rope, context, offset):
        b, n, _ = h.shape
        q = self.q_norm(self.q_proj(h).reshape(b, n, self.heads, -1))
        q = rope(q.swapaxes(1, 2), offset=offset)
        k, v = self.kv(h, rope, offset)
        ck, cv = context
        mask = create_causal_mask(n, offset=ck.shape[2], window_size=self.window)
        out = mx.fast.scaled_dot_product_attention(
            q,
            mx.concatenate([ck, k], axis=2),
            mx.concatenate([cv, v], axis=2),
            scale=self.scale,
            mask=mask,
        )
        return self.o_proj(out.swapaxes(1, 2).reshape(b, n, -1))


class DraftLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim, dc = cfg["hidden_size"], cfg["dflash_config"]
        self.self_attn = DraftAttention(cfg)
        self.mlp = MLP(dim, cfg["intermediate_size"])
        self.input_layernorm = nn.RMSNorm(dim, eps=cfg["rms_norm_eps"])
        self.post_attention_layernorm = nn.RMSNorm(dim, eps=cfg["rms_norm_eps"])
        conv_args = (dim, dc["conv_kernel_size"], dc["conv_group_size"])
        self.attention_conv = GroupedConv(*conv_args)
        self.mlp_conv = GroupedConv(*conv_args)

    def __call__(self, h, rope, context, offset):
        x, c = self.attention_conv.prepare(self.input_layernorm(h))
        h = h + self.attention_conv.convolve(
            self.self_attn(x, rope, context, offset), c, 1
        )
        x, c = self.mlp_conv.prepare(self.post_attention_layernorm(h))
        return h + self.mlp_conv.convolve(self.mlp(x), c, 1)


class CandidateSelector(nn.Module):
    def __init__(self, dim, vocab, rank, top_k):
        super().__init__()
        self.top_k = top_k
        self.hidden_projection = nn.Linear(dim, rank, bias=False)
        self.predecessor_codebook = mx.zeros((vocab, rank), mx.bfloat16)
        self.successor_codebook = mx.zeros((vocab, rank), mx.bfloat16)

    def __call__(self, hidden, ids, unary, anchor, temperature, top_p, top_k, rng):
        previous = mx.concatenate([mx.broadcast_to(anchor, ids[:1].shape), ids[:-1]])
        pre = (
            self.predecessor_codebook[previous]
            * self.hidden_projection(hidden)[:, None, :]
        )
        transitions = pre @ self.successor_codebook[ids].swapaxes(1, 2)
        scores = unary[:, None, :].astype(mx.float32) + transitions.astype(mx.float32)
        picks, rows = [], []
        index = 0
        for i in range(ids.shape[0]):
            scores_i = scores[i, index]
            if temperature:
                q = probabilities(scores_i, temperature, top_p, top_k)
                rows.append(q)
                index = sample_probs(q, rng)
            else:
                index = mx.argmax(scores_i)
            picks.append(ids[i, index])
        return mx.stack(picks), ids, mx.stack(rows) if rows else None


class DFlash2DraftModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dc = cfg["dflash_config"]
        self.taps = tuple(dc["target_layer_ids"])
        self.mask_token = dc["mask_token_id"]
        self.block_size = cfg["block_size"]
        self.window = cfg["sliding_window"]
        if (
            not cfg["is_causal"]
            or self.window != 2048
            or self.block_size != 8
            or self.mask_token != 248077
            or (dc["selector_rank"], dc["selector_top_k"]) != (256, 16)
            or self.taps != (19, 23, 27, 31, 35)
        ):
            raise ValueError("Unsupported DFlash 2 architecture")
        dim = cfg["hidden_size"]
        self.fc = nn.Linear(len(self.taps) * dim, dim, bias=False)
        self.hidden_norm = nn.RMSNorm(dim, eps=cfg["rms_norm_eps"])
        self.norm = nn.RMSNorm(dim, eps=cfg["rms_norm_eps"])
        self.layers = [DraftLayer(cfg) for _ in range(cfg["num_hidden_layers"])]
        self.rope = initialize_rope(
            cfg["head_dim"],
            cfg["rope_theta"],
            False,
            cfg["rope_scaling"],
            cfg["max_position_embeddings"],
        )
        self.candidate_selector = CandidateSelector(
            dim, cfg["vocab_size"], dc["selector_rank"], dc["selector_top_k"]
        )

    def extend_context(self, cache, taps, end):
        """Cache only committed context keys. RoPE uses the absolute token position."""
        cap = self.window - 1
        taps = taps[:, -cap:]
        h = self.hidden_norm(self.fc(taps))
        new = []
        for i, layer in enumerate(self.layers):
            kv = layer.self_attn.kv(h, self.rope, end - h.shape[1])
            if cache is not None and h.shape[1] < cap:
                kv = tuple(
                    mx.concatenate([a, b], axis=2)
                    for a, b in zip(cache[i], kv, strict=True)
                )
            new.append(tuple(mx.contiguous(a[:, :, -cap:]) for a in kv))
        return new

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
        for layer, kv in zip(self.layers, cache, strict=True):
            h = layer(h, self.rope, kv, offset)
        hidden = self.norm(h[:, 1:])[0]
        logits = (
            self.lm_head(hidden) if shortlist is None else shortlist.project(hidden)
        )
        k = self.candidate_selector.top_k
        indices = mx.argpartition(-logits, k - 1, axis=-1)[:, :k]
        unary = mx.take_along_axis(logits, indices, axis=-1)
        ids = indices if shortlist is None else shortlist.ids[indices]
        return self.candidate_selector(
            hidden, ids, unary, anchor, temperature, top_p, top_k, rng
        )
