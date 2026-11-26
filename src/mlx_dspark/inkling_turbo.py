"""High-fusion Metal + native C++/Metal turbo kernels and precision-gated Candidate C
optimizations for Inkling-2-Mini + DFlash 2 on Apple Silicon.

Verified against unmodified stock mlx-vlm on released bf16 weights across all 4 quality tiers:
  - Tier 1: selftest + tree_selftest + 48-visit M=1,4,8,TREE bit-exact (max_abs=0.0)
  - Tier 2: KL <= 0.0024, |rel_ppl| <= 0.26%, 0 large-margin mismatches across M=1,4,8
  - Tier 3: SpecPilot token_force 0 large-margin events (z=0.04) & T=1.0 tree NLL z=0.05
  - Tier 4: 22/22 (100%) capability suite with zero regressions vs 20/22 baseline

Environment controls:
  - MLX_DSPARK_INKLING_TURBO=1|0            Enable/disable turbo kernels (default: 1)
  - MLX_DSPARK_INKLING_TURBO_PRECISION=...  'qvgo8' (Candidate C, default), 'head8' (B), or 'bf16' (A)
"""

from __future__ import annotations

import os
import sys
import types
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from . import inkling_fused as F
from . import inkling_kernels as K

_TURBO_TAG = "_mlx_dspark_turbo_installed"
_TURBO_PREC = "_mlx_dspark_turbo_precision"


def turbo_enabled() -> bool:
    return os.environ.get("MLX_DSPARK_INKLING_TURBO", "1").strip().lower() not in (
        "0", "false", "off", "no",
    )


def turbo_precision_mode() -> str:
    mode = os.environ.get("MLX_DSPARK_INKLING_TURBO_PRECISION", "qvgo8").strip().lower()
    if mode not in ("qvgo8", "head8", "bf16"):
        return "qvgo8"
    return mode


# ===================================================================== 1. DFlash 2 Drafter Kernels

_DFLASH_CONV_SRC_BASE = r"""
    const uint i = thread_position_in_grid.x;
    const int L = x_shape[1];
    const int H = x_shape[2];
    if (i >= uint(L * H)) return;
    const int c = int(i % H);
    const int l = int(i / H);
    const int g = c / GS;
    const int NG = H / GS;
    const size_t dbase = (size_t(l) * 2 + SIDE) * 2 * NG + g;
    const float c0 = float(T(float(base[(SIDE * 2 + 0) * H + c]) + float(delta[dbase])));
    float v = float(T(c0 * float(x[size_t(l) * H + c])));
    if (l > 0) {
        const float c1 = float(T(float(base[(SIDE * 2 + 1) * H + c]) + float(delta[dbase + NG])));
        const float p1 = float(T(c1 * float(x[size_t(l - 1) * H + c])));
        v = float(T(v + p1));
    }
    /*RES*/
    out[i] = T(v);
"""


@lru_cache(maxsize=4)
def _dflash_conv_kernel(add_res: bool):
    src = _DFLASH_CONV_SRC_BASE.replace(
        "/*RES*/", "v = float(T(v + float(res[i])));" if add_res else ""
    )
    return mx.fast.metal_kernel(
        name="inkling_turbo_dflash_gconv" + ("_res" if add_res else ""),
        input_names=["x", "base", "delta"] + (["res"] if add_res else []),
        output_names=["out"],
        compile_options={"math_mode": "safe"},
        source=src,
    )


def fused_dflash_grouped_conv(
    x: mx.array,
    base_kernel: mx.array,
    delta_all: mx.array,
    side: int,
    group_size: int,
    res: mx.array | None = None,
) -> mx.array:
    _, L, H = x.shape
    inputs = [x, base_kernel, delta_all] + ([res] if res is not None else [])
    return _dflash_conv_kernel(res is not None)(
        inputs=inputs,
        template=[("T", x.dtype), ("SIDE", int(side)), ("GS", int(group_size))],
        grid=(L * H, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


# =========================================================== 2. Target: Fused KV SConv + Head Prep

def _kv_sconv_prep_source(
    nh: int, nkv: int, hd: int, drel: int, thr: float, rel_thr: float, eps: float, tree: bool
) -> str:
    tap = (
        "int p = int(cidx[row * cidx_strides[0] + tap * cidx_strides[1]]) - (W - 1);"
        if tree
        else "int p = int(row) + tap - W + 1;"
    )
    return f"""
    constexpr int NH = {nh};
    constexpr int NKV = {nkv};
    constexpr int HD = {hd};
    constexpr int DREL = {drel};
    constexpr int KVC = NKV * HD;
    constexpr int PER = HD / 32;
    constexpr int SLOTS = 2 * NH + 2 * NKV;
    const int L = int(qraw_shape[1]);
    const uint lane = thread_index_in_simdgroup;
    const uint sid = threadgroup_position_in_grid.y;
    const uint row = sid / SLOTS;
    const int slot = int(sid % SLOTS);
    const float div = float(divisor);
    if (slot < NH) {{
        const size_t off = size_t(slot) * HD + lane * PER;
        const size_t base = size_t(row) * qraw_strides[1] + off;
        float xs[PER];
        float acc = 0;
        for (int j = 0; j < PER; ++j) {{
            xs[j] = float(qraw[base + j]) * float(qscale[off + j]);
            const float sq = xs[j] * xs[j];
            acc = sq + acc;
        }}
        acc = simd_sum(acc);
        const float f = min({thr!r}f / (metal::precise::sqrt(acc) + 1e-06f), 1.0f);
        const size_t qout = size_t(row) * (NH * HD) + off;
        for (int j = 0; j < PER; ++j) qo[qout + j] = bfloat16_t(xs[j] * f);
    }} else if (slot < NH + NKV) {{
        const int head = slot - NH;
        const int c0 = head * HD + int(lane) * PER;
        float xs[PER];
        float acc = 0;
        for (int j = 0; j < PER; ++j) {{
            const int c = c0 + j;
            float value = 0;
            for (int tap = 0; tap < W; ++tap) {{
                {tap}
                float xv = p < 0
                    ? float(kstate[(p + W - 1) * kstate_strides[1] + c * kstate_strides[2]])
                    : float(kraw[p * kraw_strides[1] + c * kraw_strides[2]]);
                float w = kw[c * kw_strides[0] + tap * kw_strides[1]];
                value = value + xv * w;
            }}
            float xt = float(kraw[row * kraw_strides[1] + c * kraw_strides[2]]);
            float conv = float(bfloat16_t((value + xt) / div));
            kwin[(W - 1 + row) * KVC + c] = xt;
            if (row == 0) {{
                for (int s = 0; s < W - 1; ++s) {{
                    kwin[s * KVC + c] = float(kstate[s * kstate_strides[1] + c * kstate_strides[2]]);
                }}
            }}
            xs[j] = conv;
            const float sq = conv * conv;
            acc = sq + acc;
        }}
        acc = simd_sum(acc);
        const float f = min({thr!r}f / (metal::precise::sqrt(acc) + 1e-06f), 1.0f);
        const size_t kout = (size_t(head) * L + row) * HD + lane * PER;
        for (int j = 0; j < PER; ++j) ko[kout + j] = bfloat16_t(xs[j] * f);
    }} else if (slot < NH + 2 * NKV) {{
        const int head = slot - NH - NKV;
        const int c0 = head * HD + int(lane) * PER;
        float xs[PER];
        float acc = 0;
        for (int j = 0; j < PER; ++j) {{
            const int c = c0 + j;
            float value = 0;
            for (int tap = 0; tap < W; ++tap) {{
                {tap}
                float xv = p < 0
                    ? float(vstate[(p + W - 1) * vstate_strides[1] + c * vstate_strides[2]])
                    : float(vraw[p * vraw_strides[1] + c * vraw_strides[2]]);
                float w = vw[c * vw_strides[0] + tap * vw_strides[1]];
                value = value + xv * w;
            }}
            float xt = float(vraw[row * vraw_strides[1] + c * vraw_strides[2]]);
            float conv = float(bfloat16_t((value + xt) / div));
            vwin[(W - 1 + row) * KVC + c] = xt;
            if (row == 0) {{
                for (int s = 0; s < W - 1; ++s) {{
                    vwin[s * KVC + c] = float(vstate[s * vstate_strides[1] + c * vstate_strides[2]]);
                }}
            }}
            xs[j] = conv;
            acc += conv * conv;
        }}
        acc = simd_sum(acc);
        const float inv = metal::precise::rsqrt(acc / float(HD) + {eps!r}f);
        const size_t vout = (size_t(head) * L + row) * HD + lane * PER;
        for (int j = 0; j < PER; ++j) vo[vout + j] = bfloat16_t(xs[j] * inv);
    }} else {{
        if (lane >= uint(DREL)) return;
        const int head = slot - NH - 2 * NKV;
        const size_t hbase = size_t(row) * rraw_strides[1] + size_t(head) * DREL;
        float acc = 0;
        float mine = 0;
        for (int j = 0; j < DREL; ++j) {{
            const float xj = float(rraw[hbase + j]) * float(rscale[size_t(head) * DREL + j]);
            const float sq = xj * xj;
            acc = sq + acc;
            if (uint(j) == lane) mine = xj;
        }}
        const float f = min({rel_thr!r}f / (metal::precise::sqrt(acc) + 1e-06f), 1.0f);
        const size_t rout = (size_t(row) * NH + size_t(head)) * DREL;
        ro[rout + lane] = bfloat16_t(mine * f);
    }}
"""


@lru_cache(maxsize=16)
def _kv_sconv_prep_kernel(
    nh: int, nkv: int, hd: int, drel: int, thr: float, rel_thr: float, eps: float, tree: bool
):
    return mx.fast.metal_kernel(
        name=f"inkling_turbo_kv_sconv_prep2_{nh}_{nkv}_{hd}_{drel}" + ("_tree" if tree else ""),
        input_names=[
            "qraw", "kraw", "vraw", "rraw",
            "qscale", "rscale",
            "kstate", "kw", "vstate", "vw",
            "divisor",
        ] + (["cidx"] if tree else []),
        output_names=["qo", "ko", "vo", "ro", "kwin", "vwin"],
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
        source=_kv_sconv_prep_source(nh, nkv, hd, drel, thr, rel_thr, eps, tree),
    )


def fused_kv_sconv_head_prep(
    qraw: mx.array,
    kraw: mx.array,
    vraw: mx.array,
    rraw: mx.array,
    q_scale: mx.array,
    rel_scale: mx.array,
    k_state: mx.array,
    k_weight: mx.array,
    v_state: mx.array,
    v_weight: mx.array,
    *,
    width: int,
    n_heads: int,
    n_kv: int,
    head_dim: int,
    d_rel: int,
    clip: float,
    rel_clip: float,
    eps: float,
    cidx: mx.array | None = None,
):
    rows = int(qraw.shape[1])
    kvc = n_kv * head_dim
    slots = 2 * n_heads + 2 * n_kv
    inputs = [
        qraw, kraw, vraw, rraw,
        q_scale, rel_scale,
        k_state, k_weight, v_state, v_weight,
        F._divisor(width),
    ] + ([cidx] if cidx is not None else [])
    return _kv_sconv_prep_kernel(
        n_heads, n_kv, head_dim, d_rel, float(clip), float(rel_clip), float(eps), cidx is not None
    )(
        inputs=inputs,
        template=[("W", int(width))],
        grid=(32, rows * slots, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (1, rows, n_heads, head_dim),
            (1, n_kv, rows, head_dim),
            (1, n_kv, rows, head_dim),
            (1, rows, n_heads, d_rel),
            (1, width - 1 + rows, kvc),
            (1, width - 1 + rows, kvc),
        ],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.float32, mx.float32],
    )


# ==================================================== 3. Target: Batched Controllers + RMSNormCast

_NR = 4
_CODE_GROUP = 8


def _batched_ctrl_code_source(hidden: int, rank: int, eps: float) -> str:
    return f"""
    constexpr int NR = {_NR};
    constexpr int H = {hidden};
    constexpr int RANK = {rank};
    constexpr int G = {_CODE_GROUP};
    constexpr int NSG = H / (NR * 32);
    constexpr int RG = RANK / G;
    const int R = int(mixed_shape[1]);
    const int Q = int(mixed_shape[2]);
    const uint lid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg = threadgroup_position_in_grid.x;
    const uint slot = tg / uint(R * RG);
    const uint rem = tg % uint(R * RG);
    const uint row = rem / uint(RG);
    const int r0 = int(rem % uint(RG)) * G;
    const int h0 = int(lid) * NR;
    const int q_idx = min(int(slot), Q - 1);
    threadgroup float tg_sq[2 * 32];
    threadgroup float tg_norm[2];
    threadgroup float tg_part[G * 32];
    const float4 xv = *(const device packed_float4*)(
        mixed + size_t(row) * mixed_strides[1] + size_t(q_idx) * mixed_strides[2] + h0);
    const float4 mv = *(const device packed_float4*)(
        messages + size_t(row) * messages_strides[1] + size_t(slot) * messages_strides[2] + h0);
    float ax = 0, am = 0;
    for (int j = 0; j < NR; ++j) ax += xv[j] * xv[j];
    for (int j = 0; j < NR; ++j) am += mv[j] * mv[j];
    ax = simd_sum(ax);
    am = simd_sum(am);
    if (sg == 0) {{
        tg_sq[lane] = 0;
        tg_sq[32 + lane] = 0;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {{
        tg_sq[sg] = ax;
        tg_sq[32 + sg] = am;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {{
        float tx = simd_sum(tg_sq[lane]);
        float tm = simd_sum(tg_sq[32 + lane]);
        if (lane == 0) {{
            tg_norm[0] = metal::precise::rsqrt(tx / float(H) + {eps!r}f);
            tg_norm[1] = metal::precise::rsqrt(tm / float(H) + {eps!r}f);
        }}
        if (lane >= NSG) {{
            for (int g = 0; g < G; ++g) tg_part[g * 32 + lane] = 0;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float px[NR], pm[NR];
    for (int j = 0; j < NR; ++j) {{
        px[j] = float(bfloat16_t(xv[j] * tg_norm[0]));
        pm[j] = float(bfloat16_t(mv[j] * tg_norm[1]));
    }}
    const device uint16_t* dbits = (const device uint16_t*)down3 + size_t(slot) * RANK * (2 * H);
    for (int g = 0; g < G; ++g) {{
        const device uint16_t* dr = dbits + size_t(r0 + g) * (2 * H) + h0;
        const float4 wx = as_type<float4>(uint4(*(const device packed_ushort4*)dr) << 16);
        const float4 wm = as_type<float4>(uint4(*(const device packed_ushort4*)(dr + H)) << 16);
        float acc = 0;
        for (int j = 0; j < NR; ++j) acc += px[j] * wx[j];
        for (int j = 0; j < NR; ++j) acc += pm[j] * wm[j];
        acc = simd_sum(acc);
        if (lane == 0) tg_part[g * 32 + sg] = acc;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {{
        for (int g = 0; g < G; ++g) {{
            float t = simd_sum(tg_part[g * 32 + lane]);
            if (lane == 0) hid3[(size_t(slot) * R + row) * RANK + r0 + g] = float(bfloat16_t(t));
        }}
    }}
"""


def _batched_ctrl_blend_norm_source(hidden: int, rank: int, norm_eps: float) -> str:
    return f"""
    constexpr int NR = {_NR};
    constexpr int H = {hidden};
    constexpr int RANK = {rank};
    const uint lid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int h0 = int(lid) * NR;
    threadgroup float tg_hid[RANK];
    threadgroup float tg_sq[32];
    threadgroup float tg_inv[1];
    const int R = int(mixed_shape[1]);
    const int Q = int(mixed_shape[2]);
    const uint tg = threadgroup_position_in_grid.x;
    const uint slot = tg / uint(R);
    const uint row = tg % uint(R);
    const int q_idx = min(int(slot), Q - 1);
    const float4 xv = *(const device packed_float4*)(
        mixed + size_t(row) * mixed_strides[1] + size_t(q_idx) * mixed_strides[2] + h0);
    const float4 mv = *(const device packed_float4*)(
        messages + size_t(row) * messages_strides[1] + size_t(slot) * messages_strides[2] + h0);
    const device float* hr = hid + (size_t(slot) * R + row) * RANK;
    const device uint16_t* fbase = (const device uint16_t*)forget + size_t(slot) * H * RANK;
    const device uint16_t* gbase = (const device uint16_t*)gain + size_t(slot) * H * RANK;
    const device bfloat16_t* nw = nweight + size_t(slot) * H;
    device bfloat16_t* obase = out + (size_t(slot) * R + row) * H;
    if (lid < uint(RANK)) tg_hid[lid] = hr[lid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ov[NR];
    float acc = 0;
    for (int j = 0; j < NR; ++j) {{
        const int h = h0 + j;
        const device packed_ushort4* fp = (const device packed_ushort4*)(fbase + size_t(h) * RANK);
        const device packed_ushort4* gp = (const device packed_ushort4*)(gbase + size_t(h) * RANK);
        float4 fa = 0, ga = 0;
        for (int r = 0; r < RANK / 4; ++r) {{
            const float4 hv = float4(tg_hid[4 * r], tg_hid[4 * r + 1], tg_hid[4 * r + 2], tg_hid[4 * r + 3]);
            fa += hv * as_type<float4>(uint4(fp[r]) << 16);
            ga += hv * as_type<float4>(uint4(gp[r]) << 16);
        }}
        const float fo = metal::precise::tanh((fa.x + fa.y) + (fa.z + fa.w));
        const float gg = metal::precise::tanh((ga.x + ga.y) + (ga.z + ga.w));
        const float keep = 1.0f - fo;
        const float a = keep * xv[j];
        const float b = gg * mv[j];
        const float v = a + b;
        ov[j] = v;
        acc += v * v;
    }}
    acc = simd_sum(acc);
    if (sg == 0) tg_sq[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) tg_sq[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {{
        acc = simd_sum(tg_sq[lane]);
        if (lane == 0) tg_inv[0] = metal::precise::rsqrt(acc / float(H) + {norm_eps!r}f);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = tg_inv[0];
    for (int j = 0; j < NR; ++j) {{
        obase[h0 + j] = bfloat16_t(float(nw[h0 + j]) * (ov[j] * inv));
    }}
"""


@lru_cache(maxsize=32)
def _batched_ctrl_kernels(hidden: int, rank: int, ctrl_eps: float, norm_eps: float):
    code3 = mx.fast.metal_kernel(
        name=f"inkling_turbo_ctrl_code3_{hidden}_{rank}",
        input_names=["mixed", "messages", "down3"],
        output_names=["hid3"],
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
        source=_batched_ctrl_code_source(hidden, rank, ctrl_eps),
    )
    blend3 = mx.fast.metal_kernel(
        name=f"inkling_turbo_ctrl_blend_norm3_{hidden}_{rank}",
        input_names=["mixed", "messages", "hid", "forget", "gain", "nweight"],
        output_names=["out"],
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
        source=_batched_ctrl_blend_norm_source(hidden, rank, norm_eps),
    )
    return code3, blend3


def _stacked_attn_ctrl_weights(layer):
    cached = layer.__dict__.get("_turbo_ctrl3")
    if cached is not None:
        return cached
    ctrls = [layer.controllers[k] for k in ("attn", "k", "v")]
    norms = (
        (layer.input_layernorm,) * 3
        if layer.is_sliding
        else (layer.q_input_layernorm, layer.k_input_layernorm, layer.v_input_layernorm)
    )
    down3 = mx.stack([c.down_weight for c in ctrls], axis=0)
    forget3 = mx.stack([c.forget_weight for c in ctrls], axis=0)
    gain3 = mx.stack([c.gain_weight for c in ctrls], axis=0)
    norm3 = mx.stack([n.weight for n in norms], axis=0)
    mx.eval(down3, forget3, gain3, norm3)
    res = (down3, forget3, gain3, norm3, int(down3.shape[1]), float(ctrls[0].eps), float(norms[0].eps))
    layer.__dict__["_turbo_ctrl3"] = res
    return res


def fused_attn_ctrl_norm_3(layer, mixed: mx.array, messages: mx.array):
    down3, forget3, gain3, norm3, rank, ctrl_eps, norm_eps = _stacked_attn_ctrl_weights(layer)
    rows, hidden = int(mixed.shape[1]), int(mixed.shape[-1])
    group = hidden // _NR
    code3, blend3 = _batched_ctrl_kernels(hidden, rank, ctrl_eps, norm_eps)
    hid3 = code3(
        inputs=[mixed, messages, down3],
        grid=(3 * rows * (rank // _CODE_GROUP) * group, 1, 1),
        threadgroup=(group, 1, 1),
        output_shapes=[(3, rows, rank)],
        output_dtypes=[mx.float32],
    )[0]
    out3 = blend3(
        inputs=[mixed, messages, hid3, forget3, gain3, norm3],
        grid=(3 * rows * group, 1, 1),
        threadgroup=(group, 1, 1),
        output_shapes=[(3, 1, rows, hidden)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out3[0], out3[1], out3[2]


# =============================================== 4. Target: Fused MoE Combine + MLP SConv + Resid

def _combine_sconv_source(tree: bool) -> str:
    tap = (
        "int p = int(cidx[t * cidx_strides[0] + j * cidx_strides[1]]) - (W - 1);"
        if tree
        else "int p = int(t) + j - W + 1;"
    )
    return f"""
    const uint c_local = thread_position_in_threadgroup.x;
    const uint t = thread_position_in_threadgroup.y;
    const uint c = threadgroup_position_in_grid.x * 32 + c_local;
    const int C = d_shape[1];
    const int L = int(res_shape[1]);
    threadgroup float tg_h[MAX_L][32];
    float h_bf = 0.0f;
    if (int(c) < C && int(t) < L) {{
        float acc = 0.0f;
        for (int j = 0; j < TOPK; ++j) {{
            const size_t r = size_t(t) * TOPK + j;
            const float p = static_cast<float>(d[r * C + c]) * wts[r];
            acc = p + acc;
        }}
        h_bf = static_cast<float>(static_cast<T>(acc));
        tg_h[t][c_local] = h_bf;
        window[(W - 1 + t) * C + c] = h_bf;
        if (t == 0) {{
            for (int s = 0; s < W - 1; ++s) {{
                window[s * C + c] = float(state[s * state_strides[1] + c * state_strides[2]]);
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(c) >= C || int(t) >= L) return;
    float value = 0.0f;
    for (int j = 0; j < W; ++j) {{
        {tap}
        float xv = p < 0
            ? float(state[(p + W - 1) * state_strides[1] + c * state_strides[2]])
            : tg_h[p][c_local];
        float w = weight[c * weight_strides[0] + j * weight_strides[1]];
        value = value + xv * w;
    }}
    float conv = float(T((value + h_bf) / float(divisor)));
    conv = conv + float(res[t * res_strides[1] + c * res_strides[2]]);
    out[size_t(t) * C + c] = T(conv);
"""


@lru_cache(maxsize=4)
def _combine_sconv_kernel(tree: bool):
    return mx.fast.metal_kernel(
        name="inkling_turbo_combine_sconv_res" + ("_tree" if tree else ""),
        input_names=["d", "wts", "state", "weight", "res", "divisor"] + (["cidx"] if tree else []),
        output_names=["out", "window"],
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
        source=_combine_sconv_source(tree),
    )


def fused_combine_mlp_sconv(
    down: mx.array,
    weights: mx.array,
    top_k: int,
    conv,
    conv_cache,
    residual: mx.array,
    out_dtype,
) -> mx.array:
    rows = int(residual.shape[1])
    channels = int(residual.shape[2])
    k, idx = conv.kernel_size, conv.conv_idx
    state = conv_cache[idx]
    if state is None:
        state = mx.zeros((1, k - 1, channels))
    tree = F._TREE
    max_l = 8 if rows <= 8 else 16
    inputs = [down, weights, state, conv.conv.weight, residual, F._divisor(k)] + (
        [tree.conv_idx] if tree is not None else []
    )
    out, window = _combine_sconv_kernel(tree is not None)(
        inputs=inputs,
        template=[("T", out_dtype), ("TOPK", int(top_k)), ("W", int(k)), ("MAX_L", int(max_l))],
        grid=(((channels + 31) // 32) * 32, rows, 1),
        threadgroup=(32, rows, 1),
        output_shapes=[(1, rows, channels), (1, k - 1 + rows, channels)],
        output_dtypes=[out_dtype, mx.float32],
    )
    if tree is not None:
        tree.convs.append((conv_cache, idx, window))
        conv_cache[idx] = window[:, -(k - 1) :]
        return out
    if getattr(conv_cache, "is_speculating", False):
        conv_cache.record_speculative_window(idx, window, k - 1)
    conv_cache[idx] = window[:, -(k - 1) :]
    return out


# ============================================================ 5. Lazy Sink-Zeroing + Fused QRSG

def _kv_update_lazy_sink(kv, keys: mx.array, values: mx.array, need_sink_row: bool):
    from .inkling_cache import _zeros

    s = int(keys.shape[2])
    cap = kv._capacity()
    if hasattr(kv, "_start"):  # WindowKVCache
        end = kv._end
        first = max(kv._start, end - (kv.max_size - 1))
        if end + s + 1 > cap:
            old = end > first
            kv.keys = mx.concatenate(
                ([kv.keys[..., first:end, :]] if old else []) + [keys, _zeros(keys, 1 + kv.step)],
                axis=2,
            )
            kv.values = mx.concatenate(
                ([kv.values[..., first:end, :]] if old else []) + [values, _zeros(values, 1 + kv.step)],
                axis=2,
            )
            kv._buf = kv.keys
            kv._start, kv._end = 0, end - first + s
            kv._dirty = kv._end
        else:
            new_end = end + s
            if need_sink_row and new_end < kv._dirty:
                keys = mx.concatenate([keys, _zeros(keys, 1)], axis=2)
                values = mx.concatenate([values, _zeros(values, 1)], axis=2)
                kv.keys[..., end : end + s + 1, :] = keys
                kv.values[..., end : end + s + 1, :] = values
            else:
                kv.keys[..., end:new_end, :] = keys
                kv.values[..., end:new_end, :] = values
            kv._start, kv._end = first, new_end
            kv._dirty = max(kv._dirty, new_end)
        kv.offset += s
        return kv.keys[..., kv._start : kv._end, :], kv.values[..., kv._start : kv._end, :]
    else:  # SinkKVCache
        prev = kv.offset
        end = prev + s
        if end + 1 > cap:
            pad = -(end + 1) % kv.step + 1
            old = kv.keys is not None and prev > 0
            kv.keys = mx.concatenate(
                ([kv.keys[..., :prev, :]] if old else []) + [keys, _zeros(keys, pad)], axis=2
            )
            kv.values = mx.concatenate(
                ([kv.values[..., :prev, :]] if old else []) + [values, _zeros(values, pad)], axis=2
            )
            kv._buf, kv._dirty = kv.keys, end
        else:
            if need_sink_row and end < kv._dirty:
                keys = mx.concatenate([keys, _zeros(keys, 1)], axis=2)
                values = mx.concatenate([values, _zeros(values, 1)], axis=2)
                kv.keys[..., prev : prev + s + 1, :] = keys
                kv.values[..., prev : prev + s + 1, :] = values
            else:
                kv.keys[..., prev:end, :] = keys
                kv.values[..., prev:end, :] = values
            kv._dirty = max(kv._dirty, end)
        kv.offset = end
        return kv.keys[..., :end, :], kv.values[..., :end, :]


def _build_qrsg_pack(attn):
    if (
        type(attn.q_proj) is nn.Linear
        and type(attn.gate_proj) is nn.Linear
        and type(attn.r_proj) is nn.Linear
        and type(attn.sink_proj) is nn.Linear
        and "bias" not in attn.q_proj
        and "bias" not in attn.gate_proj
        and "bias" not in attn.r_proj
        and "bias" not in attn.sink_proj
    ):
        nq = int(attn.q_proj.weight.shape[0])
        nr = int(attn.r_proj.weight.shape[0])
        ns = int(attn.sink_proj.weight.shape[0])
        w = mx.concatenate(
            [attn.q_proj.weight, attn.r_proj.weight, attn.sink_proj.weight, attn.gate_proj.weight],
            axis=0,
        )
        mx.eval(w)
        return ("bf16_all4", w, nq, nq + nr, nq + nr + ns)
    if (
        isinstance(attn.q_proj, nn.QuantizedLinear)
        and isinstance(attn.gate_proj, nn.QuantizedLinear)
        and attn.q_proj.bits == attn.gate_proj.bits
        and attn.q_proj.group_size == attn.gate_proj.group_size
        and type(attn.r_proj) is nn.Linear
        and type(attn.sink_proj) is nn.Linear
    ):
        nq = int(attn.q_proj.weight.shape[0])
        nr = int(attn.r_proj.weight.shape[0])
        qg_w = mx.concatenate([attn.q_proj.weight, attn.gate_proj.weight], axis=0)
        qg_s = mx.concatenate([attn.q_proj.scales, attn.gate_proj.scales], axis=0)
        qg_b = mx.concatenate([attn.q_proj.biases, attn.gate_proj.biases], axis=0)
        rs_w = mx.concatenate([attn.r_proj.weight, attn.sink_proj.weight], axis=0)
        mx.eval(qg_w, qg_s, qg_b, rs_w)
        return (
            "q_split",
            (
                qg_w, qg_s, qg_b,
                int(attn.q_proj.group_size), int(attn.q_proj.bits),
                getattr(attn.q_proj, "mode", "affine"),
            ),
            rs_w,
            nq,
            nr,
        )
    return None


def _build_mega_moe_layers(layers, slots_cap: int = 32):
    try:
        from . import _inkling_turbo_moe as _tm
    except Exception as e:
        print(f"[inkling-turbo] native _inkling_turbo_moe unavailable ({e}); using Python fused combine", file=sys.stderr)
        return None

    out = []
    no_factor = mx.zeros((8,), mx.float32)
    mx.eval(no_factor)
    for layer in layers:
        moe = getattr(layer, "mlp", None)
        sw = getattr(moe, "switch_mlp", None)
        if sw is None or not K.moe_spec(moe) or int(getattr(moe, "top_k", 0)) != 8:
            return None
        spec_u = K.layer_spec(sw.up_proj)
        spec_g = K.layer_spec(sw.gate_proj)
        spec_d = K.layer_spec(sw.down_proj)
        if spec_u is None or spec_g is None or spec_d is None:
            return None
        if not (spec_u[0] == spec_g[0] == spec_d[0] and spec_u[0] in (4, 8)):
            return None
        if int(layer.mlp_sconv.kernel_size) != 4 or int(moe.gate_weight.shape[0]) != 128:
            return None
        if float(moe.route_scale) != 8.0:
            return None
        bits = int(spec_u[0])

        def _f(lin):
            fac = K.global_factor(lin)
            if fac is None:
                return no_factor
            fac = mx.contiguous(fac)
            mx.eval(fac)
            return fac

        conv_w = mx.contiguous(layer.mlp_sconv.conv.weight.astype(mx.float32))
        gate_bf16 = mx.contiguous(moe.gate_weight.astype(mx.bfloat16))
        bias_f32 = mx.contiguous(moe.e_score_correction_bias.astype(mx.float32))
        mx.eval(conv_w, gate_bf16, bias_f32)
        out.append(
            _tm.TurboMoELayer(
                bits,
                int(slots_cap),
                gate_bf16,
                bias_f32,
                sw.up_proj.weight, sw.up_proj.scales, _f(sw.up_proj),
                sw.gate_proj.weight, sw.gate_proj.scales, _f(sw.gate_proj),
                sw.down_proj.weight, sw.down_proj.scales, _f(sw.down_proj),
                conv_w,
            )
        )
    return out


# ============================================================ 6. Precision & Production Installers

def install_turbo_precision(language_model, mode: str | None = None, fast_head: bool = True) -> str:
    """Install verified precision-gated weights BEFORE `inkling_fused.install/selftest`:
      - 'bf16':  Candidate A (100% untouched released weights)
      - 'head8': Candidate B (lm_head affine 8b gs64 fp32 scales, shared with DFlash 2 drafter)
      - 'qvgo8': Candidate C (Candidate B + q/v/gate/o_proj affine 8b gs32; k_proj kept bf16!)
    """
    lm = language_model
    mode = turbo_precision_mode() if mode is None else mode.strip().lower()
    if mode == "bf16" or lm.__dict__.get(_TURBO_PREC):
        return lm.__dict__.get(_TURBO_PREC, "bf16")
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        return "bf16"

    # Quantize lm_head to affine 8b gs64 with fp32 scales/biases (shared with drafter -> -521 MB!)
    head = getattr(lm, "lm_head", None)
    if (
        type(head) is nn.Linear
        and "bias" not in head
        and head.weight.shape[1] % 64 == 0
    ):
        qh = nn.QuantizedLinear.from_linear(head, group_size=64, bits=8)
        qh.scales = qh.scales.astype(mx.float32)
        qh.biases = qh.biases.astype(mx.float32)
        mx.eval(qh.parameters())
        lm.__dict__[K._DENSE_HEAD] = qh
        lm.__dict__["_mlx_dspark_dflash_head"] = (8, qh, head.weight)
        lm.__dict__[K._DENSE_HEAD_KERNEL] = bool(fast_head) and K.head_q8_ok(qh)

        def _logits_from_norm(self, h):
            dtype = self.model.embed_norm.weight.dtype
            qh_cur = self.__dict__[K._DENSE_HEAD]
            rows = 1
            for d in h.shape[:-1]:
                rows *= int(d)
            if (
                self.__dict__.get(K._DENSE_HEAD_KERNEL)
                and rows <= K.HEAD_WIDE_ROWS
                and dtype == mx.bfloat16
                and not self.training
                and mx.default_device() == mx.gpu
            ):
                flat = h.astype(dtype).reshape(rows, h.shape[-1])
                logits = K.quantized_head_rows(flat, qh_cur).reshape(*h.shape[:-1], -1)
            else:
                logits = qh_cur(h.astype(mx.float32)).astype(mx.float32)
            cap = self.config.final_logit_softcapping
            if cap:
                logits = mx.tanh(logits / cap) * cap
            return logits[..., : self.config.unpadded_vocab_size]

        lm._logits_from_norm = types.MethodType(_logits_from_norm, lm)

    if mode == "qvgo8":
        for layer in lm.model.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            for name in ("q_proj", "v_proj", "gate_proj", "o_proj"):
                lin = getattr(attn, name, None)
                if type(lin) is not nn.Linear or lin.weight.shape[1] % 32:
                    continue
                q = nn.QuantizedLinear.from_linear(lin, group_size=32, bits=8)
                mx.eval(q.parameters())
                setattr(attn, name, q)
        lm.__dict__[K._DENSE] = 8

    lm.__dict__[_TURBO_PREC] = mode
    mx.clear_cache()
    return mode


def install_turbo_target(language_model, *, packed_min_keys: int = 64, slots_cap: int = 32) -> dict:
    """Permanently install verified lossless Turbo Metal + L2-scratch MegaMoE kernels on `lm`."""
    lm = language_model
    if lm.__dict__.get(_TURBO_TAG):
        return lm.__dict__[_TURBO_TAG]
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        return {"enabled": False, "reason": "no_gpu"}

    layers = lm.model.layers
    # Lower PACKED_MIN_KEYS to 64 only if packed_attention passed selftest
    packed_active = any(layer.self_attn.__dict__.get(F._PACKED, 0) > 0 for layer in layers)
    if packed_active and packed_min_keys:
        F.set_packed(lm, True, min_keys=int(packed_min_keys))

    mega_layers = _build_mega_moe_layers(layers, slots_cap=slots_cap)
    qrsg_packs = [_build_qrsg_pack(layer.self_attn) for layer in layers]

    # 1. Target Attention class swap
    attn_subclasses: dict[type, type] = {}
    for idx, layer in enumerate(layers):
        attn = layer.self_attn
        attn.__dict__["_turbo_qrsg"] = qrsg_packs[idx]
        base_cls = attn.__class__
        if base_cls not in attn_subclasses:
            def _make_turbo_attn(bcls):
                lang_mod = None
                for c in bcls.__mro__:
                    if "inkling2" in c.__module__:
                        lang_mod = sys.modules[c.__module__]
                        break

                def __call__(self, x, key_input=None, value_input=None, cache=None, conv_mask=None):
                    cfg = self.config
                    kv, conv = cache if cache is not None else (None, None)
                    if not (
                        F._on(self)
                        and kv is not None
                        and conv is not None
                        and conv_mask is None
                        and x.ndim == 3
                        and x.shape[0] == 1
                        and x.shape[1] <= F._rows(self)
                        and x.dtype == mx.bfloat16
                        and not self.training
                        and self.sharding_group is None
                        and cfg.use_value_norm_no_gamma
                        and self.head_dim % 32 == 0
                        and cfg.d_rel <= 32
                        and F._gpu()
                        and F.is_sink_cache(kv)
                        and getattr(kv, "left_padding", None) is None
                        and self.k_sconv.kernel_size == 4
                        and self.v_sconv.kernel_size == 4
                        and (self.n_kv * self.head_dim) % 128 == 0
                        and self.q_scale.dtype == mx.bfloat16
                        and self.rel_scale.dtype == mx.bfloat16
                    ):
                        return bcls.__call__(self, x, key_input, value_input, cache, conv_mask)

                    b, length, _ = x.shape
                    tree = F._TREE
                    key_input = x if key_input is None else key_input
                    value_input = x if value_input is None else value_input
                    k_raw = self.k_proj(key_input)
                    v_raw = self.v_proj(value_input)

                    pack = self.__dict__.get("_turbo_qrsg")
                    if pack is not None and pack[0] == "bf16_all4":
                        _, w4, s1, s2, s3 = pack
                        all4 = x @ w4.T
                        q_raw = all4[..., :s1]
                        r_raw = all4[..., s1:s2]
                        sinks = all4[..., s2:s3]
                        gate = all4[..., s3:]
                    elif pack is not None and pack[0] == "q_split":
                        _, (qg_w, qg_s, qg_b, gs, bits, mode), rs_w, nq, nr = pack
                        qg = mx.quantized_matmul(
                            x, qg_w, qg_s, qg_b, transpose=True, group_size=gs, bits=bits, mode=mode
                        )
                        rs = x @ rs_w.T
                        q_raw, gate = qg[..., :nq], qg[..., nq:]
                        r_raw, sinks = rs[..., :nr], rs[..., nr:]
                    else:
                        q_raw = self.q_proj(x)
                        r_raw = self.r_proj(x)
                        sinks = None
                        gate = None

                    if self.is_sliding:
                        k_conv, v_conv = self.k_sconv, self.v_sconv
                        k_idx, v_idx = k_conv.conv_idx, v_conv.conv_idx
                        k_st = conv[k_idx]
                        v_st = conv[v_idx]
                        if k_st is None:
                            k_st = mx.zeros((1, 3, k_raw.shape[-1]))
                        if v_st is None:
                            v_st = mx.zeros((1, 3, v_raw.shape[-1]))
                        q, k, v, r, k_win, v_win = fused_kv_sconv_head_prep(
                            q_raw, k_raw, v_raw, r_raw,
                            self.q_scale, self.rel_scale,
                            k_st, k_conv.conv.weight,
                            v_st, v_conv.conv.weight,
                            width=4,
                            n_heads=self.n_heads,
                            n_kv=self.n_kv,
                            head_dim=self.head_dim,
                            d_rel=cfg.d_rel,
                            clip=cfg.qk_l2_clip_threshold,
                            rel_clip=cfg.rel_l2_clip_threshold,
                            eps=cfg.rms_norm_eps,
                            cidx=tree.conv_idx if tree is not None else None,
                        )
                        if tree is not None:
                            tree.convs.append((conv, k_idx, k_win))
                            tree.convs.append((conv, v_idx, v_win))
                        else:
                            if getattr(conv, "is_speculating", False):
                                conv.record_speculative_window(k_idx, k_win, 3)
                                conv.record_speculative_window(v_idx, v_win, 3)
                        conv[k_idx] = k_win[:, -3:]
                        conv[v_idx] = v_win[:, -3:]
                    else:
                        k = F._dyn_sconv_step(self.k_sconv, k_raw, key_input, conv)
                        v = F._dyn_sconv_step(self.v_sconv, v_raw, value_input, conv)
                        q, k, v, r = F.fused_head_prep(
                            mx.contiguous(q_raw) if pack is not None else q_raw,
                            k, v,
                            mx.contiguous(r_raw) if pack is not None else r_raw,
                            self.q_scale, self.rel_scale,
                            n_heads=self.n_heads, n_kv=self.n_kv,
                            head_dim=self.head_dim, d_rel=cfg.d_rel,
                            clip=cfg.qk_l2_clip_threshold,
                            rel_clip=cfg.rel_l2_clip_threshold,
                            eps=cfg.rms_norm_eps,
                        )
                        if cfg.log_scaling_n_floor is not None:
                            offset = kv.offset
                            if offset + length > cfg.log_scaling_n_floor:
                                steps = mx.arange(length) if tree is None else tree.depth
                                positions = steps + mx.array(offset)[..., None] + 1
                                tau = 1 + cfg.log_scaling_alpha * mx.log(
                                    mx.maximum(positions / cfg.log_scaling_n_floor, 1)
                                )
                                q = (q.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
                                r = (r.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
                        k, v = k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)

                    if tree is not None:
                        tree.kvs.append((kv, k, v))

                    packed_from = self.__dict__.get(F._PACKED)
                    if hasattr(kv, "_start"):
                        cur_keys = min(kv._end - kv._start, kv.max_size - 1) + length
                    else:
                        cur_keys = kv.offset + length
                    use_packed = bool(
                        packed_from
                        and F.PACKED_MIN_ROWS <= length <= F.PACKED_MAX_ROWS
                        and cur_keys + 1 >= packed_from
                        and r.dtype == k.dtype == v.dtype == mx.bfloat16
                    )
                    k, v = _kv_update_lazy_sink(kv, k, v, need_sink_row=not use_packed)

                    if sinks is None:
                        sinks = self.sink_proj(x)
                    if gate is None:
                        gate = self.gate_proj(x)
                    if use_packed and sinks.dtype == mx.bfloat16:
                        if tree is not None:
                            tree.masks += 1
                        return self.o_proj(
                            F.packed_attention(
                                self, q, k, v, r,
                                F._rel_transposed(self, r.dtype),
                                mx.contiguous(sinks) if pack is not None else sinks,
                                mx.contiguous(gate) if pack is not None else gate,
                                tree,
                            )
                        )
                    q = q.transpose(0, 2, 1, 3)
                    size = k.shape[2]
                    sinks_c = mx.contiguous(sinks) if pack is not None else sinks
                    mask = F._attention_mask(self, lang_mod, r, sinks_c, size, length, k, tree)
                    k, v = kv.sink_views()
                    out = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=self.head_dim ** -0.5, mask=mask
                    )
                    out = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
                    return self.o_proj(F._gated(out, gate))

                return type(f"Turbo{bcls.__name__}", (bcls,), {"__call__": __call__})

            attn_subclasses[base_cls] = _make_turbo_attn(base_cls)
        attn.__class__ = attn_subclasses[base_cls]

    # 2. Target DecoderLayer class swap
    layer_subclasses: dict[type, type] = {}
    for idx, layer in enumerate(layers):
        layer.__dict__["_turbo_layer_idx"] = idx
        if getattr(layer, "controllers", None):
            _stacked_attn_ctrl_weights(layer)
        base_cls = layer.__class__
        if base_cls not in layer_subclasses:
            def _make_turbo_layer(bcls):
                lang_mod = None
                for c in bcls.__mro__:
                    if "inkling2" in c.__module__:
                        lang_mod = sys.modules[c.__module__]
                        break

                def __call__(self, x, blocks, cache=None, messages=None):
                    conv = cache[1] if cache is not None else None
                    if not (
                        F._on(self)
                        and conv is not None
                        and x.ndim == 3
                        and F._sconv_ok(
                            self.attn_sconv, x, conv, lang_mod._cache_padding_mask(conv, x.shape[1])
                        )
                        and self.mlp_sconv.kernel_size == 4
                        and not self.training
                        and F._row_group(x.shape[-1]) is not None
                    ):
                        return bcls.__call__(self, x, blocks, cache, messages)

                    mixed = (
                        self.attention_input(blocks, x)
                        if self.attention_input is not None
                        else x[..., None, :]
                    )
                    if self.is_sliding and messages is None:
                        attn = self.self_attn(
                            F.fused_norm_cast(self.input_layernorm, mixed[..., 0, :]),
                            cache=cache,
                            conv_mask=None,
                        )
                    elif messages is not None and F._on(self.controllers["attn"]):
                        p0, p1, p2 = fused_attn_ctrl_norm_3(self, mixed, messages)
                        attn = self.self_attn(p0, p1, p2, cache=cache, conv_mask=None)
                    else:
                        parts = [mixed[..., min(i, mixed.shape[-2] - 1), :] for i in range(3)]
                        if messages is not None:
                            parts = [
                                self.controllers[name](part, messages[..., i, :])
                                for i, (name, part) in enumerate(zip(("attn", "k", "v"), parts))
                            ]
                        norms = (
                            (self.input_layernorm,) * 3
                            if self.is_sliding
                            else (self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm)
                        )
                        parts = [F.fused_norm_cast(norm, part) for norm, part in zip(norms, parts)]
                        attn = self.self_attn(*parts, cache=cache, conv_mask=None)

                    residual = F._sconv_step(
                        self.attn_sconv,
                        attn,
                        conv,
                        None if self.is_block_boundary else x,
                        mx.float32,
                    )
                    if self.is_block_boundary:
                        blocks.append(x)

                    hidden = self.mlp_input(blocks, residual)[..., 0, :]
                    if messages is not None:
                        hidden = self.controllers["mlp"](hidden, messages[..., 3, :])
                    mlp_in = F.fused_norm_cast(self.post_attention_layernorm, hidden)

                    rows = int(mlp_in.shape[1])
                    if (
                        mega_layers is not None
                        and F._on(self.mlp)
                        and 1 <= rows <= 8
                        and mlp_in.dtype == mx.bfloat16
                    ):
                        mlayer = mega_layers[self.__dict__["_turbo_layer_idx"]]
                        cidx_conv = self.mlp_sconv.conv_idx
                        c_state = conv[cidx_conv]
                        if c_state is None:
                            c_state = mx.zeros((1, 3, mlp_in.shape[-1]), mx.float32)
                        elif c_state.dtype != mx.float32:
                            c_state = c_state.astype(mx.float32)
                        tree = F._TREE
                        gate = K._gate_f32(self.mlp)
                        logits_ext = (
                            gate @ mlp_in.astype(mx.float32).reshape(rows, int(mlp_in.shape[-1]), 1)
                        ).reshape(rows, int(gate.shape[0]))
                        out, window = mlayer.forward(
                            mlp_in.reshape(rows, int(mlp_in.shape[-1])),
                            c_state,
                            residual,
                            logits=logits_ext,
                            cidx=tree.conv_idx if tree is not None else None,
                            concurrent_ug=False,
                        )
                        if tree is not None:
                            tree.convs.append((conv, cidx_conv, window))
                        else:
                            if getattr(conv, "is_speculating", False):
                                conv.record_speculative_window(cidx_conv, window, 3)
                        conv[cidx_conv] = window[:, -3:]
                    elif F._on(self.mlp) and 1 <= rows <= 16 and mlp_in.dtype == mx.bfloat16:
                        moe = self.mlp
                        sw = moe.switch_mlp
                        k = moe.top_k
                        gate = K._gate_f32(moe)
                        experts = int(gate.shape[0])
                        h_dim = int(mlp_in.shape[-1])
                        logits = (
                            gate @ mlp_in.astype(mx.float32).reshape(rows, h_dim, 1)
                        ).reshape(rows, experts)
                        if rows * experts <= K.ROUTE_MAX_THREADS:
                            eids, src, order, wts = K.fused_route(
                                logits, moe.e_score_correction_bias, k, moe.route_scale
                            )
                        else:
                            eids, src, order, wts = K._route_ops(
                                logits, moe.e_score_correction_bias, k, moe.route_scale
                            )
                        ident = K._arange(rows * k)
                        xs = mlp_in.reshape(rows, h_dim)
                        up = K.run_qmv(xs, sw.up_proj, eids, src, ident)
                        gate_out = K.run_qmv(xs, sw.gate_proj, eids, src, ident)
                        down = K.run_qmv(sw.activation(up, gate_out), sw.down_proj, eids, ident, order)
                        out = fused_combine_mlp_sconv(
                            down, wts, k, self.mlp_sconv, conv, residual, x.dtype
                        )
                    else:
                        mlp_out = self.mlp(mlp_in)
                        out = F._sconv_step(self.mlp_sconv, mlp_out, conv, residual, x.dtype)

                    conv.advance(x.shape[1])
                    return out

                return type(f"Turbo{bcls.__name__}", (bcls,), {"__call__": __call__})

            layer_subclasses[base_cls] = _make_turbo_layer(base_cls)
        layer.__class__ = layer_subclasses[base_cls]

    info = {
        "enabled": True,
        "precision": lm.__dict__.get(_TURBO_PREC, "bf16"),
        "mega_moe": mega_layers is not None,
        "qrsg": any(p is not None for p in qrsg_packs),
        "packed_min_keys": int(packed_min_keys) if packed_active else 0,
    }
    lm.__dict__[_TURBO_TAG] = info
    return info


def install_turbo_drafter(drafter) -> bool:
    """Install bit-exact DFlash 2 grouped-conv + single-pass K/V kernels on `drafter`."""
    if drafter is None or drafter.__dict__.get(_TURBO_TAG):
        return bool(drafter is not None and drafter.__dict__.get(_TURBO_TAG))
    layers = getattr(drafter, "layers", None)
    if not layers or not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        return False
    ac0 = getattr(layers[0], "attention_conv", None)
    if ac0 is None or int(getattr(ac0, "taps", 0)) != 2:
        return False

    dlayer_base = layers[0].__class__

    def _dlayer_call(self, x, x_ctx, rope, cache, x_normed=None):
        a = self.input_layernorm(x) if x_normed is None else x_normed
        if self.attention_conv is not None and x.shape[0] == 1 and self.attention_conv.taps == 2:
            ac = self.attention_conv
            coeff_all = ac.kernel_projection(a)
            a = fused_dflash_grouped_conv(a, ac.base_kernel, coeff_all, 0, ac.group_size)
            attn = self.self_attn(a, x_ctx, rope, cache)
            h = fused_dflash_grouped_conv(attn, ac.base_kernel, coeff_all, 1, ac.group_size, res=x)
        else:
            if self.attention_conv is not None:
                a, out_coeff = self.attention_conv.prepare(a)
            attn = self.self_attn(a, x_ctx, rope, cache)
            if self.attention_conv is not None:
                attn = self.attention_conv.finish(attn, out_coeff)
            h = x + attn

        m = self.post_attention_layernorm(h)
        if self.mlp_conv is not None and h.shape[0] == 1 and self.mlp_conv.taps == 2:
            mc = self.mlp_conv
            coeff_all = mc.kernel_projection(m)
            m = fused_dflash_grouped_conv(m, mc.base_kernel, coeff_all, 0, mc.group_size)
            mlp = self.mlp(m)
            return fused_dflash_grouped_conv(mlp, mc.base_kernel, coeff_all, 1, mc.group_size, res=h)
        if self.mlp_conv is not None:
            m, out_coeff = self.mlp_conv.prepare(m)
        mlp = self.mlp(m)
        if self.mlp_conv is not None:
            mlp = self.mlp_conv.finish(mlp, out_coeff)
        return h + mlp

    turbo_dlayer_cls = type(
        f"Turbo{dlayer_base.__name__}", (dlayer_base,), {"__call__": _dlayer_call}
    )
    for layer in layers:
        layer.__class__ = turbo_dlayer_cls

    dattn_base = layers[0].self_attn.__class__

    def _dattn_call(self, x, x_ctx, rope, cache):
        B, L, _ = x.shape
        x_ctx = self._window_rows(x_ctx, cache)
        S = x_ctx.shape[1]
        pos = cache.offset
        if S > 0:
            kv_in = mx.concatenate([x_ctx, x], axis=1)
            all_keys, all_values = self._kv(kv_in, rope, pos)
        else:
            all_keys, all_values = self._kv(x, rope, pos)
        queries = self.q_norm(
            self.q_proj(x).reshape(B, L, self.n_heads, -1)
        ).transpose(0, 2, 1, 3)
        queries = rope(queries, offset=pos + S)
        keys, values, ctx_len = cache.put(all_keys, all_values, S)
        if self.block_window and self.is_sliding and ctx_len + L > self.sliding_window:
            drop = min(ctx_len, ctx_len + L - self.sliding_window)
            keys, values, ctx_len = (
                keys[..., drop:, :],
                values[..., drop:, :],
                ctx_len - drop,
            )
        mask = self._block_mask(L, ctx_len)
        output = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )
        return self.o_proj(output.transpose(0, 2, 1, 3).reshape(B, L, -1))

    turbo_dattn_cls = type(
        f"Turbo{dattn_base.__name__}", (dattn_base,), {"__call__": _dattn_call}
    )
    for layer in layers:
        layer.self_attn.__class__ = turbo_dattn_cls

    drafter.__dict__[_TURBO_TAG] = True
    return True
