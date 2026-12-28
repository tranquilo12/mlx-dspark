"""Coalesced 8-bit Metal kernels for Qwen4 GatedResidual hyper-connections."""

from __future__ import annotations

import math
import struct

import mlx.core as mx
import mlx.nn as nn


def _f32_bits(val: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(val)))[0]


_HC_NORM_SRC = r"""
  const int row = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int lane = int(thread_index_in_simdgroup);
  const int sg = int(simdgroup_index_in_threadgroup);
  const int c = row % HC;
  const int j0 = tid * 8;
  const device TO* hp = HYPER + size_t(row) * D + j0;
  const device TO* wp = W + size_t(c) * D + j0;
  device TO* nout = OUT + size_t(row) * D + j0;

  float ss = 0.0f;
  float vals[8];
  #pragma clang loop unroll(full)
  for (int e = 0; e < 8; ++e) {
    const float v = float(hp[e]);
    vals[e] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  threadgroup float sg_ss[8];
  if (lane == 0) {
    sg_ss[sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float inv_rms;
  if (tid == 0) {
    float total = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      total += sg_ss[i];
    }
    inv_rms = rsqrt(total / float(D) + as_type<float>(int(EPS_BITS)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = inv_rms;
  #pragma clang loop unroll(full)
  for (int e = 0; e < 8; ++e) {
    nout[e] = TO(float(TO(vals[e] * scale)) * float(wp[e]));
  }
"""

_HC_INJ_NORM_SRC = r"""
  const int row = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int lane = int(thread_index_in_simdgroup);
  const int sg = int(simdgroup_index_in_threadgroup);
  const int r = row / HC;
  const int c = row % HC;
  const int j0 = tid * 8;
  const device TO* hp = HYPER + size_t(row) * D + j0;
  const device TO* xp = X + size_t(r) * D + j0;
  const device TO* wp = W + size_t(c) * D + j0;
  device TO* hout = H_OUT + size_t(row) * D + j0;
  device TO* nout = N_OUT + size_t(row) * D + j0;
  const float inj = float(INJ[row]);

  float ss = 0.0f;
  float vals[8];
  #pragma clang loop unroll(full)
  for (int e = 0; e < 8; ++e) {
    const TO prod = TO(float(xp[e]) * inj);
    const TO h_new = TO(float(hp[e]) + float(prod));
    hout[e] = h_new;
    const float v = float(h_new);
    vals[e] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  threadgroup float sg_ss[8];
  if (lane == 0) {
    sg_ss[sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float inv_rms;
  if (tid == 0) {
    float total = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      total += sg_ss[i];
    }
    inv_rms = rsqrt(total / float(D) + as_type<float>(int(EPS_BITS)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = inv_rms;
  #pragma clang loop unroll(full)
  for (int e = 0; e < 8; ++e) {
    nout[e] = TO(float(TO(vals[e] * scale)) * float(wp[e]));
  }
"""

_HC8_HEADER = r"""
template <typename T>
inline T mlx_sigmoid_bf(T x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return T(x < 0 ? y : 1 - y);
}

template <typename T>
inline T mlx_silu_bf(T x) {
  return T(float(x) * float(mlx_sigmoid_bf(x)));
}
"""

# Coalesced single-pass 8-bit down projection: 1 SG per output row (4 rows/TG -> 65 TGs),
# sequential k=0..K matching MLX qmv_fast accumulation order with zero TG barriers.
_HC_DOWN_SRC = r"""
  const int out_row = int(threadgroup_position_in_grid.y) * 4 + int(simdgroup_index_in_threadgroup);
  if (out_row >= N) {
    return;
  }
  const int lane = int(thread_index_in_simdgroup);
  constexpr int KW8 = K / 8;
  constexpr int KG = K / 64;
  const device uint2* w_row = (const device uint2*)Wq + size_t(out_row) * KW8;
  const device T* s_row = SC + size_t(out_row) * KG;
  const device T* b_row = BI + size_t(out_row) * KG;

  float acc[R];
  #pragma clang loop unroll(full)
  for (int v = 0; v < R; ++v) {
    acc[v] = 0.0f;
  }

  for (int k0 = 0; k0 < K; k0 += 256) {
    const int k = k0 + lane * 8;
    const uint2 wp = w_row[k >> 3];
    const int g = k >> 6;
    const float sc = float(s_row[g]);
    const float bi = float(b_row[g]);
    const uint w0 = wp.x;
    const uint w1 = wp.y;
    const float f0 = float(w0 & 0xffu);
    const float f1 = float((w0 >> 8) & 0xffu);
    const float f2 = float((w0 >> 16) & 0xffu);
    const float f3 = float((w0 >> 24) & 0xffu);
    const float f4 = float(w1 & 0xffu);
    const float f5 = float((w1 >> 8) & 0xffu);
    const float f6 = float((w1 >> 16) & 0xffu);
    const float f7 = float((w1 >> 24) & 0xffu);
    #pragma clang loop unroll(full)
    for (int v = 0; v < R; ++v) {
      const device T* xp = X + size_t(v) * K + k;
      const float x0 = float(xp[0]);
      const float x1 = float(xp[1]);
      const float x2 = float(xp[2]);
      const float x3 = float(xp[3]);
      const float x4 = float(xp[4]);
      const float x5 = float(xp[5]);
      const float x6 = float(xp[6]);
      const float x7 = float(xp[7]);
      const float sx = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
      const float dot = x0 * f0 + x1 * f1 + x2 * f2 + x3 * f3
                      + x4 * f4 + x5 * f5 + x6 * f6 + x7 * f7;
      acc[v] += sc * dot + sx * bi;
    }
  }

  #pragma clang loop unroll(full)
  for (int v = 0; v < R; ++v) {
    const float tot = simd_sum(acc[v]);
    if (lane == 0) {
      const T scaled = T(float(T(tot)) * (1.0f / float(HC)));
      if (out_row < LOW) {
        WLOW[size_t(v) * LOW + out_row] = mlx_silu_bf(scaled);
      } else if (USE_COMBINE) {
        INJ[size_t(v) * HC + (out_row - LOW)] = T(2.0f * float(mlx_sigmoid_bf(scaled)));
      }
    }
  }
"""

# Coalesced single-pass 8-bit up projection + sigmoid + stream mean:
# 1 col j per SG (4 SGs/TG -> 512 TGs = 2048 SGs), WLOW cached in TG SRAM,
# parallel lane < R epilogue (no lane==0 serial loop).
_HC_UP_MIX_SRC = r"""
  const int tid = int(thread_index_in_threadgroup);
  const int sg = int(simdgroup_index_in_threadgroup);
  const int lane = int(thread_index_in_simdgroup);
  const int j = int(threadgroup_position_in_grid.y) * 4 + sg;
  threadgroup T wlow_s[R][256];
  for (int i = tid; i < R * 256; i += 128) {
    wlow_s[i >> 8][i & 255] = WLOW[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  T mix_acc = T(0);
  const int k = lane * 8;
  const int g = lane >> 3;
  #pragma clang loop unroll(full)
  for (int c = 0; c < HC; ++c) {
    const int row_idx = c * D + j;
    const uint2 wp = ((const device uint2*)Wq)[size_t(row_idx) * 32 + lane];
    const float sc = float(SC[size_t(row_idx) * 4 + g]);
    const float bi = float(BI[size_t(row_idx) * 4 + g]);
    const uint w0 = wp.x;
    const uint w1 = wp.y;
    const float f0 = float(w0 & 0xffu);
    const float f1 = float((w0 >> 8) & 0xffu);
    const float f2 = float((w0 >> 16) & 0xffu);
    const float f3 = float((w0 >> 24) & 0xffu);
    const float f4 = float(w1 & 0xffu);
    const float f5 = float((w1 >> 8) & 0xffu);
    const float f6 = float((w1 >> 16) & 0xffu);
    const float f7 = float((w1 >> 24) & 0xffu);
    float my_acc = 0.0f;
    #pragma clang loop unroll(full)
    for (int v = 0; v < R; ++v) {
      const float x0 = float(wlow_s[v][k + 0]);
      const float x1 = float(wlow_s[v][k + 1]);
      const float x2 = float(wlow_s[v][k + 2]);
      const float x3 = float(wlow_s[v][k + 3]);
      const float x4 = float(wlow_s[v][k + 4]);
      const float x5 = float(wlow_s[v][k + 5]);
      const float x6 = float(wlow_s[v][k + 6]);
      const float x7 = float(wlow_s[v][k + 7]);
      const float sx = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
      const float dot = x0 * f0 + x1 * f1 + x2 * f2 + x3 * f3
                      + x4 * f4 + x5 * f5 + x6 * f6 + x7 * f7;
      const float acc = simd_sum(sc * dot + sx * bi);
      if (lane == v) {
        my_acc = acc;
      }
    }
    if (lane < R) {
      const T w_up = mlx_sigmoid_bf(T(my_acc));
      const T prod = T(float(w_up) * float(NORM[size_t(lane) * (HC * D) + row_idx]));
      mix_acc = T(float(mix_acc) + float(prod));
    }
  }
  if (lane < R) {
    MIX[size_t(lane) * D + j] = T(float(mix_acc) * (1.0f / float(HC)));
  }
"""

_K_NORM = None
_K_INJ_NORM = None
_K_DOWN = None
_K_UP = None


def _norm_kernel():
    global _K_NORM
    if _K_NORM is None:
        _K_NORM = mx.fast.metal_kernel(
            name="qwen4_hc_norm_v2",
            input_names=["HYPER", "W"],
            output_names=["OUT"],
            source=_HC_NORM_SRC,
        )
    return _K_NORM


def _inj_norm_kernel():
    global _K_INJ_NORM
    if _K_INJ_NORM is None:
        _K_INJ_NORM = mx.fast.metal_kernel(
            name="qwen4_hc_inject_and_norm",
            input_names=["HYPER", "X", "INJ", "W"],
            output_names=["H_OUT", "N_OUT"],
            source=_HC_INJ_NORM_SRC,
        )
    return _K_INJ_NORM


def _down_kernel():
    global _K_DOWN
    if _K_DOWN is None:
        _K_DOWN = mx.fast.metal_kernel(
            name="qwen4_hc_down_v2",
            input_names=["X", "Wq", "SC", "BI"],
            output_names=["WLOW", "INJ"],
            header=_HC8_HEADER,
            source=_HC_DOWN_SRC,
        )
    return _K_DOWN


def _up_kernel():
    global _K_UP
    if _K_UP is None:
        _K_UP = mx.fast.metal_kernel(
            name="qwen4_hc_up_mix_v2",
            input_names=["WLOW", "NORM", "Wq", "SC", "BI"],
            output_names=["MIX"],
            header=_HC8_HEADER,
            source=_HC_UP_MIX_SRC,
        )
    return _K_UP


def hc_norm_metal(
    hyper: mx.array, weight: mx.array, *, hc: int = 4, d: int = 2048, eps: float = 1e-6
) -> mx.array:
    """Single-launch coalesced grouped RMSNorm over [..., hc * d] with pre-folded weight."""
    prefix = hyper.shape[:-1]
    rows = int(math.prod(prefix)) if prefix else 1
    out = _norm_kernel()(
        inputs=[hyper.reshape(-1, hc * d), weight],
        template=[("TO", hyper.dtype), ("HC", hc), ("D", d), ("EPS_BITS", _f32_bits(eps))],
        grid=(rows * hc * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, hc * d)],
        output_dtypes=[hyper.dtype],
    )[0]
    return out.reshape(*prefix, hc * d)


def hc_inject_and_norm_metal(
    hyper: mx.array,
    x: mx.array,
    inject: mx.array,
    weight: mx.array,
    *,
    hc: int = 4,
    d: int = 2048,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    """Fused residual stream inject + next-sublayer grouped RMSNorm in one launch."""
    prefix = hyper.shape[:-1]
    rows = int(math.prod(prefix)) if prefix else 1
    h_out, n_out = _inj_norm_kernel()(
        inputs=[
            hyper.reshape(rows * hc, d),
            x.reshape(rows, d),
            inject.reshape(rows * hc),
            weight,
        ],
        template=[("TO", hyper.dtype), ("HC", hc), ("D", d), ("EPS_BITS", _f32_bits(eps))],
        grid=(rows * hc * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, hc * d), (rows, hc * d)],
        output_dtypes=[hyper.dtype, hyper.dtype],
    )
    return h_out.reshape(*prefix, hc * d), n_out.reshape(*prefix, hc * d)


def hc_down_silu_inject_metal(
    normed: mx.array,
    w_down: mx.array,
    s_down: mx.array,
    b_down: mx.array,
    *,
    lowrank: int = 256,
    hc: int = 4,
    use_combine: bool = True,
) -> mx.array | tuple[mx.array, mx.array]:
    """Compute w_low = silu(down[:256] / 4) and optionally inject = 2 * sigmoid(down[256:] / 4)."""
    prefix = normed.shape[:-1]
    rows = int(math.prod(prefix)) if prefix else 1
    k = int(normed.shape[-1])
    n = int(w_down.shape[0])
    expected = lowrank + (hc if use_combine else 0)
    if n != expected:
        raise ValueError(f"Expected {expected} rows in down projection, got {n}")
    if not (1 <= rows <= 8) or k % 1024 != 0:
        down = mx.quantized_matmul(
            normed, w_down, s_down, b_down, transpose=True, group_size=64, bits=8, mode="affine"
        )
        if not use_combine:
            return _hc_down_epilogue_only(down)
        return _hc_down_epilogue_combine(down)
    w_low, inject = _down_kernel()(
        inputs=[normed.reshape(rows, k), w_down, s_down, b_down],
        template=[
            ("T", normed.dtype),
            ("K", k),
            ("N", n),
            ("LOW", lowrank),
            ("HC", hc),
            ("USE_COMBINE", 1 if use_combine else 0),
            ("R", rows),
        ],
        grid=(32, math.ceil(n / 4) * 4, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(rows, lowrank), (rows, hc) if use_combine else (1, 1)],
        output_dtypes=[normed.dtype, normed.dtype],
    )
    if not use_combine:
        return w_low.reshape(*prefix, lowrank)
    return w_low.reshape(*prefix, lowrank), inject.reshape(*prefix, hc)


def hc_up_mix_metal(
    w_low: mx.array,
    normed: mx.array,
    w_up: mx.array,
    s_up: mx.array,
    b_up: mx.array,
    *,
    hc: int = 4,
    d: int = 2048,
) -> mx.array:
    """Coalesced single-pass 8-bit up projection + sigmoid + stream mean."""
    prefix = w_low.shape[:-1]
    rows = int(math.prod(prefix)) if prefix else 1
    if not (1 <= rows <= 16) or int(w_low.shape[-1]) != 256:
        raise ValueError("hc_up_mix_metal requires 1 <= rows <= 16 and lowrank == 256")
    if rows > 8 or hc != 4 or d != 2048:
        up = mx.quantized_matmul(
            w_low, w_up, s_up, b_up, transpose=True, group_size=64, bits=8, mode="affine"
        )
        return _hc_up_mix_compiled(up, normed)
    mixed = _up_kernel()(
        inputs=[w_low.reshape(rows, 256), normed.reshape(rows, hc * d), w_up, s_up, b_up],
        template=[("T", w_low.dtype), ("HC", hc), ("D", d), ("R", rows)],
        grid=(128, d // 4, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, d)],
        output_dtypes=[w_low.dtype],
    )[0]
    return mixed.reshape(*prefix, d)


@mx.compile
def _hc_norm_compiled(hyper: mx.array, weight: mx.array) -> mx.array:
    shape = hyper.shape
    x = mx.fast.rms_norm(hyper.reshape(*shape[:-1], 4, 2048), None, eps=1e-6).reshape(shape)
    return x * weight


@mx.compile
def _hc_down_epilogue_combine(down: mx.array) -> tuple[mx.array, mx.array]:
    return nn.silu(down[..., :256] / 4), 2 * mx.sigmoid(down[..., 256:] / 4)


@mx.compile
def _hc_down_epilogue_only(down: mx.array) -> mx.array:
    return nn.silu(down / 4)


@mx.compile
def _hc_up_mix_compiled(up: mx.array, normed: mx.array) -> mx.array:
    shape = normed.shape
    w = mx.sigmoid(up).reshape(*shape[:-1], 4, 2048)
    return (w * normed.reshape(*shape[:-1], 4, 2048)).mean(axis=-2)


@mx.compile
def _hc_inject_compiled(hyper: mx.array, x: mx.array, inject: mx.array) -> mx.array:
    return hyper + (x[..., None, :] * inject[..., None]).reshape(hyper.shape)


def hc_inject_metal(
    hyper: mx.array, x: mx.array, inject: mx.array, *, hc: int = 4, d: int = 2048
) -> mx.array:
    """Fused hyper + (x[..., None, :] * inject[..., None]).reshape(...) via mx.compile."""
    del hc, d
    return _hc_inject_compiled(hyper, x, inject)


def gated_residual_from_normed(module: nn.Module, normed: mx.array):
    """Execute GatedResidual down+up+mix from a pre-normalized hyper tensor."""
    prefix = normed.shape[:-1]
    rows = int(math.prod(prefix)) if prefix else 1
    dn = module.input_mix_weight_down
    up = module.input_mix_weight_up
    if (
        1 <= rows <= 8
        and int(module.hc) == 4
        and int(module.d) == 2048
        and int(module.lowrank) == 256
        and isinstance(dn, nn.QuantizedLinear)
        and isinstance(up, nn.QuantizedLinear)
        and int(dn.bits) == 8
        and int(up.bits) == 8
    ):
        if module.use_combine:
            w_low, inject = hc_down_silu_inject_metal(
                normed,
                dn.weight,
                dn.scales,
                dn.biases,
                lowrank=256,
                hc=4,
                use_combine=True,
            )
            mixed = hc_up_mix_metal(
                w_low, normed, up.weight, up.scales, up.biases, hc=4, d=2048
            )
            return mixed, inject
        w_low = hc_down_silu_inject_metal(
            normed,
            dn.weight,
            dn.scales,
            dn.biases,
            lowrank=256,
            hc=4,
            use_combine=False,
        )
        return hc_up_mix_metal(w_low, normed, up.weight, up.scales, up.biases, hc=4, d=2048)

    down = dn(normed)
    if module.use_combine:
        w_low, inject = _hc_down_epilogue_combine(down)
        return _hc_up_mix_compiled(up(w_low), normed), inject
    w_low = _hc_down_epilogue_only(down)
    return _hc_up_mix_compiled(up(w_low), normed)


def gated_residual_fused(module: nn.Module, hyper: mx.array):
    """Execute GatedResidual using coalesced single-pass Metal kernels."""
    if (
        int(module.hc) != 4
        or int(module.d) != 2048
        or int(module.lowrank) != 256
        or float(module.hc_norm.eps) != 1e-6
    ):
        return module(hyper)
    normed = hc_norm_metal(hyper, module.hc_norm.weight, hc=4, d=2048, eps=1e-6)
    return gated_residual_from_normed(module, normed)
