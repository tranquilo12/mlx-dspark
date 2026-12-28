"""Skinny multi-row 8-bit affine quantized matmul and projection concatenation."""

from __future__ import annotations

import math

import mlx.core as mx

_QMM8_SRC = r"""
  constexpr int G = K / 64;
  constexpr int SLICES = 2;
  constexpr int FIELDS = 4;
  constexpr int WPR = K / 4;
  const int lane = int(thread_index_in_simdgroup);
  const int c = int(simdgroup_index_in_threadgroup);
  const int fm = ((lane >> 4) << 2) + ((lane >> 1) & 3);
  const int fn = (((lane >> 3) & 1) << 2) + ((lane & 1) << 1);
  const int R = X_shape[0];
  const int n0 = int(threadgroup_position_in_grid.x) * (8 * NT);
  const int m0 = int(threadgroup_position_in_grid.y) * (8 * RT);

  int nrow[NT];
  for (int t = 0; t < NT; ++t) {
    nrow[t] = min(n0 + 8 * t + fm, N - 1);
  }
  const device T* x0[RT];
  const device T* x1[RT];
  for (int r = 0; r < RT; ++r) {
    x0[r] = X + size_t(min(m0 + 8 * r + fn, R - 1)) * K;
    x1[r] = X + size_t(min(m0 + 8 * r + fn + 1, R - 1)) * K;
  }

  float acc[RT][NT][2];
  for (int r = 0; r < RT; ++r) {
    for (int t = 0; t < NT; ++t) {
      acc[r][t][0] = 0.0f;
      acc[r][t][1] = 0.0f;
    }
  }

  for (int g = c; g < G; g += S) {
    simdgroup_matrix<float, 8, 8> P[RT][NT];
    float sum0[RT], sum1[RT];
    for (int r = 0; r < RT; ++r) {
      sum0[r] = 0.0f;
      sum1[r] = 0.0f;
      for (int t = 0; t < NT; ++t) {
        P[r][t] = simdgroup_matrix<float, 8, 8>(0.0f);
      }
    }
    #pragma clang loop unroll(full)
    for (int sl = 0; sl < SLICES; ++sl) {
      uint2 w[NT];
      for (int t = 0; t < NT; ++t) {
        w[t] = *(const device uint2*)((const device uint*)Wq + size_t(nrow[t]) * WPR + 8 * (2 * g + sl) + fn);
      }
      const int xo = 64 * g + 32 * sl + FIELDS * fm;
      float xv0[RT][4], xv1[RT][4];
      for (int r = 0; r < RT; ++r) {
        const device T* p0 = x0[r] + xo;
        const device T* p1 = x1[r] + xo;
        #pragma clang loop unroll(full)
        for (int e = 0; e < 4; ++e) {
          float v0 = float(p0[e]);
          float v1 = float(p1[e]);
          xv0[r][e] = v0;
          xv1[r][e] = v1;
          sum0[r] += v0;
          sum1[r] += v1;
        }
      }
      #pragma clang loop unroll(full)
      for (int s = 0; s < 4; ++s) {
        const uint mask = 0xffu << (8 * s);
        const float pre = as_type<float>(uint(127 - 8 * s) << 23);
        simdgroup_matrix<float, 8, 8> b[RT];
        for (int r = 0; r < RT; ++r) {
          b[r].thread_elements()[0] = xv0[r][s] * pre;
          b[r].thread_elements()[1] = xv1[r][s] * pre;
        }
        for (int t = 0; t < NT; ++t) {
          simdgroup_matrix<float, 8, 8> a;
          a.thread_elements()[0] = float(w[t].x & mask);
          a.thread_elements()[1] = float(w[t].y & mask);
          for (int r = 0; r < RT; ++r) {
            simdgroup_multiply_accumulate(P[r][t], a, b[r], P[r][t]);
          }
        }
      }
    }
    for (int r = 0; r < RT; ++r) {
      for (int d = 2; d <= 16; d <<= 1) {
        if (d == 8) continue;
        sum0[r] += simd_shuffle_xor(sum0[r], ushort(d));
        sum1[r] += simd_shuffle_xor(sum1[r], ushort(d));
      }
    }
    for (int t = 0; t < NT; ++t) {
      const float sc = float(SC[size_t(nrow[t]) * G + g]);
      const float bi = float(BI[size_t(nrow[t]) * G + g]);
      for (int r = 0; r < RT; ++r) {
        acc[r][t][0] = fma(bi, sum0[r], fma(sc, P[r][t].thread_elements()[0], acc[r][t][0]));
        acc[r][t][1] = fma(bi, sum1[r], fma(sc, P[r][t].thread_elements()[1], acc[r][t][1]));
      }
    }
  }

  threadgroup float part[S * RT * NT * 64];
  for (int r = 0; r < RT; ++r) {
    for (int t = 0; t < NT; ++t) {
      for (int e = 0; e < 2; ++e) {
        part[((c * RT + r) * NT + t) * 64 + fm * 8 + fn + e] = acc[r][t][e];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = c * 32 + lane; i < RT * NT * 64; i += S * 32) {
    float v = 0.0f;
    for (int q = 0; q < S; ++q) {
      v += part[q * (RT * NT * 64) + i];
    }
    const int r = i / (NT * 64);
    const int t = (i / 64) % NT;
    const int e = i % 64;
    const int row = m0 + 8 * r + (e % 8);
    const int n = n0 + 8 * t + (e / 8);
    if (row < R && n < N) {
      OUT[size_t(row) * N + n] = TO(v);
    }
  }
"""

_KERNEL = None
_PLAN_CACHE: dict[tuple, tuple] = {}


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(
            name="qwen4_skinny_qmm8",
            input_names=["X", "Wq", "SC", "BI"],
            output_names=["OUT"],
            source=_QMM8_SRC,
        )
    return _KERNEL


def concat_quantized_linears(linears):
    """Concatenate uniform 8-bit group-64 affine QuantizedLinear weights along output axis 0."""
    if not linears:
        raise ValueError("Expected at least one QuantizedLinear")
    for mod in linears:
        if (
            int(mod.bits) != 8
            or int(mod.group_size) != 64
            or getattr(mod, "mode", "affine") != "affine"
            or "biases" not in mod
            or "bias" in mod
        ):
            raise ValueError("Only bias-free 8-bit group-64 affine layers can concat")
    w = mx.concatenate([m.weight for m in linears], axis=0)
    scales = mx.concatenate([m.scales for m in linears], axis=0)
    biases = mx.concatenate([m.biases for m in linears], axis=0)
    splits = tuple(int(m.weight.shape[0]) for m in linears)
    mx.eval(w, scales, biases)
    return w, scales, biases, splits


def _plan(rows: int, n: int, k: int, dtype, out_dtype):
    key = (rows, n, k, dtype, out_dtype)
    cached = _PLAN_CACHE.get(key)
    if cached is not None:
        return cached
    rt = 1 if rows <= 8 else 2
    g = k // 64
    if n >= 4096:
        nt, s = 4, min(8, g)
    elif n >= 1024:
        nt, s = (4 if rt == 1 else 2), min(16, g)
    else:
        nt, s = (2 if rt == 1 and n >= 16 else 1), min(16, g)
    template = [
        ("T", dtype),
        ("TO", out_dtype),
        ("K", k),
        ("N", n),
        ("NT", nt),
        ("RT", rt),
        ("S", s),
    ]
    grid = (math.ceil(n / (8 * nt)) * s * 32, math.ceil(rows / (8 * rt)), 1)
    tg = (s * 32, 1, 1)
    cached = (template, grid, tg)
    _PLAN_CACHE[key] = cached
    return cached


def skinny_qmm_8bit(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    out_dtype=None,
) -> mx.array:
    """Compute x @ dequant8(w).T using single-read multi-row Metal kernel for 1 <= R <= 16."""
    prefix_shape = x.shape[:-1]
    k = int(x.shape[-1])
    rows = int(math.prod(prefix_shape)) if prefix_shape else 1
    n = int(w.shape[0])
    target_dtype = out_dtype or x.dtype
    if not (1 <= rows <= 16) or k % 64 != 0:
        y = mx.quantized_matmul(
            x,
            w,
            scales,
            biases,
            transpose=True,
            group_size=64,
            bits=8,
            mode="affine",
        )
        return y.astype(target_dtype) if y.dtype != target_dtype else y
    x2 = x.reshape(rows, k)
    template, grid, tg = _plan(rows, n, k, x2.dtype, target_dtype)
    y = _kernel()(
        inputs=[x2, w, scales, biases],
        template=template,
        grid=grid,
        threadgroup=tg,
        output_shapes=[(rows, n)],
        output_dtypes=[target_dtype],
    )[0]
    return y.reshape(*prefix_shape, n)
