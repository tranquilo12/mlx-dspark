"""Zero-barrier 6-bit expert-run & fused BF16-gate Metal kernels for Qwen4 SparseMoeBlock."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

# Fused BF16 router gate (256 x 2048 -> fp32) + shared_expert_gate (1 x 2048 -> bf16)
# eliminating on-the-fly weight promotion to fp32 and saving 2 launches/layer.
_MOE_GATE_BF16_SRC = r"""
  const int out_row = int(threadgroup_position_in_grid.y);
  const int tid = int(thread_index_in_threadgroup);
  const int sg = int(simdgroup_index_in_threadgroup);
  const int lane = int(thread_index_in_simdgroup);
  const device T* w_row = (out_row < 256) ? (GW + size_t(out_row) * K) : SGW;

  float acc[R];
  #pragma clang loop unroll(full)
  for (int v = 0; v < R; ++v) {
    acc[v] = 0.0f;
  }

  for (int k0 = sg * 256; k0 < K; k0 += 1024) {
    const int k = k0 + lane * 8;
    const device T* wp = w_row + k;
    const float w0 = float(wp[0]);
    const float w1 = float(wp[1]);
    const float w2 = float(wp[2]);
    const float w3 = float(wp[3]);
    const float w4 = float(wp[4]);
    const float w5 = float(wp[5]);
    const float w6 = float(wp[6]);
    const float w7 = float(wp[7]);
    #pragma clang loop unroll(full)
    for (int v = 0; v < R; ++v) {
      const device T* xp = X + size_t(v) * K + k;
      acc[v] += float(xp[0]) * w0 + float(xp[1]) * w1 + float(xp[2]) * w2 + float(xp[3]) * w3
              + float(xp[4]) * w4 + float(xp[5]) * w5 + float(xp[6]) * w6 + float(xp[7]) * w7;
    }
  }

  threadgroup float part[4][8];
  #pragma clang loop unroll(full)
  for (int v = 0; v < R; ++v) {
    const float s = simd_sum(acc[v]);
    if (lane == 0) {
      part[sg][v] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < R) {
    const float tot = (part[0][tid] + part[1][tid]) + (part[2][tid] + part[3][tid]);
    if (out_row < 256) {
      LOGITS[size_t(tid) * 256 + out_row] = tot;
    } else {
      SGATE[tid] = T(tot);
    }
  }
"""

_ROUTE_RUNS_SRC = r"""
  const int tid = int(thread_index_in_threadgroup);
  const int sg = int(simdgroup_index_in_threadgroup);
  const int lane = int(thread_index_in_simdgroup);

  threadgroup int tok_exp[16 * 8];
  threadgroup float tok_w[16 * 8];

  for (int s = sg; s < R; s += 8) {
    float vals[8];
    int eids[8];
    const int base = s * 256;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
      int eid = j * 32 + lane;
      vals[j] = float(LOGITS[base + eid]);
      eids[j] = eid;
    }
    float top_v[8];
    int top_i[8];
    for (int k = 0; k < 8; ++k) {
      float best_v = vals[0];
      int best_e = eids[0];
      #pragma clang loop unroll(full)
      for (int j = 1; j < 8; ++j) {
        if (vals[j] > best_v || (vals[j] == best_v && eids[j] < best_e)) {
          best_v = vals[j];
          best_e = eids[j];
        }
      }
      #pragma clang loop unroll(full)
      for (int off = 1; off <= 16; off <<= 1) {
        float ov = simd_shuffle_xor(best_v, ushort(off));
        int oe = simd_shuffle_xor(best_e, ushort(off));
        if (ov > best_v || (ov == best_v && oe < best_e)) {
          best_v = ov;
          best_e = oe;
        }
      }
      top_v[k] = best_v;
      top_i[k] = best_e;
      #pragma clang loop unroll(full)
      for (int j = 0; j < 8; ++j) {
        if (eids[j] == best_e) {
          vals[j] = -INFINITY;
        }
      }
    }
    if (lane == 0) {
      const float mxv = top_v[0];
      float ex[8];
      #pragma clang loop unroll(full)
      for (int k = 0; k < 8; ++k) {
        ex[k] = metal::fast::exp(top_v[k] - mxv);
      }
      const float s0 = ((ex[0] + ex[1]) + ex[2]) + ex[3];
      const float s1 = ((ex[4] + ex[5]) + ex[6]) + ex[7];
      const float inv = 1.0f / (s0 + s1);
      for (int k = 0; k < 8; ++k) {
        tok_exp[s * 8 + k] = top_i[k];
        tok_w[s * 8 + k] = ex[k] * inv;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup int sorted_e[16 * 8];
  if (tid < ROUTES) {
    const int mine = tok_exp[tid];
    int pos = 0;
    for (int r = 0; r < ROUTES; ++r) {
      const int other = tok_exp[r];
      pos += (other < mine || (other == mine && r < tid)) ? 1 : 0;
    }
    sorted_e[pos] = mine;
    EIDS[pos] = mine;
    SRC[pos] = tid >> 3;
    DST[pos] = tid;
    WTS[tid] = tok_w[tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    int nu = 0;
    int i = 0;
    while (i < ROUTES) {
      const int e = sorted_e[i];
      int j = i + 1;
      while (j < ROUTES && sorted_e[j] == e) {
        ++j;
      }
      RUNS[nu * 3 + 0] = e;
      RUNS[nu * 3 + 1] = i;
      RUNS[nu * 3 + 2] = j - i;
      ++nu;
      i = j;
    }
    N_UNIQUE[0] = nu;
  }
"""

_MOE6_HEADER = r"""
template <typename T>
inline T mlx_sigmoid_bf(T x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return T(x < 0 ? y : 1 - y);
}

template <typename T>
inline T mlx_silu_bf(T g) {
  return T(float(g) * float(mlx_sigmoid_bf(g)));
}

template <typename T>
inline float load_x6(const device T* xp, thread float* xt) {
  float s = 0.0f;
  #pragma clang loop unroll(full)
  for (int i = 0; i < 8; i += 4) {
    const float x0 = float(xp[i]);
    const float x1 = float(xp[i + 1]);
    const float x2 = float(xp[i + 2]);
    const float x3 = float(xp[i + 3]);
    s += x0 + x1 + x2 + x3;
    xt[i]     = x0;
    xt[i + 1] = x1 / 64.0f;
    xt[i + 2] = x2 / 16.0f;
    xt[i + 3] = x3 / 4.0f;
  }
  return s;
}

inline void load_w6(const device uint8_t* p, thread uint8_t* wb) {
  const device uint16_t* p16 = (const device uint16_t*)p;
  const uint16_t a = p16[0];
  const uint16_t b = p16[1];
  const uint16_t c = p16[2];
  wb[0] = uint8_t(a & 0xffu);
  wb[1] = uint8_t(a >> 8);
  wb[2] = uint8_t(b & 0xffu);
  wb[3] = uint8_t(b >> 8);
  wb[4] = uint8_t(c & 0xffu);
  wb[5] = uint8_t(c >> 8);
}

inline float qdot6_reg(
    const thread uint8_t* w,
    const thread float* xt,
    const float scale,
    const float bias,
    const float sum) {
  float accum = 0.0f;
  #pragma clang loop unroll(full)
  for (int i = 0; i < 2; ++i) {
    const thread float* xp = xt + 4 * i;
    const thread uint8_t* wp = w + 3 * i;
    accum += float(wp[0] & 0x3fu) * xp[0];
    accum += float(wp[0] & 0xc0u) * xp[1];
    accum += float(wp[1] & 0x0fu) * (xp[1] * 256.0f);
    accum += float(wp[1] & 0xf0u) * xp[2];
    accum += float(wp[2] & 0x03u) * (xp[2] * 256.0f);
    accum += float(wp[2] & 0xfcu) * xp[3];
  }
  return scale * accum + sum * bias;
}

template <typename T, int K, int N, int V>
inline void run_tile_gate_up(
    const device T* X,
    const device uint32_t* GW,
    const device T* GS,
    const device T* GB,
    const device uint32_t* UW,
    const device T* US,
    const device T* UB,
    device T* INTER,
    const thread int* rs,
    const thread int* rd,
    const int expert,
    const int out_row,
    const uint lane) {
  constexpr int KW = (K * 3) / 4;
  constexpr int KG = K / 64;
  const size_t base_w = (size_t(expert) * N + size_t(out_row)) * KW + lane * 6;
  const size_t base_sb = (size_t(expert) * N + size_t(out_row)) * KG + (lane >> 3);
  const device uint8_t* gws = (const device uint8_t*)GW + base_w;
  const device uint8_t* uws = (const device uint8_t*)UW + base_w;
  const device T* gss = GS + base_sb;
  const device T* gbs = GB + base_sb;
  const device T* uss = US + base_sb;
  const device T* ubs = UB + base_sb;

  const device T* xp[V];
  float res_g[V][2];
  float res_u[V][2];
  #pragma unroll
  for (int v = 0; v < V; ++v) {
    xp[v] = X + size_t(rs[v]) * K + lane * 8;
    res_g[v][0] = 0.0f;
    res_g[v][1] = 0.0f;
    res_u[v][0] = 0.0f;
    res_u[v][1] = 0.0f;
  }
  for (int k = 0; k < K; k += 256) {
    float xt[V][8];
    float xs[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) {
      xs[v] = load_x6<T>(xp[v] + k, xt[v]);
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      uint8_t wb[6];
      load_w6(gws + size_t(r) * KW, wb);
      const float gsc = float(gss[size_t(r) * KG]);
      const float gbi = float(gbs[size_t(r) * KG]);
      #pragma unroll
      for (int v = 0; v < V; ++v) {
        res_g[v][r] += qdot6_reg(wb, xt[v], gsc, gbi, xs[v]);
      }
      load_w6(uws + size_t(r) * KW, wb);
      const float usc = float(uss[size_t(r) * KG]);
      const float ubi = float(ubs[size_t(r) * KG]);
      #pragma unroll
      for (int v = 0; v < V; ++v) {
        res_u[v][r] += qdot6_reg(wb, xt[v], usc, ubi, xs[v]);
      }
    }
    gws += 192;
    uws += 192;
    gss += 4;
    gbs += 4;
    uss += 4;
    ubs += 4;
  }
  #pragma unroll
  for (int v = 0; v < V; ++v) {
    device T* y = INTER + size_t(rd[v]) * N + out_row;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float gv = simd_sum(res_g[v][r]);
      const float uv = simd_sum(res_u[v][r]);
      if (lane == 0) {
        const T silu_g = mlx_silu_bf(T(gv));
        y[r] = T(float(silu_g) * float(T(uv)));
      }
    }
  }
}

template <typename T, int K, int N, int V>
inline void run_tile_down(
    const device T* INTER,
    const device uint32_t* DW,
    const device T* DS,
    const device T* DB,
    device T* ROUTED,
    const thread int* rs,
    const thread int* rd,
    const int expert,
    const int out_row,
    const uint lane) {
  constexpr int KW = (K * 3) / 4;
  constexpr int KG = K / 64;
  const device uint8_t* ws =
      (const device uint8_t*)DW + (size_t(expert) * N + size_t(out_row)) * KW + lane * 6;
  const device T* dss = DS + (size_t(expert) * N + size_t(out_row)) * KG + (lane >> 3);
  const device T* dbs = DB + (size_t(expert) * N + size_t(out_row)) * KG + (lane >> 3);

  const device T* xp[V];
  float res[V][4];
  #pragma unroll
  for (int v = 0; v < V; ++v) {
    xp[v] = INTER + size_t(rs[v]) * K + lane * 8;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      res[v][r] = 0.0f;
    }
  }
  for (int k = 0; k < K; k += 256) {
    float xt[V][8];
    float xs[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) {
      xs[v] = load_x6<T>(xp[v] + k, xt[v]);
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      uint8_t wb[6];
      load_w6(ws + size_t(r) * KW, wb);
      const float sc = float(dss[size_t(r) * KG]);
      const float bi = float(dbs[size_t(r) * KG]);
      #pragma unroll
      for (int v = 0; v < V; ++v) {
        res[v][r] += qdot6_reg(wb, xt[v], sc, bi, xs[v]);
      }
    }
    ws += 192;
    dss += 4;
    dbs += 4;
  }
  #pragma unroll
  for (int v = 0; v < V; ++v) {
    device T* y = ROUTED + size_t(rd[v]) * N + out_row;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float acc = simd_sum(res[v][r]);
      if (lane == 0) {
        y[r] = T(acc);
      }
    }
  }
}
"""

# Compact-run gate+up+SwiGLU: grid.z indexes compact active runs [0..n_unique-1] directly.
_RUN_GATE_UP_6_SRC = r"""
  const int run_idx = int(threadgroup_position_in_grid.z);
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  int expert, begin, end;
  if (USE_COMPACT) {
    if (run_idx >= int(N_UNIQUE[0])) {
      return;
    }
    expert = int(RUNS[run_idx * 3 + 0]);
    begin = int(RUNS[run_idx * 3 + 1]);
    end = begin + int(RUNS[run_idx * 3 + 2]);
  } else {
    const int R = int(EIDS_shape[0]);
    expert = int(EIDS[run_idx]);
    if (run_idx > 0 && int(EIDS[run_idx - 1]) == expert) {
      return;
    }
    begin = run_idx;
    end = run_idx + 1;
    while (end < R && int(EIDS[end]) == expert) {
      ++end;
    }
  }
  const int out_row = int(threadgroup_position_in_grid.y) * 8 + int(sg) * 2;
  if (out_row >= N) {
    return;
  }
  while (begin < end) {
    const int nv = end - begin;
    thread int rs[4];
    thread int rd[4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int idx = min(begin + v, end - 1);
      rs[v] = int(SRC[idx]);
      rd[v] = int(DST[idx]);
    }
    if (nv >= 4) {
      run_tile_gate_up<T, K, N, 4>(
          X, GW, GS, GB, UW, US, UB, INTER, rs, rd, expert, out_row, lane);
      begin += 4;
    } else if (nv == 3) {
      run_tile_gate_up<T, K, N, 3>(
          X, GW, GS, GB, UW, US, UB, INTER, rs, rd, expert, out_row, lane);
      begin += 3;
    } else if (nv == 2) {
      run_tile_gate_up<T, K, N, 2>(
          X, GW, GS, GB, UW, US, UB, INTER, rs, rd, expert, out_row, lane);
      begin += 2;
    } else {
      run_tile_gate_up<T, K, N, 1>(
          X, GW, GS, GB, UW, US, UB, INTER, rs, rd, expert, out_row, lane);
      begin += 1;
    }
  }
"""

# Compact-run down projection: 4 SGs/TG (16 output rows/TG, half the TG launches!) + compact runs.
_RUN_DOWN_6_SRC = r"""
  const int run_idx = int(threadgroup_position_in_grid.z);
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  int expert, begin, end;
  if (USE_COMPACT) {
    if (run_idx >= int(N_UNIQUE[0])) {
      return;
    }
    expert = int(RUNS[run_idx * 3 + 0]);
    begin = int(RUNS[run_idx * 3 + 1]);
    end = begin + int(RUNS[run_idx * 3 + 2]);
  } else {
    const int R = int(EIDS_shape[0]);
    expert = int(EIDS[run_idx]);
    if (run_idx > 0 && int(EIDS[run_idx - 1]) == expert) {
      return;
    }
    begin = run_idx;
    end = run_idx + 1;
    while (end < R && int(EIDS[end]) == expert) {
      ++end;
    }
  }
  const int out_row = int(threadgroup_position_in_grid.y) * 16 + int(sg) * 4;
  if (out_row >= N) {
    return;
  }
  while (begin < end) {
    const int nv = end - begin;
    thread int rs[4];
    thread int rd[4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int idx = min(begin + v, end - 1);
      rs[v] = int(DST[idx]);
      rd[v] = int(DST[idx]);
    }
    if (nv >= 4) {
      run_tile_down<T, K, N, 4>(
          INTER, DW, DS, DB, ROUTED, rs, rd, expert, out_row, lane);
      begin += 4;
    } else if (nv == 3) {
      run_tile_down<T, K, N, 3>(
          INTER, DW, DS, DB, ROUTED, rs, rd, expert, out_row, lane);
      begin += 3;
    } else if (nv == 2) {
      run_tile_down<T, K, N, 2>(
          INTER, DW, DS, DB, ROUTED, rs, rd, expert, out_row, lane);
      begin += 2;
    } else {
      run_tile_down<T, K, N, 1>(
          INTER, DW, DS, DB, ROUTED, rs, rd, expert, out_row, lane);
      begin += 1;
    }
  }
"""

_K_GATE = None
_K_ROUTE = None
_K_GATE_UP = None
_K_DOWN = None
_DUMMY_I32 = None


def _dummy_i32():
    global _DUMMY_I32
    if _DUMMY_I32 is None:
        _DUMMY_I32 = mx.zeros((8,), dtype=mx.int32)
    return _DUMMY_I32


def _gate_kernel():
    global _K_GATE
    if _K_GATE is None:
        _K_GATE = mx.fast.metal_kernel(
            name="qwen4_moe_gate_bf16",
            input_names=["X", "GW", "SGW"],
            output_names=["LOGITS", "SGATE"],
            source=_MOE_GATE_BF16_SRC,
        )
    return _K_GATE


def _route_kernel():
    global _K_ROUTE
    if _K_ROUTE is None:
        _K_ROUTE = mx.fast.metal_kernel(
            name="qwen4_moe_route_runs_compact",
            input_names=["LOGITS"],
            output_names=["EIDS", "SRC", "DST", "WTS", "RUNS", "N_UNIQUE"],
            source=_ROUTE_RUNS_SRC,
        )
    return _K_ROUTE


def _gate_up_kernel():
    global _K_GATE_UP
    if _K_GATE_UP is None:
        _K_GATE_UP = mx.fast.metal_kernel(
            name="qwen4_moe_run_gate_up_6bit_v2",
            input_names=[
                "X",
                "GW",
                "GS",
                "GB",
                "UW",
                "US",
                "UB",
                "EIDS",
                "SRC",
                "DST",
                "RUNS",
                "N_UNIQUE",
            ],
            output_names=["INTER"],
            header=_MOE6_HEADER,
            source=_RUN_GATE_UP_6_SRC,
        )
    return _K_GATE_UP


def _down_kernel():
    global _K_DOWN
    if _K_DOWN is None:
        _K_DOWN = mx.fast.metal_kernel(
            name="qwen4_moe_run_down_6bit_v2",
            input_names=["INTER", "DW", "DS", "DB", "EIDS", "DST", "RUNS", "N_UNIQUE"],
            output_names=["ROUTED"],
            header=_MOE6_HEADER,
            source=_RUN_DOWN_6_SRC,
        )
    return _K_DOWN


def moe_gate_bf16_metal(
    x: mx.array, gate_w: mx.array, sgate_w: mx.array
) -> tuple[mx.array, mx.array]:
    """Fused BF16 router logits (fp32) + shared_expert_gate (bf16) in one launch."""
    rows, k = map(int, x.shape)
    if not (1 <= rows <= 8) or k != 2048:
        logits = x.astype(mx.float32) @ gate_w.astype(mx.float32).T
        sgate = x @ sgate_w.T
        return logits, sgate
    logits, sgate = _gate_kernel()(
        inputs=[x, gate_w, sgate_w],
        template=[("T", x.dtype), ("K", k), ("R", rows)],
        grid=(128, 257, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, 256), (rows, 1)],
        output_dtypes=[mx.float32, x.dtype],
    )
    return logits, sgate


def moe_route_compact_metal(
    logits: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Compute top-8 sorted routes, FP32 softmax weights, and compact [ROUTES, 3] run table."""
    rows = int(math.prod(logits.shape[:-1])) if logits.ndim > 1 else 1
    if not (1 <= rows <= 16) or int(logits.shape[-1]) != 256:
        raise ValueError("moe_route_runs_metal requires 1 <= rows <= 16 and 256 experts")
    routes = rows * 8
    eids, src, dst, wts, runs, n_unique = _route_kernel()(
        inputs=[logits.reshape(rows, 256).astype(mx.float32)],
        template=[("R", rows), ("ROUTES", routes)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(routes,), (routes,), (routes,), (routes,), (routes, 3), (1,)],
        output_dtypes=[mx.int32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32],
    )
    return eids, src, dst, wts, runs, n_unique


def moe_route_runs_metal(
    logits: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Compute top-8 experts sorted into contiguous runs plus FP32 softmax weights."""
    eids, src, dst, wts, _, _ = moe_route_compact_metal(logits)
    return eids, src, dst, wts


def moe_run_gate_up_swiglu_6bit(
    x: mx.array,
    gate_w: mx.array,
    gate_s: mx.array,
    gate_b: mx.array,
    up_w: mx.array,
    up_s: mx.array,
    up_b: mx.array,
    eids: mx.array,
    src: mx.array,
    dst: mx.array,
    *,
    n: int | None = None,
    runs: mx.array | None = None,
    n_unique: mx.array | None = None,
) -> mx.array:
    """Zero-barrier 6-bit gate+up+SwiGLU sharing each expert read across contiguous runs."""
    rows = int(math.prod(x.shape[:-1])) if x.ndim > 1 else 1
    k = int(x.shape[-1])
    out_n = int(gate_w.shape[1]) if n is None else int(n)
    routes = int(eids.shape[0])
    use_compact = runs is not None and n_unique is not None
    dummy = _dummy_i32()
    return _gate_up_kernel()(
        inputs=[
            x.reshape(rows, k),
            gate_w,
            gate_s,
            gate_b,
            up_w,
            up_s,
            up_b,
            eids,
            src,
            dst,
            runs if use_compact else dummy,
            n_unique if use_compact else dummy,
        ],
        template=[
            ("T", x.dtype),
            ("K", k),
            ("N", out_n),
            ("USE_COMPACT", 1 if use_compact else 0),
        ],
        grid=(32, math.ceil(out_n / 8) * 4, routes),
        threadgroup=(32, 4, 1),
        output_shapes=[(routes, out_n)],
        output_dtypes=[x.dtype],
    )[0]


def moe_run_down_6bit(
    inter: mx.array,
    down_w: mx.array,
    down_s: mx.array,
    down_b: mx.array,
    eids: mx.array,
    dst: mx.array,
    *,
    n: int | None = None,
    runs: mx.array | None = None,
    n_unique: mx.array | None = None,
) -> mx.array:
    """Zero-barrier 6-bit down projection (4 SGs/TG, 16 rows/TG) sharing each expert read."""
    routes, k = map(int, inter.shape)
    out_n = int(down_w.shape[1]) if n is None else int(n)
    use_compact = runs is not None and n_unique is not None
    dummy = _dummy_i32()
    return _down_kernel()(
        inputs=[
            inter,
            down_w,
            down_s,
            down_b,
            eids,
            dst,
            runs if use_compact else dummy,
            n_unique if use_compact else dummy,
        ],
        template=[
            ("T", inter.dtype),
            ("K", k),
            ("N", out_n),
            ("USE_COMPACT", 1 if use_compact else 0),
        ],
        grid=(32, math.ceil(out_n / 16) * 4, routes),
        threadgroup=(32, 4, 1),
        output_shapes=[(routes, out_n)],
        output_dtypes=[inter.dtype],
    )[0]


@mx.compile
def _reduce_shared_compiled(
    routed_out: mx.array,
    wts: mx.array,
    shared_out: mx.array,
    shared_gate: mx.array,
) -> mx.array:
    rows, d = shared_out.shape
    out = (
        (routed_out.reshape(rows, 8, d) * wts.reshape(rows, 8, 1))
        .sum(axis=-2)
        .astype(shared_out.dtype)
    )
    return out + mx.sigmoid(shared_gate.reshape(rows, 1)) * shared_out


def moe_reduce_shared_metal(
    routed_out: mx.array,
    wts: mx.array,
    shared_out: mx.array,
    shared_gate: mx.array,
) -> mx.array:
    """Weight routed [R*8, D] slots in FP32 and add sigmoid(shared_gate) * shared_out."""
    return _reduce_shared_compiled(routed_out, wts, shared_out, shared_gate)


@mx.compile
def _swiglu_split(gu: mx.array) -> mx.array:
    g, u = mx.split(gu, 2, axis=-1)
    return nn.silu(g) * u


def sparse_moe_fused(
    mlp: nn.Module,
    x: mx.array,
    shared_gate_up=None,
    moe_views=None,
    gate_w_f32=None,
) -> mx.array:
    """Execute SparseMoeBlock with zero-barrier 6-bit expert-run Metal kernels."""
    prefix = x.shape[:-1]
    rows = int(math.prod(prefix)) if prefix else 1
    d = int(x.shape[-1])
    if not (1 <= rows <= 16):
        return mlp(x)

    x2 = x.reshape(rows, d)
    if gate_w_f32 is not None:
        logits = x2.astype(mx.float32) @ gate_w_f32.T
    else:
        logits = mlp.gate(x2.astype(mx.float32))
    sgate = mlp.shared_expert_gate(x2)
    eids, src, dst, wts, runs, n_unique = moe_route_compact_metal(logits)

    sw = mlp.switch_mlp
    inter_n = int(sw.gate_proj.weight.shape[1])
    down_n = int(sw.down_proj.weight.shape[1])
    if moe_views is not None:
        gw, gs, gb, uw, us, ub, dw, ds, db = moe_views
    else:
        gw, gs, gb = sw.gate_proj.weight, sw.gate_proj.scales, sw.gate_proj.biases
        uw, us, ub = sw.up_proj.weight, sw.up_proj.scales, sw.up_proj.biases
        dw, ds, db = sw.down_proj.weight, sw.down_proj.scales, sw.down_proj.biases

    inter = moe_run_gate_up_swiglu_6bit(
        x2,
        gw,
        gs,
        gb,
        uw,
        us,
        ub,
        eids,
        src,
        dst,
        n=inter_n,
        runs=runs,
        n_unique=n_unique,
    )
    routed = moe_run_down_6bit(
        inter,
        dw,
        ds,
        db,
        eids,
        dst,
        n=down_n,
        runs=runs,
        n_unique=n_unique,
    )
    if shared_gate_up is not None:
        sgw, sgs, sgb = shared_gate_up
        gu = mx.quantized_matmul(
            x2, sgw, sgs, sgb, transpose=True, group_size=64, bits=8, mode="affine"
        )
        sh_out = mlp.shared_expert.down_proj(_swiglu_split(gu))
    else:
        sh_out = mlp.shared_expert(x2)
    return moe_reduce_shared_metal(routed, wts, sh_out, sgate).reshape(*prefix, d)
