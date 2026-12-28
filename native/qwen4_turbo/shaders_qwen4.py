"""Generate Metal shader library header for Qwen4-35B-A3B native C++ primitives."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import sys

HEADER = r"""#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

inline bfloat mlx_sigmoid_bf(bfloat x) {
  const float xf = float(x);
  const bfloat ax = bfloat(metal::abs(xf));
  if (float(ax) > 80.0f) {
    return (xf < 0.0f) ? bfloat(0.0f) : bfloat(1.0f);
  }
  const bfloat e = bfloat(metal::precise::exp(float(ax)));
  const bfloat denom = bfloat(1.0f + float(e));
  const bfloat y = bfloat(1.0f / float(denom));
  return (xf < 0.0f) ? y : bfloat(1.0f - float(y));
}

inline bfloat mlx_silu_bf(bfloat g) {
  return bfloat(float(g) * float(mlx_sigmoid_bf(g)));
}

inline bfloat mlx_softplus_bf(bfloat x) {
  // Match MLX nn.softplus(x) = LogAddExp<bfloat>(x, 0) = max(x, 0) + log1p(exp(-|x|)).
  const bfloat m = (float(x) > 0.0f) ? x : bfloat(0.0f);
  const bfloat diff = bfloat(-metal::abs(float(x)));
  const float ef = float(bfloat(metal::precise::exp(float(diff))));
  const float u = 1.0f + ef;
  const float lp = (u == 1.0f) ? ef : (metal::precise::log(u) * (ef / (u - 1.0f)));
  return bfloat(float(m) + float(bfloat(lp)));
}

inline float load_x6(const device bfloat* xp, thread float* xt) {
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

template <int K, int N, int V>
inline void run_tile_gate_up_6bit(
    const device bfloat* X,
    const device uint32_t* GW,
    const device bfloat* GS,
    const device bfloat* GB,
    const device uint32_t* UW,
    const device bfloat* US,
    const device bfloat* UB,
    device bfloat* INTER,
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
  const device bfloat* gss = GS + base_sb;
  const device bfloat* gbs = GB + base_sb;
  const device bfloat* uss = US + base_sb;
  const device bfloat* ubs = UB + base_sb;

  const device bfloat* xp[V];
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
      xs[v] = load_x6(xp[v] + k, xt[v]);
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
    device bfloat* y = INTER + size_t(rd[v]) * N + out_row;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float gv = simd_sum(res_g[v][r]);
      const float uv = simd_sum(res_u[v][r]);
      if (lane == 0) {
        const bfloat silu_g = mlx_silu_bf(bfloat(gv));
        y[r] = bfloat(float(silu_g) * float(bfloat(uv)));
      }
    }
  }
}

template <int K, int N, int V>
inline void run_tile_down_6bit(
    const device bfloat* INTER,
    const device uint32_t* DW,
    const device bfloat* DS,
    const device bfloat* DB,
    device bfloat* ROUTED,
    const thread int* rs,
    const thread int* rd,
    const int expert,
    const int out_row,
    const uint lane) {
  constexpr int KW = (K * 3) / 4;
  constexpr int KG = K / 64;
  const device uint8_t* ws =
      (const device uint8_t*)DW + (size_t(expert) * N + size_t(out_row)) * KW + lane * 6;
  const device bfloat* dss = DS + (size_t(expert) * N + size_t(out_row)) * KG + (lane >> 3);
  const device bfloat* dbs = DB + (size_t(expert) * N + size_t(out_row)) * KG + (lane >> 3);

  const device bfloat* xp[V];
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
      xs[v] = load_x6(xp[v] + k, xt[v]);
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
    device bfloat* y = ROUTED + size_t(rd[v]) * N + out_row;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float acc = simd_sum(res[v][r]);
      if (lane == 0) {
        y[r] = bfloat(acc);
      }
    }
  }
}

kernel void qwen4_moe_gate_up_6bit(
    const device bfloat* X [[buffer(0)]],
    const device uint32_t* GW [[buffer(1)]],
    const device bfloat* GS [[buffer(2)]],
    const device bfloat* GB [[buffer(3)]],
    const device uint32_t* UW [[buffer(4)]],
    const device bfloat* US [[buffer(5)]],
    const device bfloat* UB [[buffer(6)]],
    const device int* SRC [[buffer(7)]],
    const device int* DST [[buffer(8)]],
    const device int* RUNS [[buffer(9)]],
    const device int* COUNT [[buffer(10)]],
    device bfloat* INTER [[buffer(11)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 num_tgs [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int n_unique = COUNT[0];
  const int out_row = int(tg_pos.y) * 8 + int(sg) * 2;
  if (out_row >= 512) {
    return;
  }
  for (int run_idx = int(tg_pos.z); run_idx < n_unique; run_idx += int(num_tgs.z)) {
    const int expert = RUNS[run_idx * 3 + 0];
    int begin = RUNS[run_idx * 3 + 1];
    const int end = begin + RUNS[run_idx * 3 + 2];
    while (begin < end) {
      const int nv = end - begin;
      thread int rs[4];
      thread int rd[4];
      #pragma unroll
      for (int v = 0; v < 4; ++v) {
        const int idx = min(begin + v, end - 1);
        rs[v] = SRC[idx];
        rd[v] = DST[idx];
      }
      if (nv >= 4) {
        run_tile_gate_up_6bit<2048, 512, 4>(
            X, GW, GS, GB, UW, US, UB, INTER, rs, rd, expert, out_row, lane);
        begin += 4;
      } else if (nv == 3) {
        run_tile_gate_up_6bit<2048, 512, 3>(
            X, GW, GS, GB, UW, US, UB, INTER, rs, rd, expert, out_row, lane);
        begin += 3;
      } else if (nv == 2) {
        run_tile_gate_up_6bit<2048, 512, 2>(
            X, GW, GS, GB, UW, US, UB, INTER, rs, rd, expert, out_row, lane);
        begin += 2;
      } else {
        run_tile_gate_up_6bit<2048, 512, 1>(
            X, GW, GS, GB, UW, US, UB, INTER, rs, rd, expert, out_row, lane);
        begin += 1;
      }
    }
  }
}

kernel void qwen4_moe_down_6bit(
    const device bfloat* INTER [[buffer(0)]],
    const device uint32_t* DW [[buffer(1)]],
    const device bfloat* DS [[buffer(2)]],
    const device bfloat* DB [[buffer(3)]],
    const device int* DST [[buffer(4)]],
    const device int* RUNS [[buffer(5)]],
    const device int* COUNT [[buffer(6)]],
    device bfloat* ROUTED [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 num_tgs [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int n_unique = COUNT[0];
  const int out_row = int(tg_pos.y) * 16 + int(sg) * 4;
  if (out_row >= 2048) {
    return;
  }
  for (int run_idx = int(tg_pos.z); run_idx < n_unique; run_idx += int(num_tgs.z)) {
    const int expert = RUNS[run_idx * 3 + 0];
    int begin = RUNS[run_idx * 3 + 1];
    const int end = begin + RUNS[run_idx * 3 + 2];
    while (begin < end) {
      const int nv = end - begin;
      thread int rs[4];
      thread int rd[4];
      #pragma unroll
      for (int v = 0; v < 4; ++v) {
        const int idx = min(begin + v, end - 1);
        rs[v] = DST[idx];
        rd[v] = DST[idx];
      }
      if (nv >= 4) {
        run_tile_down_6bit<512, 2048, 4>(
            INTER, DW, DS, DB, ROUTED, rs, rd, expert, out_row, lane);
        begin += 4;
      } else if (nv == 3) {
        run_tile_down_6bit<512, 2048, 3>(
            INTER, DW, DS, DB, ROUTED, rs, rd, expert, out_row, lane);
        begin += 3;
      } else if (nv == 2) {
        run_tile_down_6bit<512, 2048, 2>(
            INTER, DW, DS, DB, ROUTED, rs, rd, expert, out_row, lane);
        begin += 2;
      } else {
        run_tile_down_6bit<512, 2048, 1>(
            INTER, DW, DS, DB, ROUTED, rs, rd, expert, out_row, lane);
        begin += 1;
      }
    }
  }
}

kernel void qwen4_moe_reduce_inject_norm(
    const device bfloat* ROUTED [[buffer(0)]],
    const device float* WTS [[buffer(1)]],
    const device bfloat* SH_OUT [[buffer(2)]],
    const device bfloat* SGATE [[buffer(3)]],
    const device bfloat* H [[buffer(4)]],
    const device bfloat* INJ [[buffer(5)]],
    const device bfloat* NEXT_W [[buffer(6)]],
    const device uchar* ROW_MASK [[buffer(7)]],
    device bfloat* H_OUT [[buffer(8)]],
    device bfloat* N_OUT [[buffer(9)]],
    constant int& has_next_norm [[buffer(10)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int row = int(tg_pos.x);
  const int r = row >> 2;
  const int c = row & 3;
  const int j0 = int(tid) * 8;
  const device bfloat* hp = H + size_t(row) * 2048 + j0;
  device bfloat* hout = H_OUT + size_t(row) * 2048 + j0;
  const bool act = (ROW_MASK[r] != 0);

  float ss = 0.0f;
  float vals[8];
  if (!act) {
    #pragma clang loop unroll(full)
    for (int e = 0; e < 8; ++e) {
      const bfloat h_new = hp[e];
      hout[e] = h_new;
      const float v = float(h_new);
      vals[e] = v;
      ss += v * v;
    }
  } else {
    const float inj = float(INJ[row]);
    const float sig_sg = float(mlx_sigmoid_bf(SGATE[r]));
    const device bfloat* sh_p = SH_OUT + size_t(r) * 2048 + j0;
    float w[8];
    const device bfloat* rp[8];
    #pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
      const int slot = r * 8 + k;
      w[k] = WTS[slot];
      rp[k] = ROUTED + size_t(slot) * 2048 + j0;
    }
    #pragma clang loop unroll(full)
    for (int e = 0; e < 8; ++e) {
      float rsum = 0.0f;
      {
        #pragma clang fp contract(off)
        #pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
          const float prod_k = float(rp[k][e]) * w[k];
          rsum = rsum + prod_k;
        }
      }
      const bfloat r_bf = bfloat(rsum);
      const bfloat sh_bf = bfloat(sig_sg * float(sh_p[e]));
      const bfloat moe_v = bfloat(float(r_bf) + float(sh_bf));
      const bfloat prod = bfloat(float(moe_v) * inj);
      const bfloat h_new = bfloat(float(hp[e]) + float(prod));
      hout[e] = h_new;
      const float v = float(h_new);
      vals[e] = v;
      ss += v * v;
    }
  }

  if (has_next_norm) {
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
      inv_rms = rsqrt(total / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = inv_rms;
    const device bfloat* wp = NEXT_W + size_t(c) * 2048 + j0;
    device bfloat* nout = N_OUT + size_t(row) * 2048 + j0;
    #pragma clang loop unroll(full)
    for (int e = 0; e < 8; ++e) {
      nout[e] = bfloat(float(bfloat(vals[e] * scale)) * float(wp[e]));
    }
  }
}

kernel void qwen4_shared_swiglu(
    const device bfloat* SH_GU [[buffer(0)]],
    device bfloat* SH_INT [[buffer(1)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int r = int(tg_pos.x);
  const int col = int(tg_pos.y) * 256 + int(tid);
  const bfloat g = SH_GU[size_t(r) * 1024 + col];
  const bfloat u = SH_GU[size_t(r) * 1024 + 512 + col];
  SH_INT[size_t(r) * 512 + col] = bfloat(float(mlx_silu_bf(g)) * float(u));
}

kernel void qwen4_hc_inject_norm(
    const device bfloat* H [[buffer(0)]],
    const device bfloat* X [[buffer(1)]],
    const device bfloat* INJ [[buffer(2)]],
    const device bfloat* W [[buffer(3)]],
    device bfloat* H_OUT [[buffer(4)]],
    device bfloat* N_OUT [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int row = int(tg_pos.x);
  const int r = row >> 2;
  const int c = row & 3;
  const int j0 = int(tid) * 8;
  const device bfloat* hp = H + size_t(row) * 2048 + j0;
  const device bfloat* xp = X + size_t(r) * 2048 + j0;
  const device bfloat* wp = W + size_t(c) * 2048 + j0;
  device bfloat* hout = H_OUT + size_t(row) * 2048 + j0;
  device bfloat* nout = N_OUT + size_t(row) * 2048 + j0;
  const float inj = float(INJ[row]);

  float ss = 0.0f;
  float vals[8];
  #pragma clang loop unroll(full)
  for (int e = 0; e < 8; ++e) {
    const bfloat prod = bfloat(float(xp[e]) * inj);
    const bfloat h_new = bfloat(float(hp[e]) + float(prod));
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
    inv_rms = rsqrt(total / 2048.0f + 1e-6f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = inv_rms;
  #pragma clang loop unroll(full)
  for (int e = 0; e < 8; ++e) {
    nout[e] = bfloat(float(bfloat(vals[e] * scale)) * float(wp[e]));
  }
}

kernel void qwen4_gdn_packed_hist(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device bfloat* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device bfloat* y [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant int& T [[buffer(8)]],
    constant int& save_hist [[buffer(9)]],
    uint3 tpig [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int Hk = 16;
  constexpr int Hv = 32;
  constexpr int Dk = 128;
  constexpr int Dv = 128;
  constexpr int lanes_per_row = 4;
  constexpr int rows_per_simdgroup = 8;
  constexpr int values_per_lane = 32;
  constexpr int partials_per_lane = 8;

  const uint hv_idx = tpig.z;
  const uint hk_idx = hv_idx >> 1;
  const uint row_in_sg = lane >> 2;
  const uint lane_in_row = lane & 3u;
  const uint dv_idx = tpig.y * rows_per_simdgroup + row_in_sg;

  auto q_ = q + hk_idx * Dk + lane_in_row * values_per_lane;
  auto k_ = k + hk_idx * Dk + lane_in_row * values_per_lane;
  auto v_ = v + hv_idx * Dv;
  y += hv_idx * Dv;

  auto i_state = state_in + (size_t(hv_idx) * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
  const size_t state_stride = size_t(Hv) * Dv * Dk;
  auto h_state = state_out + (size_t(hv_idx) * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

  float state[values_per_lane];
  for (int i = 0; i < values_per_lane; ++i) {
    state[i] = i_state[i];
  }

  auto g_ = g;
  auto beta_ = beta;
  for (int t = 0; t < T; ++t) {
    const float gt = g_[hv_idx];
    float part[partials_per_lane];
    for (int pb = 0; pb < partials_per_lane; ++pb) {
      float acc = 0.0f;
      for (int i = 0; i < 4; ++i) {
        const int e = pb * 4 + i;
        state[e] = state[e] * gt;
        acc += state[e] * float(k_[e]);
      }
      part[pb] = acc;
    }
    float kv_mem =
        ((part[0] + part[1]) + (part[2] + part[3])) +
        ((part[4] + part[5]) + (part[6] + part[7]));
    kv_mem += simd_shuffle_xor(kv_mem, 1);
    kv_mem += simd_shuffle_xor(kv_mem, 2);

    const float delta = (float(v_[dv_idx]) - kv_mem) * float(beta_[hv_idx]);

    for (int pb = 0; pb < partials_per_lane; ++pb) {
      float acc = 0.0f;
      for (int i = 0; i < 4; ++i) {
        const int e = pb * 4 + i;
        state[e] = state[e] + float(k_[e]) * delta;
        acc += state[e] * float(q_[e]);
      }
      part[pb] = acc;
    }
    float out =
        ((part[0] + part[1]) + (part[2] + part[3])) +
        ((part[4] + part[5]) + (part[6] + part[7]));
    out += simd_shuffle_xor(out, 1);
    out += simd_shuffle_xor(out, 2);
    if (lane_in_row == 0) {
      y[dv_idx] = bfloat(out);
    }

    if (save_hist) {
      for (int i = 0; i < values_per_lane; ++i) {
        h_state[i] = state[i];
      }
      h_state += state_stride;
    }

    q_ += Hk * Dk;
    k_ += Hk * Dk;
    v_ += Hv * Dv;
    y += Hv * Dv;
    g_ += Hv;
    beta_ += Hv;
  }
  if (!save_hist) {
    for (int i = 0; i < values_per_lane; ++i) {
      h_state[i] = state[i];
    }
  }
}

kernel void qwen4_gdn_rms_norm_gated(
    const device bfloat* OUT_IN [[buffer(0)]],
    const device bfloat* QKVZ [[buffer(1)]],
    const device bfloat* W [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int row = int(tg_pos.x);  // t * 32 + hv
  const int t = row >> 5;
  const int hv = row & 31;
  const int base_c = int(lane) * 4;
  const device bfloat* xp = OUT_IN + size_t(row) * 128 + base_c;
  const device bfloat* zp = QKVZ + size_t(t) * 12288 + 8192 + size_t(hv) * 128 + base_c;
  const device bfloat* wp = W + base_c;
  device bfloat* yp = Y + size_t(row) * 128 + base_c;

  float vals[4];
  float ss = 0.0f;
  #pragma clang loop unroll(full)
  for (int e = 0; e < 4; ++e) {
    const float v = float(xp[e]);
    vals[e] = v;
    ss += v * v;
  }
  const float inv = rsqrt(simd_sum(ss) / 128.0f + 1e-6f);
  #pragma clang loop unroll(full)
  for (int e = 0; e < 4; ++e) {
    const float normed = float(bfloat(vals[e] * inv)) * float(wp[e]);
    const float zf = float(zp[e]);
    const float ey = 1.0f / (1.0f + metal::precise::exp(metal::abs(zf)));
    const float sig = (zf < 0.0f) ? ey : (1.0f - ey);
    yp[e] = bfloat(float(bfloat(normed)) * sig);
  }
}

inline uint32_t qsa_float_to_ordered_u32(float v) {
  if (v == 0.0f) {
    v = 0.0f;
  }
  const uint32_t u = as_type<uint32_t>(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

kernel void qwen4_qsa_idx_score(
    const device float* IQ [[buffer(0)]],
    const device bfloat* IDX_VALS [[buffer(1)]],
    const device int* N_COMPLETE [[buffer(2)]],
    const device bfloat* PARTIAL_BLK_K [[buffer(3)]],
    device float* SCORES [[buffer(4)]],
    constant int& S [[buffer(5)]],
    constant int& n_blocks [[buffer(6)]],
    constant int& has_tree_partial [[buffer(7)]],
    constant int& base_partial_blk [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int j = int(tg_pos.x) * 8 + int(sg);
  const int s_i = int(tg_pos.y);
  if (j >= n_blocks || s_i >= S) {
    return;
  }
  if (j >= N_COMPLETE[s_i]) {
    if (lane == 0) {
      SCORES[size_t(s_i) * n_blocks + j] = -INFINITY;
    }
    return;
  }
  // r = 4: complete block j key lives at row 3 + 4 * j; tree boundary allows up to 2 extra blocks.
  const device bfloat4* kp4 =
      (has_tree_partial && j >= base_partial_blk && j < base_partial_blk + 2)
      ? (const device bfloat4*)(PARTIAL_BLK_K + (size_t(s_i) * 2 + size_t(j - base_partial_blk)) * 128)
      : (const device bfloat4*)(IDX_VALS + size_t(3 + 4 * j) * 128);
  const bfloat4 kv = kp4[lane];
  const float k0 = float(kv[0]), k1 = float(kv[1]), k2 = float(kv[2]), k3 = float(kv[3]);
  float sum_relu = 0.0f;
  #pragma clang loop unroll(full)
  for (int h = 0; h < 4; ++h) {
    const device float4* qp4 = (const device float4*)(IQ + (size_t(h) * S + size_t(s_i)) * 128);
    const float4 qv = qp4[lane];
    const float dot = simd_sum((qv[0] * k0 + qv[1] * k1) + (qv[2] * k2 + qv[3] * k3));
    sum_relu += max(0.0f, dot);
  }
  if (lane == 0) {
    SCORES[size_t(s_i) * n_blocks + j] = sum_relu * 0.08838834764831845f;
  }
}

kernel void qwen4_qsa_idx_top512(
    const device float* SCORES [[buffer(0)]],
    const device int* N_COMPLETE [[buffer(1)]],
    device int* TOP_BLK [[buffer(2)]],
    constant int& n_blocks [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int K_TOP = 512;
  const int s_i = int(tg_pos.x);
  const int nc_raw = N_COMPLETE[s_i];
  const int nc = min(nc_raw, n_blocks);
  device int* out_row = TOP_BLK + size_t(s_i) * (K_TOP + 1);
  if (nc <= K_TOP) {
    for (int j = int(tid); j < K_TOP; j += 256) {
      out_row[j] = (j < nc) ? j : -1;
    }
    if (tid == 0) {
      out_row[K_TOP] = nc_raw;
    }
    return;
  }

  const device float* row = SCORES + size_t(s_i) * n_blocks;
  threadgroup atomic_uint hist[256];
  threadgroup uint32_t tg_prefix;
  threadgroup uint32_t tg_mask;
  threadgroup int tg_rem;
  if (tid == 0) {
    tg_prefix = 0u;
    tg_mask = 0u;
    tg_rem = K_TOP;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int pass = 0; pass < 4; ++pass) {
    const uint shift = uint(24 - pass * 8);
    const uint32_t pref = tg_prefix;
    const uint32_t pmask = tg_mask;
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int j = int(tid); j < nc; j += 256) {
      const uint32_t key = qsa_float_to_ordered_u32(row[j]);
      if ((key & pmask) == pref) {
        const uint bucket = (key >> shift) & 0xffu;
        atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
      int rem = tg_rem;
      for (int b = 255; b >= 0; --b) {
        const int c = int(atomic_load_explicit(&hist[b], memory_order_relaxed));
        if (c >= rem) {
          tg_prefix = pref | (uint32_t(b) << shift);
          tg_mask = pmask | (0xffu << shift);
          tg_rem = rem;
          break;
        }
        rem -= c;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint32_t thresh = tg_prefix;
  threadgroup uint tg_sg[8];
  threadgroup uint tg_sg_off[8];
  threadgroup uint tg_total_gt;
  threadgroup uint tg_cur_ties;
  threadgroup uint tg_cur_out;

  uint local_gt = 0u;
  for (int j = int(tid); j < nc; j += 256) {
    if (qsa_float_to_ordered_u32(row[j]) > thresh) {
      local_gt += 1u;
    }
  }
  const uint sg_gt = simd_sum(local_gt);
  if (lane == 0u) {
    tg_sg[sg] = sg_gt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint total = 0u;
    for (int s = 0; s < 8; ++s) {
      total += tg_sg[s];
    }
    tg_total_gt = total;
    tg_cur_ties = 0u;
    tg_cur_out = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_gt = tg_total_gt;
  const uint tie_quota = (total_gt < uint(K_TOP)) ? (uint(K_TOP) - total_gt) : 0u;
  uint cur_ties = 0u;
  uint cur_out = 0u;
  for (int base = 0; base < nc && cur_out < uint(K_TOP); base += 256) {
    const int j = base + int(tid);
    uint is_gt = 0u;
    uint is_tie = 0u;
    if (j < nc) {
      const uint32_t key = qsa_float_to_ordered_u32(row[j]);
      is_gt = (key > thresh) ? 1u : 0u;
      is_tie = (key == thresh) ? 1u : 0u;
    }

    const uint tie_lane_off = simd_prefix_exclusive_sum(is_tie);
    const uint tie_sg_sum = simd_sum(is_tie);
    if (lane == 0u) {
      tg_sg[sg] = tie_sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint run = 0u;
      for (int s = 0; s < 8; ++s) {
        tg_sg_off[s] = run;
        run += tg_sg[s];
      }
      tg_cur_ties = cur_ties + run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tie_rank = cur_ties + tg_sg_off[sg] + tie_lane_off;
    const uint take = (is_gt != 0u || (is_tie != 0u && tie_rank < tie_quota)) ? 1u : 0u;

    const uint take_lane_off = simd_prefix_exclusive_sum(take);
    const uint take_sg_sum = simd_sum(take);
    if (lane == 0u) {
      tg_sg[sg] = take_sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint run = 0u;
      for (int s = 0; s < 8; ++s) {
        tg_sg_off[s] = run;
        run += tg_sg[s];
      }
      tg_cur_out = cur_out + run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (take != 0u) {
      const uint pos = cur_out + tg_sg_off[sg] + take_lane_off;
      if (pos < uint(K_TOP)) {
        out_row[pos] = j;
      }
    }
    cur_ties = tg_cur_ties;
    cur_out = tg_cur_out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    out_row[K_TOP] = nc_raw;
  }
}

kernel void qwen4_qsa_sparse_attn_splitk(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* KV_K [[buffer(1)]],
    const device bfloat* KV_V [[buffer(2)]],
    const device int* TOP_BLK [[buffer(3)]],
    const device int* Q_END [[buffer(4)]],
    const device int* DEPTH [[buffer(5)]],
    const device ushort* ANC_MASK [[buffer(6)]],
    device float* O_PART [[buffer(7)]],
    device float* ML_PART [[buffer(8)]],
    constant int& S [[buffer(9)]],
    constant int& kv_alloc [[buffer(10)]],
    constant int& kv_len [[buffer(11)]],
    constant int& base_offset [[buffer(12)]],
    constant int& tree_mode [[buffer(13)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int K_TOP = 512;
  constexpr float SCALE_LOG2E = 0.0625f * M_LOG2E_F;
  const int s_i = int(tg_pos.x);
  const int kv_h = int(tg_pos.y);
  const int split = int(tg_pos.z);
  const int h = kv_h * 8 + int(sg);
  const int d0 = int(lane) * 8;

  const device bfloat4* qp4 =
      (const device bfloat4*)(Q + (size_t(h) * S + size_t(s_i)) * 256 + d0);
  const bfloat4 qv0 = qp4[0];
  const bfloat4 qv1 = qp4[1];
  float qr[8];
  qr[0] = float(qv0[0]); qr[1] = float(qv0[1]); qr[2] = float(qv0[2]); qr[3] = float(qv0[3]);
  qr[4] = float(qv1[0]); qr[5] = float(qv1[1]); qr[6] = float(qv1[2]); qr[7] = float(qv1[3]);

  float oreg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float m_val = -FLT_MAX;
  float l_val = 0.0f;

  const device bfloat* kh_base = KV_K + size_t(kv_h) * size_t(kv_alloc) * 256 + d0;
  const device bfloat* vh_base = KV_V + size_t(kv_h) * size_t(kv_alloc) * 256 + d0;
  const device int* blk_row = TOP_BLK + size_t(s_i) * (K_TOP + 1);
  const int tok_lim = tree_mode ? base_offset : min(kv_len, Q_END[s_i] + 1);
  const int slot_start = split * 64;
  const int slot_end = (split == 7) ? (K_TOP + 1) : (slot_start + 64);

  for (int slot = slot_start; slot < slot_end; ++slot) {
    const int blk = blk_row[slot];
    if (blk < 0) {
      continue;
    }
    const int t_start = blk * 4;
    if (t_start >= tok_lim) {
      continue;
    }
    const int t_end = min(t_start + 4, tok_lim);
    for (int tok = t_start; tok < t_end; ++tok) {
      const device bfloat4* kp4 = (const device bfloat4*)(kh_base + size_t(tok) * 256);
      const bfloat4 k0 = kp4[0];
      const bfloat4 k1 = kp4[1];
      float dot = (qr[0] * float(k0[0]) + qr[1] * float(k0[1]))
                + (qr[2] * float(k0[2]) + qr[3] * float(k0[3]))
                + (qr[4] * float(k1[0]) + qr[5] * float(k1[1]))
                + (qr[6] * float(k1[2]) + qr[7] * float(k1[3]));
      const float s_log2 = simd_sum(dot) * SCALE_LOG2E;
      float p = 0.0f;
      if (l_val == 0.0f) {
        m_val = s_log2;
        l_val = 1.0f;
        p = 1.0f;
      } else if (s_log2 > m_val) {
        const float corr = metal::precise::exp2(m_val - s_log2);
        #pragma clang loop unroll(full)
        for (int e = 0; e < 8; ++e) {
          oreg[e] *= corr;
        }
        l_val = l_val * corr + 1.0f;
        m_val = s_log2;
        p = 1.0f;
      } else {
        p = metal::precise::exp2(s_log2 - m_val);
        l_val += p;
      }
      const device bfloat4* vp4 = (const device bfloat4*)(vh_base + size_t(tok) * 256);
      const bfloat4 v0 = vp4[0];
      const bfloat4 v1 = vp4[1];
      oreg[0] = fma(p, float(v0[0]), oreg[0]);
      oreg[1] = fma(p, float(v0[1]), oreg[1]);
      oreg[2] = fma(p, float(v0[2]), oreg[2]);
      oreg[3] = fma(p, float(v0[3]), oreg[3]);
      oreg[4] = fma(p, float(v1[0]), oreg[4]);
      oreg[5] = fma(p, float(v1[1]), oreg[5]);
      oreg[6] = fma(p, float(v1[2]), oreg[6]);
      oreg[7] = fma(p, float(v1[3]), oreg[7]);
    }
  }

  if (tree_mode && split == 7) {
    const ushort anc = ANC_MASK[s_i];
    const int nc = blk_row[K_TOP];
    for (int r = 0; r < S; ++r) {
      if ((anc & ushort(1u << r)) == 0u) {
        continue;
      }
      const int blk_r = (base_offset + DEPTH[r]) >> 2;
      bool allowed = (blk_r == nc);
      if (!allowed) {
        for (int bi = 0; bi < K_TOP; ++bi) {
          if (blk_row[bi] == blk_r) {
            allowed = true;
            break;
          }
        }
      }
      if (!allowed) {
        continue;
      }
      const int tok = base_offset + r;
      const device bfloat4* kp4 = (const device bfloat4*)(kh_base + size_t(tok) * 256);
      const bfloat4 k0 = kp4[0];
      const bfloat4 k1 = kp4[1];
      float dot = (qr[0] * float(k0[0]) + qr[1] * float(k0[1]))
                + (qr[2] * float(k0[2]) + qr[3] * float(k0[3]))
                + (qr[4] * float(k1[0]) + qr[5] * float(k1[1]))
                + (qr[6] * float(k1[2]) + qr[7] * float(k1[3]));
      const float s_log2 = simd_sum(dot) * SCALE_LOG2E;
      float p = 0.0f;
      if (l_val == 0.0f) {
        m_val = s_log2;
        l_val = 1.0f;
        p = 1.0f;
      } else if (s_log2 > m_val) {
        const float corr = metal::precise::exp2(m_val - s_log2);
        #pragma clang loop unroll(full)
        for (int e = 0; e < 8; ++e) {
          oreg[e] *= corr;
        }
        l_val = l_val * corr + 1.0f;
        m_val = s_log2;
        p = 1.0f;
      } else {
        p = metal::precise::exp2(s_log2 - m_val);
        l_val += p;
      }
      const device bfloat4* vp4 = (const device bfloat4*)(vh_base + size_t(tok) * 256);
      const bfloat4 v0 = vp4[0];
      const bfloat4 v1 = vp4[1];
      oreg[0] = fma(p, float(v0[0]), oreg[0]);
      oreg[1] = fma(p, float(v0[1]), oreg[1]);
      oreg[2] = fma(p, float(v0[2]), oreg[2]);
      oreg[3] = fma(p, float(v0[3]), oreg[3]);
      oreg[4] = fma(p, float(v1[0]), oreg[4]);
      oreg[5] = fma(p, float(v1[1]), oreg[5]);
      oreg[6] = fma(p, float(v1[2]), oreg[6]);
      oreg[7] = fma(p, float(v1[3]), oreg[7]);
    }
  }

  const size_t part_idx = (size_t(s_i) * 16 + size_t(h)) * 8 + size_t(split);
  device float* op = O_PART + part_idx * 256 + d0;
  #pragma clang loop unroll(full)
  for (int e = 0; e < 8; ++e) {
    op[e] = oreg[e];
  }
  if (lane == 0) {
    ML_PART[part_idx * 2 + 0] = m_val;
    ML_PART[part_idx * 2 + 1] = l_val;
  }
}

kernel void qwen4_qsa_splitk_reduce_gate(
    const device float* O_PART [[buffer(0)]],
    const device float* ML_PART [[buffer(1)]],
    const device bfloat* GATE [[buffer(2)]],
    device bfloat* OUT [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int s_i = int(tg_pos.x) >> 4;
  const int h = int(tg_pos.x) & 15;
  const int d0 = int(lane) * 8;
  const size_t base_ml = (size_t(s_i) * 16 + size_t(h)) * 8;

  float ms[8];
  float ls[8];
  float m_max = -FLT_MAX;
  #pragma clang loop unroll(full)
  for (int sp = 0; sp < 8; ++sp) {
    ms[sp] = ML_PART[(base_ml + sp) * 2 + 0];
    ls[sp] = ML_PART[(base_ml + sp) * 2 + 1];
    if (ls[sp] > 0.0f && ms[sp] > m_max) {
      m_max = ms[sp];
    }
  }
  float ws[8];
  float l_tot = 0.0f;
  #pragma clang loop unroll(full)
  for (int sp = 0; sp < 8; ++sp) {
    const float w = (ls[sp] > 0.0f) ? metal::precise::exp2(ms[sp] - m_max) : 0.0f;
    ws[sp] = w;
    l_tot += w * ls[sp];
  }
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int sp = 0; sp < 8; ++sp) {
    const float w = ws[sp];
    if (w == 0.0f) {
      continue;
    }
    const device float* op = O_PART + (base_ml + sp) * 256 + d0;
    #pragma clang loop unroll(full)
    for (int e = 0; e < 8; ++e) {
      o[e] = fma(w, op[e], o[e]);
    }
  }
  const size_t g_off = size_t(s_i) * 4096 + size_t(h) * 256 + d0;
  const device bfloat* gp = GATE + g_off;
  device bfloat* outp = OUT + g_off;
  #pragma clang loop unroll(full)
  for (int e = 0; e < 8; ++e) {
    const bfloat ob = bfloat(o[e] * inv_l);
    outp[e] = bfloat(float(ob) * float(mlx_sigmoid_bf(gp[e])));
  }
}

kernel void qwen4_gdn_conv_qknorm_tree(
    const device bfloat* CSTATE [[buffer(0)]],
    const device bfloat* QKVZ [[buffer(1)]],
    const device bfloat* CW [[buffer(2)]],
    const device int* CONV_IDX [[buffer(3)]],
    device bfloat* Q_OUT [[buffer(4)]],
    device bfloat* K_OUT [[buffer(5)]],
    device bfloat* V_OUT [[buffer(6)]],
    device bfloat* RING_OUT [[buffer(7)]],
    constant int& S [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr float INV_SCALE = 0.08838834764831845f;
  constexpr float RMS_EPS = 1e-6f * INV_SCALE * INV_SCALE;
  const int h = int(tg_pos.x);
  if (h >= 64) {
    return;
  }

  int c[4];
  float w0[4], w1[4], w2[4], w3[4];
  #pragma clang loop unroll(full)
  for (int e = 0; e < 4; ++e) {
    int ch = h * 128 + int(lane) * 4 + e;
    c[e] = ch;
    w0[e] = float(CW[ch * 4 + 0]);
    w1[e] = float(CW[ch * 4 + 1]);
    w2[e] = float(CW[ch * 4 + 2]);
    w3[e] = float(CW[ch * 4 + 3]);
    RING_OUT[ch] = CSTATE[ch];
    RING_OUT[8192 + ch] = CSTATE[8192 + ch];
    RING_OUT[2 * 8192 + ch] = CSTATE[2 * 8192 + ch];
    for (int s = 0; s < S; ++s) {
      RING_OUT[size_t(3 + s) * 8192 + ch] = QKVZ[size_t(s) * 12288 + ch];
    }
  }
  // Ensure RING_OUT writes are visible to this same SIMD group (single-TG per head).
  simdgroup_barrier(mem_flags::mem_device);

  for (int s = 0; s < S; ++s) {
    const int i0 = CONV_IDX[s * 4 + 0];
    const int i1 = CONV_IDX[s * 4 + 1];
    const int i2 = CONV_IDX[s * 4 + 2];
    const int i3 = CONV_IDX[s * 4 + 3];
    float val[4];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (int e = 0; e < 4; ++e) {
      const int ch = c[e];
      const float x0 = float(RING_OUT[size_t(i0) * 8192 + ch]);
      const float x1 = float(RING_OUT[size_t(i1) * 8192 + ch]);
      const float x2 = float(RING_OUT[size_t(i2) * 8192 + ch]);
      const float x3 = float(RING_OUT[size_t(i3) * 8192 + ch]);
      const float rc = x0 * w0[e] + x1 * w1[e] + x2 * w2[e] + x3 * w3[e];
      const bfloat rc_t = bfloat(rc);
      const float v = float(rc_t) * float(mlx_sigmoid_bf(rc_t));
      val[e] = float(bfloat(v));
      sq += val[e] * val[e];
    }

    if (h < 32) {
      const float sum_sq = simd_sum(sq);
      const float rms = rsqrt(sum_sq / 128.0f + RMS_EPS);
      const float scale = float(bfloat(h < 16 ? (INV_SCALE * INV_SCALE) : INV_SCALE));
      if (h < 16) {
        const size_t base = (size_t(s) * 16 + h) * 128 + int(lane) * 4;
        #pragma clang loop unroll(full)
        for (int e = 0; e < 4; ++e) {
          Q_OUT[base + e] = bfloat(float(bfloat(val[e] * rms)) * scale);
        }
      } else {
        const size_t base = (size_t(s) * 16 + (h - 16)) * 128 + int(lane) * 4;
        #pragma clang loop unroll(full)
        for (int e = 0; e < 4; ++e) {
          K_OUT[base + e] = bfloat(float(bfloat(val[e] * rms)) * scale);
        }
      }
    } else {
      const size_t base = (size_t(s) * 32 + (h - 32)) * 128 + int(lane) * 4;
      #pragma clang loop unroll(full)
      for (int e = 0; e < 4; ++e) {
        V_OUT[base + e] = bfloat(val[e]);
      }
    }
  }
}

kernel void qwen4_gdn_packed_hist_tree(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device bfloat* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    const device int* parent [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    device float* state_out [[buffer(8)]],
    constant int& T [[buffer(9)]],
    uint3 tpig [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int Hk = 16;
  constexpr int Hv = 32;
  constexpr int Dk = 128;
  constexpr int Dv = 128;
  constexpr int rows_per_simdgroup = 8;
  constexpr int values_per_lane = 32;
  constexpr int partials_per_lane = 8;

  const uint hv_idx = tpig.z;
  const uint hk_idx = hv_idx >> 1;
  const uint row_in_sg = lane >> 2;
  const uint lane_in_row = lane & 3u;
  const uint dv_idx = tpig.y * rows_per_simdgroup + row_in_sg;

  auto q_ = q + hk_idx * Dk + lane_in_row * values_per_lane;
  auto k_ = k + hk_idx * Dk + lane_in_row * values_per_lane;
  auto v_ = v + hv_idx * Dv;
  y += hv_idx * Dv;

  const size_t state_stride = size_t(Hv) * Dv * Dk;
  const size_t row_off = (size_t(hv_idx) * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
  auto i_state = state_in + row_off;
  auto h_base = state_out + row_off;

  float state[values_per_lane];
  for (int i = 0; i < values_per_lane; ++i) {
    state[i] = i_state[i];
  }

  auto g_ = g;
  auto beta_ = beta;
  for (int t = 0; t < T; ++t) {
    if (t > 0) {
      const int p = parent[t];
      // Stay register-hot along linear DFS segments; reload only on branch jumps.
      if (p != t - 1) {
        const device float* src = (p < 0) ? i_state : (h_base + size_t(p) * state_stride);
        for (int i = 0; i < values_per_lane; ++i) {
          state[i] = src[i];
        }
      }
    }
    const float gt = g_[hv_idx];
    float part[partials_per_lane];
    for (int pb = 0; pb < partials_per_lane; ++pb) {
      float acc = 0.0f;
      for (int i = 0; i < 4; ++i) {
        const int e = pb * 4 + i;
        state[e] = state[e] * gt;
        acc += state[e] * float(k_[e]);
      }
      part[pb] = acc;
    }
    float kv_mem =
        ((part[0] + part[1]) + (part[2] + part[3])) +
        ((part[4] + part[5]) + (part[6] + part[7]));
    kv_mem += simd_shuffle_xor(kv_mem, 1);
    kv_mem += simd_shuffle_xor(kv_mem, 2);

    const float delta = (float(v_[dv_idx]) - kv_mem) * float(beta_[hv_idx]);

    for (int pb = 0; pb < partials_per_lane; ++pb) {
      float acc = 0.0f;
      for (int i = 0; i < 4; ++i) {
        const int e = pb * 4 + i;
        state[e] = state[e] + float(k_[e]) * delta;
        acc += state[e] * float(q_[e]);
      }
      part[pb] = acc;
    }
    float out =
        ((part[0] + part[1]) + (part[2] + part[3])) +
        ((part[4] + part[5]) + (part[6] + part[7]));
    out += simd_shuffle_xor(out, 1);
    out += simd_shuffle_xor(out, 2);
    if (lane_in_row == 0) {
      y[dv_idx] = bfloat(out);
    }

    device float* dst = h_base + size_t(t) * state_stride;
    for (int i = 0; i < values_per_lane; ++i) {
      dst[i] = state[i];
    }

    q_ += Hk * Dk;
    k_ += Hk * Dk;
    v_ += Hv * Dv;
    y += Hv * Dv;
    g_ += Hv;
    beta_ += Hv;
  }
}
"""

source: list[str] = [HEADER]

for rows in range(1, 17):
    routes = rows * 8
    chunk_r = min(rows, 8)

    # 1. Mask-aware compact route kernel
    source.append(f"""kernel void qwen4_route_{rows}(
    const device float* LOGITS [[buffer(0)]],
    const device uchar* ROW_MASK [[buffer(1)]],
    device int* EIDS [[buffer(2)]],
    device int* SRC [[buffer(3)]],
    device int* DST [[buffer(4)]],
    device float* WTS [[buffer(5)]],
    device int* RUNS [[buffer(6)]],
    device int* COUNT [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
  constexpr int R = {rows};
  constexpr int ROUTES = {routes};
  threadgroup int tok_exp[16 * 8];
  threadgroup float tok_w[16 * 8];

  for (int s = int(sg); s < R; s += 8) {{
    if (ROW_MASK[s] == 0) {{
      if (lane == 0) {{
        for (int k = 0; k < 8; ++k) {{
          tok_exp[s * 8 + k] = 256;
          tok_w[s * 8 + k] = 0.0f;
        }}
      }}
      continue;
    }}
    float vals[8];
    int eids[8];
    const int base = s * 256;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {{
      int eid = j * 32 + int(lane);
      vals[j] = LOGITS[base + eid];
      eids[j] = eid;
    }}
    float top_v[8];
    int top_i[8];
    for (int k = 0; k < 8; ++k) {{
      float best_v = vals[0];
      int best_e = eids[0];
      #pragma clang loop unroll(full)
      for (int j = 1; j < 8; ++j) {{
        if (vals[j] > best_v || (vals[j] == best_v && eids[j] < best_e)) {{
          best_v = vals[j];
          best_e = eids[j];
        }}
      }}
      #pragma clang loop unroll(full)
      for (int off = 1; off <= 16; off <<= 1) {{
        float ov = simd_shuffle_xor(best_v, ushort(off));
        int oe = simd_shuffle_xor(best_e, ushort(off));
        if (ov > best_v || (ov == best_v && oe < best_e)) {{
          best_v = ov;
          best_e = oe;
        }}
      }}
      top_v[k] = best_v;
      top_i[k] = best_e;
      #pragma clang loop unroll(full)
      for (int j = 0; j < 8; ++j) {{
        if (eids[j] == best_e) {{
          vals[j] = -3.4028234e38f;
        }}
      }}
    }}
    if (lane == 0) {{
      const float mxv = top_v[0];
      float ex[8];
      #pragma clang loop unroll(full)
      for (int k = 0; k < 8; ++k) {{
        ex[k] = metal::fast::exp(top_v[k] - mxv);
      }}
      const float s0 = ((ex[0] + ex[1]) + ex[2]) + ex[3];
      const float s1 = ((ex[4] + ex[5]) + ex[6]) + ex[7];
      const float inv = 1.0f / (s0 + s1);
      for (int k = 0; k < 8; ++k) {{
        tok_exp[s * 8 + k] = top_i[k];
        tok_w[s * 8 + k] = ex[k] * inv;
      }}
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup int sorted_e[16 * 8];
  if (int(tid) < ROUTES) {{
    const int mine = tok_exp[tid];
    int pos = 0;
    for (int r = 0; r < ROUTES; ++r) {{
      const int other = tok_exp[r];
      pos += (other < mine || (other == mine && r < int(tid))) ? 1 : 0;
    }}
    sorted_e[pos] = mine;
    EIDS[pos] = mine;
    SRC[pos] = int(tid) >> 3;
    DST[pos] = int(tid);
    WTS[tid] = tok_w[tid];
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {{
    int nu = 0;
    int active = 0;
    int i = 0;
    while (i < ROUTES && sorted_e[i] < 256) {{
      const int e = sorted_e[i];
      int j = i + 1;
      while (j < ROUTES && sorted_e[j] == e) {{
        ++j;
      }}
      RUNS[nu * 3 + 0] = e;
      RUNS[nu * 3 + 1] = i;
      RUNS[nu * 3 + 2] = j - i;
      active += (j - i);
      ++nu;
      i = j;
    }}
    COUNT[0] = nu;
    COUNT[1] = active;
  }}
}}
""")

    # 1b. Standalone 1-TG SGATE kernel (pipelined alongside affine_qmv_mma for rows>=4)
    source.append(f"""kernel void qwen4_sgate_{rows}(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* SGATE_W [[buffer(1)]],
    device bfloat* SGATE [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]]) {{
  constexpr int R = {rows};
  constexpr int CR = {chunk_r};
  for (int r0 = 0; r0 < R; r0 += CR) {{
    const int nr = min(CR, R - r0);
    float acc[CR];
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      acc[v] = 0.0f;
    }}
    for (int k0 = 0; k0 < 2048; k0 += 256) {{
      const int k = k0 + int(lane) * 8;
      const device bfloat* wp = SGATE_W + k;
      float w[8];
      #pragma clang loop unroll(full)
      for (int e = 0; e < 8; ++e) {{
        w[e] = float(wp[e]);
      }}
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        const int rv = min(r0 + v, R - 1);
        const device bfloat* xp = X + size_t(rv) * 2048 + k;
        #pragma clang loop unroll(full)
        for (int e = 0; e < 8; ++e) {{
          acc[v] = fma(float(xp[e]), w[e], acc[v]);
        }}
      }}
    }}
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      const float s = simd_sum(acc[v]);
      if (lane == 0 && v < nr) {{
        SGATE[r0 + v] = bfloat(s);
      }}
    }}
  }}
}}
""")

    # 2. Shared expert gate+up+SwiGLU (8-bit) + sgate:
    #    rows==1 -> exact qmv_fast_impl (grid=(1,129,1), tg=(32,4,1))
    #    rows>=2 -> exact qmv_wide_impl<kl=8> (grid=(1,65,1), tg=(32,2,1))
    if rows == 1:
        source.append(f"""kernel void qwen4_shared_gu_sgate_{rows}(
    const device bfloat* X [[buffer(0)]],
    const device uint32_t* SGU_W [[buffer(1)]],
    const device bfloat* SGU_S [[buffer(2)]],
    const device bfloat* SGU_B [[buffer(3)]],
    const device bfloat* SGATE_W [[buffer(4)]],
    device bfloat* SH_INT [[buffer(5)]],
    device bfloat* SGATE [[buffer(6)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr int R = {rows};
  constexpr int CR = {chunk_r};
  if (int(tg_pos.y) == 128) {{
    if (sg != 0) {{
      return;
    }}
    for (int r0 = 0; r0 < R; r0 += CR) {{
      const int nr = min(CR, R - r0);
      float acc[CR];
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        acc[v] = 0.0f;
      }}
      for (int k0 = 0; k0 < 2048; k0 += 256) {{
        const int k = k0 + int(lane) * 8;
        const device bfloat* wp = SGATE_W + k;
        float w[8];
        #pragma clang loop unroll(full)
        for (int e = 0; e < 8; ++e) {{
          w[e] = float(wp[e]);
        }}
        #pragma clang loop unroll(full)
        for (int v = 0; v < CR; ++v) {{
          const int rv = min(r0 + v, R - 1);
          const device bfloat* xp = X + size_t(rv) * 2048 + k;
          #pragma clang loop unroll(full)
          for (int e = 0; e < 8; ++e) {{
            acc[v] = fma(float(xp[e]), w[e], acc[v]);
          }}
        }}
      }}
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        const float s = simd_sum(acc[v]);
        if (lane == 0 && v < nr) {{
          SGATE[r0 + v] = bfloat(s);
        }}
      }}
    }}
    return;
  }}

  const int out_row = int(tg_pos.y) * 4 + int(sg);
  const device uint2* gw_row = (const device uint2*)SGU_W + size_t(out_row) * 256;
  const device bfloat* gs_row = SGU_S + size_t(out_row) * 32;
  const device bfloat* gb_row = SGU_B + size_t(out_row) * 32;
  const device uint2* uw_row = (const device uint2*)SGU_W + size_t(512 + out_row) * 256;
  const device bfloat* us_row = SGU_S + size_t(512 + out_row) * 32;
  const device bfloat* ub_row = SGU_B + size_t(512 + out_row) * 32;

  for (int r0 = 0; r0 < R; r0 += CR) {{
    const int nr = min(CR, R - r0);
    float ag[CR];
    float au[CR];
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      ag[v] = 0.0f;
      au[v] = 0.0f;
    }}
    for (int k0 = 0; k0 < 2048; k0 += 256) {{
      const int k = k0 + int(lane) * 8;
      const int g = k >> 6;
      const uint2 gwp = gw_row[k >> 3];
      const float gsc = float(gs_row[g]);
      const float gbi = float(gb_row[g]);
      const float gf0 = float(gwp.x & 0xffu);
      const float gf1 = float((gwp.x >> 8) & 0xffu);
      const float gf2 = float((gwp.x >> 16) & 0xffu);
      const float gf3 = float((gwp.x >> 24) & 0xffu);
      const float gf4 = float(gwp.y & 0xffu);
      const float gf5 = float((gwp.y >> 8) & 0xffu);
      const float gf6 = float((gwp.y >> 16) & 0xffu);
      const float gf7 = float((gwp.y >> 24) & 0xffu);

      const uint2 uwp = uw_row[k >> 3];
      const float usc = float(us_row[g]);
      const float ubi = float(ub_row[g]);
      const float uf0 = float(uwp.x & 0xffu);
      const float uf1 = float((uwp.x >> 8) & 0xffu);
      const float uf2 = float((uwp.x >> 16) & 0xffu);
      const float uf3 = float((uwp.x >> 24) & 0xffu);
      const float uf4 = float(uwp.y & 0xffu);
      const float uf5 = float((uwp.y >> 8) & 0xffu);
      const float uf6 = float((uwp.y >> 16) & 0xffu);
      const float uf7 = float((uwp.y >> 24) & 0xffu);

      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        const int rv = min(r0 + v, R - 1);
        const device bfloat* xp = X + size_t(rv) * 2048 + k;
        const float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[2]), x3 = float(xp[3]);
        const float x4 = float(xp[4]), x5 = float(xp[5]), x6 = float(xp[6]), x7 = float(xp[7]);
        float sx = 0.0f;
        sx += x0; sx += x1; sx += x2; sx += x3; sx += x4; sx += x5; sx += x6; sx += x7;
        float gd = 0.0f;
        gd += x0 * gf0; gd += x1 * gf1; gd += x2 * gf2; gd += x3 * gf3;
        gd += x4 * gf4; gd += x5 * gf5; gd += x6 * gf6; gd += x7 * gf7;
        float ud = 0.0f;
        ud += x0 * uf0; ud += x1 * uf1; ud += x2 * uf2; ud += x3 * uf3;
        ud += x4 * uf4; ud += x5 * uf5; ud += x6 * uf6; ud += x7 * uf7;
        ag[v] += gsc * gd + sx * gbi;
        au[v] += usc * ud + sx * ubi;
      }}
    }}
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      const float gv = simd_sum(ag[v]);
      const float uv = simd_sum(au[v]);
      if (lane == 0 && v < nr) {{
        const bfloat silu_g = mlx_silu_bf(bfloat(gv));
        SH_INT[size_t(r0 + v) * 512 + out_row] = bfloat(float(silu_g) * float(bfloat(uv)));
      }}
    }}
  }}
}}
""")
    else:
        source.append(f"""kernel void qwen4_shared_gu_sgate_{rows}(
    const device bfloat* X [[buffer(0)]],
    const device uint32_t* SGU_W [[buffer(1)]],
    const device bfloat* SGU_S [[buffer(2)]],
    const device bfloat* SGU_B [[buffer(3)]],
    const device bfloat* SGATE_W [[buffer(4)]],
    device bfloat* SH_INT [[buffer(5)]],
    device bfloat* SGATE [[buffer(6)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr int R = {rows};
  constexpr int CR = {chunk_r};
  if (int(tg_pos.y) == 64) {{
    if (sg != 0) {{
      return;
    }}
    for (int r0 = 0; r0 < R; r0 += CR) {{
      const int nr = min(CR, R - r0);
      float acc[CR];
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        acc[v] = 0.0f;
      }}
      for (int k0 = 0; k0 < 2048; k0 += 256) {{
        const int k = k0 + int(lane) * 8;
        const device bfloat* wp = SGATE_W + k;
        float w[8];
        #pragma clang loop unroll(full)
        for (int e = 0; e < 8; ++e) {{
          w[e] = float(wp[e]);
        }}
        #pragma clang loop unroll(full)
        for (int v = 0; v < CR; ++v) {{
          const int rv = min(r0 + v, R - 1);
          const device bfloat* xp = X + size_t(rv) * 2048 + k;
          #pragma clang loop unroll(full)
          for (int e = 0; e < 8; ++e) {{
            acc[v] = fma(float(xp[e]), w[e], acc[v]);
          }}
        }}
      }}
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        const float s = simd_sum(acc[v]);
        if (lane == 0 && v < nr) {{
          SGATE[r0 + v] = bfloat(s);
        }}
      }}
    }}
    return;
  }}

  const int k_lane = int(lane) & 7;
  const int sg_row = int(lane) >> 3;
  const int out_row = int(tg_pos.y) * 8 + int(sg) * 4 + sg_row;
  const device uint2* gw_row = (const device uint2*)SGU_W + size_t(out_row) * 256;
  const device bfloat* gs_row = SGU_S + size_t(out_row) * 32;
  const device bfloat* gb_row = SGU_B + size_t(out_row) * 32;
  const device uint2* uw_row = (const device uint2*)SGU_W + size_t(512 + out_row) * 256;
  const device bfloat* us_row = SGU_S + size_t(512 + out_row) * 32;
  const device bfloat* ub_row = SGU_B + size_t(512 + out_row) * 32;

  for (int r0 = 0; r0 < R; r0 += CR) {{
    const int nr = min(CR, R - r0);
    float ag[CR];
    float au[CR];
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      ag[v] = 0.0f;
      au[v] = 0.0f;
    }}
    for (int g = k_lane; g < 32; g += 8) {{
      const float gsc = float(gs_row[g]);
      const float gbi = float(gb_row[g]);
      const float usc = float(us_row[g]);
      const float ubi = float(ub_row[g]);
      for (int sc = 0; sc < 8; ++sc) {{
        const int k0 = g * 64 + sc * 8;
        const uint2 gwp = gw_row[g * 8 + sc];
        const float gw0 = fma(gsc, float(gwp.x & 0xffu), gbi);
        const float gw1 = fma(gsc, float((gwp.x >> 8) & 0xffu), gbi);
        const float gw2 = fma(gsc, float((gwp.x >> 16) & 0xffu), gbi);
        const float gw3 = fma(gsc, float((gwp.x >> 24) & 0xffu), gbi);
        const float gw4 = fma(gsc, float(gwp.y & 0xffu), gbi);
        const float gw5 = fma(gsc, float((gwp.y >> 8) & 0xffu), gbi);
        const float gw6 = fma(gsc, float((gwp.y >> 16) & 0xffu), gbi);
        const float gw7 = fma(gsc, float((gwp.y >> 24) & 0xffu), gbi);

        const uint2 uwp = uw_row[g * 8 + sc];
        const float uw0 = fma(usc, float(uwp.x & 0xffu), ubi);
        const float uw1 = fma(usc, float((uwp.x >> 8) & 0xffu), ubi);
        const float uw2 = fma(usc, float((uwp.x >> 16) & 0xffu), ubi);
        const float uw3 = fma(usc, float((uwp.x >> 24) & 0xffu), ubi);
        const float uw4 = fma(usc, float(uwp.y & 0xffu), ubi);
        const float uw5 = fma(usc, float((uwp.y >> 8) & 0xffu), ubi);
        const float uw6 = fma(usc, float((uwp.y >> 16) & 0xffu), ubi);
        const float uw7 = fma(usc, float((uwp.y >> 24) & 0xffu), ubi);

        #pragma clang loop unroll(full)
        for (int v = 0; v < CR; ++v) {{
          const int rv = min(r0 + v, R - 1);
          const device bfloat* xc = X + size_t(rv) * 2048 + k0;
          const float x0 = float(xc[0]), x1 = float(xc[1]), x2 = float(xc[2]), x3 = float(xc[3]);
          const float x4 = float(xc[4]), x5 = float(xc[5]), x6 = float(xc[6]), x7 = float(xc[7]);
          float ga = 0.0f;
          ga = fma(x0, gw0, ga); ga = fma(x1, gw1, ga); ga = fma(x2, gw2, ga); ga = fma(x3, gw3, ga);
          ga = fma(x4, gw4, ga); ga = fma(x5, gw5, ga); ga = fma(x6, gw6, ga); ga = fma(x7, gw7, ga);
          float ua = 0.0f;
          ua = fma(x0, uw0, ua); ua = fma(x1, uw1, ua); ua = fma(x2, uw2, ua); ua = fma(x3, uw3, ua);
          ua = fma(x4, uw4, ua); ua = fma(x5, uw5, ua); ua = fma(x6, uw6, ua); ua = fma(x7, uw7, ua);
          ag[v] += ga;
          au[v] += ua;
        }}
      }}
    }}
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      ag[v] += simd_shuffle_down(ag[v], 4);
      ag[v] += simd_shuffle_down(ag[v], 2);
      ag[v] += simd_shuffle_down(ag[v], 1);
      au[v] += simd_shuffle_down(au[v], 4);
      au[v] += simd_shuffle_down(au[v], 2);
      au[v] += simd_shuffle_down(au[v], 1);
    }}
    if (k_lane == 0) {{
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        if (v < nr) {{
          const bfloat silu_g = mlx_silu_bf(bfloat(ag[v]));
          SH_INT[size_t(r0 + v) * 512 + out_row] = bfloat(float(silu_g) * float(bfloat(au[v])));
        }}
      }}
    }}
  }}
}}
""")

    # 3. Shared expert down projection (8-bit, K=512, N=2048, grid=(1,128,1), tg=(32,4,1))
    #    rows==1 -> exact qmv_fast_impl; rows>=2 -> exact qmv_wide_impl<kl=8>
    if rows == 1:
        source.append(f"""kernel void qwen4_shared_down_{rows}(
    const device bfloat* SH_INT [[buffer(0)]],
    const device uint32_t* SDN_W [[buffer(1)]],
    const device bfloat* SDN_S [[buffer(2)]],
    const device bfloat* SDN_B [[buffer(3)]],
    device bfloat* SH_OUT [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr int R = {rows};
  constexpr int CR = {chunk_r};
  const int out_row = int(tg_pos.y) * 16 + int(sg) * 4;
  for (int r0 = 0; r0 < R; r0 += CR) {{
    const int nr = min(CR, R - r0);
    float acc[CR][4];
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      #pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {{
        acc[v][r] = 0.0f;
      }}
    }}
    for (int k0 = 0; k0 < 512; k0 += 256) {{
      const int k = k0 + int(lane) * 8;
      const int g = k >> 6;
      float xv[CR][8];
      float xs[CR];
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        const int rv = min(r0 + v, R - 1);
        const device bfloat* xp = SH_INT + size_t(rv) * 512 + k;
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (int e = 0; e < 8; ++e) {{
          const float xe = float(xp[e]);
          xv[v][e] = xe;
          s += xe;
        }}
        xs[v] = s;
      }}
      #pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {{
        const size_t row_id = size_t(out_row + r);
        const uint2 wp = ((const device uint2*)SDN_W)[row_id * 64 + (k >> 3)];
        const float sc = float(SDN_S[row_id * 8 + g]);
        const float bi = float(SDN_B[row_id * 8 + g]);
        const float f0 = float(wp.x & 0xffu);
        const float f1 = float((wp.x >> 8) & 0xffu);
        const float f2 = float((wp.x >> 16) & 0xffu);
        const float f3 = float((wp.x >> 24) & 0xffu);
        const float f4 = float(wp.y & 0xffu);
        const float f5 = float((wp.y >> 8) & 0xffu);
        const float f6 = float((wp.y >> 16) & 0xffu);
        const float f7 = float((wp.y >> 24) & 0xffu);
        #pragma clang loop unroll(full)
        for (int v = 0; v < CR; ++v) {{
          float dot = 0.0f;
          dot += xv[v][0] * f0; dot += xv[v][1] * f1; dot += xv[v][2] * f2; dot += xv[v][3] * f3;
          dot += xv[v][4] * f4; dot += xv[v][5] * f5; dot += xv[v][6] * f6; dot += xv[v][7] * f7;
          acc[v][r] += sc * dot + xs[v] * bi;
        }}
      }}
    }}
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      #pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {{
        const float s = simd_sum(acc[v][r]);
        if (lane == 0 && v < nr) {{
          SH_OUT[size_t(r0 + v) * 2048 + out_row + r] = bfloat(s);
        }}
      }}
    }}
  }}
}}
""")
    else:
        source.append(f"""kernel void qwen4_shared_down_{rows}(
    const device bfloat* SH_INT [[buffer(0)]],
    const device uint32_t* SDN_W [[buffer(1)]],
    const device bfloat* SDN_S [[buffer(2)]],
    const device bfloat* SDN_B [[buffer(3)]],
    device bfloat* SH_OUT [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr int R = {rows};
  constexpr int CR = {chunk_r};
  const int k_lane = int(lane) & 7;
  const int sg_row = int(lane) >> 3;
  const int out_row = int(tg_pos.y) * 16 + int(sg) * 4 + sg_row;
  const device uint2* w_row = (const device uint2*)SDN_W + size_t(out_row) * 64;
  const float sc = float(SDN_S[size_t(out_row) * 8 + k_lane]);
  const float bi = float(SDN_B[size_t(out_row) * 8 + k_lane]);

  for (int r0 = 0; r0 < R; r0 += CR) {{
    const int nr = min(CR, R - r0);
    float result[CR];
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      result[v] = 0.0f;
    }}
    for (int sc_i = 0; sc_i < 8; ++sc_i) {{
      const int k0 = k_lane * 64 + sc_i * 8;
      const uint2 wp = w_row[k_lane * 8 + sc_i];
      const float w0 = fma(sc, float(wp.x & 0xffu), bi);
      const float w1 = fma(sc, float((wp.x >> 8) & 0xffu), bi);
      const float w2 = fma(sc, float((wp.x >> 16) & 0xffu), bi);
      const float w3 = fma(sc, float((wp.x >> 24) & 0xffu), bi);
      const float w4 = fma(sc, float(wp.y & 0xffu), bi);
      const float w5 = fma(sc, float((wp.y >> 8) & 0xffu), bi);
      const float w6 = fma(sc, float((wp.y >> 16) & 0xffu), bi);
      const float w7 = fma(sc, float((wp.y >> 24) & 0xffu), bi);
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        const int rv = min(r0 + v, R - 1);
        const device bfloat* xc = SH_INT + size_t(rv) * 512 + k0;
        float acc = 0.0f;
        acc = fma(float(xc[0]), w0, acc);
        acc = fma(float(xc[1]), w1, acc);
        acc = fma(float(xc[2]), w2, acc);
        acc = fma(float(xc[3]), w3, acc);
        acc = fma(float(xc[4]), w4, acc);
        acc = fma(float(xc[5]), w5, acc);
        acc = fma(float(xc[6]), w6, acc);
        acc = fma(float(xc[7]), w7, acc);
        result[v] += acc;
      }}
    }}
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      result[v] += simd_shuffle_down(result[v], 4);
      result[v] += simd_shuffle_down(result[v], 2);
      result[v] += simd_shuffle_down(result[v], 1);
    }}
    if (k_lane == 0) {{
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        if (v < nr) {{
          SH_OUT[size_t(r0 + v) * 2048 + out_row] = bfloat(result[v]);
        }}
      }}
    }}
  }}
}}
""")

    # 4. HyperConn down (8-bit, K=8192, N=256/260):
    #    rows==1 -> exact qmv_fast_impl (grid=(1,N,1), tg=(32,1,1))
    #    rows>=2 -> exact qmv_wide_impl<kl=8> (grid=(1,ceil(N/4),1), tg=(32,1,1), 65 TGs across 40 cores)
    if rows == 1:
        source.append(f"""kernel void qwen4_hc_down_{rows}(
    const device bfloat* X [[buffer(0)]],
    const device uint32_t* Wq [[buffer(1)]],
    const device bfloat* SC [[buffer(2)]],
    const device bfloat* BI [[buffer(3)]],
    device bfloat* WLOW [[buffer(4)]],
    device bfloat* INJ [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& use_combine [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {{
  constexpr int R = {rows};
  constexpr int CR = {chunk_r};
  const int out_row = int(tg_pos.y);
  if (out_row >= N) {{
    return;
  }}
  const device uint2* w_row = (const device uint2*)Wq + size_t(out_row) * 1024;
  const device bfloat* s_row = SC + size_t(out_row) * 128;
  const device bfloat* b_row = BI + size_t(out_row) * 128;

  for (int r0 = 0; r0 < R; r0 += CR) {{
    const int nr = min(CR, R - r0);
    float acc[CR];
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      acc[v] = 0.0f;
    }}
    for (int k0 = 0; k0 < 8192; k0 += 256) {{
      const int k = k0 + int(lane) * 8;
      const uint2 wp = w_row[k >> 3];
      const int g = k >> 6;
      const float sc = float(s_row[g]);
      const float bi = float(b_row[g]);
      const float f0 = float(wp.x & 0xffu);
      const float f1 = float((wp.x >> 8) & 0xffu);
      const float f2 = float((wp.x >> 16) & 0xffu);
      const float f3 = float((wp.x >> 24) & 0xffu);
      const float f4 = float(wp.y & 0xffu);
      const float f5 = float((wp.y >> 8) & 0xffu);
      const float f6 = float((wp.y >> 16) & 0xffu);
      const float f7 = float((wp.y >> 24) & 0xffu);
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        const int rv = min(r0 + v, R - 1);
        const device bfloat* xp = X + size_t(rv) * 8192 + k;
        const float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[2]), x3 = float(xp[3]);
        const float x4 = float(xp[4]), x5 = float(xp[5]), x6 = float(xp[6]), x7 = float(xp[7]);
        float sx = 0.0f;
        sx += x0; sx += x1; sx += x2; sx += x3; sx += x4; sx += x5; sx += x6; sx += x7;
        float dot = 0.0f;
        dot += x0 * f0; dot += x1 * f1; dot += x2 * f2; dot += x3 * f3;
        dot += x4 * f4; dot += x5 * f5; dot += x6 * f6; dot += x7 * f7;
        acc[v] += sc * dot + sx * bi;
      }}
    }}
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      const float tot = simd_sum(acc[v]);
      if (lane == 0 && v < nr) {{
        const bfloat scaled = bfloat(float(bfloat(tot)) * 0.25f);
        if (out_row < 256) {{
          WLOW[size_t(r0 + v) * 256 + out_row] = mlx_silu_bf(scaled);
        }} else if (use_combine) {{
          INJ[size_t(r0 + v) * 4 + (out_row - 256)] = bfloat(2.0f * float(mlx_sigmoid_bf(scaled)));
        }}
      }}
    }}
  }}
}}
""")
    else:
        source.append(f"""kernel void qwen4_hc_down_{rows}(
    const device bfloat* X [[buffer(0)]],
    const device uint32_t* Wq [[buffer(1)]],
    const device bfloat* SC [[buffer(2)]],
    const device bfloat* BI [[buffer(3)]],
    device bfloat* WLOW [[buffer(4)]],
    device bfloat* INJ [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& use_combine [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {{
  constexpr int R = {rows};
  constexpr int CR = {chunk_r};
  const int k_lane = int(lane) & 7;
  const int sg_row = int(lane) >> 3;
  const int out_row = int(tg_pos.y) * 4 + sg_row;
  if (out_row >= N) {{
    return;
  }}
  const device uint2* w_row = (const device uint2*)Wq + size_t(out_row) * 1024;
  const device bfloat* s_row = SC + size_t(out_row) * 128;
  const device bfloat* b_row = BI + size_t(out_row) * 128;

  for (int r0 = 0; r0 < R; r0 += CR) {{
    const int nr = min(CR, R - r0);
    float result[CR];
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      result[v] = 0.0f;
    }}
    for (int g = k_lane; g < 128; g += 8) {{
      const float sc = float(s_row[g]);
      const float bi = float(b_row[g]);
      for (int sc_i = 0; sc_i < 8; ++sc_i) {{
        const int k0 = g * 64 + sc_i * 8;
        const uint2 wp = w_row[g * 8 + sc_i];
        const float w0 = fma(sc, float(wp.x & 0xffu), bi);
        const float w1 = fma(sc, float((wp.x >> 8) & 0xffu), bi);
        const float w2 = fma(sc, float((wp.x >> 16) & 0xffu), bi);
        const float w3 = fma(sc, float((wp.x >> 24) & 0xffu), bi);
        const float w4 = fma(sc, float(wp.y & 0xffu), bi);
        const float w5 = fma(sc, float((wp.y >> 8) & 0xffu), bi);
        const float w6 = fma(sc, float((wp.y >> 16) & 0xffu), bi);
        const float w7 = fma(sc, float((wp.y >> 24) & 0xffu), bi);
        #pragma clang loop unroll(full)
        for (int v = 0; v < CR; ++v) {{
          const int rv = min(r0 + v, R - 1);
          const device bfloat* xc = X + size_t(rv) * 8192 + k0;
          float acc = 0.0f;
          acc = fma(float(xc[0]), w0, acc);
          acc = fma(float(xc[1]), w1, acc);
          acc = fma(float(xc[2]), w2, acc);
          acc = fma(float(xc[3]), w3, acc);
          acc = fma(float(xc[4]), w4, acc);
          acc = fma(float(xc[5]), w5, acc);
          acc = fma(float(xc[6]), w6, acc);
          acc = fma(float(xc[7]), w7, acc);
          result[v] += acc;
        }}
      }}
    }}
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      result[v] += simd_shuffle_down(result[v], 4);
      result[v] += simd_shuffle_down(result[v], 2);
      result[v] += simd_shuffle_down(result[v], 1);
    }}
    if (k_lane == 0) {{
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        if (v < nr) {{
          const bfloat scaled = bfloat(float(bfloat(result[v])) * 0.25f);
          if (out_row < 256) {{
            WLOW[size_t(r0 + v) * 256 + out_row] = mlx_silu_bf(scaled);
          }} else if (use_combine) {{
            INJ[size_t(r0 + v) * 4 + (out_row - 256)] = bfloat(2.0f * float(mlx_sigmoid_bf(scaled)));
          }}
        }}
      }}
    }}
  }}
}}
""")

    # 5. HyperConn up + sigmoid + stream mean:
    #    rows==1 -> exact qmv_impl<K=256> (grid=(1,512,1), tg=(32,4,1))
    #    rows>=2 -> exact qmv_wide_impl<kl=8> (grid=(1,128,1), tg=(32,4,1))
    if rows == 1:
        source.append(f"""kernel void qwen4_hc_up_mix_{rows}(
    const device bfloat* WLOW [[buffer(0)]],
    const device bfloat* NORM [[buffer(1)]],
    const device uint32_t* Wq [[buffer(2)]],
    const device bfloat* SC [[buffer(3)]],
    const device bfloat* BI [[buffer(4)]],
    device bfloat* MIX [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
  constexpr int R = {rows};
  constexpr int CR = {chunk_r};
  const int j = int(tg_pos.y) * 4 + int(sg);
  const int k0 = int(lane) * 4;
  const int g0 = int(lane) >> 4;
  const int g1 = g0 + 2;

  for (int r0 = 0; r0 < R; r0 += CR) {{
    const int nr = min(CR, R - r0);
    bfloat mix_acc = bfloat(0);
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) {{
      const int row_idx = c * 2048 + j;
      const device uint32_t* w_row = Wq + size_t(row_idx) * 64;
      const uint32_t wp0 = w_row[lane];
      const uint32_t wp1 = w_row[32 + lane];
      const float sc0 = float(SC[size_t(row_idx) * 4 + g0]);
      const float bi0 = float(BI[size_t(row_idx) * 4 + g0]);
      const float sc1 = float(SC[size_t(row_idx) * 4 + g1]);
      const float bi1 = float(BI[size_t(row_idx) * 4 + g1]);
      const float a0 = float(wp0 & 0xffu);
      const float a1 = float((wp0 >> 8) & 0xffu);
      const float a2 = float((wp0 >> 16) & 0xffu);
      const float a3 = float((wp0 >> 24) & 0xffu);
      const float b0 = float(wp1 & 0xffu);
      const float b1 = float((wp1 >> 8) & 0xffu);
      const float b2 = float((wp1 >> 16) & 0xffu);
      const float b3 = float((wp1 >> 24) & 0xffu);

      float my_acc = 0.0f;
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        const int rv = min(r0 + v, R - 1);
        const device bfloat* xp0 = WLOW + size_t(rv) * 256 + k0;
        const device bfloat* xp1 = xp0 + 128;
        const float u0 = float(xp0[0]), u1 = float(xp0[1]), u2 = float(xp0[2]), u3 = float(xp0[3]);
        const float v0 = float(xp1[0]), v1 = float(xp1[1]), v2 = float(xp1[2]), v3 = float(xp1[3]);
        float sx0 = 0.0f; sx0 += u0; sx0 += u1; sx0 += u2; sx0 += u3;
        float dot0 = 0.0f; dot0 += u0 * a0; dot0 += u1 * a1; dot0 += u2 * a2; dot0 += u3 * a3;
        float sx1 = 0.0f; sx1 += v0; sx1 += v1; sx1 += v2; sx1 += v3;
        float dot1 = 0.0f; dot1 += v0 * b0; dot1 += v1 * b1; dot1 += v2 * b2; dot1 += v3 * b3;
        float acc = 0.0f;
        acc += sc0 * dot0 + sx0 * bi0;
        acc += sc1 * dot1 + sx1 * bi1;
        const float tot = simd_sum(acc);
        if (int(lane) == v) {{
          my_acc = tot;
        }}
      }}
      if (int(lane) < nr) {{
        const bfloat w_up = mlx_sigmoid_bf(bfloat(my_acc));
        const bfloat prod = bfloat(float(w_up) * float(NORM[size_t(r0 + int(lane)) * 8192 + row_idx]));
        mix_acc = bfloat(float(mix_acc) + float(prod));
      }}
    }}
    if (int(lane) < nr) {{
      MIX[size_t(r0 + int(lane)) * 2048 + j] = bfloat(float(mix_acc) * 0.25f);
    }}
  }}
}}
""")
    else:
        source.append(f"""kernel void qwen4_hc_up_mix_{rows}(
    const device bfloat* WLOW [[buffer(0)]],
    const device bfloat* NORM [[buffer(1)]],
    const device uint32_t* Wq [[buffer(2)]],
    const device bfloat* SC [[buffer(3)]],
    const device bfloat* BI [[buffer(4)]],
    device bfloat* MIX [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
  constexpr int R = {rows};
  constexpr int CR = {chunk_r};
  const int k_lane = int(lane) & 3;
  const int sg_row = int(lane) >> 2;
  const int j = int(tg_pos.y) * 32 + int(sg) * 8 + sg_row;

  for (int r0 = 0; r0 < R; r0 += CR) {{
    const int nr = min(CR, R - r0);
    float mix_acc[CR];
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      mix_acc[v] = 0.0f;
    }}
    for (int c = 0; c < 4; ++c) {{
      const int row_idx = c * 2048 + j;
      float result[CR];
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        result[v] = 0.0f;
      }}
      const device uint2* w_row = (const device uint2*)Wq + size_t(row_idx) * 32;
      const float sc = float(SC[size_t(row_idx) * 4 + k_lane]);
      const float bi = float(BI[size_t(row_idx) * 4 + k_lane]);
      for (int sc_i = 0; sc_i < 8; ++sc_i) {{
        const int k0 = k_lane * 64 + sc_i * 8;
        const uint2 wp = w_row[k_lane * 8 + sc_i];
        const float w0 = fma(sc, float(wp.x & 0xffu), bi);
        const float w1 = fma(sc, float((wp.x >> 8) & 0xffu), bi);
        const float w2 = fma(sc, float((wp.x >> 16) & 0xffu), bi);
        const float w3 = fma(sc, float((wp.x >> 24) & 0xffu), bi);
        const float w4 = fma(sc, float(wp.y & 0xffu), bi);
        const float w5 = fma(sc, float((wp.y >> 8) & 0xffu), bi);
        const float w6 = fma(sc, float((wp.y >> 16) & 0xffu), bi);
        const float w7 = fma(sc, float((wp.y >> 24) & 0xffu), bi);
        #pragma clang loop unroll(full)
        for (int v = 0; v < CR; ++v) {{
          const int rv = min(r0 + v, R - 1);
          const device bfloat* xc = WLOW + size_t(rv) * 256 + k0;
          float acc = 0.0f;
          acc = fma(float(xc[0]), w0, acc);
          acc = fma(float(xc[1]), w1, acc);
          acc = fma(float(xc[2]), w2, acc);
          acc = fma(float(xc[3]), w3, acc);
          acc = fma(float(xc[4]), w4, acc);
          acc = fma(float(xc[5]), w5, acc);
          acc = fma(float(xc[6]), w6, acc);
          acc = fma(float(xc[7]), w7, acc);
          result[v] += acc;
        }}
      }}
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        result[v] += simd_shuffle_down(result[v], 2);
        result[v] += simd_shuffle_down(result[v], 1);
      }}
      if (k_lane == 0) {{
        #pragma clang loop unroll(full)
        for (int v = 0; v < CR; ++v) {{
          if (v < nr) {{
            const bfloat w_up = mlx_sigmoid_bf(bfloat(result[v]));
            const bfloat prod = bfloat(float(w_up) * float(NORM[size_t(r0 + v) * 8192 + row_idx]));
            mix_acc[v] = float(bfloat(mix_acc[v] + float(prod)));
          }}
        }}
      }}
    }}
    if (k_lane == 0) {{
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        if (v < nr) {{
          MIX[size_t(r0 + v) * 2048 + j] = bfloat(mix_acc[v] * 0.25f);
        }}
      }}
    }}
  }}
}}
""")

    # 6. GDN strided conv1d + silu + qknorm -> L2-hot Q, K, V (+ next_cstate, optional conv_ring)
    source.append(f"""kernel void qwen4_gdn_conv_qknorm_{rows}(
    const device bfloat* CSTATE [[buffer(0)]],
    const device bfloat* QKVZ [[buffer(1)]],
    const device bfloat* CW [[buffer(2)]],
    device bfloat* CSTATE_OUT [[buffer(3)]],
    device bfloat* Q_OUT [[buffer(4)]],
    device bfloat* K_OUT [[buffer(5)]],
    device bfloat* V_OUT [[buffer(6)]],
    device bfloat* RING_OUT [[buffer(7)]],
    constant int& need_ring [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {{
  constexpr int S = {rows};
  constexpr float INV_SCALE = 0.08838834764831845f;  // 128^-0.5
  constexpr float RMS_EPS = 1e-6f * INV_SCALE * INV_SCALE;
  const int h = int(tg_pos.x);
  if (h >= 64) {{
    return;
  }}

  int c[4];
  float w0[4], w1[4], w2[4], w3[4];
  #pragma clang loop unroll(full)
  for (int e = 0; e < 4; ++e) {{
    int ch = h * 128 + int(lane) * 4 + e;
    c[e] = ch;
    w0[e] = float(CW[ch * 4 + 0]);
    w1[e] = float(CW[ch * 4 + 1]);
    w2[e] = float(CW[ch * 4 + 2]);
    w3[e] = float(CW[ch * 4 + 3]);
  }}

  float hist[4][{rows + 3}];
  #pragma clang loop unroll(full)
  for (int e = 0; e < 4; ++e) {{
    const int ch = c[e];
    hist[e][0] = float(CSTATE[ch]);
    hist[e][1] = float(CSTATE[8192 + ch]);
    hist[e][2] = float(CSTATE[2 * 8192 + ch]);
    if (need_ring) {{
      RING_OUT[ch] = bfloat(hist[e][0]);
      RING_OUT[8192 + ch] = bfloat(hist[e][1]);
      RING_OUT[2 * 8192 + ch] = bfloat(hist[e][2]);
    }}
    for (int s = 0; s < S; ++s) {{
      const bfloat mv = QKVZ[size_t(s) * 12288 + ch];
      hist[e][3 + s] = float(mv);
      if (need_ring) {{
        RING_OUT[size_t(3 + s) * 8192 + ch] = mv;
      }}
    }}
    CSTATE_OUT[ch] = bfloat(hist[e][S]);
    CSTATE_OUT[8192 + ch] = bfloat(hist[e][S + 1]);
    CSTATE_OUT[2 * 8192 + ch] = bfloat(hist[e][S + 2]);
  }}

  for (int s = 0; s < S; ++s) {{
    float val[4];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (int e = 0; e < 4; ++e) {{
      const float rc = hist[e][s] * w0[e] + hist[e][s + 1] * w1[e] + hist[e][s + 2] * w2[e] + hist[e][s + 3] * w3[e];
      const bfloat rc_t = bfloat(rc);
      const float v = float(rc_t) * float(mlx_sigmoid_bf(rc_t));
      val[e] = float(bfloat(v));
      sq += val[e] * val[e];
    }}

    if (h < 32) {{
      const float sum_sq = simd_sum(sq);
      const float rms = rsqrt(sum_sq / 128.0f + RMS_EPS);
      const float scale = float(bfloat(h < 16 ? (INV_SCALE * INV_SCALE) : INV_SCALE));
      if (h < 16) {{
        const size_t base = (size_t(s) * 16 + h) * 128 + int(lane) * 4;
        #pragma clang loop unroll(full)
        for (int e = 0; e < 4; ++e) {{
          Q_OUT[base + e] = bfloat(float(bfloat(val[e] * rms)) * scale);
        }}
      }} else {{
        const size_t base = (size_t(s) * 16 + (h - 16)) * 128 + int(lane) * 4;
        #pragma clang loop unroll(full)
        for (int e = 0; e < 4; ++e) {{
          K_OUT[base + e] = bfloat(float(bfloat(val[e] * rms)) * scale);
        }}
      }}
    }} else {{
      const size_t base = (size_t(s) * 32 + (h - 32)) * 128 + int(lane) * 4;
      #pragma clang loop unroll(full)
      for (int e = 0; e < 4; ++e) {{
        V_OUT[base + e] = bfloat(val[e]);
      }}
    }}
  }}
}}
""")

    # 7. Fused GDN in_proj_b + in_proj_a (8-bit [64, 2048]) + g_gate & beta:
    #    rows==1 -> exact qmv_fast_impl (grid=(1,64,1), tg=(32,1,1))
    #    rows>=2 -> exact qmv_wide_impl<kl=8> (grid=(1,8,1), tg=(32,2,1))
    if rows == 1:
        source.append(f"""kernel void qwen4_gdn_ba_gates_{rows}(
    const device bfloat* X [[buffer(0)]],
    const device uint32_t* BAW [[buffer(1)]],
    const device bfloat* BAS [[buffer(2)]],
    const device bfloat* BAB [[buffer(3)]],
    const device float* A_LOG [[buffer(4)]],
    const device bfloat* DT_BIAS [[buffer(5)]],
    device float* G_OUT [[buffer(6)]],
    device bfloat* BETA_OUT [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {{
  constexpr int R = {rows};
  constexpr int CR = {chunk_r};
  const int out_row = int(tg_pos.y);  // 0..31 = b, 32..63 = a
  const device uint2* w_row = (const device uint2*)BAW + size_t(out_row) * 256;
  const device bfloat* s_row = BAS + size_t(out_row) * 32;
  const device bfloat* b_row = BAB + size_t(out_row) * 32;

  for (int r0 = 0; r0 < R; r0 += CR) {{
    const int nr = min(CR, R - r0);
    float acc[CR];
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      acc[v] = 0.0f;
    }}
    for (int k0 = 0; k0 < 2048; k0 += 256) {{
      const int k = k0 + int(lane) * 8;
      const uint2 wp = w_row[k >> 3];
      const int g = k >> 6;
      const float sc = float(s_row[g]);
      const float bi = float(b_row[g]);
      const float f0 = float(wp.x & 0xffu);
      const float f1 = float((wp.x >> 8) & 0xffu);
      const float f2 = float((wp.x >> 16) & 0xffu);
      const float f3 = float((wp.x >> 24) & 0xffu);
      const float f4 = float(wp.y & 0xffu);
      const float f5 = float((wp.y >> 8) & 0xffu);
      const float f6 = float((wp.y >> 16) & 0xffu);
      const float f7 = float((wp.y >> 24) & 0xffu);
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        const int rv = min(r0 + v, R - 1);
        const device bfloat* xp = X + size_t(rv) * 2048 + k;
        const float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[2]), x3 = float(xp[3]);
        const float x4 = float(xp[4]), x5 = float(xp[5]), x6 = float(xp[6]), x7 = float(xp[7]);
        float sx = 0.0f;
        sx += x0; sx += x1; sx += x2; sx += x3; sx += x4; sx += x5; sx += x6; sx += x7;
        float dot = 0.0f;
        dot += x0 * f0; dot += x1 * f1; dot += x2 * f2; dot += x3 * f3;
        dot += x4 * f4; dot += x5 * f5; dot += x6 * f6; dot += x7 * f7;
        acc[v] += sc * dot + sx * bi;
      }}
    }}
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      const float tot = simd_sum(acc[v]);
      if (lane == 0 && v < nr) {{
        const int rv = r0 + v;
        if (out_row < 32) {{
          BETA_OUT[size_t(rv) * 32 + out_row] = mlx_sigmoid_bf(bfloat(tot));
        }} else {{
          const int hv = out_row - 32;
          const bfloat sp = mlx_softplus_bf(bfloat(float(bfloat(tot)) + float(DT_BIAS[hv])));
          const float neg_a = -metal::precise::exp(A_LOG[hv]) * float(sp);
          G_OUT[size_t(rv) * 32 + hv] = metal::precise::exp(neg_a);
        }}
      }}
    }}
  }}
}}
""")
    else:
        source.append(f"""kernel void qwen4_gdn_ba_gates_{rows}(
    const device bfloat* X [[buffer(0)]],
    const device uint32_t* BAW [[buffer(1)]],
    const device bfloat* BAS [[buffer(2)]],
    const device bfloat* BAB [[buffer(3)]],
    const device float* A_LOG [[buffer(4)]],
    const device bfloat* DT_BIAS [[buffer(5)]],
    device float* G_OUT [[buffer(6)]],
    device bfloat* BETA_OUT [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
  constexpr int R = {rows};
  constexpr int CR = {chunk_r};
  const int k_lane = int(lane) & 7;
  const int sg_row = int(lane) >> 3;
  const int out_row = int(tg_pos.y) * 8 + int(sg) * 4 + sg_row;  // 0..31 = b, 32..63 = a
  const device uint2* w_row = (const device uint2*)BAW + size_t(out_row) * 256;
  const device bfloat* s_row = BAS + size_t(out_row) * 32;
  const device bfloat* b_row = BAB + size_t(out_row) * 32;

  for (int r0 = 0; r0 < R; r0 += CR) {{
    const int nr = min(CR, R - r0);
    float result[CR];
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      result[v] = 0.0f;
    }}
    for (int g = k_lane; g < 32; g += 8) {{
      const float sc = float(s_row[g]);
      const float bi = float(b_row[g]);
      for (int sc_i = 0; sc_i < 8; ++sc_i) {{
        const int k0 = g * 64 + sc_i * 8;
        const uint2 wp = w_row[g * 8 + sc_i];
        const float w0 = fma(sc, float(wp.x & 0xffu), bi);
        const float w1 = fma(sc, float((wp.x >> 8) & 0xffu), bi);
        const float w2 = fma(sc, float((wp.x >> 16) & 0xffu), bi);
        const float w3 = fma(sc, float((wp.x >> 24) & 0xffu), bi);
        const float w4 = fma(sc, float(wp.y & 0xffu), bi);
        const float w5 = fma(sc, float((wp.y >> 8) & 0xffu), bi);
        const float w6 = fma(sc, float((wp.y >> 16) & 0xffu), bi);
        const float w7 = fma(sc, float((wp.y >> 24) & 0xffu), bi);
        #pragma clang loop unroll(full)
        for (int v = 0; v < CR; ++v) {{
          const int rv = min(r0 + v, R - 1);
          const device bfloat* xc = X + size_t(rv) * 2048 + k0;
          float acc = 0.0f;
          acc = fma(float(xc[0]), w0, acc);
          acc = fma(float(xc[1]), w1, acc);
          acc = fma(float(xc[2]), w2, acc);
          acc = fma(float(xc[3]), w3, acc);
          acc = fma(float(xc[4]), w4, acc);
          acc = fma(float(xc[5]), w5, acc);
          acc = fma(float(xc[6]), w6, acc);
          acc = fma(float(xc[7]), w7, acc);
          result[v] += acc;
        }}
      }}
    }}
    #pragma clang loop unroll(full)
    for (int v = 0; v < CR; ++v) {{
      result[v] += simd_shuffle_down(result[v], 4);
      result[v] += simd_shuffle_down(result[v], 2);
      result[v] += simd_shuffle_down(result[v], 1);
    }}
    if (k_lane == 0) {{
      #pragma clang loop unroll(full)
      for (int v = 0; v < CR; ++v) {{
        if (v < nr) {{
          const int rv = r0 + v;
          if (out_row < 32) {{
            BETA_OUT[size_t(rv) * 32 + out_row] = mlx_sigmoid_bf(bfloat(result[v]));
          }} else {{
            const int hv = out_row - 32;
            const bfloat sp = mlx_softplus_bf(bfloat(float(bfloat(result[v])) + float(DT_BIAS[hv])));
            const float neg_a = -metal::precise::exp(A_LOG[hv]) * float(sp);
            G_OUT[size_t(rv) * 32 + hv] = metal::precise::exp(neg_a);
          }}
        }}
      }}
    }}
  }}
}}
""")

text = "\n".join(source)
Path(sys.argv[1]).write_text(
    'constexpr char qwen4_shader_key[] = "q4turbo_'
    + sha256(text.encode()).hexdigest()[:16]
    + '";\n'
    + 'constexpr char qwen4_shader_source[] = R"Q4TURBO('
    + text
    + ')Q4TURBO";\n'
)
