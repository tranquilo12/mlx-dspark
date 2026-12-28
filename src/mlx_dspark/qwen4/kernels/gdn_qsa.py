"""Fused Metal kernels for GatedDeltaNet (strided conv+silu+qknorm, packed state-hist, gated norm) and QSA."""

from __future__ import annotations

import struct

import mlx.core as mx


def _f32_bits(val: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(val)))[0]


_GDN_CONV_QKNORM_SRC = r"""
  // Match the operation order and dtype of MLX's sigmoid.
  auto activate = [](TO x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return TO(x < 0 ? y : 1 - y);
  };
  const int lane = int(thread_index_in_simdgroup);
  const int h = int(threadgroup_position_in_grid.x);
  if (h >= 64) {
    return;
  }

  int c[4];
  float w0[4], w1[4], w2[4], w3[4];
  #pragma clang loop unroll(full)
  for (int e = 0; e < 4; ++e) {
    int ch = h * 128 + lane * 4 + e;
    c[e] = ch;
    w0[e] = float(CW[ch * 4 + 0]);
    w1[e] = float(CW[ch * 4 + 1]);
    w2[e] = float(CW[ch * 4 + 2]);
    w3[e] = float(CW[ch * 4 + 3]);
  }

  float hist[4][19];
  #pragma clang loop unroll(full)
  for (int e = 0; e < 4; ++e) {
    int ch = c[e];
    hist[e][0] = float(CSTATE[ch]);
    hist[e][1] = float(CSTATE[8192 + ch]);
    hist[e][2] = float(CSTATE[2 * 8192 + ch]);
    if (NEED_RING) {
      RING_OUT[ch] = TO(hist[e][0]);
      RING_OUT[8192 + ch] = TO(hist[e][1]);
      RING_OUT[2 * 8192 + ch] = TO(hist[e][2]);
    }
    for (int s = 0; s < S; ++s) {
      TO mv = MQKV[size_t(s) * STRIDE + ch];
      hist[e][3 + s] = float(mv);
      if (NEED_RING) {
        RING_OUT[size_t(3 + s) * 8192 + ch] = mv;
      }
    }
    CSTATE_OUT[ch] = TO(hist[e][S]);
    CSTATE_OUT[8192 + ch] = TO(hist[e][S + 1]);
    CSTATE_OUT[2 * 8192 + ch] = TO(hist[e][S + 2]);
  }

  for (int s = 0; s < S; ++s) {
    float val[4];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (int e = 0; e < 4; ++e) {
      float rc = hist[e][s] * w0[e] + hist[e][s + 1] * w1[e] + hist[e][s + 2] * w2[e] + hist[e][s + 3] * w3[e];
      float rc_t = float(TO(rc));
      if (NEED_RAW) {
        RAW_OUT[size_t(s) * 8192 + c[e]] = TO(rc_t);
      }
      float v = rc_t * float(activate(TO(rc_t)));
      val[e] = float(TO(v));
      sq += val[e] * val[e];
    }

    if (h < 32) {
      float sum_sq = simd_sum(sq);
      // normalize_qk applies the scale after RMSNorm rounds to the input dtype.
      const float inv = as_type<float>(int(INV_SCALE_BITS));
      const float rms = rsqrt(sum_sq / 128.0f + as_type<float>(int(EPS_BITS)) * inv * inv);
      const float scale = float(TO(h < 16 ? inv * inv : inv));
      if (h < 16) {
        const size_t base = (size_t(s) * 16 + h) * 128 + lane * 4;
        #pragma clang loop unroll(full)
        for (int e = 0; e < 4; ++e) {
          Q_OUT[base + e] = TO(float(TO(val[e] * rms)) * scale);
        }
      } else {
        const size_t base = (size_t(s) * 16 + (h - 16)) * 128 + lane * 4;
        #pragma clang loop unroll(full)
        for (int e = 0; e < 4; ++e) {
          K_OUT[base + e] = TO(float(TO(val[e] * rms)) * scale);
        }
      }
    } else {
      const size_t base = (size_t(s) * 32 + (h - 32)) * 128 + lane * 4;
      #pragma clang loop unroll(full)
      for (int e = 0; e < 4; ++e) {
        V_OUT[base + e] = TO(val[e]);
      }
    }
  }
"""

# Bit-identical to mlx_lm.kernels.gated_delta._gated_delta_kernel_packed, capturing
# per-step recurrent state_hist [T, Hv, Dv, Dk] for O(1) slice commit on partial accept.
_GDN_PACKED_HIST_SRC = r"""
  constexpr int lanes_per_row = 4;
  constexpr int rows_per_simdgroup = 32 / lanes_per_row;
  constexpr int values_per_lane = Dk / lanes_per_row;
  constexpr int partials_per_lane = values_per_lane / 4;

  auto n = thread_position_in_grid.z;
  auto b_idx = n / Hv;
  auto hv_idx = n % Hv;
  auto hk_idx = hv_idx / (Hv / Hk);

  auto lane = thread_index_in_simdgroup;
  auto row_in_simdgroup = lane / lanes_per_row;
  auto lane_in_row = lane & (lanes_per_row - 1);
  auto row_group = thread_position_in_grid.y;
  auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

  auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
  auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
  auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
  y += (b_idx * T * Hv + hv_idx) * Dv;

  auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
  const size_t state_stride = size_t(Hv) * Dv * Dk;
  auto h_state = state_hist + (size_t(hv_idx) * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

  float state[values_per_lane];
  for (int i = 0; i < values_per_lane; ++i) {
    state[i] = static_cast<float>(i_state[i]);
  }

  auto g_ = g + b_idx * T * Hv;
  auto beta_ = beta + b_idx * T * Hv;

  for (int t = 0; t < T; ++t) {
    float gt = static_cast<float>(g_[hv_idx]);

    float part[partials_per_lane];
    for (int pb = 0; pb < partials_per_lane; ++pb) {
      float acc = 0.0f;
      for (int i = 0; i < 4; ++i) {
        int e = pb * 4 + i;
        state[e] = state[e] * gt;
        acc += state[e] * static_cast<float>(k_[e]);
      }
      part[pb] = acc;
    }
    float kv_mem =
        ((part[0] + part[1]) + (part[2] + part[3])) +
        ((part[4] + part[5]) + (part[6] + part[7]));
    kv_mem += simd_shuffle_xor(kv_mem, 1);
    kv_mem += simd_shuffle_xor(kv_mem, 2);

    auto delta =
        (static_cast<float>(v_[dv_idx]) - kv_mem) *
        static_cast<float>(beta_[hv_idx]);

    for (int pb = 0; pb < partials_per_lane; ++pb) {
      float acc = 0.0f;
      for (int i = 0; i < 4; ++i) {
        int e = pb * 4 + i;
        state[e] = state[e] + static_cast<float>(k_[e]) * delta;
        acc += state[e] * static_cast<float>(q_[e]);
      }
      part[pb] = acc;
    }
    float out =
        ((part[0] + part[1]) + (part[2] + part[3])) +
        ((part[4] + part[5]) + (part[6] + part[7]));
    out += simd_shuffle_xor(out, 1);
    out += simd_shuffle_xor(out, 2);
    if (lane_in_row == 0) {
      y[dv_idx] = static_cast<InT>(out);
    }

    for (int i = 0; i < values_per_lane; ++i) {
      h_state[i] = static_cast<StT>(state[i]);
    }
    h_state += state_stride;

    q_ += Hk * Dk;
    k_ += Hk * Dk;
    v_ += Hv * Dv;
    y += Hv * Dv;
    g_ += Hv;
    beta_ += Hv;
  }
"""

_QSA_GATE_SIGMOID_SRC = r"""
  // Match the operation order and dtype of MLX's sigmoid.
  auto activate = [](TO x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return TO(x < 0 ? y : 1 - y);
  };
  const int col = int(thread_position_in_grid.x);
  const int bs = int(thread_position_in_grid.y);
  const int b = bs / S;
  const int s = bs % S;
  const int h = col / HD;
  const int d = col % HD;
  const size_t sdpa_idx = ((size_t(b) * NH + h) * S + s) * HD + d;
  const size_t flat_idx = size_t(bs) * (NH * HD) + col;
  const float sig = float(activate(TO(GATE[flat_idx])));
  OUT[flat_idx] = TO(float(SDPA[sdpa_idx]) * sig);
"""

_K_GDN_CONV = None
_K_GDN_HIST = None
_K_QSA_GATE = None
_RMS_GATE_COMPILED: dict[float, object] = {}


def _get_rms_gate_compiled(eps: float):
    fn = _RMS_GATE_COMPILED.get(eps)
    if fn is None:

        @mx.compile
        def _fn(x: mx.array, gate: mx.array, weight: mx.array) -> mx.array:
            out = mx.fast.rms_norm(x, weight, eps=eps)
            return (out * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype).reshape(
                x.shape[0], x.shape[1], -1
            )

        _RMS_GATE_COMPILED[eps] = fn = _fn
    return fn


def _gdn_conv_kernel():
    global _K_GDN_CONV
    if _K_GDN_CONV is None:
        _K_GDN_CONV = mx.fast.metal_kernel(
            name="qwen4_gdn_conv_silu_qknorm_strided",
            input_names=["CSTATE", "MQKV", "CW"],
            output_names=["CSTATE_OUT", "Q_OUT", "K_OUT", "V_OUT", "RAW_OUT", "RING_OUT"],
            source=_GDN_CONV_QKNORM_SRC,
            compile_options={"math_mode": "safe"},
        )
    return _K_GDN_CONV


def _gdn_hist_kernel():
    global _K_GDN_HIST
    if _K_GDN_HIST is None:
        _K_GDN_HIST = mx.fast.metal_kernel(
            name="qwen4_gated_delta_packed_hist",
            input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
            output_names=["y", "state_hist"],
            source=_GDN_PACKED_HIST_SRC,
        )
    return _K_GDN_HIST


def _qsa_gate_kernel():
    global _K_QSA_GATE
    if _K_QSA_GATE is None:
        _K_QSA_GATE = mx.fast.metal_kernel(
            name="qwen4_qsa_gate_sigmoid",
            input_names=["SDPA", "GATE"],
            output_names=["OUT"],
            source=_QSA_GATE_SIGMOID_SRC,
            compile_options={"math_mode": "safe"},
        )
    return _K_QSA_GATE


def gdn_conv_silu_qknorm_metal(
    conv_state: mx.array,
    mixed_qkv: mx.array,
    conv_weight: mx.array,
    *,
    inv_scale: float = 128.0**-0.5,
    eps: float = 1e-6,
    return_raw: bool = False,
    mqkv_stride: int | None = None,
    return_conv_ring: bool = False,
):
    """Fused strided conv1d + silu + split(q,k,v) + normalize_qk for B=1, 1 <= S <= 16."""
    b, s, c = map(int, mixed_qkv.shape)
    stride = c if mqkv_stride is None else int(mqkv_stride)
    if b != 1 or not (1 <= s <= 16) or stride < 8192 or c != stride:
        raise ValueError("gdn_conv_silu_qknorm_metal requires B=1, 1 <= S <= 16, stride >= 8192")
    raw_rows = s if return_raw else 1
    ring_rows = (3 + s) if return_conv_ring else 1
    next_cstate, q, k, v, raw, ring = _gdn_conv_kernel()(
        inputs=[conv_state.reshape(3, 8192), mixed_qkv.reshape(s, stride), conv_weight.reshape(8192, 4)],
        template=[
            ("TO", mixed_qkv.dtype),
            ("S", s),
            ("STRIDE", stride),
            ("INV_SCALE_BITS", _f32_bits(inv_scale)),
            ("EPS_BITS", _f32_bits(eps)),
            ("NEED_RAW", 1 if return_raw else 0),
            ("NEED_RING", 1 if return_conv_ring else 0),
        ],
        grid=(64 * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (1, 3, 8192),
            (1, s, 16, 128),
            (1, s, 16, 128),
            (1, s, 32, 128),
            (1, raw_rows, 8192),
            (1, ring_rows, 8192),
        ],
        output_dtypes=[
            mixed_qkv.dtype,
            mixed_qkv.dtype,
            mixed_qkv.dtype,
            mixed_qkv.dtype,
            mixed_qkv.dtype,
            mixed_qkv.dtype,
        ],
    )
    if return_conv_ring and return_raw:
        return next_cstate, q, k, v, raw, ring
    if return_conv_ring:
        return next_cstate, q, k, v, ring
    if return_raw:
        return next_cstate, q, k, v, raw
    return next_cstate, q, k, v


def gated_delta_packed_hist_metal(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
) -> tuple[mx.array, mx.array]:
    """Packed B=1 Dk=128 gated delta update emitting per-step state_hist [T, Hv, Dv, Dk]."""
    b, t, hk, dk = map(int, k.shape)
    hv, dv = map(int, v.shape[2:])
    if b != 1 or dk != 128 or dv % 8 != 0 or g.dtype != mx.float32 or state.dtype != mx.float32:
        raise ValueError("gated_delta_packed_hist_metal requires B=1, Dk=128, Dv%8==0, fp32 g/state")
    y, state_hist = _gdn_hist_kernel()(
        inputs=[q, k, v, g, beta, state, t],
        template=[
            ("InT", q.dtype),
            ("StT", state.dtype),
            ("Dk", dk),
            ("Dv", dv),
            ("Hk", hk),
            ("Hv", hv),
        ],
        grid=(32, dv // 8, hv),
        threadgroup=(32, 2, 1),
        output_shapes=[(1, t, hv, dv), (t, hv, dv, dk)],
        output_dtypes=[q.dtype, state.dtype],
    )
    return y, state_hist


def rms_norm_gated_sigmoid_metal(
    x: mx.array, gate: mx.array, weight: mx.array, *, eps: float = 1e-6
) -> mx.array:
    """Fused RMSNorm(x, weight) * sigmoid(gate) over [B, S, 32, 128] -> [B, S, 4096]."""
    b, s, hv, dv = map(int, x.shape)
    if dv != 128:
        raise ValueError("rms_norm_gated_sigmoid_metal requires dv == 128")
    del b, s, hv
    return _get_rms_gate_compiled(float(eps))(x, gate, weight)


def qsa_gate_sigmoid_metal(sdpa_out: mx.array, gate: mx.array) -> mx.array:
    """Fused [B, H, S, D] -> [B, S, H*D] * sigmoid(gate) for QSA output."""
    b, nh, s, hd = map(int, sdpa_out.shape)
    out = _qsa_gate_kernel()(
        inputs=[sdpa_out, gate.reshape(b * s, nh * hd)],
        template=[("TO", sdpa_out.dtype), ("S", s), ("NH", nh), ("HD", hd)],
        grid=(nh * hd, b * s, 1),
        threadgroup=(min(256, nh * hd), 1, 1),
        output_shapes=[(b, s, nh * hd)],
        output_dtypes=[sdpa_out.dtype],
    )[0]
    return out
