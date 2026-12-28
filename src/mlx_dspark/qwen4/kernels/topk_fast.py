"""Exact 2-pass Metal top-k candidate extractor for large-vocabulary verify logits."""

from __future__ import annotations

import math

import mlx.core as mx

_TOPK_STAGE1_SRC = r"""
  const int tid = int(thread_index_in_threadgroup);
  const int lane = int(thread_index_in_simdgroup);
  const int sg = int(simdgroup_index_in_threadgroup);
  const int chunk = int(threadgroup_position_in_grid.y);
  const int row = int(threadgroup_position_in_grid.z);

  const int chunk_base = chunk * CHUNK_STRIDE;
  const device T* row_ptr = LOGITS + size_t(row) * V;
  const float temp = float(TEMP[0]);

  float vals[16];
  #pragma clang loop unroll(full)
  for (int j = 0; j < 16; ++j) {
    const int idx = chunk_base + j * 256 + tid;
    vals[j] = (idx < V) ? (float(row_ptr[idx]) / temp) : -INFINITY;
  }

  uint used = 0u;
  threadgroup float sg_v[8];
  threadgroup int sg_id[8];
  threadgroup int win_tid_s;

  const size_t out_base = (size_t(row) * NCHUNKS + size_t(chunk)) * K_BUF;
  for (int step = 0; step < K_BUF; ++step) {
    float bv = -INFINITY;
    int bj = -1;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 16; ++j) {
      if (((used >> j) & 1u) == 0u && vals[j] > bv) {
        bv = vals[j];
        bj = j;
      }
    }
    int bid = (bj >= 0) ? (chunk_base + bj * 256 + tid) : V;

    float sv = bv;
    int sid = bid;
    #pragma clang loop unroll(full)
    for (int off = 1; off <= 16; off <<= 1) {
      const float ov = simd_shuffle_xor(sv, ushort(off));
      const int oid = simd_shuffle_xor(sid, ushort(off));
      if (ov > sv || (ov == sv && oid < sid)) {
        sv = ov;
        sid = oid;
      }
    }
    if (lane == 0) {
      sg_v[sg] = sv;
      sg_id[sg] = sid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
      float tv = sg_v[0];
      int tid_id = sg_id[0];
      #pragma clang loop unroll(full)
      for (int s = 1; s < 8; ++s) {
        if (sg_v[s] > tv || (sg_v[s] == tv && sg_id[s] < tid_id)) {
          tv = sg_v[s];
          tid_id = sg_id[s];
        }
      }
      CAND_V[out_base + step] = tv;
      CAND_I[out_base + step] = tid_id;
      win_tid_s = (tid_id < V) ? ((tid_id - chunk_base) & 255) : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == win_tid_s && bj >= 0) {
      used |= (1u << bj);
    }
  }
"""

_TOPK_STAGE2_SRC = r"""
  const int tid = int(thread_index_in_threadgroup);
  const int lane = int(thread_index_in_simdgroup);
  const int sg = int(simdgroup_index_in_threadgroup);
  const int row = int(threadgroup_position_in_grid.y);

  const size_t in_base = size_t(row) * N_CAND;
  float vals[8];
  int ids[8];
  #pragma clang loop unroll(full)
  for (int j = 0; j < 8; ++j) {
    const int idx = j * 256 + tid;
    if (idx < N_CAND) {
      vals[j] = CAND_V[in_base + idx];
      ids[j] = CAND_I[in_base + idx];
    } else {
      vals[j] = -INFINITY;
      ids[j] = V;
    }
  }

  uint used = 0u;
  threadgroup float sg_v[8];
  threadgroup int sg_id[8];
  threadgroup int win_tid_s;

  const size_t out_base = size_t(row) * K_BUF;
  for (int step = 0; step < K_BUF; ++step) {
    float bv = -INFINITY;
    int bid = V;
    int bj = -1;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
      if (((used >> j) & 1u) == 0u) {
        const float vv = vals[j];
        const int ii = ids[j];
        if (vv > bv || (vv == bv && ii < bid)) {
          bv = vv;
          bid = ii;
          bj = j;
        }
      }
    }

    float sv = bv;
    int sid = bid;
    int stid = tid;
    #pragma clang loop unroll(full)
    for (int off = 1; off <= 16; off <<= 1) {
      const float ov = simd_shuffle_xor(sv, ushort(off));
      const int oid = simd_shuffle_xor(sid, ushort(off));
      const int otid = simd_shuffle_xor(stid, ushort(off));
      if (ov > sv || (ov == sv && oid < sid)) {
        sv = ov;
        sid = oid;
        stid = otid;
      }
    }
    if (lane == 0) {
      sg_v[sg] = sv;
      sg_id[sg] = sid;
      // Encode winner tid in separate array? Compute from sid matching in pass.
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
      float tv = sg_v[0];
      int best_id = sg_id[0];
      #pragma clang loop unroll(full)
      for (int s = 1; s < 8; ++s) {
        if (sg_v[s] > tv || (sg_v[s] == tv && sg_id[s] < best_id)) {
          tv = sg_v[s];
          best_id = sg_id[s];
        }
      }
      OUT_V[out_base + step] = tv;
      OUT_I[out_base + step] = best_id;
      win_tid_s = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (bj >= 0 && win_tid_s < V && bid == win_tid_s) {
      used |= (1u << bj);
    }
  }
"""

_K_STAGE1 = None
_K_STAGE2 = None


def _stage1_kernel():
    global _K_STAGE1
    if _K_STAGE1 is None:
        _K_STAGE1 = mx.fast.metal_kernel(
            name="qwen4_topk_stage1",
            input_names=["LOGITS", "TEMP"],
            output_names=["CAND_V", "CAND_I"],
            source=_TOPK_STAGE1_SRC,
        )
    return _K_STAGE1


def _stage2_kernel():
    global _K_STAGE2
    if _K_STAGE2 is None:
        _K_STAGE2 = mx.fast.metal_kernel(
            name="qwen4_topk_stage2",
            input_names=["CAND_V", "CAND_I"],
            output_names=["OUT_V", "OUT_I"],
            source=_TOPK_STAGE2_SRC,
        )
    return _K_STAGE2


def topk_sorted_metal(
    logits: mx.array, temperature: float, top_k: int
) -> tuple[mx.array, mx.array, mx.array]:
    """Return sorted (s_ids, s_vals, exact_buf) for top_k <= 24 across large vocabularies."""
    orig_ndim = logits.ndim
    if orig_ndim == 1:
        logits_2d = logits[None, :]
    else:
        logits_2d = logits.reshape(-1, int(logits.shape[-1]))
    rows, vocab = map(int, logits_2d.shape)
    k_buf = min(top_k + 8, 32)
    chunk_stride = 256 * 16  # 4096 elements per TG
    n_chunks = math.ceil(vocab / chunk_stride)
    n_cand = n_chunks * k_buf
    if n_cand > 256 * 8:
        raise ValueError("Vocabulary too large for 2-stage topk_sorted_metal")

    temp_arr = mx.array([float(temperature)], dtype=mx.float32)
    cand_v, cand_i = _stage1_kernel()(
        inputs=[logits_2d, temp_arr],
        template=[
            ("T", logits_2d.dtype),
            ("V", vocab),
            ("NCHUNKS", n_chunks),
            ("CHUNK_STRIDE", chunk_stride),
            ("K_BUF", k_buf),
        ],
        grid=(256, n_chunks, rows),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, n_cand), (rows, n_cand)],
        output_dtypes=[mx.float32, mx.int32],
    )
    s_vals, s_ids = _stage2_kernel()(
        inputs=[cand_v, cand_i],
        template=[("V", vocab), ("N_CAND", n_cand), ("K_BUF", k_buf)],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, k_buf), (rows, k_buf)],
        output_dtypes=[mx.float32, mx.int32],
    )
    kth = s_vals[:, top_k - 1 : top_k]
    exact_buf = mx.all(s_vals[:, -1:] < kth)
    if orig_ndim == 1:
        return s_ids[0], s_vals[0], exact_buf
    return s_ids.reshape(*logits.shape[:-1], k_buf), s_vals.reshape(*logits.shape[:-1], k_buf), exact_buf


def topk_exact_metal(logits: mx.array, k: int) -> tuple[mx.array, mx.array]:
    """Return deterministic descending top-k (ids, vals) over large vocabularies."""
    orig_ndim = logits.ndim
    logits_2d = logits[None, :] if orig_ndim == 1 else logits.reshape(-1, int(logits.shape[-1]))
    rows, vocab = map(int, logits_2d.shape)
    chunk_stride = 256 * 16  # 4096 elements per TG
    n_chunks = math.ceil(vocab / chunk_stride)
    n_cand = n_chunks * k
    if not (1 <= k <= 32) or vocab < chunk_stride or n_cand > 256 * 8:
        ids = mx.argpartition(-logits_2d, k - 1, axis=-1)[:, :k]
        vals = mx.take_along_axis(logits_2d, ids, axis=-1)
        order = mx.argsort(-vals, axis=-1)
        s_ids = mx.take_along_axis(ids, order, axis=-1)
        s_vals = mx.take_along_axis(vals, order, axis=-1)
    else:
        temp_arr = mx.array([1.0], dtype=mx.float32)
        cand_v, cand_i = _stage1_kernel()(
            inputs=[logits_2d, temp_arr],
            template=[
                ("T", logits_2d.dtype),
                ("V", vocab),
                ("NCHUNKS", n_chunks),
                ("CHUNK_STRIDE", chunk_stride),
                ("K_BUF", k),
            ],
            grid=(256, n_chunks, rows),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, n_cand), (rows, n_cand)],
            output_dtypes=[mx.float32, mx.int32],
        )
        s_vals_f32, s_ids = _stage2_kernel()(
            inputs=[cand_v, cand_i],
            template=[("V", vocab), ("N_CAND", n_cand), ("K_BUF", k)],
            grid=(256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, k), (rows, k)],
            output_dtypes=[mx.float32, mx.int32],
        )
        s_vals = s_vals_f32.astype(logits_2d.dtype)
    if orig_ndim == 1:
        return s_ids[0], s_vals[0]
    return s_ids.reshape(*logits.shape[:-1], k), s_vals.reshape(*logits.shape[:-1], k)
