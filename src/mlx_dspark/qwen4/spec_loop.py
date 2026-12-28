"""Qwen4-35B-A3B serving speculative loop (M3-OFF linear m=6 + opt-3a stock fallback)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from time import perf_counter_ns
from typing import Any

import mlx.core as mx
import numpy as np

from ..generate import (
    GenResult,
    _Penalizer,
    _Streamer,
    _logprobs_for_block,
    eos_token_ids,
)
from .compat import EOS_IDS, is_unrestricted_sampling
from .kernels.topk_fast import topk_sorted_metal
from .sampling import RandomStream, probabilities, sample_probs
from .spec_cache import ChainTransaction
from .taps import TapCapture


def configure_prefill_cache(cache, prompt_len: int) -> None:
    """Enlarge QSA KV and indexer cache step sizes for long prefills."""
    if prompt_len < 2048:
        return
    for entry in cache:
        if hasattr(entry, "caches"):
            for sub in entry.caches:
                if hasattr(sub, "step") and sub.step < 4096:
                    sub.step = 4096


def _cache_arrays(cache) -> list[mx.array]:
    arrays: list[mx.array] = []
    for c in cache:
        if hasattr(c, "caches"):
            for kv in c.caches:
                arrays.extend((kv.keys, kv.values))
        else:
            arrays.extend(a for a in c.cache if a is not None)
    return [a for a in arrays if a is not None]


def flush_state(cache) -> None:
    arrays = _cache_arrays(cache)
    if arrays:
        mx.eval(*arrays)


@mx.compile
def _topk_finalize_compiled(s_vals: mx.array, kth: mx.array, top_p: mx.array) -> mx.array:
    p_k = mx.softmax(mx.where(s_vals >= kth, s_vals, -mx.inf), axis=-1)
    before = mx.cumsum(p_k, axis=-1) - p_k
    cutoff = mx.min(mx.where(before < top_p, p_k, mx.inf), axis=-1, keepdims=True)
    p_k = mx.where(p_k >= cutoff, p_k, 0.0)
    return p_k / p_k.sum(axis=-1, keepdims=True)


def _topk_probs_sparse(logits, temperature, top_p, top_k):
    if not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("Invalid top_p or top_k")
    vocab = int(logits.shape[-1])
    if 1 <= top_k <= 24 and vocab >= 8192 and (logits.ndim == 1 or int(logits.shape[0]) <= 16):
        s_ids, s_vals, exact_buf = topk_sorted_metal(logits, temperature, top_k)
        kth = s_vals[..., top_k - 1 : top_k]
    else:
        scaled = logits.astype(mx.float32) / temperature
        k_buf = min(top_k + 32, vocab)
        ids = mx.argpartition(-scaled, k_buf - 1, axis=-1)[..., :k_buf]
        vals = mx.take_along_axis(scaled, ids, axis=-1)
        order = mx.argsort(-vals, axis=-1)
        s_vals = mx.take_along_axis(vals, order, axis=-1)
        s_ids = mx.take_along_axis(ids, order, axis=-1)
        kth = s_vals[..., top_k - 1 : top_k]
        exact_buf = mx.array(True) if k_buf == vocab else mx.all(s_vals[..., -1:] < kth)
    if top_p < 1:
        p_k = _topk_finalize_compiled(s_vals, kth, mx.array(top_p, dtype=mx.float32))
    else:
        p_k = mx.softmax(mx.where(s_vals >= kth, s_vals, -mx.inf), axis=-1)
    return s_ids, p_k, exact_buf


def _sample_sparse_row(
    ids_list, probs_list, u_val, q_ids_list=None, q_probs_list=None
) -> int:
    p_map = {int(t): float(pr) for t, pr in zip(ids_list, probs_list) if pr > 0.0}
    q_map = (
        {int(t): float(qr) for t, qr in zip(q_ids_list, q_probs_list) if qr > 0.0}
        if q_ids_list is not None
        else {}
    )
    tids = sorted(p_map)
    p_arr = np.array([p_map[t] for t in tids], dtype=np.float32)
    if q_ids_list is not None:
        q_arr = np.array([q_map.get(t, 0.0) for t in tids], dtype=np.float32)
        res = np.maximum(np.float32(0.0), p_arr - q_arr)
        mass = float(res.sum(dtype=np.float32))
        dist = (res / np.float32(mass)).astype(np.float32) if mass > 0.0 else p_arr
    else:
        dist = p_arr
    cum = np.cumsum(dist, dtype=np.float32)
    thr = np.float32(u_val) * cum[-1]
    hits = np.flatnonzero(cum > thr)
    if hits.size > 0:
        return tids[int(hits[0])]
    pos = np.flatnonzero(dist > 0.0)
    return tids[int(pos[-1])] if pos.size > 0 else tids[-1]


def choose(logits, temperature, top_p, top_k, rng):
    if temperature == 0:
        return mx.argmax(logits, axis=-1)
    vocab = int(logits.shape[-1])
    if 0 < top_k < vocab:
        p_ids, p_vals, exact_buf = _topk_probs_sparse(logits, temperature, top_p, top_k)
        u = rng.uniform(())
        mx.eval(exact_buf, p_ids, p_vals, u)
        if bool(exact_buf.item()):
            return mx.array(
                _sample_sparse_row(p_ids.tolist(), p_vals.tolist(), u.item()),
                mx.int32,
            )
        probs = probabilities(logits, temperature, top_p, top_k)
        cumulative = mx.cumsum(probs, axis=-1)
        threshold = u[..., None] * cumulative[..., -1:]
        crossed = cumulative > threshold
        last = mx.max(mx.where(probs > 0, mx.arange(vocab), -1), axis=-1)
        return mx.where(mx.any(crossed, axis=-1), mx.argmax(crossed, axis=-1), last)
    return sample_probs(probabilities(logits, temperature, top_p, top_k), rng)


def verify_round(
    logits,
    proposals,
    candidate_ids,
    q_rows,
    sampling,
    rng,
    stop_ids,
    *,
    extra_eval=(),
):
    temperature, top_p, top_k = sampling
    if proposals is None:
        tok = choose(logits[-1], temperature, top_p, top_k, rng)
        if extra_eval:
            mx.eval(tok, *extra_eval)
        return [int(tok.item())], 0
    if temperature:
        vocab = int(logits.shape[-1])
        if 0 < top_k < vocab:
            all_p_ids, all_p_vals, exact_buf = _topk_probs_sparse(
                logits, temperature, top_p, top_k
            )
            p_ids = all_p_ids[:-1]
            p_vals = all_p_vals[:-1]
            qt = mx.where(candidate_ids == proposals[:, None], q_rows, 0.0).sum(axis=-1)
            pt = mx.where(p_ids == proposals[:, None], p_vals, 0.0).sum(axis=-1)
            ratio = mx.minimum(1.0, pt / mx.where(qt > 0, qt, 1.0))
            u_accept = rng.uniform(qt.shape)
            flags = u_accept < mx.where(qt > 0, ratio, 1.0)
            u_corr = rng.uniform(qt.shape)
            mx.eval(exact_buf, flags, all_p_ids, all_p_vals, u_corr, *extra_eval)
            emitted: list[int] = []
            accepted = 0
            if bool(exact_buf.item()):
                p_ids_rows = all_p_ids.tolist()
                p_vals_rows = all_p_vals.tolist()
                q_ids_rows = candidate_ids.tolist()
                q_probs_rows = q_rows.tolist()
                u_corr_rows = u_corr.tolist()
                for idx, (token, ok) in enumerate(
                    zip(proposals.tolist(), flags.tolist(), strict=True)
                ):
                    if not ok:
                        rep = _sample_sparse_row(
                            p_ids_rows[idx],
                            p_vals_rows[idx],
                            u_corr_rows[idx],
                            q_ids_rows[idx],
                            q_probs_rows[idx],
                        )
                        emitted.append(int(rep))
                        return emitted, accepted
                    emitted.append(int(token))
                    accepted += 1
                    if int(token) in stop_ids:
                        return emitted, accepted
                u_bonus = rng.uniform(())
                mx.eval(u_bonus)
                emitted.append(
                    int(
                        _sample_sparse_row(
                            p_ids_rows[-1], p_vals_rows[-1], u_bonus.item()
                        )
                    )
                )
                return emitted, accepted

            p = probabilities(logits[:-1], temperature, top_p, top_k)
            pt_full = mx.take_along_axis(p, proposals[:, None], axis=-1)[..., 0]
            ratio_full = mx.minimum(1.0, pt_full / mx.where(qt > 0, qt, 1.0))
            flags_full = u_accept < mx.where(qt > 0, ratio_full, 1.0)
            mx.eval(flags_full)
            for idx, (token, ok) in enumerate(
                zip(proposals.tolist(), flags_full.tolist(), strict=True)
            ):
                if not ok:
                    q_row = mx.put_along_axis(
                        mx.zeros_like(p[idx]), candidate_ids[idx], q_rows[idx], axis=-1
                    )
                    residual = mx.maximum(0, p[idx] - q_row)
                    mass = residual.sum(axis=-1, keepdims=True)
                    correction = mx.where(
                        mass > 0, residual / mx.where(mass > 0, mass, 1), p[idx]
                    )
                    cum = mx.cumsum(correction, axis=-1)
                    crossed = cum > (u_corr[idx] * cum[-1])
                    last = mx.max(
                        mx.where(correction > 0, mx.arange(vocab), -1), axis=-1
                    )
                    rep = mx.where(mx.any(crossed), mx.argmax(crossed), last).item()
                    emitted.append(int(rep))
                    return emitted, accepted
                emitted.append(int(token))
                accepted += 1
                if int(token) in stop_ids:
                    return emitted, accepted
            emitted.append(int(choose(logits[-1], temperature, top_p, top_k, rng).item()))
            return emitted, accepted

        p = probabilities(logits[:-1], temperature, top_p, top_k)
        qt = mx.where(candidate_ids == proposals[:, None], q_rows, 0).sum(axis=-1)
        pt = mx.take_along_axis(p, proposals[:, None], axis=-1)[..., 0]
        ratio = mx.minimum(1.0, pt / mx.where(qt > 0, qt, 1))
        u_accept = rng.uniform(qt.shape)
        flags = u_accept < mx.where(qt > 0, ratio, 1)
        u_corr = rng.uniform(qt.shape)
        mx.eval(flags)
        emitted = []
        accepted = 0
        for idx, (token, ok) in enumerate(
            zip(proposals.tolist(), flags.tolist(), strict=True)
        ):
            if not ok:
                q_row = mx.put_along_axis(
                    mx.zeros_like(p[idx]), candidate_ids[idx], q_rows[idx], axis=-1
                )
                residual = mx.maximum(0, p[idx] - q_row)
                mass = residual.sum(axis=-1, keepdims=True)
                correction = mx.where(
                    mass > 0, residual / mx.where(mass > 0, mass, 1), p[idx]
                )
                cum = mx.cumsum(correction, axis=-1)
                crossed = cum > (u_corr[idx] * cum[-1])
                last = mx.max(
                    mx.where(correction > 0, mx.arange(vocab), -1), axis=-1
                )
                rep = mx.where(mx.any(crossed), mx.argmax(crossed), last).item()
                emitted.append(int(rep))
                return emitted, accepted
            emitted.append(int(token))
            accepted += 1
            if int(token) in stop_ids:
                return emitted, accepted
        emitted.append(int(choose(logits[-1], temperature, top_p, top_k, rng).item()))
        return emitted, accepted

    picks = mx.argmax(logits[:-1], axis=-1)
    bonus = mx.argmax(logits[-1], axis=-1)
    flags = picks == proposals
    mx.eval(picks, bonus, flags, *extra_eval)
    emitted = []
    accepted = 0
    for token, ok in zip(picks.tolist(), flags.tolist(), strict=True):
        t_int = int(token)
        emitted.append(t_int)
        if not ok:
            return emitted, accepted
        accepted += 1
        if t_int in stop_ids:
            return emitted, accepted
    emitted.append(int(bonus.item()))
    return emitted, accepted


def _build_draft_context(draft, tap_tail: mx.array | None, end_offset: int):
    if draft is None or tap_tail is None or tap_tail.shape[1] == 0:
        return None
    ctx = None
    tail_len = int(tap_tail.shape[1])
    start = end_offset - tail_len
    for j in range(0, tail_len, 2048):
        piece = tap_tail[:, j : j + 2048]
        ctx = draft.extend_context(ctx, piece, start + j + int(piece.shape[1]))
        mx.eval(ctx)
    return ctx


def _prefill_boundaries(start: int, end: int, marks: Sequence[int] | None, chunk_size: int = 2048) -> list[int]:
    pts = {end}
    for pos in range(start + chunk_size, end, chunk_size):
        pts.add(pos)
    if marks:
        for mk in marks:
            if start < int(mk) < end:
                pts.add(int(mk))
    return sorted(pts)


def qwen4_generate(
    target_wrapper,
    tokenizer,
    draft_bundle: dict[str, Any] | Any | None,
    *,
    prompt_ids: list[int],
    cache=None,
    ctx_caches=None,
    reuse_len: int = 0,
    max_new_tokens: int = 256,
    max_draft_tokens: int | None = 5,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    logprobs: int | None = None,
    seed: int | None = None,
    stop: list[str] | None = None,
    on_text: Callable[[str], None] | None = None,
    on_round: Callable[..., Any] | None = None,
    on_prefill: Callable[..., Any] | None = None,
    on_prefill_chunk: Callable[[int], None] | None = None,
    prefill_marks: Sequence[int] | None = None,
    cancelled: Callable[[], bool] | None = None,
    tap_tail_in: mx.array | None = None,
    **ignored_kwargs,
) -> GenResult:
    """Execute Qwen4-35B-A3B speculative or stock decode returning GenResult.

    opt-3a: automatically falls back to stock m=1 decoding whenever
    ``temperature > 0 and top_p >= 1.0 and top_k == 0``.
    Penalties and logprobs also fall back to exact m=1 decoding.
    """
    del ignored_kwargs
    if not prompt_ids:
        raise ValueError("Empty prompt_ids")
    max_tokens = max(1, int(max_new_tokens))
    temp = float(temperature)
    tp = float(top_p)
    tk = int(top_k)
    pen = _Penalizer(presence_penalty, frequency_penalty)
    lp_list: list | None = [] if logprobs is not None else None
    unrestricted = is_unrestricted_sampling(temp, tp, tk)
    needs_serial_stock = pen.active or lp_list is not None
    raw_target = target_wrapper.model
    turbo_runner = getattr(target_wrapper, "_qwen4_turbo", None)
    fast_draft = None
    shortlist = None
    use_turbo = (
        not unrestricted
        and not needs_serial_stock
        and draft_bundle is not None
        and turbo_runner is not None
        and max_draft_tokens is not None
        and int(max_draft_tokens) >= 1
    )
    if use_turbo:
        if isinstance(draft_bundle, dict):
            fast_draft = draft_bundle["fast_draft"]
            shortlist = draft_bundle.get("shortlist")
        else:
            fast_draft = getattr(draft_bundle, "fast_draft", None)
            shortlist = getattr(draft_bundle, "shortlist", None)
        if fast_draft is None:
            use_turbo = False
    if use_turbo:
        # Locked M3-OFF policy (opt-1a)
        turbo_runner._qsa_has_native = False
        # Clear ring state so separate requests never share stale drafter buffers.
        fast_draft._ring_key = None
        fast_draft._ring_bufs = None
        fast_draft._ring_pos = 0
        width_max = min(6, 1 + int(max_draft_tokens))
    else:
        width_max = 1

    if getattr(target_wrapper, "qwen4_turbo", None) is not None:
        if unrestricted:
            target_wrapper.qwen4_turbo["fallback_reason"] = "unrestricted_sampling_stock_fallback"
        elif needs_serial_stock:
            target_wrapper.qwen4_turbo["fallback_reason"] = "penalties_or_logprobs_stock_fallback"
        elif draft_bundle is not None and turbo_runner is not None and not use_turbo and max_draft_tokens not in (None, 0):
            target_wrapper.qwen4_turbo["fallback_reason"] = "drafter_unavailable"
        else:
            native_ok = bool(target_wrapper.qwen4_turbo.get("native_ext", False))
            target_wrapper.qwen4_turbo["fallback_reason"] = (
                None if native_ok else target_wrapper.qwen4_turbo.get("fallback_reason")
            )

    stop_ids = set(EOS_IDS) | eos_token_ids(tokenizer)

    rng = RandomStream(int(seed) if seed is not None else 42)
    t_start = perf_counter_ns()
    if cache is None:
        cache = raw_target.make_cache()
        reuse_len = 0
    configure_prefill_cache(cache, len(prompt_ids))

    reused = max(0, min(int(reuse_len), len(prompt_ids) - 1))
    tap_cap = (fast_draft.window - 1) if use_turbo else 0
    marks_set = {int(m) for m in (prefill_marks or ())}
    if use_turbo:
        # Keep the trailing (window - 1) Tap A rows covering both the stable
        # checkpoint boundary (when close to prompt end) and len(prompt_ids).
        tail_anchor = min(
            (m for m in marks_set if m >= max(0, len(prompt_ids) - 128)),
            default=len(prompt_ids),
        )
        tail_start = max(0, min(len(prompt_ids), tail_anchor) - tap_cap)
    else:
        tail_start = len(prompt_ids)

    ctx_holder = ctx_caches
    if use_turbo and ctx_holder is None and on_prefill is not None:
        from ..dflash_model import DFlashCtxWindow

        ctx_holder = [DFlashCtxWindow(cap=tap_cap)]

    tap_tail: mx.array | None = None
    if use_turbo and reused > 0:
        if tap_tail_in is not None:
            tap_tail = tap_tail_in
        elif ctx_holder and ctx_holder[0].k is not None and ctx_holder[0].end == reused:
            tap_tail = ctx_holder[0].k

    boundaries = _prefill_boundaries(reused, len(prompt_ids), prefill_marks, chunk_size=2048)

    h = None
    cur = reused
    with (TapCapture(raw_target, ["A"]) if use_turbo else nullcontext()) as taps:
        for b_end in boundaries:
            if cancelled is not None and cancelled():
                return GenResult(
                    text="", token_ids=[], num_tokens=0, num_rounds=0,
                    accept_lengths=[], target_forwards=0,
                    seconds=(perf_counter_ns() - t_start) / 1e9,
                    finish_reason="cancel", prompt_tokens=len(prompt_ids),
                    reused_tokens=reused,
                )
            chunk = prompt_ids[cur:b_end]
            h = raw_target.model(mx.array([chunk], dtype=mx.int32), cache)
            if use_turbo and taps is not None:
                if b_end <= tail_start and tap_tail is None:
                    taps.rows.clear()
                    mx.eval(h)
                else:
                    keep_from = 0 if tap_tail is not None else max(0, tail_start - cur)
                    rows = taps.take("A")[:, keep_from:]
                    mx.eval(h, rows)
                    tap_tail = rows if tap_tail is None else mx.concatenate([tap_tail, rows], axis=1)
                    if int(tap_tail.shape[1]) > tap_cap:
                        tap_tail = mx.contiguous(tap_tail[:, -tap_cap:])
                    mx.eval(tap_tail)
            else:
                mx.eval(h)
            flush_state(cache)
            cur = b_end
            if on_prefill_chunk is not None:
                on_prefill_chunk(cur)
            if on_prefill is not None and cur in marks_set:
                if ctx_holder and tap_tail is not None:
                    ctx_holder[0].set(tap_tail, end=cur)
                on_prefill(cache, ctx_holder, cur)

    if use_turbo:
        head_logits = turbo_runner.head(h[:, -1])[0]
        context = _build_draft_context(fast_draft, tap_tail, len(prompt_ids))
    else:
        head_logits = raw_target.lm_head(h[:, -1])[0]
        context = None

    anchor_logits = (
        head_logits - pen.block_penalty(head_logits.shape[-1], [], head_logits.dtype)[0]
        if pen.active
        else head_logits
    )
    anchor = choose(anchor_logits, temp, tp, tk, rng)
    first_tok = int(anchor.item())
    emitted: list[int] = [first_tok]
    pen.add([first_tok])
    if lp_list is not None:
        lp_list.extend(_logprobs_for_block(head_logits[None, :], [first_tok], int(logprobs)))

    decode_start = perf_counter_ns()
    prefill_s = (decode_start - t_start) / 1e9
    st = _Streamer(tokenizer, stop_ids, on_text, stop)
    st.update(emitted)
    ttft_s = (perf_counter_ns() - t_start) / 1e9

    accept_lengths: list[int] = []
    target_forwards = 1
    offset = len(prompt_ids)
    finish_reason = "stop" if (emitted[-1] in stop_ids or st.stopped) else "length"

    try:
        while len(emitted) < max_tokens and emitted[-1] not in stop_ids and not st.stopped:
            if cancelled is not None and cancelled():
                finish_reason = "cancel"
                break
            rem = max_tokens - len(emitted)
            width = min(width_max, rem)
            if use_turbo and width > 1:
                proposals, ids, q_rows = fast_draft(
                    anchor,
                    width,
                    context,
                    offset,
                    rng=rng,
                    temperature=temp,
                    top_p=tp,
                    top_k=tk,
                    shortlist=shortlist,
                )
                if q_rows is not None:
                    mx.eval(proposals, ids, q_rows)
                else:
                    mx.eval(proposals)
                block = mx.concatenate([anchor.reshape(1), proposals])
                try:
                    logits = turbo_runner(block[None], cache, tap="A", record_rollback=True)[0]
                except BaseException:
                    turbo_runner.abort(cache)
                    raise
                new_ids, accepted = verify_round(
                    logits,
                    proposals,
                    ids,
                    q_rows,
                    (temp, tp, tk),
                    rng,
                    stop_ids,
                    extra_eval=turbo_runner.pending_eval_arrays(cache),
                )
                keep = 1 + accepted
                turbo_runner.commit(cache, keep)
                offset += keep
                rows = turbo_runner.take_tap(keep)
                context = fast_draft.extend_context(context, rows, offset)
                drafted_n = width - 1
                round_src = "drafter"
                round_cap = width_max - 1
                target_forwards += 1
            else:
                step_logits = (
                    turbo_runner(anchor.reshape(1, 1), cache, tap="A", record_rollback=False)[0]
                    if use_turbo
                    else raw_target(anchor.reshape(1, 1), cache)[0]
                )
                raw_row = step_logits[-1]
                adj_row = (
                    raw_row - pen.block_penalty(raw_row.shape[-1], [], raw_row.dtype)[0]
                    if pen.active
                    else raw_row
                )
                tok = choose(adj_row, temp, tp, tk, rng)
                if use_turbo:
                    mx.eval(tok, *turbo_runner.pending_eval_arrays(cache))
                    rows = turbo_runner.take_tap(1)
                    offset += 1
                    context = fast_draft.extend_context(context, rows, offset)
                    round_cap = width_max - 1
                else:
                    mx.eval(tok)
                    offset += 1
                    round_cap = 0
                tok_int = int(tok.item())
                pen.add([tok_int])
                if lp_list is not None:
                    lp_list.extend(_logprobs_for_block(raw_row[None, :], [tok_int], int(logprobs)))
                new_ids, accepted = [tok_int], 0
                drafted_n = 0
                round_src = "plain"
                target_forwards += 1

            emitted.extend(new_ids)
            accept_lengths.append(len(new_ids))
            anchor = mx.array(emitted[-1], dtype=mx.int32)
            st.update(emitted)
            if on_round is not None:
                on_round(
                    drafted=drafted_n,
                    accepted=int(accepted),
                    committed=len(new_ids),
                    cap=round_cap,
                    source=round_src,
                )
            if emitted[-1] in stop_ids or st.stopped:
                finish_reason = "stop"
                break
        else:
            if emitted[-1] in stop_ids or st.stopped:
                finish_reason = "stop"
    finally:
        if use_turbo and turbo_runner is not None:
            turbo_runner.detach_cache(cache)
        flush_state(cache)

    st.flush()
    text = st.text if st.stopped else tokenizer.decode([t for t in emitted if t not in stop_ids])
    total_s = (perf_counter_ns() - t_start) / 1e9
    return GenResult(
        text=text,
        token_ids=emitted,
        num_tokens=len(emitted),
        num_rounds=len(accept_lengths) or 1,
        accept_lengths=accept_lengths,
        target_forwards=target_forwards,
        seconds=total_s,
        finish_reason=finish_reason,
        prefill_seconds=prefill_s,
        prompt_tokens=len(prompt_ids),
        reused_tokens=reused,
        ttft_seconds=ttft_s,
        logprobs=lp_list,
    )
