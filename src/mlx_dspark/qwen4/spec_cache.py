"""Commit a contiguous prefix of a verified block on one unpadded sequence."""

from collections import defaultdict
from contextlib import ExitStack

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk
from mlx_lm.models.cache import ArraysCache, CacheList

from .taps import intercept


def fork_cache(target, cache):
    """Give the benchmark an independent cursor and array handles at the same prefix."""
    clone = target.make_cache()
    for source, dest in zip(cache, clone, strict=True):
        if isinstance(source, CacheList):
            for src, dst in zip(source.caches, dest.caches, strict=True):
                dst.offset = src.offset
                if src.keys is not None:
                    dst.keys, dst.values = mx.array(src.keys), mx.array(src.values)
        else:
            dest.cache = list(source.cache)
            dest.left_padding, dest.lengths = source.left_padding, source.lengths
    return clone


class ChainTransaction:
    """Keep GDN and PLE inputs for local state replay. The QSA buffers stay in place."""

    def __init__(self, target, cache, width):
        self.target = target
        self.cache = cache
        self.width = width
        self.before = {}
        self.inputs = {}
        self._gdn_traces = defaultdict(dict)
        self._ple_traces = defaultdict(dict)
        self.stack = ExitStack()

    def recorder(self, key):
        def wrap(fn):
            def record(*args, **kwargs):
                self.inputs[key] = (fn, args, kwargs)
                return fn(*args, **kwargs)

            return record

        return wrap

    def _trace_output(self, store, field):
        def wrap(fn):
            def call(*args, **kwargs):
                out = fn(*args, **kwargs)
                store[field] = out
                return out

            return call

        return wrap

    def _trace_conv1d(self, store):
        def wrap(fn):
            def call(conv_input, *args, **kwargs):
                raw_conv = fn(conv_input, *args, **kwargs)
                store["conv_input"] = conv_input
                store["raw_conv"] = raw_conv
                return raw_conv

            return call

        return wrap

    def _trace_first_arg(self, store, field):
        def wrap(fn):
            def call(first, *args, **kwargs):
                store[field] = first
                return fn(first, *args, **kwargs)

            return call

        return wrap

    def __enter__(self):
        try:
            for i, (layer, c) in enumerate(
                zip(self.target.layers, self.cache, strict=True)
            ):
                if isinstance(c, CacheList):
                    offsets = tuple(kv.offset for kv in c.caches)
                    if len(offsets) != 2 or offsets[0] != offsets[1]:
                        raise ValueError("QSA offsets disagree")
                    self.before[i] = offsets[0]
                    continue
                if (
                    not isinstance(c, ArraysCache)
                    or c.left_padding is not None
                    or c.lengths is not None
                ):
                    raise ValueError("Expected a single unpadded recurrent cache")
                self.before[i] = tuple(c.cache)
                la = layer.linear_attn
                self.stack.enter_context(
                    intercept(layer, "linear_attn", self.recorder((i, "linear_attn")))
                )
                self.stack.enter_context(
                    intercept(
                        la, "in_proj_a", self._trace_output(self._gdn_traces[i], "a")
                    )
                )
                self.stack.enter_context(
                    intercept(
                        la, "in_proj_b", self._trace_output(self._gdn_traces[i], "b")
                    )
                )
                self.stack.enter_context(
                    intercept(la, "conv1d", self._trace_conv1d(self._gdn_traces[i]))
                )
                if (ple := layer.ple) is not None:
                    self.stack.enter_context(
                        intercept(layer, "ple", self.recorder((i, "ple")))
                    )
                    self.stack.enter_context(
                        intercept(
                            ple,
                            "_short_conv",
                            self._trace_first_arg(self._ple_traces[i], "conv_x"),
                        )
                    )
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stack.close()
        if exc_type is not None:
            self._gdn_traces.clear()
            self._ple_traces.clear()
            self.inputs.clear()
            for i, c in enumerate(self.cache):
                old = self.before[i]
                if isinstance(c, CacheList):
                    for kv in c.caches:
                        kv.trim(kv.offset - old)
                else:
                    c.cache = list(old)

    def commit(
        self,
        keep,
        *,
        corrupt_gdn_offset=False,
        skip_ple_rollback=False,
        skip_qsa_trim=False,
    ):
        if not 1 <= keep <= self.width <= 16:
            raise ValueError("Invalid contiguous commit length")
        for i, c in enumerate(self.cache):
            if isinstance(c, CacheList) and any(
                k.offset != self.before[i] + self.width for k in c.caches
            ):
                raise ValueError("QSA verify width differs from the transaction")
        rejected = self.width - keep
        try:
            if not rejected:
                return
            for i, c in enumerate(self.cache):
                old = self.before[i]
                if isinstance(c, CacheList):
                    # The indexer stores its pooled block keys at token-row offsets.
                    if not skip_qsa_trim and c.trim(rejected) != rejected:
                        raise RuntimeError("Incomplete QSA trim")
                    continue
                c[0], c[1] = old[:2]
                if len(old) == 4 and not skip_ple_rollback:
                    c[2], c[3] = old[2:]
                    _, (_h, ids, _), kwargs = self.inputs[i, "ple"]
                    if kwargs.get("mask") is not None:
                        raise ValueError("Padded PLE replay is unsupported")
                    ple = self.target.layers[i].ple
                    eos = ple.ple_embedding.eos_token_id
                    n_hist = ple.ple_embedding.ngram_size - 1
                    prev = (
                        (old[3] ^ eos)
                        if old[3] is not None
                        else mx.full((ids.shape[0], n_hist), eos, ids.dtype)
                    )
                    hist = mx.concatenate([prev, ids[:, :keep]], axis=1)
                    c[3] = mx.contiguous(hist[:, -n_hist:]) ^ eos

                    conv_x = self._ple_traces[i]["conv_x"][:, :keep]
                    n_conv = ple.short_conv_state_len
                    st = (
                        old[2]
                        if old[2] is not None
                        else mx.zeros(
                            (conv_x.shape[0], n_conv, conv_x.shape[-1]),
                            dtype=conv_x.dtype,
                        )
                    )
                    full = mx.concatenate([st, conv_x], axis=1)
                    c[2] = mx.contiguous(full[:, -n_conv:])

                fn, (x, mask, _), _kwargs = self.inputs[i, "linear_attn"]
                n = keep + int(corrupt_gdn_offset)
                if mask is not None:
                    fn(x[:, :n], mask[..., :n], c)
                else:
                    la = self.target.layers[i].linear_attn
                    tr = self._gdn_traces[i]
                    n_keep = la.conv_kernel_size - 1
                    c[0] = mx.contiguous(tr["conv_input"][:, n : n + n_keep])
                    conv_out = nn.silu(tr["raw_conv"][:, :n])
                    q, k, v = mx.split(
                        conv_out, [la.key_dim, 2 * la.key_dim], axis=-1
                    )
                    batch = conv_out.shape[0]
                    q = q.reshape(batch, n, la.n_k, la.dk)
                    k = k.reshape(batch, n, la.n_k, la.dk)
                    v = v.reshape(batch, n, la.n_v, la.dv)
                    q, k = normalize_qk(q, k, inv_scale=la.dk**-0.5, eps=1e-6)
                    _, state = gated_delta_update(
                        q,
                        k,
                        v,
                        a=tr["a"][:, :n],
                        b=tr["b"][:, :n],
                        A_log=la.A_log,
                        dt_bias=la.dt_bias,
                        state=old[1],
                        mask=None,
                        use_kernel=not la.training,
                    )
                    c[1] = state
        finally:
            self._gdn_traces.clear()
            self._ple_traces.clear()
            self.inputs.clear()
