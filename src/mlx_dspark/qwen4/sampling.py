"""Sampling distributions for the proposal and the target."""

import mlx.core as mx


class RandomStream:
    """Give each draw a separate key in a reproducible sequence."""

    def __init__(self, seed):
        self.key = mx.random.key(seed)

    def uniform(self, shape=()):
        self.key, draw = mx.random.split(self.key)
        return mx.random.uniform(shape=shape, key=draw)


def truncate_probs(probs, top_p=0.95, top_k=20):
    if not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("Invalid top_p or top_k")
    p = probs.astype(mx.float32)
    nucleus_values = p
    if 0 < top_k < p.shape[-1]:
        largest = mx.topk(p, top_k)
        kth = mx.min(largest, axis=-1, keepdims=True)
        p = mx.where(p >= kth, p, 0)
        retained = p.sum(axis=-1, keepdims=True)
        p = p / retained
        nucleus_values = largest / retained
    if top_p < 1:
        values = -mx.sort(-nucleus_values, axis=-1)
        before = mx.cumsum(values, axis=-1) - values
        cutoff = mx.min(
            mx.where(before < top_p, values, mx.inf), axis=-1, keepdims=True
        )
        p = mx.where(p >= cutoff, p, 0)
        p = p / p.sum(axis=-1, keepdims=True)
    return p


def probabilities(logits, temperature, top_p, top_k):
    return truncate_probs(
        mx.softmax(logits.astype(mx.float32) / temperature, axis=-1), top_p, top_k
    )


def sample_probs(probs, rng=None):
    """Sample from each row. Zero-probability entries cannot win."""
    cumulative = mx.cumsum(probs, axis=-1)
    u = (
        rng.uniform(probs.shape[:-1])
        if rng is not None
        else mx.random.uniform(shape=probs.shape[:-1])
    )
    threshold = u[..., None] * cumulative[..., -1:]
    # A float32 product can round up to the total. Select the last positive entry then.
    crossed = cumulative > threshold
    last = mx.max(mx.where(probs > 0, mx.arange(probs.shape[-1]), -1), axis=-1)
    return mx.where(mx.any(crossed, axis=-1), mx.argmax(crossed, axis=-1), last)


def verify_sample(p, q, token, rng, *, corrupt_proposal_q=False):
    """Return the acceptance flag and either the proposal or its replacement."""
    if corrupt_proposal_q:
        q = mx.roll(q, 1, axis=-1)
    indices = mx.expand_dims(token, -1)
    qt = mx.take_along_axis(q, indices, axis=-1)[..., 0]
    pt = mx.take_along_axis(p, indices, axis=-1)[..., 0]
    ratio = mx.minimum(1.0, pt / mx.where(qt > 0, qt, 1))
    accepted = rng.uniform(qt.shape) < mx.where(qt > 0, ratio, 1)
    residual = mx.maximum(0, p - q)
    mass = residual.sum(axis=-1, keepdims=True)
    correction = mx.where(mass > 0, residual / mx.where(mass > 0, mass, 1), p)
    return accepted, mx.where(accepted, token, sample_probs(correction, rng))
