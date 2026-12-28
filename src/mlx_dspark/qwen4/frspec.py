"""Build the fixed drafter shortlist from the pinned vocabulary and selector."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np


def validate_shortlist_ids(ids, size, vocab_size, anchors):
    """Validate a candidate sorted unique shortlist ID array against vocabulary and anchor rules."""
    arr = np.asarray(ids)
    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("Shortlist override IDs must be a 1D integer array")
    arr_i64 = arr.astype(np.int64, copy=False)
    if arr_i64.shape[0] != int(size):
        raise ValueError(f"Expected {size} shortlist IDs, got {arr_i64.shape[0]}")
    if arr_i64.size == 0 or arr_i64[0] < 0 or arr_i64[-1] >= int(vocab_size):
        raise ValueError("Shortlist override IDs out of vocabulary bounds")
    if arr_i64.size > 1 and not bool(np.all(arr_i64[:-1] < arr_i64[1:])):
        raise ValueError("Shortlist override IDs must be strictly ascending and unique")
    present = set(int(x) for x in arr_i64.tolist())
    missing = set(int(a) for a in anchors) - present
    if missing:
        raise ValueError(f"Shortlist override is missing {len(missing)} required anchor token(s)")
    return arr_i64.astype(np.int32)


class Shortlist:
    def __init__(self, tokenizer, draft, size=65536, *, ids_override=None):
        data = json.loads(Path(tokenizer).read_text())
        vocab = data["model"]["vocab"]
        book = draft.candidate_selector.successor_codebook
        n = book.shape[0]
        # Include byte-alphabet singletons, special tokens, and common code punctuation.
        anchors = {t["id"] for t in data["added_tokens"]}
        anchors.update(
            idx
            for token, idx in vocab.items()
            if len(token) == 1
            or token
            in {
                "def",
                "return",
                "class",
                "import",
                "->",
                "==",
                "!=",
                "//",
                "()",
                "[]",
                "{}",
                "ĠĠĠĠ",
            }
        )
        if not len(anchors) <= size <= n:
            raise ValueError("Invalid shortlist size")
        if ids_override is not None:
            if isinstance(ids_override, (str, Path)):
                p = Path(ids_override)
                if p.suffix == ".npy":
                    loaded = np.load(p, allow_pickle=False)
                elif p.suffix == ".json":
                    loaded = np.asarray(json.loads(p.read_text(encoding="utf-8")))
                else:
                    raise ValueError(f"Unsupported shortlist override file format: {p.suffix}")
            else:
                loaded = ids_override
            chosen_ids = validate_shortlist_ids(loaded, size, n, anchors)
        else:
            rank = np.full(n, n, dtype=np.int64)
            for i, pair in enumerate(data["model"]["merges"]):
                pieces = pair.split(" ") if isinstance(pair, str) else pair
                idx = vocab.get("".join(pieces))
                if idx is not None:
                    rank[idx] = min(rank[idx], i)
            # Rank fusion gives BPE frequency and successor strength equal weight.
            norm = np.concatenate(
                [
                    np.asarray(
                        mx.linalg.norm(book[i : i + 4096].astype(mx.float32), axis=-1)
                    )
                    for i in range(0, n, 4096)
                ]
            )
            strength = np.argsort(np.argsort(-norm, kind="stable"), kind="stable")
            score = rank + strength
            score[list(anchors)] = -1
            chosen_ids = np.sort(np.argsort(score, kind="stable")[:size]).astype(np.int32)
        self.ids = mx.array(chosen_ids)
        head = draft.lm_head
        self.weight = head.weight[self.ids]
        self.scales = head.scales[self.ids] if hasattr(head, "scales") else None
        if self.scales is not None:
            self.biases = head.biases[self.ids] if head.biases is not None else None
            self.params = dict(
                group_size=head.group_size, bits=head.bits, mode=head.mode
            )
        mx.eval(self.weight, self.ids)
        if self.scales is not None:
            mx.eval(self.scales, self.biases)

    def project(self, hidden):
        if self.scales is None:
            return hidden @ self.weight.T
        return mx.quantized_matmul(
            hidden,
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            **self.params,
        )
