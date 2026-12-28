"""Capture the target activations that enter the DFlash context projector."""

from contextlib import ExitStack, contextmanager

import mlx.core as mx

TARGET_LAYERS = (19, 23, 27, 31, 35)
CANDIDATES = ("A", "E", "B", "C", "D")


@contextmanager
def intercept(owner, name, wrapper):
    """Temporarily wrap one module on the resident worker's single request thread."""
    original = getattr(owner, name)
    setattr(owner, name, wrapper(original))
    try:
        yield
    finally:
        setattr(owner, name, original)


class TapCapture:
    def __init__(self, target, candidates, layers=TARGET_LAYERS):
        self.target = target
        self.layers = tuple(layers)
        self.candidates = tuple(candidates)
        self.rows = {}
        self.stack = ExitStack()

    def hook(self, key):
        def wrap(fn):
            def capture(x, *args, **kwargs):
                result = fn(x, *args, **kwargs)
                self.rows[key] = result[0]
                return result

            return capture

        return wrap

    def __enter__(self):
        blocks = self.target.layers
        try:
            for name in self.candidates:
                for t in self.layers:
                    if name == "E":
                        # At all five sites, the following block has no PLE.
                        # Its first HC input is exactly the preceding block output.
                        layer = blocks[t + 1]
                        if layer.ple is not None:
                            raise ValueError("PLE changes the input to the next HC")
                        fn = self.mixer_hook((name, t))
                        attr = "attn_hyper_connection"
                    else:
                        delta = {"A": 1, "B": 0, "C": 2, "D": 0}[name]
                        layer = blocks[t + delta]
                        attr = (
                            "mlp_hyper_connection"
                            if name == "D"
                            else "attn_hyper_connection"
                        )
                        fn = self.hook((name, t))
                    self.stack.enter_context(intercept(layer, attr, fn))
        except BaseException:
            self.stack.close()
            raise
        return self

    def mixer_hook(self, key):
        def wrap(fn):
            def capture(x):
                self.rows[key] = self.target.model.hyper_connection_mixer(x)
                return fn(x)

            return capture

        return wrap

    def take(self, name):
        return mx.concatenate([self.rows.pop((name, t)) for t in self.layers], axis=-1)

    def __exit__(self, *exc):
        self.rows.clear()
        self.stack.close()
