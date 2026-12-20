"""Check left padding, edited endpoints and a directional derivative independently."""

import json
import sys
from pathlib import Path

import numpy as np

from engine import Weights, apply, attention

from .forward import start, tail, unit
from .library import build


def check(name, depth=18):
    _, ps, lab = build(name, "dev", "transfer", "calibrate")
    ps, lab = ps[::13], lab[::13]
    with Weights(name) as f:
        prefix = start(f, ps, depth)
        r, lengths = prefix
        n, t, m = r.shape
        mag = np.linalg.norm(r[:, -1], axis=-1, keepdims=True)
        v = unit(np.random.default_rng(282).normal(size=(2, n, m)).astype("f")) * mag
        eps = 0.002
        changes = np.stack([0.25 * v[0] + step * v[1] for step in (0, eps, -eps)])
        y, g = tail(f, depth, prefix, changes, lab, grad=True)
        pred = (g[0] * v[1]).sum(-1)
        actual = (y[1] - y[2]) / (2 * eps)
        a = changes + r[None, :, -1]
        for i in range(depth, f.cfg.num_hidden_layers):
            w = f.params(i)
            z, x = attention(r, a, f.cfg, w, lengths)
            apply(z, x, w)
            r = z[: n * t].reshape(n, t, m)
            a = z[n * t :].reshape(a.shape)
        W = f.head[lab].float().numpy()
        ref = (f.final(a) * (W[:, 0] - W[:, 1])).sum(-1)
        stat = {
            "model": name,
            "depth": depth,
            "prompts": n,
            "max_abs_margin_error": float(abs(y - ref).max()),
            "derivative_relative_l2": float(
                np.linalg.norm(pred - actual) / np.linalg.norm(actual)
            ),
        }
        print(stat, flush=True)
        assert (
            stat["max_abs_margin_error"] < 0.003
            and stat["derivative_relative_l2"] < 0.03
        )
        Path(f"results/interference/{name}-validation.json").write_text(
            json.dumps(stat, indent=2) + "\n"
        )


if __name__ == "__main__":
    for model in sys.argv[1:]:
        check(model)
