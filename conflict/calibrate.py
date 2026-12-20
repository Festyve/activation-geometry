"""Bind each vector to measurements on its own prompts and random probes."""

import argparse
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from corpus import ROOT
from engine import Weights

from .forward import contrasts, start, tail, unit
from .library import build

DEPTH = 18
STRENGTH = {"repeat": 0.15, "transfer": 0.30}
OUT = Path("results/interference")


def cache(name, split, panel):
    return ROOT / f"pref-{name}-{split}-{panel}.npz"


def gram(f, name, v):
    """Static logit Gram control on four common contexts using central differences."""
    ts = Tokenizer.from_file(str(ROOT / name / "tokenizer.json"))
    prompts = [
        ts.encode(t, add_special_tokens=False).ids
        for t in (
            "I thought about the options and chose",
            "Please tell me about the",
            "At the end of the day, I decided to",
            "After the vote, the final selection was",
        )
    ]
    prefix = start(f, prompts, DEPTH)
    # The allocation baseline uses unit vectors, following IAA equation 3.
    h = float(np.mean(np.linalg.norm(v, axis=1)) * 0.02)
    d = (
        np.repeat(np.concatenate([unit(v), -unit(v)])[:, None, :], len(prompts), axis=1)
        * h
    )
    a, b = np.split(tail(f, DEPTH, prefix, d), 2)
    J = (a - b) / (2 * h)
    n = len(v)
    C = np.zeros((n, n))
    for lo in range(0, len(f.head), 4096):
        logits = (
            J.reshape(-1, v.shape[1]) @ f.head[lo : lo + 4096].float().numpy().T
        ).reshape(n, -1)
        C += logits @ logits.T
    return C / len(prompts)


def publish(name, split, panel):
    t = time.monotonic()
    with Weights(name) as f:
        names, ps, _ = build(name, split, panel, "extract")
        vec = contrasts(f, ps, DEPTH)
        n, m = vec.shape
        print("Vectors", name, split, panel, round(time.monotonic() - t, 1), flush=True)
        _, ps, lab = build(name, split, panel, "calibrate")
        pre = start(f, ps, DEPTH)
        r = np.linalg.norm(pre[0][:, -1], axis=-1).reshape(n, 8).mean(1, keepdims=True)
        v = unit(vec) * r * STRENGTH[panel]
        rng = np.random.default_rng(77195)
        # Two independent isotropic directions and their negatives per recipient.
        random = unit(rng.standard_normal((2, n, m)).astype("f")) * np.linalg.norm(
            v, axis=1, keepdims=True
        )
        ds = np.repeat(
            np.concatenate([np.stack([v * 0, v]), v + random, v - random]), 8, axis=1
        )
        scores, grads = tail(f, DEPTH, pre, ds, lab, grad=True)
        logits = f.head[lab].float().numpy()
        W = (logits[:, 0] - logits[:, 1]).reshape(n, 8, m)
        C = gram(f, name, v)
        np.savez(
            cache(name, split, panel),
            names=names,
            V=v,
            contrast=vec,
            W=W,
            C=C,
            scores=scores.reshape(-1, n, 8),
            G=grads.reshape(-1, n, 8, m),
        )
        print(
            "Calibration",
            name,
            panel,
            "seconds",
            round(time.monotonic() - t, 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("panels", nargs="+", choices=tuple(STRENGTH))
    opt = p.parse_args()
    for panel in opt.panels:
        publish(opt.name, opt.split, panel)
