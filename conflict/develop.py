"""Choose block and strength using only the ten development contrasts."""

import sys
import time

import numpy as np

from conflict.forward import contrasts, start, tail, unit
from conflict.library import QWEN, build
from engine import Weights

t = time.time()
name = sys.argv[1] if len(sys.argv) > 1 else QWEN
with Weights(name) as f:
    for depth in (18, 12) if name == QWEN else (18,):
        for panel in ("repeat", "transfer"):
            names, ps, _ = build(name, "dev", panel, "extract")
            vec = contrasts(f, ps, depth)
            print("extract", name, panel, depth, time.time() - t, flush=True)
            _, ps, lab = build(name, "dev", panel, "calibrate")
            prefix = start(f, ps, depth)
            radius = np.linalg.norm(prefix[0][:, -1], axis=-1)
            rad = radius.reshape(-1, 8).mean(1)
            print(
                "rel",
                np.round(np.linalg.norm(vec, axis=-1) / rad, 3),
                "rad",
                rad.mean(),
                flush=True,
            )
            mag = np.array([0, 0.03, 0.06, 0.10, 0.15, 0.22, 0.30, 0.45, 0.60]).astype(
                "f"
            )
            ds = (
                mag[:, None, None]
                * np.repeat(unit(vec) * rad[:, None], 8, axis=0)[None]
            )
            scores = tail(f, depth, prefix, ds, lab)
            print(
                "calib",
                time.time() - t,
                "wins",
                (scores > 0).sum(-1),
                "gain",
                np.round((scores - scores[0]).mean(-1), 2),
                flush=True,
            )
            _, ps, lab = build(name, "dev", panel, "evaluate")
            prefix = start(f, ps, depth)
            scores = tail(f, depth, prefix, ds, lab)
            print(
                "dev",
                time.time() - t,
                "wins",
                (scores > 0).sum(-1),
                "gain",
                np.round((scores - scores[0]).mean(-1), 2),
                flush=True,
            )
