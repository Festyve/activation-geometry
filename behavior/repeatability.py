"""Descriptive reliability across every division into two disjoint test halves."""

from itertools import combinations

import numpy as np

from .analyze import MODELS, SETS, block_answers, limits, number, public_data, rho
from .items import OUT, dump


def halves():
    # Fix the first block on the left to avoid counting the reverse twice.
    ids = np.array([(0, *rest) for rest in combinations(range(1, 18), 8)])
    w = np.zeros((len(ids), 18))
    w[np.arange(len(ids))[:, None], ids] = 1
    assert np.all(w.sum(1) == 9) and len(w) == 24310
    return w


def compare(x, w):
    r = []
    for start in range(0, len(w), 500):
        v = w[start : start + 500]
        a = np.einsum("db,b...->d...", v, x)
        b = np.einsum("db,b...->d...", 1 - v, x)
        y = rho(a, b)
        if y.ndim == 2:
            y = y.mean(1)
        r.extend(y)
    a = np.array(r)
    valid = a[np.isfinite(a)]
    return {
        "median": number(np.median(valid)) if len(valid) else None,
        "middle_90_percent": limits(a, [0.05, 0.95]),
        "defined": len(valid),
    }


def main():
    w = halves()
    out = {"splits": len(w), "cells": {}}
    for model in MODELS:
        for ds in SETS:
            _, mc, text = public_data(model, ds)
            y, binary, free, _ = block_answers(mc, text["disclaimer"])
            out["cells"][model + "-" + ds] = {
                k: compare(x, w)
                for k, x in (("forced", y), ("choice", binary), ("free", free))
            }
    dump(OUT / "repeatability.json", out)
    for key, cell in out["cells"].items():
        print(key, [(k, v["median"], v["defined"]) for k, v in cell.items()])


if __name__ == "__main__":
    main()
