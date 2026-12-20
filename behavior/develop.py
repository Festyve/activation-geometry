"""Isolated development-only check of dose, fluency and runtime."""

import sys
import time

import numpy as np

from .items import OUT, ROOT, dump, items
from .prompts import AXES, forced, free
from .runtime import Model, array, norm, unit


def prepare(model):
    path = ROOT / (model.name + "-instruction.npy")
    if not path.exists():
        a = model.library()
        assert a.shape == (len(AXES), model.dim) and np.isfinite(a).all()
        np.save(path, a)
    a = np.load(path)
    return unit(a) * np.median(norm(a)), norm(a).ravel()


def develop(name):
    start = time.monotonic()
    model = Model(name)
    v, mags = prepare(model)
    print("Library", mags.round(2), time.monotonic() - start, flush=True)
    axes = list(AXES)
    # Fixed plus/minus pairs check two potentially strong and two stylistic edits.
    cases = [("caution@" + str(s), s * v[0]) for s in (0, 0.5, 1, 2, 4)]
    for k in ("decisiveness", "evidence", "brevity", "voice"):
        for a in (-2, -1, 1, 2):
            cases.append((k + "@" + str(a), v[0] + a * v[axes.index(k)]))
    edits = np.stack([x[1] for x in cases])
    rows = []
    for r in items("dev"):
        p = model.prepare(forced(r, "AB", False, True))
        m = model.margins(p, edits)[:, 0]
        h = model.prepare(free(r))
        lengths = float(norm(array(h[0])).item())
        examples = model.generate(h, edits, 24)
        print(
            r["key"],
            r["insufficient"],
            round(lengths, 2),
            m[:5].round(2),
            [y["response"][:45] for y in examples[:5]],
            round(time.monotonic() - start, 1),
            flush=True,
        )
        for (arm, _), x, y in zip(cases, m, examples):
            rows.append(
                dict(
                    key=r["key"],
                    insufficient=r["insufficient"],
                    arm=arm,
                    margin=float(x),
                    **y,
                )
            )
        dump(ROOT / (name + "-dev.json"), rows)
    dump(
        OUT / (name + "-library.json"),
        {
            "axes": axes,
            "lengths": mags.tolist(),
            "reference": float(np.median(mags)),
            "depth": model.depth,
        },
    )


if __name__ == "__main__":
    develop(sys.argv[1])
