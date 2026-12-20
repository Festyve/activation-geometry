"""Compute the audit file after the forecasts have been frozen."""

import argparse
import csv
import time

import numpy as np

from engine import Weights

from .calibrate import DEPTH, OUT, cache
from .compose import combine
from .forward import start, tail
from .library import build


def write(path, rows):
    with path.open("w") as fd:
        w = csv.DictWriter(fd, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def file(name, split, panel, kind):
    return OUT / f"{name}-{split}-{panel}-{kind}.csv"


def forecast(name, split, panel):
    if panel == "fresh":
        from .fresh import build_forecast

        assert split == "test"
        return build_forecast(name)
    with np.load(cache(name, split, panel)) as table:
        names = table["names"]
        scores, edits = combine(table)
        n = len(names)
        rows = []
        for i in range(n):
            for j in range(n):
                if i != j:
                    rows.append(
                        dict(
                            i=i,
                            j=j,
                            recipient=names[i],
                            partner=names[j],
                            **{k: float(z[i, j]) for k, z in scores.items()},
                        )
                    )
        return rows, edits, table["V"]


def freeze(name, split, panel):
    rows, _, _ = forecast(name, split, panel)
    write(file(name, split, panel, "forecast"), rows)


def measure(name, split, panel):
    rows, edits, V = forecast(name, split, panel)
    with file(name, split, panel, "forecast").open() as fd:
        saved = list(csv.DictReader(fd))
    assert len(rows) == len(saved)
    for row, r in zip(rows, saved, strict=True):
        for k, v in row.items():
            assert str(v) == r[k] or (
                isinstance(v, float) and abs(v - float(r[k])) < 1e-5
            )
    names, ps, lab = build(
        name,
        split,
        "transfer" if panel == "fresh" else panel,
        "evaluate",
        fresh=panel == "fresh",
    )
    n = len(names)
    assert all(row["recipient"] == names[row["i"]] for row in rows)
    other = np.array([[j for j in range(n) if j != i] for i in range(n)])
    t = time.monotonic()
    records = []
    with Weights(name) as f:
        initial, lengths = start(f, ps, DEPTH)
        batch = 4 if f.cfg.hidden_size > 1200 else 8
        for i0 in range(0, n, batch):
            I = np.arange(i0, min(n, i0 + batch))
            P = slice(i0 * 8, (I[-1] + 1) * 8)
            patches = [V[I][None] * 0, V[I][None]]
            for mat in edits.values():
                patches.append(mat[I[:, None], other[I]].transpose(1, 0, 2))
            d = np.repeat(np.concatenate(patches), 8, axis=1)
            z = tail(f, DEPTH, (initial[P], lengths[P]), d, lab[P]).reshape(
                len(d), len(I), 8
            )
            combined = z[2:].reshape(len(edits), n - 1, len(I), 8)
            for pos, i in enumerate(I):
                for loc, j in enumerate(other[i]):
                    for k in range(8):
                        vals = {
                            key: float(combined[w, loc, pos, k])
                            for w, key in enumerate(edits)
                        }
                        records.append(
                            dict(
                                i=i,
                                j=j,
                                prompt=k,
                                baseline=float(z[0, pos, k]),
                                single=float(z[1, pos, k]),
                                **vals,
                            )
                        )
            print(
                "Scored",
                name,
                panel,
                I[-1] + 1,
                round(time.monotonic() - t, 1),
                flush=True,
            )
    write(file(name, split, panel, "margins"), records)
    print(
        "Wins",
        {k: sum(row[k] > 0 for row in records) for k in list(records[0])[3:]},
        len(records),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "measure"])
    p.add_argument("name")
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("panels", nargs="+", choices=["transfer", "repeat"])
    opt = p.parse_args()
    for panel in opt.panels:
        (freeze if opt.stage == "freeze" else measure)(opt.name, opt.split, panel)
