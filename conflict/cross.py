"""Swap input and readout vocabularies in the calibration pass only."""

import sys

import numpy as np

from .report import MODELS, OUT, capture, collate, design, interval, read, save


def estimate(name):
    from engine import Weights

    from .calibrate import DEPTH, cache
    from .forward import start, tail, unit
    from .library import build

    with np.load(cache(name, "test", "transfer")) as table:
        v = table["V"]
    n = len(v)
    pred = {}
    inputs = {
        letter: build(
            name, "test", "transfer", "calibrate", diagnostic_test_words=(letter == "B")
        )
        for letter in "AB"
    }
    with Weights(name) as f:
        for code, (_, ps, _) in inputs.items():
            pre = start(f, ps, DEPTH)
            for goal, (_, _, labels) in inputs.items():
                _, g = tail(
                    f, DEPTH, pre, np.repeat(v[None], 8, axis=1), labels, grad=True
                )
                pred[code + goal] = -g.reshape(n, 8, -1).mean(1).astype(float) @ v.T
                U = f.head[labels].float().numpy()
                pred["raw" + goal] = (
                    -unit((U[:, 0] - U[:, 1]).reshape(n, 8, -1).mean(1)) @ unit(v).T
                )
            print(name, code, flush=True)
    i, j, _, base, _ = collate(f"{name}-test-transfer")
    err = np.max(np.abs(pred["AA"][i, j] - base["solo_drop"]))
    print(name, "A/A max absolute discrepancy", err, flush=True)
    assert err < 0.001
    rows = [
        dict(i=a, j=b, **{key: float(y[a, b]) for key, y in pred.items()})
        for a, b in zip(i, j)
    ]
    save(name + "-cross", rows)


def rho(x, y, W):
    # Weighted midranks. Integer multiplicities give the same Spearman correlation
    # as explicitly repeating retained observations.
    def ranks(values):
        order = np.argsort(values)
        z = values[order]
        starts = np.r_[0, np.nonzero(np.diff(z))[0] + 1]
        inv = np.cumsum(np.r_[0, np.diff(z) != 0])
        mass = np.add.reduceat(W[:, order], starts, axis=1)
        centered = (
            np.cumsum(mass, axis=1) - 0.5 * mass - 0.5 * mass.sum(1, keepdims=True)
        )
        return centered[:, inv[np.argsort(order)]]

    a, b = ranks(x), ranks(y)
    return np.sum(W * a * b, axis=1) / np.sqrt(
        np.sum(W * a * a, axis=1) * np.sum(W * b * b, axis=1)
    )


def analyze():
    summary = []
    for name in MODELS:
        if not (OUT / (name + "-cross.csv")).exists():
            continue
        prefix = f"{name}-test-transfer"
        i, j, _, orig, M = collate(prefix)
        rows = read(OUT / (name + "-cross.csv"))
        assert [(int(r["i"]), int(r["j"])) for r in rows] == list(zip(i, j))
        preds = {
            k: np.array([float(row[k]) for row in rows]) for k in list(rows[0])[2:]
        }
        assert np.max(np.abs(preds["AA"] - orig["solo_drop"])) < 0.001
        labels = read(OUT / (prefix + "-reused.csv"))
        prior = np.array(
            [[float(r[k]) for r in labels] for k in ("single", "combined")]
        ).reshape(2, -1, 8)
        W = design(i, j)
        results = {}
        for match, miss, single, comb in [
            ("A", "B", *prior),
            ("B", "A", M["single"], M["sum"]),
        ]:
            loss = ((single > 0) & (comb <= 0)).sum(-1)
            drop = (single - comb).mean(-1)
            for code, key in [
                ("both", match * 2),
                ("neither", miss * 2),
                ("input", match + miss),
                ("readout", miss + match),
                ("raw_match", "raw" + match),
                ("raw_miss", "raw" + miss),
            ]:
                risk = preds[key]
                vals = np.stack([capture(risk, loss, W), rho(risk, drop, W)])
                results[code] = results.get(code, 0) + vals * 0.5
                summary.append(
                    dict(
                        model=name,
                        outcome=match,
                        match=code,
                        **interval(vals[0], "capture"),
                        **interval(vals[1], "rho"),
                    )
                )
        results["match_gain"] = results["both"] - results["neither"]
        results["readout_minus_input"] = results["readout"] - results["input"]
        for code, vals in results.items():
            summary.append(
                dict(
                    model=name,
                    outcome="average",
                    match=code,
                    **interval(vals[0], "capture"),
                    **interval(vals[1], "rho"),
                )
            )
    save("crossed", summary)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for model in sys.argv[1:]:
            estimate(model)
    else:
        analyze()
