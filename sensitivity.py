"""Post hoc sensitivity summaries. No fitting or additional model queries on the replication set."""

import sys

import numpy as np
from scipy.stats import spearmanr

from analyze import ALL, METHODS, METRICS, OUT, csvout, cube, read
from corpus import ROOT


def ratios(names):
    blocks, X = cube(names, True)
    out = []
    for m in METHODS[1:]:
        for subset, ix in [
            ("all", slice(None)),
            ("initial", slice(8)),
            ("larger", slice(8, None)),
        ]:
            a = X[ix, METHODS.index(m), :, 0]
            p = X[ix, 0, :, 0]
            if not len(a):
                continue

            def geom(v):
                return np.exp(np.log(v).mean(0))

            def leave(x):
                return x.sum(1, keepdims=True) - x.reshape(len(a), -1, 2).sum(2)

            loo = geom(leave(a) / leave(p))
            win = a < p
            # Drop the same extreme prompts in both arms. Rank by the larger KL, within each site.
            cutoff = np.quantile(np.maximum(a, p), 0.99, axis=1, keepdims=True)
            keep = np.maximum(a, p) <= cutoff
            trimmed = geom((a * keep).sum(1) / (p * keep).sum(1))
            out.append(
                dict(
                    method=m,
                    subset=subset,
                    win_fraction=win.mean(),
                    typical_ratio=np.median(a / p),
                    geometric_ratio=geom(a.mean(1) / p.mean(1)),
                    raw_ratio=a.sum() / p.sum(),
                    min_leave_one_out=loo.min(),
                    max_leave_one_out=loo.max(),
                    trimmed_ratio=trimmed,
                    median_edit_share=np.median(
                        X[ix, 0, :, METRICS.index("edit_share")]
                    ),
                )
            )
    csvout("sensitivity", out)


def controls(names):
    # All predictions in this function use only the original 96 test examples.
    # Haar draws use no network forward passes. Compare in curvature units alone.
    rng = np.random.default_rng(422)
    R = np.linalg.qr(rng.normal(size=(2048, 4, 4)))[0]
    blocks, X = cube(names, False)
    results = []
    ranks = []
    for cell, (name, depth) in enumerate(blocks):
        g = np.load(ROOT / f"{name}-block{depth}-d4.npz")
        H = g["H"][96:]
        z = g["Z"][96:]
        fromfile = read(OUT / (name + "-axes.csv")) + read(
            OUT / (name + "-followup-axes.csv")
        )
        fit = {
            r["method"]: np.fromstring(r["columns"], sep=" ").reshape(4, 4).T
            for r in fromfile
            if r["d"] == "4" and int(r["block"]) == depth
        }
        frames = np.concatenate([[fit[m] for m in METHODS], R])
        V = (frames[:, :, None, :] * frames[:, None, :, :]).reshape(len(frames), 16, 4)
        P = np.eye(16) - V @ V.swapaxes(1, 2)
        v = (z[:, :, None] * z[:, None, :]).reshape(len(z), 16)
        diff = v @ P
        y = diff.transpose(1, 0, 2)
        predicted = ((y @ H) * y).sum(-1).T / 4
        loss = predicted.mean(1)
        assert min(loss) > 0
        table = read(OUT / (name + "-transfer.csv")) + read(
            OUT / (name + "-followup-transfer.csv")
        )
        true = np.array(
            [
                [
                    float(x["local_err"]) / float(x["local_base"])
                    for x in table
                    if int(x["block"]) == depth and x["method"] == method
                ]
                for method in METHODS
            ]
        )
        kl = X[cell, :, :, 0].mean(1)
        for j, m in enumerate(METHODS):
            results.append(
                dict(
                    model=name,
                    block=depth,
                    method=m,
                    mean_prediction=loss[j],
                    mean_actual=true[j].mean(),
                    median_random=np.median(loss[len(METHODS) :]),
                    random_better=int((loss[len(METHODS) :] < loss[j]).sum()),
                    prompt_spearman=spearmanr(predicted[j], true[j]).statistic,
                )
            )
        ranks.append(
            dict(
                model=name,
                block=depth,
                local_rank=spearmanr(loss[: len(METHODS)], true.mean(1)).statistic,
                kl_rank=spearmanr(loss[: len(METHODS)], kl).statistic,
            )
        )
    csvout("quadratic-controls", results)
    csvout("ranking", ranks)


def transmission(names):
    """Descriptive factorization of ratio reversals. Use PCA gains as reference weights."""
    rows = []
    for replica in (False, True):
        blocks, X = cube(names, replica)
        for j, m in enumerate(METHODS[1:], 1):
            for i, (name, b) in enumerate(blocks):
                row = dict(
                    model=name,
                    block=b,
                    group="replication" if replica else "original",
                    method=m,
                )
                prev, previous = None, None
                for label, key in [
                    ("source", "local_err"),
                    ("last", "tail_err"),
                    ("kl", "kl"),
                ]:
                    v = X[i, [0, j], :, METRICS.index(key)]
                    ratio = v[1].sum() / v[0].sum()
                    if np.any(v[0] <= 0):
                        raise ValueError("PCA reference must be positive")
                    if prev is not None:
                        # Ratio if each passage retained its PCA change of loss per squared error.
                        frozen = np.dot(v[0], prev[1] / prev[0]) / v[0].sum()
                        row[label + "_composition"] = frozen / previous
                        row[label + "_gain"] = ratio / frozen
                    row[label + "_ratio"] = ratio
                    prev = v
                    previous = ratio
                np.testing.assert_allclose(
                    row["source_ratio"]
                    * row["last_composition"]
                    * row["last_gain"]
                    * row["kl_composition"]
                    * row["kl_gain"],
                    row["kl_ratio"],
                )
                rows.append(row)
    csvout("transmission", rows)


def concentration(names):
    blocks, X = cube(names, True)
    rows = []
    for j, (name, depth) in enumerate(blocks):
        for i, method in enumerate(METHODS):
            scores = X[j, i, :, 0]
            pair = scores.reshape(256, 2).sum(1)
            rows.append(
                dict(
                    model=name,
                    block=depth,
                    method=method,
                    median_kl=np.median(scores),
                    max_kl=scores.max(),
                    mean_kl=scores.mean(),
                    largest_two_pairs=np.sort(pair)[-2:].sum() / pair.sum(),
                    largest_five_pairs=np.sort(pair)[-5:].sum() / pair.sum(),
                )
            )
    csvout("concentration", rows)


if __name__ == "__main__":
    concentration(sys.argv[1:] or ALL)
    names = sys.argv[1:] or ALL
    ratios(names)
    controls(names)
    transmission(names)
