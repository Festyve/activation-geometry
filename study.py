"""Fit local frames on natural prefixes, propagate individual edits, and audit additivity."""

import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from corpus import ROOT, tokens
from engine import Weights, apply, attention, jets
from geometry import bounds, components, frames, grams, jacobi

ALL = ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "SmolLM2-1.7B"]
SPLITS = dict(train=slice(96), wiki=slice(96, 144), books=slice(144, 192))
OUT = Path("results")


def donors():
    rng = np.random.default_rng(4025)
    # Cyclic donor assignments on a random permutation, excluding the same document.
    fit = np.arange(96)

    def pair(ix, group):
        while True:
            p = rng.permutation(ix)
            if np.all(p // group != ix // group):
                return p

    return np.r_[
        pair(fit, 2), pair(np.arange(96, 144), 1), pair(np.arange(144, 192), 6)
    ]


def csvout(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: ("%.10g" % v if isinstance(v, (float, np.floating)) else v)
                    for k, v in row.items()
                }
            )


def axes_and_edits(x, y, w, name, depth, geom, obs, axes, followup):
    center = x[:96].astype("d")
    center -= center.mean(0)
    _, singular, V = np.linalg.svd(center, full_matrices=False)
    P = V[:8].T.astype("f")
    J, H = jets(x, P, w)
    diff = x[donors()] - x
    Z = diff @ P.astype("d")
    for d in [2, 4, 8]:
        g = grams(y, J[:, :d], H[:, :d, :d])
        U = frames(g)
        # Displacement-only control. Maximize training fourth moments, ignoring network.
        Q = Z[:96, :d]
        X = (Q[:, :, None] * Q[:, None, :]).reshape(96, -1)
        U["motion"] = jacobi(X.T @ X / 96, d)
        if d == 4:
            if followup:
                from weighted import fit

                U = fit(g, Z[:, :4], U)
            fitted = U
        elif followup:
            continue
        for method, B in U.items():
            axes.append(
                dict(
                    model=name,
                    block=depth,
                    d=d,
                    method=method,
                    columns=" ".join("%.12g" % v for v in B.T.ravel()),
                )
            )
            raw = components(g, B)
            for split, ix in SPLITS.items():
                limits = bounds(g["N"][ix].mean(0), d)
                stats = {k: v[ix].mean() for k, v in raw.items()}
                geom.append(
                    dict(
                        model=name,
                        block=depth,
                        d=d,
                        split=split,
                        method=method,
                        explained=(singular[:d] ** 2).sum() / (singular**2).sum(),
                        tangent_condition_max=np.linalg.cond(g["J"][ix]).max(),
                        **stats,
                        **limits,
                    )
                )
            if d == 4:
                for r in range(96, 192):
                    obs.append(
                        dict(
                            model=name,
                            block=depth,
                            id=r,
                            method=method,
                            **{k: v[r] for k, v in raw.items()},
                        )
                    )
        # Optional small local cache for follow-up diagnostics. No passages or activations in git.
        if not followup:
            np.savez(
                ROOT / f"{name}-block{depth}-d{d}.npz",
                Z=Z[:, :d],
                **g,
                **{"axis_" + k: v for k, v in U.items()},
            )
    pos = Z[96:, :4]
    basis = P[:, :4]
    joint = pos @ basis.T
    delta = [np.zeros_like(joint), joint]
    for B in fitted.values():
        partial = (pos @ B).T[:, :, None] * (basis @ B).T[:, None, :]
        assert np.allclose(partial.sum(0), joint, atol=1e-7)
        delta.extend(partial)
    ratio = (joint**2).sum(1) / (diff[96:] ** 2).sum(1)
    return np.asarray(delta, dtype="f"), list(fitted), ratio, pos


def predictions(arms, methods):
    b, z = arms[:2]
    out = [b, z]
    for i, _ in enumerate(methods):
        single = arms[2 + 4 * i : 6 + 4 * i]
        out.append(b + (single - b).sum(0))
    return np.array(out)


def diagnostics(arms, base, methods):
    values = predictions(arms.astype("d"), methods)

    def sq(v):
        return (v * v).sum(-1)

    return dict(
        err=sq(values[2:] - values[1]),
        joint=sq(values[1] - values[0]),
        noise=sq(values[0] - base),
        base=sq(base.astype("d")),
    )


def performance(f, values, labels):
    """True joint vs baseline and each additive prediction. No vocabulary truncation."""
    a, b, m = values.shape
    v = f.final(values.astype("f"))
    logits = []
    for j in range(0, len(f.head), 8192):
        h = f.head[j : j + 8192].float().numpy()
        logits.append(v.reshape(-1, m) @ h.T)
    scores = np.concatenate(logits, axis=1).reshape(a, b, -1)
    del logits
    top = scores.argmax(-1)
    nll = np.empty(b)
    kl = np.empty((a, b))
    for sl in range(0, b, 6):
        ix = slice(sl, sl + 6)
        logp = scores[:, ix].astype("d")
        logp -= logsumexp(logp, axis=-1, keepdims=True)
        kl[:, ix] = (np.exp(logp[1]) * (logp[1] - logp)).sum(-1)
        nll[ix] = -logp[0, np.arange(len(logp[0])), labels[ix]]
    assert np.min(kl) > -1e-11
    return kl, top != top[1], nll


def run(name, followup=False):
    start = time.monotonic()
    ids, labels = tokens(name)
    n, t = ids.shape
    b = 96
    geom = []
    obs = []
    axes = []
    finite = []
    with Weights(name) as f:
        c = f.cfg
        m = c.hidden_size
        r = f.initial(ids)
        arms = np.empty((0, b, m), dtype="f")
        sites = []
        blocks = [k * c.num_hidden_layers // 4 for k in range(1, 5)]
        for depth in range(1, c.num_hidden_layers + 1):
            w = f.params(depth - 1)
            z, x = attention(r, arms, c, w)
            if depth in blocks:
                last = np.arange(t - 1, n * t, t)
                pre = z[last[-b:]].copy()
                source = x[last]
            apply(z, x, w)
            r = z[: n * t].reshape(n, t, m)
            arms = z[n * t :].reshape(-1, b, m)
            if depth in blocks:
                delta, methods, ratio, pos = axes_and_edits(
                    source, r[:, -1], w, name, depth, geom, obs, axes, followup
                )
                e = np.broadcast_to(pre, delta.shape).copy()
                apply(e.reshape(-1, m), (source[-b:] + delta).reshape(-1, m), w)
                lo = len(arms)
                sites.append(
                    (
                        depth,
                        slice(lo, lo + len(e)),
                        methods,
                        diagnostics(e, r[-b:, -1], methods),
                        ratio,
                        pos,
                    )
                )
                arms = np.concatenate([arms, e])
                print(
                    name,
                    "block",
                    depth,
                    "arms",
                    len(arms),
                    "elapsed",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
            del w, x, z
        for block, ix, methods, local, ratio, pos in sites:
            tail = diagnostics(arms[ix], r[-b:, -1], methods)
            values = predictions(arms[ix].astype("d"), methods)
            kl, bad, nll = performance(f, values, labels[-b:])
            for i, method in enumerate(methods):
                U = (
                    np.fromstring(
                        next(
                            row["columns"]
                            for row in axes
                            if row["block"] == block
                            and row["d"] == 4
                            and row["method"] == method
                        ),
                        sep=" ",
                    )
                    .reshape(4, 4)
                    .T
                )
                sq = (pos @ U) ** 2
                exposure = ((sq.sum(1)) ** 2 - (sq**2).sum(1)) / 2
                for k in range(b):
                    row = dict(
                        model=name,
                        block=block,
                        id=96 + k,
                        donor=donors()[96 + k],
                        split="wiki" if k < 48 else "books",
                        method=method,
                        edit_share=ratio[k],
                        exposure=exposure[k],
                        nll=nll[k],
                        kl=kl[2 + i, k],
                        mismatch=int(bad[2 + i, k]),
                        clean_kl=kl[0, k],
                        clean_mismatch=int(bad[0, k]),
                    )
                    for tag, res in [("local", local), ("tail", tail)]:
                        for key, value in res.items():
                            row[tag + "_" + key] = (
                                value[i, k] if key == "err" else value[k]
                            )
                    finite.append(row)
            print(
                name,
                "scored",
                block,
                "elapsed",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    for tag, rows in [
        ("geometry", geom),
        ("prompts", obs),
        ("axes", axes),
        ("transfer", finite),
    ]:
        csvout(name + ("-followup-" if followup else "-") + tag, rows)


if __name__ == "__main__":
    follow = "--followup" in sys.argv
    for name in [x for x in sys.argv[1:] if x != "--followup"] or ALL:
        run(name, follow)
