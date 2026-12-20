"""A layer-streaming evaluation of counterfactual prediction on two 7B model families."""

import json
import sys
import time

import numpy as np
from scipy.special import logsumexp

from downstream import calibrate, extend, subspace
from engine import Weights, apply, attention, rms
from isometry import E, energy, haar_mean, methods, metric
from projection import NODES, RULES, design, predict
from recovery import ADDED, EXTRA, SOURCES, calibration, correction
from scale_data import FIT, MODELS, OUT, data
from scale_orders import check_local
from study import csvout

METHODS = [
    "pca",
    "raw",
    "motion",
    "paired",
    "factor",
    "matched",
    "random",
    "right",
    "context",
    "single_raw",
    "tail_raw",
    "tail_factor",
    "tail_matched",
    "tail_own",
]
# Duplicate, joint, norm-matched null patch, then four singletons per decomposition.
PRIMARY = 3 + 4 * len(METHODS)
STOP = PRIMARY + EXTRA
WIDTH = STOP + NODES
SOURCE_IDS = [METHODS.index(k) for k in SOURCES]


def pieces(X):
    return X[3:PRIMARY].reshape(len(METHODS), 4, *X.shape[1:])


def sq(x):
    return (x * x).sum(-1)


def compare(X, base):
    u = X[0].astype("d")
    v = X[1].astype("d")
    out = np.empty((len(METHODS), len(u)))
    raw = pieces(X)[METHODS.index("raw")].astype("d").sum(0)
    contrast = np.empty_like(out)
    for i, w in enumerate(pieces(X)):
        contrast[i] = sq(w.astype("d").sum(0) - raw)
        out[i] = sq(u + (w.astype("d") - u).sum(0) - v)
    return out, sq(v - u), sq(u - base), contrast


def adjust(X, W):
    # Only a clean vector and the extra calibration arms enter the correction.
    return correction(np.concatenate([X[:1], X[PRIMARY:STOP]]), W)


def compare_corrections(X, W):
    result = np.empty((3, len(ADDED), len(W)))
    for k in range(0, len(W), 24):
        sl = slice(k, k + 24)
        y = X[:, sl]
        q = adjust(y, W[sl])
        parts = pieces(y)[SOURCE_IDS].astype("d")
        base = y[0].astype("d")
        needed = y[1] - base - (parts - base).sum(1)
        result[0, :, sl] = sq(needed - q)
        result[1, :, sl] = sq(q)
        result[2, :, sl] = (q * needed).sum(-1)
    return result


def project_stats(X, V):
    out = np.empty((len(RULES), len(X[0])))
    for k in range(0, len(X[0]), 24):
        sl = slice(k, k + 24)
        out[:, sl] = sq(predict(X[STOP:, sl], V, X[0, sl].astype("d")) - X[1, sl])
    return out


def scores(f, X, labels, W, V):
    """KL of true joint against predicts made in final residual space. Exact vocab."""
    n = X.shape[1]
    m = X.shape[2]
    q = 3 + len(METHODS) + len(ADDED) + len(RULES)
    kl = np.empty((q, n))
    mismatch = np.empty((q, n), bool)
    margins = np.zeros((q, n))
    for k in range(0, n, 32):
        sl = slice(k, k + 32)
        arr = X[:PRIMARY, sl].astype("d")
        v = np.concatenate([arr[:3], arr[0] + (pieces(arr) - arr[0]).sum(1)])
        extra = v[np.array(SOURCE_IDS) + 3] + adjust(X[:, sl], W[sl])
        v = np.concatenate([v, extra, predict(X[STOP:, sl], V, arr[0])])
        output = f.final(v.astype("f")).reshape(-1, m)
        logits = np.empty((len(output), len(f.head)), dtype="f")
        for j in range(0, len(f.head), 8192):
            logits[:, j : j + 8192] = output @ f.head[j : j + 8192].float().numpy().T
        logits = logits.reshape(q, -1, len(f.head))
        if labels is not None:
            target = labels[sl]
            a = np.arange(len(target))
            margins[:, sl] = (
                logits[:, a, target[:, 1]].astype("d") - logits[:, a, target[:, 0]]
            )
        top = logits.argmax(2)
        mismatch[:, sl] = top != top[1]
        for t in range(0, logits.shape[1], 3):
            r = logits[:, t : t + 3].astype("d")
            r -= logsumexp(r, axis=-1, keepdims=True)
            kl[:, k + t : k + min(t + 3, logits.shape[1])] = (
                np.exp(r[1]) * (r[1] - r)
            ).sum(2)
        del logits
    assert abs(kl[1]).max() < 1.0e-12 and kl.min() > -1.0e-11
    return kl, mismatch, margins


class Panel:
    def __init__(self, f, name, suite, cal):
        self.cal = cal
        self.orders = []
        self.fix = {}
        self.suite = suite
        self.skip = suite == "semantic"
        self.name = name
        ids, self.lengths, labels = data(name, suite)
        self.labels = None if labels is None else labels[FIT:]
        self.r = f.initial(ids)
        self.m = self.r.shape[-1]
        self.n = len(ids) - FIT
        self.arms = np.empty((4 * WIDTH, self.n, self.m), dtype="f")
        self.done = 0
        self.sites = {}
        self.out = {}
        self.checks = []

    def layer(self, w, c, depth):
        r, m = self.r, self.m
        t = r.shape[1]
        site = 4 * depth % c.num_hidden_layers == 0
        if site:
            pre = np.empty((len(r), m), dtype="f")
            src = np.empty_like(pre)
        for k in range(0, len(r), 32):
            # FIT divisible by 32. No batch includes both fit and test examples.
            b = min(32, len(r) - k)
            sl = slice(k, k + b)
            ix = slice(k - FIT, k - FIT + b)
            updates = (
                self.arms[: self.done, ix]
                if k >= FIT
                else np.empty((0, b, m), dtype="f")
            )
            z, x = attention(
                r[sl], updates, c, w, self.lengths[sl] if self.skip else None
            )
            if site:
                pre[sl] = z[t - 1 : b * t : t]
                src[sl] = x[t - 1 : b * t : t]
            apply(z, x, w)
            r[sl] = z[: b * t].reshape(b, t, m)
            if k >= FIT:
                updates[:] = z[b * t :].reshape(-1, b, m)
            del z, x
        if site:
            self.intervene(pre, pre if self.skip else src, w, c, depth)

    def intervene(self, pre, x, w, c, depth):
        n, m = self.n, self.m
        y = self.r[:, -1]
        test = x[FIT:]
        P, train, diff = subspace(x, self.skip)
        pos = diff @ P
        K = metric(x, y, P.astype("f"), w, c.rms_norm_eps, self.skip)
        seed = 42003 + depth + 1000 * int(self.skip)
        z = pos[FIT:]
        frames, parts = methods(K[:FIT], pos[:FIT], K[FIT:], z, seed)
        fisher, step = extend(frames, parts, self.cal[depth], P, pos)
        assert list(parts) == METHODS
        # The full split is frozen here. No joint or singleton response has been observed.
        null = np.random.default_rng(seed + 10007).normal(size=z.shape)
        null *= np.sqrt(sq(z) / sq(null))[:, None]
        edits = np.concatenate(
            [
                np.stack([np.zeros_like(z), z, null]),
                *[D.transpose(2, 0, 1) for D in parts.values()],
            ]
        )
        assert edits.shape == (PRIMARY, n, 4)
        new, W = calibration(parts, z, seed + 33221)
        proj, V = design(z, seed + 19541)
        edits = np.concatenate([edits, new, proj])
        tag = "b" + str(depth) + "_"
        self.out.update(
            {
                tag + "K": K,
                tag + "end": fisher,
                tag + "step": step,
                tag + "pos": pos,
                tag + "edits": edits,
                tag + "frames": np.stack(list(frames.values())),
            }
        )
        self.orders.extend(
            check_local(test, P, w, c.rms_norm_eps, self.skip, parts, depth, self.suite)
        )
        arm = self.arms[self.done : self.done + WIDTH]
        arm[:] = pre[FIT:]
        for k in range(0, WIDTH, 3):
            e = edits[k : k + 3]
            u = test + (e @ P.T).astype("f")
            a = arm[k : k + 3]
            if self.skip:
                a[:] = u
                u = rms(u, w["post_attention_layernorm.weight"], c.rms_norm_eps)
            apply(a.reshape(-1, m), u.reshape(-1, m), w)
        local = compare(arm, y[FIT:])
        self.fix[depth] = (W, compare_corrections(arm, W), V, project_stats(arm, V))
        mean = K[:FIT].mean(0)
        D = parts["raw"]
        observed = K[FIT:]
        avg = haar_mean(D, mean)
        trueavg = haar_mean(D, observed)
        proxies = {}
        for key, split in parts.items():
            a = E(split)
            # Each denominator is the total squared length of all four components.
            length = sq(split.swapaxes(1, 2))
            proxies[key] = dict(
                training=energy(a, mean),
                downstream=energy(a, fisher.mean(0)),
                specific=energy(a, observed),
                norm_fourth=sq(length) / (sq(z) ** 2),
                max_share=length.max(1) / sq(z),
                exposure=(a * a).sum((1, 2)) / sq(z) ** 2,
            )
        self.sites[depth] = (
            self.done,
            local,
            sq(z) / sq(diff[FIT:]),
            proxies,
            avg,
            trueavg,
        )
        self.done += WIDTH
        self.checks.append(
            dict(
                block=depth,
                max_length_error=float(
                    max(
                        np.abs(
                            sq(parts[key].transpose(0, 2, 1)) - sq(D.transpose(0, 2, 1))
                        ).max()
                        for key in ("matched", "random", "context")
                    )
                ),
                max_column_error=float(np.abs(E(parts["right"]) - E(D)).max()),
                rank=float(np.linalg.matrix_rank(train)),
                noise_ratio=float(local[2].mean() / local[1].mean()),
            )
        )
        print(self.suite, depth, "edited", self.checks[-1], flush=True)

    def evaluate(self, f, save):
        assert self.done == 4 * WIDTH
        rows = []
        extras = []
        projected = []
        for depth, (offset, local, share, proxies, avg, trueavg) in self.sites.items():
            X = self.arms[offset : offset + WIDTH]
            tail = compare(X, self.r[FIT:, -1])
            W, src, V, local_proj = self.fix[depth]
            tail_proj = project_stats(X, V)
            end = compare_corrections(X, W)
            kl, mismatch, margins = scores(f, X, self.labels, W, V)
            for i, key in enumerate(RULES):
                ii = 3 + len(METHODS) + len(ADDED) + i
                for j in range(self.n):
                    r = dict(
                        model=self.name,
                        block=depth,
                        id=j,
                        method=key,
                        kl=kl[ii, j],
                        mismatch=int(mismatch[ii, j]),
                        local_err=local_proj[i, j],
                        tail_err=tail_proj[i, j],
                    )
                    if self.skip:
                        r["pred_margin"] = margins[ii, j]
                    projected.append(r)
            for i, key in enumerate(ADDED):
                ii = 3 + len(METHODS) + i
                for j in range(self.n):
                    r = dict(
                        model=self.name,
                        block=depth,
                        id=j,
                        method=key,
                        kl=kl[ii, j],
                        mismatch=int(mismatch[ii, j]),
                    )
                    if self.skip:
                        r["pred_margin"] = margins[ii, j]
                    for loc, stats in [("local", src), ("tail", end)]:
                        r[loc + "_err"] = stats[0, i, j]
                        r[loc + "_correction"] = stats[1, i, j]
                        r[loc + "_alignment"] = stats[2, i, j]
                    extras.append(r)
            for i, key in enumerate(METHODS):
                for j in range(self.n):
                    r = dict(
                        model=self.name,
                        block=depth,
                        id=j,
                        method=key,
                        share=share[j],
                        kl=kl[i + 3, j],
                        clean_kl=kl[0, j],
                        mismatch=int(mismatch[i + 3, j]),
                        clean_mismatch=int(mismatch[0, j]),
                        haar_training=avg[j],
                        haar_specific=trueavg[j],
                    )
                    if self.skip:
                        r.update(
                            clean_margin=margins[0, j],
                            joint_margin=margins[1, j],
                            null_margin=margins[2, j],
                            pred_margin=margins[i + 3, j],
                        )
                    for loc, stats in [("local", local), ("tail", tail)]:
                        r[loc + "_err"] = stats[0][i, j]
                        r[loc + "_joint"] = stats[1][j]
                        r[loc + "_noise"] = stats[2][j]
                        r[loc + "_contrast"] = stats[3][i, j]
                    for tag, value in proxies[key].items():
                        r[tag] = value[j]
                    rows.append(r)
            print(
                self.suite,
                depth,
                "scored",
                len(rows),
                "tail noise ratio",
                tail[2].mean() / tail[1].mean(),
                flush=True,
            )
        if save:
            root = self.name + "-" + self.suite
            np.savez_compressed(OUT / (root + "-splits.npz"), **self.out)
            csvout(root, rows)
            csvout(root + "-recovery", extras)
            csvout(root + "-projection", projected)
            csvout(root + "-orders", self.orders)
            (OUT / (root + "-check.json")).write_text(
                json.dumps(self.checks, indent=2) + "\n"
            )
        return rows


def run(name):
    start = time.monotonic()
    with Weights(name) as f:
        cal = calibrate(name, f)
        panels = [Panel(f, name, key, cal[key]) for key in ("semantic", "natural")]
        for i in range(f.cfg.num_hidden_layers):
            w = f.params(i)
            for panel in panels:
                panel.layer(w, f.cfg, i + 1)
            del w
            print(
                name,
                "block",
                i + 1,
                "elapsed",
                round(time.monotonic() - start, 2),
                flush=True,
            )
        for panel in panels:
            rows = panel.evaluate(f, name in MODELS)
            if name not in MODELS:
                for col in ("kl", "local_err"):
                    print(
                        "development check",
                        panel.suite,
                        col,
                        np.mean([q[col] for q in rows]),
                        flush=True,
                    )
    print(name, "complete", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:] or MODELS:
        run(m)
