"""Additional local measurements at finite step. Run after the main Mistral pass."""

import csv
import sys
import time

import numpy as np
from scipy.special import expit

from binary import CHOICES, INDICES, design, target
from downstream import subspace
from engine import Weights, apply, attention
from scale_analysis import BASE, MODELS, rows
from scale_data import FIT, data
from scale_orders import first

MODEL = MODELS[1]
STEPS = 2.0 ** -np.arange(5)
SCALES = np.r_[STEPS, -STEPS]
PANELS = ("semantic", "natural")


def points(D):
    z = D.sum(-1)
    length = np.linalg.norm(z, axis=-1)
    _, V, w = design(target(D), z)
    U = V.swapaxes(-1, -2) * length[:, None, None]
    i, j = np.triu_indices(4, 1)
    orig = D.swapaxes(-1, -2)
    a, b = (U[:, i] + U[:, j]) / 2, (U[:, i] - U[:, j]) / 2
    x = np.concatenate(
        [
            np.zeros_like(z[:, None]),
            z[:, None],
            orig,
            orig[:, i] + orig[:, j],
            U[:, :3],
            a,
            b,
        ],
        1,
    )
    L = np.zeros((13, 27))
    L[0, :6] = [3, 1, -1, -1, -1, -1]
    k = np.arange(6)
    L[1:, 0] = 1
    L[1 + k, 2 + i] = L[1 + k, 2 + j] = -1
    L[1 + k, 6 + k] = 1
    L[7 + k, 12 + i] = 1
    L[7 + k, 15 + k] = L[7 + k, 21 + k] = -1
    np.testing.assert_allclose(L @ x, 0, atol=2e-10)
    np.testing.assert_allclose(L.sum(1), 0)
    return x, L, w


def calc(x, P, D, y2, w, skip, eps):
    # Local model calls share the gate and up projections of x and P.
    n, m = x.shape
    Z = np.vstack([x, P.T])
    if skip:
        Z = Z * w["post_attention_layernorm.weight"]
    g, u = [first(Z, w["mlp." + name + "_proj.weight"]) for name in ("gate", "up")]
    C = w["mlp.down_proj.weight"].astype("d")
    probes, L, weights = points(D)
    result = []
    for i in range(0, n, 2):
        sl = slice(i, i + 2)
        X = probes[sl, None, :, :] * SCALES[None, :, None, None]
        if skip:
            sq = (x[sl] ** 2).sum(1)[:, None, None]
            sq = sq + 2 * (X * (x[sl] @ P)[:, None, None, :]).sum(-1) + (X * X).sum(-1)
            inv = 1.0 / np.sqrt(sq[:, :, :, None] / m + eps)
        else:
            inv = 1.0
        A = (g[sl, None, None, :] + X @ g[n:]) * inv
        B = (u[sl, None, None, :] + X @ u[n:]) * inv
        A *= expit(A)
        A *= B
        del B
        # The linear skip cancels before the down projection. Use float64 throughout.
        H = L @ A
        del A
        Y = (H.reshape(-1, len(C.T)) @ C.T).reshape(*H.shape[:-1], m)
        v = (Y * Y).sum(-1) / y2[sl, None, None] / SCALES[None, :, None] ** 4
        result.append(
            np.stack(
                [
                    v[:, :, 0],
                    v[:, :, 1:7].sum(-1),
                    (v[:, :, 7:] * weights[sl, None]).sum(-1),
                ],
                -1,
            )
        )
    return np.concatenate(result)


def synthetic():
    rng = np.random.default_rng(8911)
    n, m, a = 4, 16, 36
    x = rng.normal(size=(n, m))
    P = np.linalg.qr(rng.normal(size=(m, 4)))[0]
    D = np.linalg.qr(rng.normal(size=(n, 4, 4)))[0] * rng.uniform(
        0.2, 1, size=(n, 1, 4)
    )
    w = {"post_attention_layernorm.weight": rng.normal(size=m)}
    for name, sh in [("gate", (a, m)), ("up", (a, m)), ("down", (m, a))]:
        w["mlp." + name + "_proj.weight"] = rng.normal(size=sh)
    eps = 1e-5
    for skip in [False, True]:
        for scale in [1.0, 1e-3]:
            V, L, weight = points(D * scale)
            got = calc(x, P, D * scale, np.ones(n), w, skip, eps)
            X = x[:, None, None, :] + (V[:, None] * SCALES[None, :, None, None]) @ P.T
            if skip:
                X = (X / np.sqrt((X * X).mean(-1, keepdims=True) + eps)) * w[
                    "post_attention_layernorm.weight"
                ]
            a0 = X @ w["mlp.gate_proj.weight"].T
            b0 = X @ w["mlp.up_proj.weight"].T
            full = (a0 * expit(a0) * b0) @ w["mlp.down_proj.weight"].T
            direct = ((L @ full) ** 2).sum(-1) / SCALES[None, :, None] ** 4
            expected = np.stack(
                [
                    direct[:, :, 0],
                    direct[:, :, 1:7].sum(-1),
                    (direct[:, :, 7:] * weight[:, None]).sum(-1),
                ],
                -1,
            )
            np.testing.assert_allclose(got, expected, atol=1e-14, rtol=3e-6)
            if scale == 1e-3:
                est = (got[:, -1] + got[:, 4]) / 2
                np.testing.assert_allclose(est[:, 0], est[:, 2], rtol=0.0001)
    print(
        "Local implementation agrees with direct full evaluations of all 27 inputs.",
        flush=True,
    )


def selected(suite):
    return (
        np.array([t * 48 + j for t in range(6) for j in (0, 1)])
        if suite == "semantic"
        else np.arange(12)
    )


def test_block(suite, depth, x, y, w, eps, archive, raw):
    skip = suite == "semantic"
    P, _, diff = subspace(x, skip)
    name = f"b{depth}_"
    projected = diff @ P
    actual = archive[name + "pos"]
    # Re-align to the saved training coordinates in case of SVD signs.
    l, _, r = np.linalg.svd(projected[:FIT].T @ actual[:FIT])
    P = P @ (l @ r)
    mismatch = np.linalg.norm(diff @ P - actual) / np.linalg.norm(actual)
    print(suite, depth, "projected difference relative error", mismatch, flush=True)
    assert mismatch < 2e-4
    ids = selected(suite)
    edits = archive[name + "edits"]
    D = np.concatenate(
        [edits[3 + 4 * i : 7 + 4 * i, ids].transpose(1, 2, 0) for i in INDICES]
    )
    jj = np.tile(ids, len(INDICES))
    k = jj + FIT
    x = x[k].astype("d")
    y2 = (y[k].astype("d") ** 2).sum(1)
    obs = calc(x, P, D, y2, w, skip, eps)
    out = []
    r0 = []
    for b, j in enumerate(jj):
        method = CHOICES[b // len(ids)]
        row = raw[depth, method, int(j)]
        check = float(row["local_err"]) / y2[b]
        r0.append(check)
        for h, t in enumerate(STEPS):
            for setting, r in [
                ("one", obs[b, h]),
                ("both", (obs[b, h] + obs[b, h + len(STEPS)]) / 2),
            ]:
                out.append(
                    dict(
                        suite=suite,
                        block=depth,
                        method=method,
                        id=int(j),
                        step=t,
                        setting=setting,
                        joint_error=r[0],
                        original_pairs=r[1],
                        spectral=r[2],
                        quadratic=float(row["specific"]),
                        full_step_fp32=check,
                    )
                )
    delta = abs(obs[:, 0, 0] - r0).sum() / sum(r0)
    print(
        suite,
        depth,
        "double vs stored local relative absolute error",
        delta,
        flush=True,
    )
    assert delta < 0.02
    return out


class Panel:
    def __init__(self, suite, f):
        self.suite = suite
        stem = MODEL + "-" + suite
        self.archive = np.load(BASE / (stem + "-splits.npz"), allow_pickle=False)
        self.raw = {
            (int(r["block"]), r["method"], int(r["id"])): r
            for r in rows(stem)
            if r["method"] in CHOICES and int(r["id"]) in set(selected(suite))
        }
        ids, self.lens, _ = data(MODEL, suite)
        self.r = f.initial(ids)

    def run(self, w, c, depth):
        n, t, m = self.r.shape
        sem = self.suite == "semantic"
        xs = np.empty((n, m), dtype="f")
        for j in range(0, n, 32):
            sl = slice(j, j + 32)
            z, x = attention(
                self.r[sl],
                np.empty((0, 32, m), dtype="f"),
                c,
                w,
                self.lens[sl] if sem else None,
            )
            xs[sl] = (z if sem else x)[t - 1 :: t]
            apply(z, x, w)
            self.r[sl] = z.reshape(-1, t, m)
            del z, x
        if 4 * depth % c.num_hidden_layers == 0:
            return test_block(
                self.suite,
                depth,
                xs,
                self.r[:, -1],
                w,
                c.rms_norm_eps,
                self.archive,
                self.raw,
            )
        return []


def main():
    start = time.monotonic()
    with Weights(MODEL) as f:
        panels = [Panel(s, f) for s in PANELS]
        out = []
        for i in range(f.cfg.num_hidden_layers):
            w = f.params(i)
            for panel in panels:
                out.extend(panel.run(w, f.cfg, i + 1))
            del w
            print("binary pass", i + 1, round(time.monotonic() - start, 2), flush=True)
        for p in panels:
            p.archive.close()
    assert len(out) == 2880
    with (BASE / (MODEL + "-binary.csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    synthetic()
    if "--test" not in sys.argv:
        main()
