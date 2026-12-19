"""A finite version of the shared-scale test, and its small-step limit."""

import sys

import numpy as np
from scipy.optimize import nnls

from corpus import ROOT, tokens
from engine import Weights, apply, attention, mlp
from geometry import components
from study import ALL, csvout


def project(q, x):
    return x - (x * q).sum(-1, keepdims=True) * q


def fit_corners(r, d):
    """Rows are contexts, then corners. Return energies after nonnegative scaling."""
    q = r / np.linalg.norm(r, axis=-1, keepdims=True)
    n, l, m = q.shape
    i, j = np.triu_indices(d, 1)
    pair = len(i)
    q0, u, w, v = q[:, 0:1], q[:, i + 1], q[:, j + 1], q[:, 1 + d :]
    target = project(v, (q0 - u) + (v - w))
    a, b = project(v, u - v), project(v, w - v)
    aa, ab, bb, av, bv = (
        (x * y).sum(-1) for x, y in [(a, a), (a, b), (b, b), (a, target), (b, target)]
    )
    GG = np.zeros((n, d, d))
    z = np.zeros((n, d))
    for k, (f, g) in enumerate(zip(i, j)):
        GG[:, f, f] += aa[:, k]
        GG[:, g, g] += bb[:, k]
        GG[:, f, g] = GG[:, g, f] = ab[:, k]
        z[:, f] += av[:, k]
        z[:, g] += bv[:, k]
    s = np.linalg.solve(GG, z[..., None])[..., 0]
    det = aa * bb - ab**2
    t = (av * bb - bv * ab) / det
    h = (bv * aa - av * ab) / det

    def value(x, y, common):
        resid = target - x[..., None] * a - y[..., None] * b
        err = (resid * resid).sum((-1, -2))
        c = (((1 + x[..., None]) * u + (1 + y[..., None]) * w - q0) * v).sum(-1)
        bad = ((x <= -1) | (y <= -1) | (c <= 0)).any(1)
        for r in np.where(bad)[0]:
            k0 = d if common else 2 * pair
            X = np.zeros((pair, m, k0 + pair))
            for k in range(pair):
                X[k, :, i[k] if common else 2 * k] = u[r, k]
                X[k, :, j[k] if common else 2 * k + 1] = w[r, k]
                X[k, :, k0 + k] = -v[r, k]
            _, res = nnls(X.reshape(-1, X.shape[-1]), np.tile(q0[r, 0], pair))
            err[r] = res**2
        return err, bad

    free, active1 = value(t, h, False)
    tied, active2 = value(s[:, i], s[:, j], True)
    assert (free <= tied + 1e-16).all()
    return free, tied, active1 | active2


def site(name, depth, w, x, skip):
    d = 4
    ctr = x[:96].astype("d")
    ctr -= ctr.mean(0)
    _, sv, V = np.linalg.svd(ctr, full_matrices=False)
    P = V[:d].T.astype("f").astype("d")
    # Use the same held-out inputs. Evaluate the smooth function in double.
    weights = {k: v.astype("d") for k, v in w.items() if k.startswith("mlp.")}
    data = dict(np.load(ROOT / f"{name}-block{depth}-d4.npz"))
    i, j = np.triu_indices(d, 1)
    steps = np.vstack([np.zeros((1, d)), np.eye(d), np.eye(d)[i] + np.eye(d)[j]])
    signs = np.random.default_rng(947).choice([-1.0, 1.0], size=(96, d))
    unit = np.sqrt(np.mean(sv[:d] ** 2) / 95)
    rows = []
    for method in ["pca", "normal"]:
        U = data["axis_" + method]
        limits = components(data, U)
        for frac in [0.001, 0.1, 1.0]:
            h = frac * unit
            free = []
            tied = []
            active = []
            for k in range(0, 96, 16):
                delta = (steps[None] * signs[k : k + 16, None, :] * h) @ (P @ U).T
                r = skip[k : k + 16, None].astype("d")
                new = x[96 + k : 96 + k + 16, None] + delta
                out = r + mlp(new.reshape(-1, x.shape[1]), weights).reshape(new.shape)
                f, t, a = fit_corners(out, d)
                free.extend(f / h**4)
                tied.extend(t / h**4)
                active.extend(a)
            for k in range(96):
                rows.append(
                    dict(
                        model=name,
                        block=depth,
                        method=method,
                        id=96 + k,
                        step_sd=frac,
                        unit=unit,
                        pair=free[k],
                        shared=tied[k],
                        active=int(active[k]),
                        pair_limit=limits["pair"][96 + k],
                        shared_limit=limits["shared"][96 + k],
                    )
                )
    return rows


def run(name):
    ids, _ = tokens(name)
    n, t = ids.shape
    out = []
    with Weights(name) as f:
        r = f.initial(ids)
        for depth in range(1, f.cfg.num_hidden_layers + 1):
            w = f.params(depth - 1)
            z, x = attention(r, np.empty((0, 96, r.shape[-1]), dtype="f"), f.cfg, w)
            if 4 * depth % f.cfg.num_hidden_layers == 0:
                out.extend(site(name, depth, w, x[t - 1 :: t], z[t - 1 :: t][-96:]))
                print(name, "tested", depth, flush=True)
            apply(z, x, w)
            r = z.reshape(r.shape)
            del w, x, z
    csvout(name + "-corners", out)


if __name__ == "__main__":
    for model in sys.argv[1:] or ALL:
        run(model)
