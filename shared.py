"""Fit the common-scale loss itself and construct a touching global quadratic lower bound."""

import numpy as np

from geometry import components, symmetric
from weighted import diagonal, parameterize
from weighted_bound import certificate, inspect


def optimize_gain(g, P):
    L, D, K = [g[k] for k in ["J", "D", "K"]]
    n, d, _ = L.shape
    W = (
        np.eye(d) * np.trace(L, axis1=1, axis2=2)[:, None, None]
        + L
        - 2 * (L.reshape(n, -1) @ P).reshape(L.shape)
    )
    r = np.einsum("nijj->ni", (D - P @ D).reshape(n, d, d, d))
    h = -np.linalg.solve(W, r[..., None])[..., 0]
    # Apply the optimizing lift derivative, expressed in the fixed PCA frame.
    a = h[:, :, None, None] * np.eye(d)[None, None, :, :]
    B = (a + a.swapaxes(1, 2)).reshape(n, d * d, d)
    Dc = D + B @ L
    k = B @ D.transpose(0, 2, 1)
    Kc = K + k + Dc @ B.transpose(0, 2, 1)
    return Kc, Dc


def value(g, P):
    C, _ = optimize_gain(g, P)
    C = C.mean(0)
    return (np.trace(C) - np.sum(C * P)) / 2, -C / 2


def fit(g, starts):
    from scipy.optimize import minimize

    ref = value(g, diagonal(starts[0]))[0]
    best = np.inf
    for start in starts:
        fun = parameterize(start, lambda P: value(g, P))

        def scaled(x, fn=fun):
            loss, grad = fn(x)
            return loss / ref, grad / ref

        r = minimize(
            scaled,
            np.zeros(6),
            jac=True,
            method="BFGS",
            options={"gtol": 1e-10, "maxiter": 100},
        )
        if r.fun < best:
            best = r.fun
            U = fun(r.x, True)
    return U


def lower(g, U, level=4):
    d = len(U)
    L = g["J"]
    K, D = optimize_gain(g, diagonal(U))
    E = symmetric(d)[:, 1:]
    n = E.shape[1]
    # (I-P) in the full symmetric space is E Q E^T. The contracted right side is linear in Q.
    R = np.einsum("ija,tbj->tiab", E.reshape(d, d, n), E.T @ D).reshape(
        len(L), d, n * n
    )
    e, V = np.linalg.eigh(L)
    alphas = []
    for k in range(level):
        diff = np.maximum(e[:, k, None] - e, 0.0)
        a = (d - 1) * e[:, k, None] - diff.sum(1, keepdims=True) - (1 - 2 / d) * diff
        alphas.append(a)
    choices = np.array(alphas)
    ix = choices.min(-1).argmax(0)
    alpha = choices[ix, np.arange(len(e))]
    R = V.transpose(0, 2, 1) @ R
    assert np.all(alpha > 0)
    C = np.kron(E.T @ K @ E, np.eye(n)) / 2
    C -= R.transpose(0, 2, 1) @ (R / alpha[:, :, None])
    normal = g["K"] - g["D"] @ np.linalg.solve(g["J"], g["D"].transpose(0, 2, 1))
    return C, np.kron(E.T @ normal @ E, np.eye(n)) / 2


def verify_bound(g, U, C, compare=True):
    # The frozen-gain lower quadratic must meet the true objective at the fitted frame.
    # components also reports two unused losses. Supply the actual raw and normal Grams in the test.
    E = symmetric(len(U))[:, 1:]
    rng = np.random.default_rng(24412)
    for i in range(11):
        V = U if i == 0 else np.linalg.qr(rng.normal(size=U.shape))[0]
        P = diagonal(V)
        Q = np.eye(E.shape[1]) - E.T @ P @ E
        low = Q.ravel() @ C @ Q.ravel()
        true = value(g, P)[0]
        if compare:
            np.testing.assert_allclose(
                true, components(g, V)["shared"].mean(), rtol=1e-8
            )
        assert low <= true + 1e-8 * true
        if i == 0:
            np.testing.assert_allclose(low, true, rtol=1e-8)


def mixture(U, plain, normal):
    """Find per-context convex weights to strengthen the worst-case inequality."""
    import clarabel
    from scipy.sparse import csc_matrix

    from weighted_bound import basis, lift

    E, _, H = basis(4)
    Q = np.eye(E.shape[1]) - E.T @ diagonal(U) @ E
    Y = np.concatenate([H, Q[None]]).reshape(len(H) + 1, -1)
    fit, M, L = lift(plain.mean(0), U)
    k = len(M)
    d = len(plain)
    updates = Y @ (normal - plain) @ Y.T / (fit * d)
    j, i = np.tril_indices(k)

    def vec(B):
        return B[..., i, j] * np.where(i == j, 1.0, np.sqrt(2.0))

    base = -vec(np.concatenate([L, updates])).T
    eye = np.eye(len(L) + d)[-d:]
    A = csc_matrix(np.vstack([base, eye, -eye]))
    b = np.r_[vec(M), np.ones(d), np.zeros(d)]
    c = np.zeros(len(L) + d)
    c[len(L) - 1] = 1.0
    cfg = clarabel.DefaultSettings()
    cfg.max_threads = 1
    cfg.verbose = False
    cones = [clarabel.PSDTriangleConeT(k), clarabel.NonnegativeConeT(2 * d)]
    solver = clarabel.DefaultSolver(csc_matrix((len(c), len(c))), c, A, b, cones, cfg)
    out = solver.solve()
    return np.clip(np.asarray(out.x[-d:]), 0, 1)


def combine(A, B, w):
    return (A + (B - A) * w[:, None, None]).mean(0)


def judge(g, U, w, C, x):
    record = inspect(C, U, x)
    fit = value(g, diagonal(U))[0]
    record["minorant_fit"] = record["fit"]
    record["fit"] = fit
    record["rel_gap"] = max(0.0, 1 - record["lower"] / fit)
    record["mean_mix"] = w.mean()
    # The alignment argument relative to the original loss requires a touching bound.
    record.pop("alignment")
    return record


def run(name):
    from corpus import ROOT
    from study import OUT, csvout

    rows = []
    proofs = {}
    for path in sorted(ROOT.glob(name + "-block*-d4.npz")):
        data = np.load(path)
        depth = int(path.stem.split("-block")[-1].split("-")[0])
        g = {k: data[k][:96] for k in ["J", "K", "D"]}
        frames = [data["axis_" + m] for m in ["normal", "raw", "pca", "jac", "motion"]]
        U = fit(g, frames)
        A, B = lower(g, U)
        w = np.zeros(len(A))
        C = A.mean(0)
        verify_bound(dict(g, N=data["N"][:96], H=data["H"][:96]), U, C)
        x = certificate(C, U)
        result = judge(g, U, w, C, x)
        first = result["rel_gap"]
        if first > 1e-7:
            for trial in [mixture(U, A, B), np.ones(len(A))]:
                alt = combine(A, B, trial)
                other = certificate(alt, U)
                chk = judge(g, U, trial, alt, other)
                if chk["lower"] > result["lower"]:
                    result, x, w = chk, other, trial
        result["initial_gap"] = first
        print(
            name,
            depth,
            "gap %.3g" % result["rel_gap"],
            "min B %.3g" % result["curvature"],
            flush=True,
        )
        loss = components(data, U)["shared"]
        normal = components(data, frames[0])["shared"]
        rows.append(
            dict(
                model=name,
                block=depth,
                train_over_normal=loss[:96].mean() / normal[:96].mean(),
                heldout_over_normal=loss[96:].mean() / normal[96:].mean(),
                **result,
            )
        )
        for k, v in dict(**g, U=U, x=x, w=w).items():
            proofs[f"b{depth}_" + k] = v
    assert len(rows) == 4
    csvout(name + "-shared", rows)
    np.savez_compressed(OUT / (name + "-shared-proofs.npz"), **proofs)


if __name__ == "__main__":
    import sys

    from study import ALL

    for name in sys.argv[1:] or ALL:
        run(name)
