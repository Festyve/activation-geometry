"""Spectral lower bounds for the global orthogonal mixed-energy optimum.

Every feasible correction gives a valid bound in exact arithmetic.
Store the correction and Gram so third parties can verify without weights.
"""

import numpy as np
from scipy.optimize import minimize

from geometry import symmetric


def annihilator(C, S, d):
    """Project self-adjoint forms on Sym into the kernel of full symmetrization."""
    A = (S @ ((C + C.T) / 2) @ S.T).reshape((d,) * 4)
    null = A - (A + A.transpose(0, 2, 1, 3) + A.transpose(0, 3, 2, 1)) / 3
    return S.T @ null.reshape(d * d, d * d) @ S


def diagonal(U, S):
    d = len(U)
    V = S.T @ (U[:, None] * U[None, :]).reshape(d * d, d)
    return V @ V.T


def witness(C, d):
    """Minimize a spectral upper bound on captured energy by varying the correction."""
    S = symmetric(d)
    r = d - 1
    scale = np.linalg.norm(C)
    if scale == 0:
        return np.zeros_like(C)
    A = C / scale
    from scipy.special import expit

    # Smooth the sum of top eigenvalues with a free hinge threshold.
    def fg(z):
        Z = annihilator(z[:-1].reshape(A.shape), S, d)
        t = z[-1]
        B = (A + Z)[1:, 1:]
        e, V = np.linalg.eigh(B)
        y = (e - t) / temp
        prob = expit(y)
        grad = np.zeros_like(A)
        grad[0, 0] = 1
        grad[1:, 1:] = (V * prob) @ V.T
        value = temp * np.logaddexp(0, y).sum() + r * t + Z[0, 0]
        return value, np.r_[annihilator(grad, S, d).ravel(), r - prob.sum()]

    x = np.zeros(A.size + 1)
    for temp in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
        opt = minimize(
            fg,
            x,
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-15, "maxiter": 150, "gtol": 1e-10},
        )
        x = opt.x
    return annihilator(x[:-1].reshape(A.shape), S, d) * scale


def spectral_margin(C, U):
    """Build a correction in the trial basis and separate the two diagonal blocks."""
    from itertools import combinations

    from scipy.special import logsumexp

    d = len(U)
    S = symmetric(d)
    T = S.copy()
    T[:, :d] = 0
    T[np.arange(d) * (d + 1), np.arange(d)] = 1
    Q = S.T @ np.kron(U, U) @ T
    scale = np.linalg.norm(C)
    if scale == 0:
        return np.zeros_like(C)
    A = Q.T @ C @ Q / scale
    Z = np.zeros_like(A)
    pairs = list(combinations(range(d), 2))
    ix = {p: l + d for l, p in enumerate(pairs)}

    def off(i, j):
        return ix[tuple(sorted((i, j)))]

    # Cross blocks with a repeated index. At a stationary rotation the
    # two immutable entries in each row agree, up to solver tolerance.
    for i, j in pairs:
        l = off(i, j)
        mean = (A[l, i] + A[l, j]) / 2
        for k in range(d):
            if k == i or k == j:
                continue
            t = mean - A[l, k]
            Z[l, k] = Z[k, l] = t
            a, b = off(i, k), off(j, k)
            Z[a, b] = Z[b, a] = -t / np.sqrt(2)
    # Free repeated pairs and four-distinct coordinates of the kernel.
    i, j = np.triu_indices(d, 1)
    g = np.arange(d, len(A))
    four = [
        ((off(a, b), off(c, e)), (off(a, c), off(b, e)), (off(a, e), off(b, c)))
        for a, b, c, e in combinations(range(d), 4)
    ]
    h, l = np.asarray(four, dtype=int).reshape(-1, 3, 2).transpose(2, 0, 1)

    def correction(z):
        X = Z.copy()
        X[i, j] = X[j, i] = z[: len(i)]
        X[g, g] = -z[: len(i)]
        y = z[len(i) :].reshape(-1, 3)
        X[h, l] = X[l, h] = y - y.mean(1, keepdims=True)
        return X

    F = T[:, :d].T @ S[:, 1:d]

    def smooth(X, tau):
        e, V = np.linalg.eigh(X)
        s = logsumexp(e / tau)
        return s * tau, (V * np.exp(e / tau - s)) @ V.T

    def loss(z):
        B = A + correction(z)
        mn, lo = smooth(-F.T @ B[:d, :d] @ F, tau)
        mx, hi = smooth(B[d:, d:], tau)
        G = np.zeros_like(B)
        G[:d, :d] = -F @ lo @ F.T
        G[d:, d:] = hi
        y = 2 * G[h, l]
        return mn + mx, np.r_[
            2 * G[i, j] - G[g, g], (y - y.mean(1, keepdims=True)).ravel()
        ]

    z = np.zeros(len(i) + 3 * len(four))
    # Adding a uniform constant to all repeated-pair entries is immaterial.
    for tau in [1e-3, 1e-4, 1e-5]:
        opt = minimize(
            loss,
            z,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 140, "ftol": 1e-13},
        )
        z = opt.x
        if -opt.fun > 5 * tau:
            break
    return Q @ correction(z) @ Q.T * scale


def assess(C, Z, U):
    d = len(U)
    r = d - 1
    S = symmetric(d)
    assert np.allclose(U.T @ U, np.eye(d), atol=1e-9)
    assert np.linalg.norm(Z - annihilator(Z, S, d)) <= 1e-9 * np.linalg.norm(C)
    P = diagonal(U, S)
    B = C + Z
    e, V = np.linalg.eigh(B[1:, 1:])
    gap = e[-r] - e[-r - 1]
    dual = (np.trace(C) - B[0, 0] - e[-r:].sum()) / 2
    primal = (np.trace(C) - np.sum(C * P)) / 2
    base = np.linalg.eigvalsh(C[1:, 1:])[:-r].sum() / 2
    assert dual <= primal + 1e-10 * np.linalg.norm(C)
    delta = max(0.0, primal - dual)

    # Trace overlap -> permutation alignment using the doubly stochastic squared overlaps.
    def cosine(slack):
        if gap <= 0:
            return 0.0
        return max(
            0.0,
            1
            - (np.sqrt(2 * delta / gap) + np.sqrt(2 * (delta + slack) / gap)) ** 2 / d,
        )

    return dict(
        fit=primal,
        lower=dual,
        kyfan=base,
        gap=gap,
        rel_gap=delta / max(1e-300, primal),
        overlap=cosine(0),
        overlap_1pct=cosine(0.01 * primal),
    )


if __name__ == "__main__":
    import sys

    from corpus import ROOT
    from geometry import jacobi
    from study import ALL, OUT, csvout

    for model in sys.argv[1:] or ALL:
        rows = []
        proofs = {}
        for path in sorted(ROOT.glob(f"{model}-block*-d*.npz")):
            block = int(path.stem.split("-block")[-1].split("-")[0])
            data = np.load(path)
            U = data["axis_normal"]
            d = len(U)
            S = symmetric(d)
            for split, ix in [
                ("train", slice(96)),
                ("wiki", slice(96, 144)),
                ("books", slice(144, 192)),
            ]:
                A = data["N"][ix].mean(0)
                C = S.T @ A @ S
                # Held-out refits are oracle references only, never used for intervention tests.
                R = U if split == "train" else jacobi(A, d)
                Z = np.zeros_like(C) if d == 2 else spectral_margin(C, R)
                res = assess(C, Z, R)
                if res["rel_gap"] > 1e-9:
                    alt = witness(C, d)
                    check = assess(C, alt, R)
                    if check["lower"] > res["lower"]:
                        Z, res = alt, check
                prefix = f"b{block}d{d}{split}_"
                for k, v in dict(C=C, Z=Z, U=R).items():
                    proofs[prefix + k] = v
                rows.append(dict(model=model, block=block, d=d, split=split, **res))
                if split == "train":
                    print(
                        model,
                        block,
                        d,
                        "duality gap %.3g" % res["rel_gap"],
                        "overlap %.4g" % res["overlap"],
                        flush=True,
                    )
        assert len(rows) == 36
        csvout(model + "-certificates", rows)
        np.savez_compressed(OUT / (model + "-proofs.npz"), **proofs)
