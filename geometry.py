"""Small matrix computations. Frame columns are input axes. Last index is output."""

import numpy as np


def grams(y, jac, hess):
    """Batch rows. jac[b,i,:], hess[b,i,j,:]. All projections in float64."""
    n, d, o = jac.shape
    y, j, h = (
        np.asarray(a, dtype=np.float64) for a in (y, jac, hess.reshape(n, d * d, o))
    )
    norm = np.linalg.norm(y, axis=-1)[:, None, None]
    q = y[:, None] / norm

    def tangent(a):
        return (a - (a @ q.transpose(0, 2, 1)) * q) / norm

    t, b = tangent(j), tangent(h)
    J = t @ t.transpose(0, 2, 1)
    D = b @ t.transpose(0, 2, 1)
    K = b @ b.transpose(0, 2, 1)
    N = K - D @ np.linalg.pinv(J, hermitian=True, rcond=1e-12) @ D.transpose(0, 2, 1)
    h = h / norm
    return dict(N=N, K=K, D=D, J=J, H=h @ h.transpose(0, 2, 1))


def components(g, U):
    """Squared energies summed over unordered pairs for each context."""
    d = len(U)
    V = np.kron(U, U)
    i, j = np.triu_indices(d, 1)
    S = V[:, i * d + j]

    def trace(a):
        return ((g[a] @ S) * S).sum(axis=(-1, -2))

    L = U.T @ g["J"] @ U
    D = S.T @ g["D"] @ U
    rad = trace("K")
    pair = np.stack([i, j], axis=1)
    small = L[:, pair[:, :, None], pair[:, None, :]]
    rhs = D[:, np.arange(len(i))[:, None], pair]

    def reduction(A, z):
        return (
            (np.linalg.pinv(A, hermitian=True, rcond=1e-12) @ z[..., None])[..., 0] * z
        ).sum(-1)

    relaxed = rad - reduction(small, rhs).sum(1)
    normal_eq = L.copy()
    ix = np.arange(d)
    normal_eq[:, ix, ix] = L.trace(axis1=-1, axis2=-2)[:, None] - L[:, ix, ix]
    r = np.zeros((len(L), d))
    for l, (a, b) in enumerate(zip(i, j)):
        r[:, a] += D[:, l, b]
        r[:, b] += D[:, l, a]
    shared = rad - reduction(normal_eq, r)
    return dict(
        normal=trace("N"), pair=relaxed, shared=shared, radial=rad, raw=trace("H")
    )


def symmetric(d):
    """Orthonormal basis of Sym_d. Identity first. Mixed entries last."""
    i, j = np.triu_indices(d, 1)
    I = np.eye(d)
    Q = np.linalg.qr(np.column_stack([np.ones(d), I[:, :-1]]))[0]
    mix = (I[i, :, None] * I[j, None, :] + I[j, :, None] * I[i, None, :]) / np.sqrt(2)
    return np.vstack([np.array([np.diag(q) for q in Q.T]), mix]).reshape(-1, d * d).T


def bounds(A, d):
    S = symmetric(d)
    C = S.T @ A @ S
    k = d * (d - 1) // 2
    e = np.linalg.eigvalsh(C[1:, 1:])
    a = np.linalg.eigvalsh(C)
    return dict(
        kyfan=e[:k].sum() / 2,
        haar=e.sum() * k / (2 * len(e)),
        oblique=a[:k].sum() / 2,
        min_rel=a[0] / a[-1] if a[-1] > 0 else 0.0,
    )


def jacobi(A, d, restarts=4, seed=6901):
    """Cyclic Jacobi optimization for a Gram of symmetric forms, deterministic starts."""
    a = (A + A.T) / 2
    rng = np.random.default_rng(seed)
    best = np.inf
    for r in range(restarts):
        U = np.eye(d) if r == 0 else np.linalg.qr(rng.normal(size=(d, d)))[0]
        V = np.kron(U, U)
        C = V.T @ a @ V
        diag = np.arange(d) * (d + 1)
        for sweep in range(100):
            before = C[diag, diag].sum()
            for i in range(d):
                for j in range(i + 1, d):
                    ii, jj, ij = i * (d + 1), j * (d + 1), i * d + j
                    x = (C[ii, ii] + C[jj, jj] - 2 * C[ii, jj]) / 4 - C[ij, ij]
                    y = C[ii, ij] - C[jj, ij]
                    angle = np.arctan2(y, x) / 4
                    c, s = np.cos(angle), np.sin(angle)
                    R = np.eye(d)
                    R[i, i] = R[j, j] = c
                    R[i, j], R[j, i] = -s, s
                    F = np.kron(R, R)
                    C = F.T @ C @ F
                    U = U @ R
            if C[diag, diag].sum() - before <= abs(np.trace(a)) * 1e-12:
                break
        value = np.trace(a) - C[diag, diag].sum()
        if value < best:
            best, frame = value, U
    return frame


def frames(g, nfit=96):
    d = g["J"].shape[-1]

    def avg(k):
        return g[k][:nfit].mean(axis=0)

    return dict(
        pca=np.eye(d),
        jac=np.linalg.eigh(avg("J"))[1],
        raw=jacobi(avg("H"), d),
        normal=jacobi(avg("N"), d),
    )
