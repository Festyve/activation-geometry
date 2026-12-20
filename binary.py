"""Optimal scalar recovery from orthogonal binary interactions, with NumPy."""

import sys

import numpy as np

from geometry import symmetric
from scale_analysis import BASE, MODELS, rows, write

CHOICES = ["raw", "factor", "tail_matched"]
# Methods 1,4 and 12 in the zero-based order in scale.py.
INDICES = [1, 4, 12]


def target(D):
    """D has components as columns. Normalize by squared total length."""
    z = D.sum(-1)
    t = np.linalg.norm(z, axis=-1)
    assert np.all(t > 0)
    return (z[..., None] * z[..., None, :] - D @ D.swapaxes(-1, -2)) / t[
        ..., None, None
    ] ** 2


def design(M, z):
    """Eigenvectors are columns, oriented towards z. Batch dimensions broadcast."""
    a, V = np.linalg.eigh(M)
    a, V = a[..., ::-1], V[..., ::-1]
    V = V * np.where((V * z[..., None]).sum(-2) < 0, -1, 1)[..., None, :]
    i, j = np.triu_indices(M.shape[-1], 1)
    return a, V, -4 * a[..., i] * a[..., j]


def atoms(V):
    i, j = np.triu_indices(V.shape[-1], 1)
    U = V.swapaxes(-1, -2)
    p = U[..., None] * U[..., None, :]
    return (p[..., i, :, :] - p[..., j, :, :]) / 2


def quadratic(K, X):
    a = X.reshape(*X.shape[:-2], -1, 1)
    return (a.swapaxes(-1, -2) @ K @ a)[..., 0, 0] / 4


def compound(X):
    i, j = np.triu_indices(X.shape[-1], 1)
    return (
        X[..., i[:, None], i] * X[..., j[:, None], j]
        - X[..., i[:, None], j] * X[..., j[:, None], i]
    )


def uniform_bound(r):
    return 2 * (r - 1) * (3 * r - 4) / r**2


def synthetic():
    rng = np.random.default_rng(438539)
    for d in range(2, 13):
        U = np.linalg.qr(rng.normal(size=(d, d)))[0]
        for k in range(2, d + 1):
            for vals in [np.ones(k), rng.uniform(0.12, 1, k)]:
                D = U[:, :k] * vals
                M = target(D)
                a, V, w = design(M, D.sum(1))
                B = atoms(V)
                C = compound(M)
                assert np.linalg.matrix_rank(C, tol=1e-10) == k * (k - 1) // 2
                assert np.count_nonzero(abs(w) > 1e-10) == k * (k - 1) // 2
                assert np.all(np.linalg.matrix_rank(compound(B), tol=1e-10) == 1)
                np.testing.assert_allclose(
                    np.einsum("i,ijk->jk", w, compound(B)), C, atol=1e-12
                )
                G = rng.normal(size=(d * d, 20))
                K = G @ G.T
                np.testing.assert_allclose(
                    w @ quadratic(K, B), quadratic(K, M), atol=1e-12
                )
                t, H = np.linalg.eigh(C)
                sign = (H * np.where(abs(t) < 1e-10, 0, np.sign(t))) @ H.T
                np.testing.assert_allclose(
                    (sign * C).sum() * 4, abs(w).sum(), atol=1e-11
                )
                assert (abs((sign * compound(B)).sum((1, 2))) * 4).max() <= 1 + 1e-10
                assert abs(w).sum() <= uniform_bound(k) + 1e-11
                if np.all(vals == 1):
                    np.testing.assert_allclose(abs(w).sum(), uniform_bound(k))
    # Forty-five scalar observations can span the 4D quadratic forms.
    U = np.linalg.qr(rng.normal(size=(45, 4, 4)))[0]
    x = atoms(U)[:, 0].reshape(45, 16) @ symmetric(4)[:, 1:]
    assert np.linalg.matrix_rank((x[:, :, None] * x[:, None, :]).reshape(45, -1)) == 45
    print(
        "Binary count, rank, polarization and noise checks passed for d=2..12.",
        flush=True,
    )


def archive(name, suite):
    path = BASE / (name + "-" + suite + "-splits.npz")
    scores = rows(name + "-" + suite)
    out = []
    with np.load(path, allow_pickle=False) as q:
        for b in sorted({int(x["block"]) for x in scores}):
            prefix = f"b{b}_"
            x = q[prefix + "edits"]
            z = x[1]
            K = q[prefix + "K"][96:]
            for method, p in zip(CHOICES, INDICES):
                D = x[3 + 4 * p : 7 + 4 * p].transpose(1, 2, 0)
                np.testing.assert_allclose(D.sum(-1), z, atol=1e-10)
                M = target(D)
                a, V, w = design(M, z)
                g = abs(w).sum(1)
                np.testing.assert_allclose(
                    g, 8 * a[:, 0] ** 2 - 2 * (M * M).sum((1, 2)), atol=1e-12
                )
                assert g.max() <= 3 + 1e-10
                T = quadratic(K, M)
                P = (w * quadratic(K[:, None], atoms(V))).sum(1)
                np.testing.assert_allclose(P, T, rtol=1e-8, atol=T.mean() * 1e-11)
                subset = [
                    v for v in scores if v["method"] == method and int(v["block"]) == b
                ]
                assert [int(v["id"]) for v in subset] == list(range(len(T)))
                exact = np.array([float(v["specific"]) for v in subset])
                np.testing.assert_allclose(
                    P * (z * z).sum(1) ** 2, exact, rtol=1e-7, atol=exact.mean() * 1e-11
                )
                i, j = np.triu_indices(4, 1)
                pair = (
                    D[:, :, i].swapaxes(-1, -2)[..., None]
                    * D[:, :, j].swapaxes(-1, -2)[..., None, :]
                )
                split = (pair + pair.swapaxes(-1, -2)) / (z * z).sum(1)[
                    :, None, None, None
                ]
                naive = quadratic(K[:, None], split).sum(-1)
                weight = (z * z).sum(1) ** 2

                def err(y):
                    return abs((y - T) * weight).sum() / (weight * T).sum()

                out.append(
                    dict(
                        model=name,
                        suite=suite,
                        block=b,
                        method=method,
                        n=len(T),
                        spectral=err(P),
                        original_pairs=err(naive),
                        gamma_mean=g.mean(),
                        gamma_max=g.max(),
                        gamma_min=g.min(),
                    )
                )
    return out


if __name__ == "__main__":
    synthetic()
    all_rows = []
    for name in sys.argv[1:] or MODELS:
        for s in ("semantic", "natural"):
            rs = archive(name, s)
            print(
                name,
                s,
                sum(x["n"] for x in rs),
                "recovered. Largest aggregate relative error",
                max(x["spectral"] for x in rs),
                flush=True,
            )
            all_rows.extend(rs)
    if not sys.argv[1:]:
        write("binary-check", all_rows)
