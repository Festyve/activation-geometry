import numpy as np
from numpy.testing import assert_allclose

from geometry import bounds, components, grams, jacobi, symmetric


def check():
    rng = np.random.default_rng(3223)
    # Unique normal diagonalizer, perfect pairwise lifts, no common lift.
    y = np.eye(5)[None, 0]
    j = np.eye(5)[None, 1:4]
    h = np.zeros((1, 3, 3, 5))
    h[0, :, :, 4] = np.diag([1, 2, 3])
    h[0, 0, 1] = h[0, 1, 0] = j[0, 1]
    g = grams(y, j, h)
    a = components(g, np.eye(3))
    assert_allclose(
        [a[k][0] for k in ["normal", "pair", "shared", "radial"]], [0, 0, 0.5, 1]
    )
    h[0, 0, 1] = h[0, 1, 0] = j[0, 2]
    a = components(grams(y, j, h), np.eye(3))
    assert_allclose(
        [a[k][0] for k in ["normal", "pair", "shared", "radial"]], [0, 1, 1, 1]
    )
    for d in (2, 3, 4, 8):
        m = d * (d + 1) // 2
        F = symmetric(d)
        assert_allclose(F.T @ F, np.eye(m), atol=1e-12)
        U = np.linalg.qr(rng.normal(size=(d, d)))[0]
        y = rng.normal(size=(7, 13))
        j = rng.normal(size=(7, d, 13))
        h = rng.normal(size=(7, d, d, 13))
        h = (h + h.swapaxes(1, 2)) / 2
        g = grams(y, j, h)
        L = components(g, U)
        # Change of positive lift, including nonconstant first and second derivatives.
        z = rng.normal(size=(7, d, 1))
        s = np.exp(rng.normal(size=(7, 1, 1)))
        cross = j[:, None] * z[:, :, None]
        h2 = (
            h
            + cross
            + cross.swapaxes(1, 2)
            + rng.normal(size=(7, 1, 1, 1)) * y[:, None, None]
        )
        g2 = grams(y * s[:, 0], (j + z * y[:, None]) * s, h2 * s[:, None])
        for k in ("normal", "pair", "shared"):
            assert_allclose(L[k], components(g2, U)[k], atol=1e-11)
        for k, l in zip(list(L), list(L)[1:]):
            assert np.all(L[k] <= L[l] + 1e-11)
        if d == 2:
            assert_allclose(L["normal"], L["shared"], atol=1e-11)
        A = g["N"].mean(0)
        B = bounds(A, d)
        assert L["normal"].mean() >= B["kyfan"] - 1e-10
        # Dense direct least squares independently checks the small Gram shortcut.
        for n in range(7):
            T = U.T @ j[n]
            rows = []
            values = []
            pairs = list(zip(*np.triu_indices(d, 1)))
            for k, (i, l) in enumerate(pairs):
                X = np.zeros((d + len(pairs), 13))
                X[i], X[l], X[d + k] = T[l], T[i], y[n]
                rows.append(X.T)
                values.append(np.einsum("i,j,ijs->s", U[:, i], U[:, l], h[n]))
            X, b = np.vstack(rows), np.concatenate(values)
            res = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
            assert_allclose(res @ res / (y[n] @ y[n]), L["shared"][n], atol=1e-10)
        # A hidden orthogonal basis with exact separability.
        E = np.einsum("ik,jk,ks->ijs", U, U, rng.normal(size=(d, 12))).reshape(
            d * d, 12
        )
        R = jacobi(E @ E.T, d)
        assert_allclose(abs(U.T @ R).max(0), 1, atol=1e-8)
        if d == 2:
            assert_allclose(components(g, jacobi(A, d))["normal"].mean(), B["kyfan"])
    print("Geometry tests passed.")


if __name__ == "__main__":
    check()
