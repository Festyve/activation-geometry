"""Independent analytic and numerical checks of the two fixed-total design bounds."""

from itertools import product

import numpy as np
from numpy.testing import assert_allclose

from geometry import symmetric
from isometry import E, basis, haar
from recovery import binary, eigenvalue, sphere


def discrete(p):
    # Mixture on axes and cube. Its second and fourth moments match a uniform sphere.
    axes = np.vstack([np.eye(p), -np.eye(p)])
    cube = np.array(list(product([-1.0, 1.0], repeat=p))) / np.sqrt(p)
    return np.vstack([axes, cube]), np.r_[
        np.full(2 * p, 1 / (p * (p + 2))), np.full(len(cube), p / (len(cube) * (p + 2)))
    ]


def spectrum(X, w, d):
    V = X.reshape(len(w), -1) @ symmetric(d)[:, 1:]
    return np.linalg.eigvalsh((V.T * w) @ V)


def check(d):
    p = d - 1
    e = np.eye(d)[:1]
    points, w = discrete(p)
    v = spectrum(E(binary(e, points))[0], w, d)
    target = eigenvalue(d)
    assert_allclose(v[:-1], target, rtol=1.0e-10)
    assert_allclose(v[-1] / v[0], d * (d + 1) / 2)
    balanced = spectrum(E(binary(e, points, 0.5))[0], w, d)
    assert (abs(balanced) < 1.0e-10).sum() == p
    if d == 4:
        u = spectrum(E(binary(e, sphere()))[0], np.ones(12) / 12, d)
        assert_allclose(u, v, atol=1.0e-12)
    rng = np.random.default_rng(5138 + d)
    # Arbitrary mixtures of ranks, length shares and nonuniform orientations.
    for _ in range(16):
        n = 240
        a = rng.lognormal(0, 1.8, size=(n, d))
        a[np.arange(d) >= rng.integers(2, d + 1, (n, 1))] = 0
        a = np.sqrt(a / a.sum(1)[:, None])
        u, B = basis(a)
        R = e.T @ u[:, None, :] + np.eye(d)[None, :, 1:] @ haar(
            rng, (n,), p
        ) @ B.transpose(0, 2, 1)
        D = R * a[:, None, :]
        assert_allclose(D.sum(2), np.repeat(e, n, axis=0), atol=1.0e-12)
        M = E(D)
        delta = M[:, 0, 0]
        assert_allclose((M * M).sum((1, 2)), delta, atol=1.0e-11)
        ev = spectrum(M, rng.dirichlet(np.ones(n)), d)
        assert ev[0] <= target + 1.0e-12
        assert ev[-1] >= ev[0] * d * (d + 1) / 2 - 1.0e-12
    # Cubic coefficient under a random column rotation. Test a rank-one trilinear form.
    _, Z = basis(np.ones((1, d)))
    b = rng.normal(size=(50000, p))
    u = b / np.linalg.norm(b, axis=1, keepdims=True)
    obs = (((u @ Z[0].T) ** 3).sum(1) / 6) ** 2
    predicted = (1 - 3 / (p + 2)) / (6 * d * (d + 3))
    assert abs(obs.mean() - predicted) < 5 * obs.std() / np.sqrt(len(obs))
    print(
        "d",
        d,
        "minimum",
        v[0],
        "condition",
        v[-1] / v[0],
        "cubic MC/theory",
        obs.mean() / predicted,
    )


if __name__ == "__main__":
    for d in [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]:
        check(d)
