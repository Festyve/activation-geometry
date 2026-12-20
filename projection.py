"""Extrapolate from projections onto lines chosen in a plane containing the target."""

import numpy as np

NODES = 16
RULES = ["arc", "average", "equal_energy", "ray", "distance", "ray4"]


def nodes(r, b):
    return b * (1 - np.cos(np.arange(1, r + 1) * np.pi / r)) / 2


def lagrange(a):
    x = np.r_[0.0, a]
    return np.array(
        [
            np.prod((1 - np.delete(x, i)) / (s - np.delete(x, i)))
            for i, s in enumerate(x)
        ]
    )


def positions(z, seed):
    u = np.random.default_rng(seed).normal(size=z.shape)
    e = z / np.linalg.norm(z, axis=1, keepdims=True)
    v = u - (e * u).sum(1, keepdims=True) * e
    return (
        v
        * np.linalg.norm(z, axis=1, keepdims=True)
        / np.linalg.norm(v, axis=1, keepdims=True)
    )


def arc(z, v, a):
    t = a[:, None, None]
    center = t * z
    shift = np.sqrt(t * (1 - t)) * v
    return np.concatenate([center + shift, center - shift])


def design(z, seed):
    v = positions(z, seed)
    a = nodes(2, 2 / 3)
    c = nodes(2, 1 / 3)
    patches = [arc(z, v, a), arc(z, v, c)]
    W = np.zeros((len(RULES), NODES))
    W[0, :4] = np.tile(lagrange(a)[1:] / 2, 2)
    W[1, :4] = 0.5
    W[2, 4:8] = np.tile(lagrange(c)[1:] / 2, 2)
    for j, (k, scale) in enumerate(
        [(8, a), (10, 1 - np.sqrt(1 - a)), (12, nodes(4, 2 / 3))]
    ):
        W[3 + j, k : k + len(scale)] = lagrange(scale)[1:]
        patches.append(scale[:, None, None] * z)
    X = np.concatenate(patches)
    np.testing.assert_allclose(((z - X[:8]) * X[:8]).sum(-1), 0, atol=1.0e-8)
    np.testing.assert_allclose((X[4:8] ** 2).sum((0, 2)), (z * z).sum(1), atol=1.0e-9)
    return X, W


def predict(states, W, base):
    # No true joint, other calibration arms or singleton outputs are visible.
    return base + (W @ (states.astype("d") - base).transpose(1, 0, 2)).swapaxes(0, 1)


def check():
    rng = np.random.default_rng(6325)
    for d in (2, 3, 4, 8):
        z = rng.normal(size=(13, d))
        v = positions(z, 1)
        for r in (1, 2, 3, 4):
            x = nodes(r, 0.71)
            a = arc(z, v, x)
            w = lagrange(x)
            amp = np.abs(w).sum()
            np.testing.assert_allclose(amp, np.cosh(r * np.arccosh(2 / 0.71 - 1)))
            P = rng.normal(size=(d, r))

            def poly(u):
                return np.prod(1 + u @ P, axis=-1)

            pred = w[0] + w[1:] @ ((poly(a[:r]) + poly(a[r:])) / 2)
            np.testing.assert_allclose(pred, poly(z), atol=1.0e-9)
        X, W = design(z, 367)
        G = rng.normal(size=(d, 6))

        def F(x):
            return (x @ G + 2) ** 2

        pred = predict(F(X), W, F(z * 0))
        for i in (0, 2, 3, 4, 5):
            np.testing.assert_allclose(pred[i], F(z), atol=1.0e-10)
        np.testing.assert_allclose(
            np.abs(W[:3]).sum(1) + abs(1 - W[:3].sum(1)), [7, 3, 49]
        )
    print(
        "Projection moments and sharp amplification checked in 2, 3, 4 and 8 dimensions."
    )


if __name__ == "__main__":
    check()
