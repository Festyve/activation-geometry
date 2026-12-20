"""One calibration total and twelve orthogonal decompositions, plus a central baseline."""

import numpy as np

from downstream import directions
from geometry import symmetric
from isometry import E, basis

ADDED = ["binary_raw", "binary_factor", "central_raw", "central_factor"]
SOURCES = ["raw", "factor", "raw", "factor"]
EXTRA = 45


def sphere():
    phi = (1 + np.sqrt(5)) / 2
    return np.stack(
        [
            np.roll([0.0, s, t * phi], k)
            for k in range(3)
            for s in (-1.0, 1.0)
            for t in (-1.0, 1.0)
        ]
    ) / np.sqrt(1 + phi * phi)


def eigenvalue(d):
    return (d + 1) / (2 * (d - 1) * (d + 2) ** 2)


def binary(e, points, share=None):
    """For each axis e and sphere point produce two orthogonal columns adding to e."""
    n, d = e.shape
    if share is None:
        share = (1 + (d + 2) ** (-0.5)) / 2
    _, B = basis(e)
    U = points @ B.swapaxes(1, 2)
    left = share * e[:, None, :] + np.sqrt(share * (1 - share)) * U
    return np.stack([left, e[:, None, :] - left], axis=-1)


def calibration(parts, z, seed):
    """Return extra input edits and weights applying to the changes from the clean output."""
    n, d = z.shape
    assert d == 4
    u = np.random.default_rng(seed).normal(size=z.shape)
    length = np.linalg.norm(z, axis=1)
    t = z / length[:, None]
    e = u - (u * t).sum(1)[:, None] * t
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    np.testing.assert_allclose((e * t).sum(1), 0, atol=1e-12)
    scale = length / 2
    A = binary(e, sphere())
    X = E(A).reshape(n, 12, -1)
    F = symmetric(4)[:, 1:]
    # Check the design in the Frobenius-orthonormal traceless subspace.
    vals = np.linalg.eigvalsh((X @ F).swapaxes(1, 2) @ (X @ F) / 12)
    np.testing.assert_allclose(vals[:, 0], eigenvalue(4), atol=1.0e-10)
    np.testing.assert_allclose(vals[:, -1], 10 * eigenvalue(4), atol=1.0e-10)
    target = np.stack([E(parts[k]) for k in ["raw", "factor"]], axis=1).reshape(
        n, 2, -1
    )
    target /= scale[:, None, None] ** 2
    coeff = target @ np.linalg.pinv(X, rcond=1.0e-11)
    np.testing.assert_allclose(coeff @ X, target, atol=1.0e-10)
    V = directions(d)
    Y = (V[:, :, None] * V[:, None, :]).reshape(10, -1)
    c = target @ np.linalg.pinv(Y, rcond=1.0e-11) / 2
    np.testing.assert_allclose(2 * c @ Y, target, atol=1.0e-10)
    W = np.zeros((n, 4, EXTRA))
    W[:, :2, 0] = coeff.sum(-1)
    W[:, :2, 1:13] = W[:, :2, 13:25] = -coeff
    W[:, 2:, 25:35] = W[:, 2:, 35:] = c
    edits = (
        np.concatenate(
            [
                e[:, None, :],
                A[:, :, :, 0],
                A[:, :, :, 1],
                np.broadcast_to(np.vstack([V, -V]), (n, 20, d)),
            ],
            1,
        )
        * scale[:, None, None]
    )
    assert np.isfinite(W).all()
    return edits.transpose(1, 0, 2), W


def correction(arms, W):
    # This function cannot see the target edit, its answer or the singleton outputs.
    return (
        W @ arms[1:].transpose(1, 0, 2).astype("d")
        - W.sum(2, keepdims=True) * arms[0, :, None, :]
    ).swapaxes(0, 1)


def check():
    rng = np.random.default_rng(8129)
    z = rng.normal(size=(23, 4))

    def frame():
        U = np.linalg.qr(rng.normal(size=(4, 4)))[0]
        return U * (z @ U)[:, None, :]

    D = dict(raw=frame(), factor=frame())
    edits, W = calibration(D, z, 111)
    H = rng.normal(size=(4, 4, 5))
    L = rng.normal(size=(4, 5))
    b = rng.normal(size=5)

    def fn(x):
        return np.einsum("...i,...j,ijm->...m", x, x, H) + x @ L + b

    pred = correction(fn(np.concatenate([np.zeros_like(z)[None], edits])), W)
    for i, name in enumerate(SOURCES):
        single = fn(D[name].swapaxes(1, 2))
        np.testing.assert_allclose(
            b + (single - b).sum(1) + pred[i], fn(z), atol=1.0e-10
        )
    print("Across 23 random totals, both calibrations recover both quadratic errors.")


if __name__ == "__main__":
    check()
