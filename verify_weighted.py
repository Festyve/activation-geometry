"""Verify the published displacement witnesses with NumPy alone (no solver or model)."""

import csv
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

from geometry import symmetric
from weighted_bound import basis, inspect, lift


def check(name):
    dat = np.load(Path("results") / (name + "-weighted-proofs.npz"), allow_pickle=False)
    with open(Path("results") / (name + "-weighted-certificates.csv")) as fd:
        rows = list(csv.DictReader(fd))
    assert len(rows) == 12 and len(dat.files) == 36
    E, F, H = basis(4)
    S = symmetric(4)[:, 1:]
    np.testing.assert_allclose(E, S)
    Y = H.reshape(len(H), -1)
    np.testing.assert_allclose(Y @ Y.T, np.eye(25), atol=1e-10)
    tensor = (E @ H @ E.T).reshape(25, 4, 4, 4, 4)
    for p in permutations(range(1, 5)):
        np.testing.assert_allclose(tensor.transpose((0,) + p), tensor, atol=1e-10)
    rng = np.random.default_rng(7328)

    def complement(U):
        v = S.T @ (U[:, None, :] * U[None, :, :]).reshape(16, 4)
        return np.eye(9) - v @ v.T

    for row in rows:
        prefix = "b" + row["block"] + "_" + row["method"] + "_"
        C, U, x = [dat[prefix + k] for k in ("C", "U", "x")]
        np.testing.assert_allclose(U.T @ U, np.eye(4), atol=1e-10)
        assert np.linalg.eigvalsh(C)[0] >= -1e-10 * np.linalg.norm(C)
        if row["method"] == "normal":
            refs = np.load(Path("results") / (name + "-proofs.npz"), allow_pickle=False)
            A = refs["b" + row["block"] + "d4train_C"][1:, 1:]
            np.testing.assert_allclose(C, np.kron(A, np.eye(9)) / 2, atol=1e-12)
        report = inspect(C, U, x)
        for k, a in report.items():
            np.testing.assert_allclose(a, float(row[k]), atol=1e-10, rtol=1e-6)
        fit, M, L = lift(C, U)
        Q0 = complement(U)
        B = M + np.tensordot(x, L, axes=(0, 0))
        # Reconstruct feasible points and verify the polynomial without the Lagrange terms.
        for _ in range(12):
            V = np.linalg.qr(rng.normal(size=(4, 4)))[0]
            Q = complement(V)
            t = Y @ (Q - Q0).ravel()
            np.testing.assert_allclose(t @ Y, (Q - Q0).ravel(), atol=1e-10)
            v = np.r_[t, 1.0]
            np.testing.assert_allclose(
                v @ B @ v - x[-1], Q.ravel() @ C @ Q.ravel() / fit - 1, atol=1e-10
            )
            assert Q.ravel() @ C @ Q.ravel() >= report["lower"] - fit * 1e-9
    print(name, len(rows), "quadratic certificates checked")


if __name__ == "__main__":
    models = sorted(
        p.name.split("-weighted-proofs")[0]
        for p in Path("results").glob("*-weighted-proofs.npz")
    )
    assert models
    for name in sys.argv[1:] or models:
        check(name)
