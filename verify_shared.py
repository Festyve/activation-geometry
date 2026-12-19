"""Check direct shared-scale objectives, the envelope minorant, and saved multipliers."""

import csv
import sys
from pathlib import Path

import numpy as np

from geometry import components
from shared import combine, judge, lower, verify_bound


def check(name):
    folder = Path("results")
    dat = np.load(folder / (name + "-shared-proofs.npz"), allow_pickle=False)
    with open(folder / (name + "-shared.csv")) as fd:
        rows = list(csv.DictReader(fd))
    assert len(rows) == 4
    for row in rows:
        prefix = "b" + row["block"] + "_"
        g = {k: dat[prefix + k] for k in ["J", "D", "K"]}
        U, x, w = [dat[prefix + k] for k in ["U", "x", "w"]]
        assert (w >= 0).all() and (w <= 1).all()
        np.testing.assert_allclose(U.T @ U, np.eye(4), atol=1e-9)
        d, j, k = g["D"], g["J"], g["K"]
        assert np.linalg.eigvalsh(j).min() > 0
        normal = k - d @ np.linalg.solve(j, d.transpose(0, 2, 1))
        assert np.linalg.eigvalsh(normal).min() > -1e-10 * np.linalg.norm(k)
        A, B = lower(g, U)
        # Only the shared component is used below, for which H is not needed.
        direct = dict(g, N=normal, H=k)
        verify_bound(direct, U, A.mean(0))
        C = combine(A, B, w)
        res = judge(g, U, w, C, x)
        empirical = components(direct, U)["shared"].mean()
        np.testing.assert_allclose(res["fit"], empirical, rtol=1e-8)
        for key, value in res.items():
            np.testing.assert_allclose(value, float(row[key]), rtol=1e-5, atol=1e-9)
        assert 0 < res["lower"] <= (1 + 1e-8) * empirical
    print(name, len(rows), "shared-scale certificates checked")


if __name__ == "__main__":
    models = sorted(
        p.name.split("-shared-proofs")[0]
        for p in Path("results").glob("*-shared-proofs.npz")
    )
    assert models
    for name in sys.argv[1:] or models:
        check(name)
