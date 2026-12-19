"""Verify public spectral witnesses without a model, a dataset, or an optimizer."""

import csv
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

from certify import assess
from geometry import symmetric


def records(file):
    with file.open() as fd:
        return list(csv.DictReader(fd))


def verify(name):
    base = Path("results")
    fits = records(base / (name + "-certificates.csv"))
    g = records(base / (name + "-geometry.csv"))
    dat = np.load(base / (name + "-proofs.npz"), allow_pickle=False)
    assert len(fits) == 36 and len(dat.files) == 108
    for row in fits:
        b, d, s = int(row["block"]), int(row["d"]), row["split"]
        prefix = f"b{b}d{d}{s}_"
        C, Z, U = [dat[prefix + k] for k in ["C", "Z", "U"]]
        S = symmetric(d)
        # Independent check using all 24 permutations.
        T = (S @ Z @ S.T).reshape((d,) * 4)
        sym = sum(T.transpose(p) for p in permutations(range(4))) / 24
        norm = np.linalg.norm(C)
        assert np.linalg.norm(sym) < 1e-10 * norm
        assert np.linalg.norm(C - C.T) < 1e-10 * norm
        assert np.linalg.norm(Z - Z.T) < 1e-10 * norm
        assert np.linalg.eigvalsh(C)[0] > -1e-10 * norm
        np.testing.assert_allclose(U.T @ U, np.eye(d), atol=1e-10)
        res = assess(C, Z, U)
        for key, actual in res.items():
            atol = (
                1e-10 if key in ["rel_gap", "overlap", "overlap_1pct"] else 1e-10 * norm
            )
            np.testing.assert_allclose(actual, float(row[key]), rtol=1e-7, atol=atol)
        [source] = [
            r
            for r in g
            if (int(r["block"]), int(r["d"]), r["split"], r["method"])
            == (b, d, s, "normal")
        ]
        np.testing.assert_allclose(float(source["kyfan"]), res["kyfan"], rtol=1e-7)
        if s == "train":
            np.testing.assert_allclose(float(source["normal"]), res["fit"], rtol=1e-7)
        assert 0 < res["lower"] <= float(source["normal"]) + norm * 1e-9
    print(name, len(fits), "certificates checked")


if __name__ == "__main__":
    models = [
        p.name.split("-proofs")[0]
        for p in Path("results").glob("*-proofs.npz")
        if not p.name.endswith(("-weighted-proofs.npz", "-shared-proofs.npz"))
    ]
    assert models
    for name in sys.argv[1:] or sorted(models):
        verify(name)
