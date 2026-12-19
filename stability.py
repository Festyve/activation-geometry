"""Article-bootstrap refits inside the fixed PCA space, conditional on its orientation."""

import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from corpus import ROOT
from geometry import jacobi
from study import ALL, csvout


def alignment(U, V):
    match = (U.T @ V) ** 2
    i, j = linear_sum_assignment(-match)
    return match[i, j].mean(), match[i, j].min()


def run(name):
    rows = []
    for path in sorted(ROOT.glob(f"{name}-block*-d*.npz")):
        block = int(path.stem.split("-block")[-1].split("-")[0])
        cache = np.load(path)
        U = cache["axis_normal"]
        d = len(U)
        A = cache["N"][:96].reshape(48, 2, d * d, d * d).mean(1)
        rng = np.random.default_rng(5206)

        def energy(V):
            i, j = np.triu_indices(d, 1)
            S = np.kron(V, V)[:, i * d + j]
            return ((A.mean(0) @ S) * S).sum()

        ref = energy(U)
        for k in range(64):
            ix = rng.integers(0, 48, size=48)
            V = jacobi(A[ix].mean(0), d, restarts=4)
            mean, worst = alignment(U, V)
            rows.append(
                dict(
                    model=name,
                    block=block,
                    d=d,
                    rep=k,
                    mean_cos2=mean,
                    min_cos2=worst,
                    refit_loss=energy(V) / ref,
                )
            )
        print(
            name,
            block,
            d,
            "median squared cosine",
            round(float(np.median([r["mean_cos2"] for r in rows[-64:]])), 4),
            flush=True,
        )
    assert len(rows) == 64 * 12
    csvout(name + "-stability", rows)


if __name__ == "__main__":
    for model in sys.argv[1:] or ALL:
        run(model)
