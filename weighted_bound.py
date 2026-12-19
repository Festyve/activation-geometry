"""Quadratic lower bounds for normal curvature and both donor-weighted objectives in a fixed 4D plane."""

import sys

import numpy as np

from geometry import symmetric


def basis(d):
    # E contains orthonormal vectorizations of a basis of traceless symmetric d by d matrices.
    E = symmetric(d)[:, 1:]
    n = E.shape[1]
    F = symmetric(n).T.reshape(-1, n, n)
    lifted = (E @ F @ E.T).reshape((-1,) + (d,) * 4)
    sym = (
        lifted + lifted.transpose(0, 1, 3, 2, 4) + lifted.transpose(0, 1, 4, 3, 2)
    ) / 3
    M = lifted.reshape(len(F), -1) @ sym.reshape(len(F), -1).T
    e, V = np.linalg.eigh(M)
    H = (V[:, e > 1 - 1e-10].T @ F.reshape(len(F), -1)).reshape(-1, n, n)
    assert d != 4 or len(H) == 25
    return E, F, H


def matrices(K, z, independent):
    E, _, _ = basis(z.shape[1])
    X = (z[:, :, None] * z[:, None, :]).reshape(len(z), -1) @ E
    L = E.T @ K @ E
    if independent:
        L = np.broadcast_to(L.mean(0), L.shape)
    n = E.shape[1]
    C = (
        L.reshape(len(z), -1).T @ (X[:, :, None] * X[:, None, :]).reshape(len(z), -1)
    ) / (4 * len(z))
    return C.reshape(n, n, n, n).transpose(0, 2, 1, 3).reshape(n * n, n * n)


def lift(C, U):
    E, F, H = basis(len(U))
    n = E.shape[1]
    V0 = E.T @ (U[:, None] * U[None, :]).reshape(U.size, len(U))
    Q = np.eye(n) - V0 @ V0.T
    V = np.concatenate([H, Q[None]])
    Y = V.reshape(len(V), -1)
    M = Y @ C @ Y.T
    M = (M + M.T) / 2
    fit = M[-1, -1]
    M /= fit
    M[-1, -1] = 0
    # Every feasible difference D satisfies <A, D² + DQ + QD - D>=0.
    L = (F @ V[:, None]).reshape(len(V), len(F), -1).transpose(1, 0, 2) @ Y.T
    L = (L + L.transpose(0, 2, 1)) / 2
    L[:, -1, -1] = 0
    grad = F.reshape(len(F), -1) @ Y[:-1].T
    L[:, -1, :-1] -= grad / 2
    L[:, :-1, -1] -= grad / 2
    AUX = np.zeros_like(M)
    AUX[-1, -1] = 1
    return fit, M, np.concatenate([L, AUX[None]])


def certificate(C, U):
    import clarabel
    from scipy.sparse import csc_matrix

    _, M, L = lift(C, U)
    n = len(M)
    # Clarabel's upper triangle in column-major order, isometric off diagonal entries.
    j, i = np.tril_indices(n)
    s = np.where(i == j, 1.0, np.sqrt(2.0))

    def vec(A):
        return A[..., i, j] * s

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.tol_gap_abs = 1e-9
    settings.tol_feas = 1e-9
    settings.tol_gap_rel = 1e-9
    obj = np.zeros(len(L))
    obj[-1] = 1
    solver = clarabel.DefaultSolver(
        csc_matrix((len(L), len(L))),
        obj,
        csc_matrix(-vec(L).T),
        vec(M),
        [clarabel.PSDTriangleConeT(n)],
        settings,
    )
    opt = solver.solve()
    return np.array(opt.x)


def inspect(C, U, x):
    fit, M, L = lift(C, U)
    B = M + np.tensordot(x, L, axes=(0, 0))
    # Recompute the residual eigenspectrum. Bound remains valid for any multiplier.
    smallest = np.linalg.eigvalsh(B)[0]
    loss = max(0.0, x[-1] + max(0.0, -smallest) * (1 + 2 * (len(U) - 1)))
    # An alternative bound follows by completing a square when the leading block is positive.
    lam = np.linalg.eigvalsh(B[:-1, :-1])[0]
    grad = 2 * B[-1, :-1]
    if lam > 1e-10:
        loss = min(loss, max(0.0, grad @ np.linalg.solve(B[:-1, :-1], grad) / 4))
        alignment = max(0.0, 1 - (np.linalg.norm(grad) / lam) ** 2 / (2 * len(U)))
    else:
        alignment = 0.0
    return dict(
        fit=fit,
        lower=fit * (1 - loss),
        rel_gap=loss,
        slack=x[-1],
        min_eig=smallest,
        curvature=lam,
        gradient=np.linalg.norm(grad),
        alignment=alignment,
    )


def run(name):
    import csv

    from corpus import ROOT
    from study import OUT, csvout
    from weighted import diagonal, risk

    rows = []
    proof = {}
    with open(OUT / (name + "-followup-axes.csv")) as fd:
        entries = list(csv.DictReader(fd))
    with open(OUT / (name + "-axes.csv")) as fd:
        entries.extend(
            r for r in csv.DictReader(fd) if r["method"] == "normal" and r["d"] == "4"
        )
    for row in entries:
        depth = int(row["block"])
        method = row["method"]
        ind = method == "factor"
        data = np.load(ROOT / f"{name}-block{depth}-d4.npz")
        z = data["Z"][:96]
        K = data["H"][:96]
        U = np.fromstring(row["columns"], sep=" ").reshape(4, 4).T
        U0, _, V0 = np.linalg.svd(U)
        U = U0 @ V0
        if method == "normal":
            E = symmetric(4)[:, 1:]
            A = E.T @ data["N"][:96].mean(0) @ E
            C = np.kron(A, np.eye(9)) / 2
            direct = np.trace((np.eye(16) - diagonal(U)) @ data["N"][:96].mean(0)) / 2
        else:
            C = matrices(K, z, ind)
            direct = risk(K, z, ind)(diagonal(U))[0]
        x = certificate(C, U)
        res = inspect(C, U, x)
        np.testing.assert_allclose(direct, res["fit"], rtol=1e-9)
        rows.append(dict(model=name, block=depth, method=method, **res))
        prefix = f"b{depth}_{method}_"
        for k, v in dict(C=C, U=U, x=x).items():
            proof[prefix + k] = v
        print(name, depth, method, "gap", res["rel_gap"], flush=True)
    assert len(rows) == 12
    csvout(name + "-weighted-certificates", rows)
    np.savez_compressed(OUT / (name + "-weighted-proofs.npz"), **proof)


if __name__ == "__main__":
    from study import ALL

    for name in sys.argv[1:] or ALL:
        run(name)
