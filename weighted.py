"""Fit displacement-weighted frames, with no use of held-out donors."""

import numpy as np
from scipy.linalg import expm, expm_frechet
from scipy.optimize import minimize


def diagonal(U):
    V = (U[:, None] * U[None, :]).reshape(U.size, len(U))
    return V @ V.T


def risk(K, z, independent):
    """Gradient w.r.t. the d² by d² projector. K has shape n x d² x d²."""
    n, d = z.shape
    X = (z[:, :, None] * z[:, None]).reshape(n, d * d)
    if independent:
        K = K.mean(0, keepdims=True)

    def objective(P):
        v = X - X @ P
        u = (v[:, None] @ K)[:, 0]
        return (v * u).sum() / (4 * n), -(X.T @ u) / (2 * n)

    return objective


def parameterize(start, fn):
    d = len(start)
    i, j = np.triu_indices(d, 1)

    def objective(x, return_frame=False):
        A = np.zeros((d, d))
        A[i, j] = x
        A[j, i] = -x
        U = start @ expm(A)
        if return_frame:
            return U
        V = (U[:, None] * U[None, :]).reshape(d * d, d)
        value, G = fn(V @ V.T)
        W = ((G + G.T) @ V).reshape(d, d, d)
        dU = np.einsum("ijk,jk->ik", W + W.swapaxes(0, 1), U)
        T = expm_frechet(A.T, start.T @ dU, compute_expm=False)
        return value, T[i, j] - T[j, i]

    return objective


def fit(g, z, baselines):
    K = g["H"][:96]
    z = z[:96].astype("d")
    result = {}
    for independent, key in [(False, "paired"), (True, "factor")]:
        fn = risk(K, z, independent)
        scale = fn(diagonal(baselines["pca"]))[0]
        best = np.inf
        for start in baselines.values():
            objective = parameterize(start, fn)

            def fg(x):
                f, a = objective(x)
                return f / scale, a / scale

            r = minimize(
                fg,
                np.zeros(6),
                method="BFGS",
                jac=True,
                options={"gtol": 1e-8, "maxiter": 120},
            )
            if r.fun < best:
                best = r.fun
                result[key] = objective(r.x, True)
    return result


if __name__ == "__main__":
    rng = np.random.default_rng(132)
    H = rng.normal(size=(16, 16, 20))
    K = H @ H.transpose(0, 2, 1)
    z = rng.normal(size=(16, 4))
    for mode in (True, False):
        obj = parameterize(np.eye(4), risk(K, z, mode))
        x = rng.normal(size=6)
        f, g = obj(x)
        U = obj(x, True)
        Z = (
            z[:, :, None] * z[:, None, :]
            - np.einsum("bi,ji,ki->bjk", (z @ U) ** 2, U, U)
        ).reshape(16, 16)
        check = (
            np.linalg.norm(
                np.einsum("bi,bio->bo", Z, H)
                if not mode
                else np.einsum("bi,aio->bao", Z, H)
            )
            ** 2
        )
        np.testing.assert_allclose(f, check / (4 * 16 * (16 if mode else 1)))
        grad = [(obj(x + v)[0] - obj(x - v)[0]) * 5e5 for v in (np.eye(6) * 1e-6)]
        np.testing.assert_allclose(g, grad, atol=1e-6)
    print("Weighted risk and derivatives passed.")
