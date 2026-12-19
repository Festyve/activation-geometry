"""Independent autograd checks for the compatibility identity and lifted examples."""

from itertools import permutations

import torch
from torch.func import jacfwd


def check(d):
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(91 + d)
    m = d + 5
    E = torch.randn(m, d)
    L = torch.randn(m, d)
    u = torch.randn(m)
    A = torch.randn(d, d)
    p = 0.1 * torch.randn(d)

    def normalize(v):
        return v / torch.linalg.norm(v)

    def additive(z):
        return u + E @ z + L @ (z * z)

    def generic(z):
        return normalize(u + torch.sin(E @ z) + L @ (z * z))

    for exact in (False, True):

        def q(z):
            return normalize(additive(z)) if exact else generic(z)

        def g(z):
            if exact:
                return jacfwd(lambda t: torch.log(torch.linalg.norm(additive(t))))(z)
            return A @ z + z**2

        def residual(z):
            H = jacfwd(jacfwd(q))(z)
            T = jacfwd(q)(z)
            w = g(z)
            return (
                H
                + q(z)[:, None, None] * (T.T @ T)
                + w[:, None] * T[:, None, :]
                + T[:, :, None] * w
            )

        T = jacfwd(q)(p)
        R = residual(p)
        deriv = jacfwd(residual)(p)
        w = g(p)
        W = jacfwd(g)(p)
        D = W + w[:, None] * w - T.T @ T
        for i, j, k in permutations(range(d), 3):
            err = (W[k, i] - W[i, k]) * T[:, j] - D[j, k] * T[:, i] + D[j, i] * T[:, k]
            err += (
                deriv[:, i, j, k]
                - deriv[:, k, j, i]
                - w[i] * R[:, j, k]
                + w[k] * R[:, i, j]
            )
            assert torch.linalg.norm(err - q(p) * (q(p) @ err)) < 1e-10
            if exact:
                assert torch.linalg.norm(R[:, i, j]) < 1e-10
                assert abs(D[i, j]) < 1e-10
    print(d, "dimensional identity verified")


if __name__ == "__main__":
    for d in [3, 4, 8]:
        check(d)
