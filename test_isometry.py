"""Independent tests of derivatives, rotations, conditional mean and the quadratic blind spot."""

import numpy as np
import torch
from numpy.testing import assert_allclose

from isometry import E, basis, energy, haar, haar_mean, hessian, match, random_controls


def jets_check():
    rng = np.random.default_rng(2)
    m, l = 14, 19
    P = np.linalg.qr(rng.normal(size=(m, 4)))[0]
    x = rng.normal(size=(17, m))
    eps = 0.04
    w = {
        "mlp.gate_proj.weight": rng.normal(size=(l, m)),
        "mlp.up_proj.weight": rng.normal(size=(l, m)),
        "mlp.down_proj.weight": rng.normal(size=(m, l)),
        "post_attention_layernorm.weight": rng.normal(size=m),
    }
    A, B, C, S = map(torch.from_numpy, w.values())
    for skip in (True, False):
        for sl, H in hessian(x, P, w, eps, skip):

            def fn(v):
                u = torch.from_numpy(x[sl.start]) + torch.from_numpy(P) @ v
                z = S * u / (u.square().mean() + eps).sqrt() if skip else u
                y = C @ (torch.nn.functional.silu(A @ z) * (B @ z))
                return y + u if skip else y

            T = torch.func.jacfwd(torch.func.jacfwd(fn))(
                torch.zeros(4, dtype=torch.float64)
            )
            i, j = np.triu_indices(4)
            assert_allclose(H[0], T.numpy()[:, i, j].T, atol=1.0e-10)


def check():
    rng = np.random.default_rng(0)
    for d in [3, 4, 8]:
        n = 4
        z = rng.normal(size=(n, d))
        z[0] = 0
        F = haar(rng, (n,), d)
        D = F * (z[:, None, :] @ F)
        G = rng.normal(size=(n, d * d, 5))
        K = G @ G.swapaxes(1, 2)
        left, right = random_controls(D, rng)
        for H in [left, right, match(D, K), match(D, K.mean(0))]:
            assert_allclose(H.sum(-1), z, atol=1.0e-10)
        for H in [left, match(D, K), match(D, K.mean(0))]:
            assert_allclose(H.swapaxes(1, 2) @ H, D.swapaxes(1, 2) @ D, atol=1.0e-10)
        for k in [K, K.mean(0)]:
            assert (energy(E(match(D, k)), k) <= energy(E(D), k) + 1.0e-9).all()
        assert_allclose(E(right), E(D), atol=1.0e-10)
        assert_allclose(
            (E(D) ** 2).sum((1, 2)),
            (z * z).sum(1) ** 2 - ((D * D).sum(1) ** 2).sum(1),
            atol=1.0e-10,
        )
        equal = np.eye(d)[None] * np.ones((4, 1, 1))
        assert_allclose(E(random_controls(equal, rng)[0]), E(equal), atol=1.0e-10)
        # Compare exact conditional expectation with fresh Haar draws.
        _, B = basis(z)
        mean = haar_mean(D, K)
        total = []
        for _ in range(48):
            O = haar(rng, (n, 256), d - 1)
            R = (
                np.eye(d)
                + B[:, None] @ (O - np.eye(d - 1)) @ B.transpose(0, 2, 1)[:, None]
            )
            total.append(energy(E(R @ D[:, None]), K[:, None]))
        empirical = np.hstack(total)
        assert (
            np.abs(mean - empirical.mean(1))
            <= 5 * empirical.std(1) / np.sqrt(empirical.shape[1]) + 1.0e-10
        ).all()
        print(d, "dimensions, exact Haar mean within five standard errors")
    jets_check()
    print(
        "RMSNorm, skip path and fixed-skip Hessians verified against float64 torch.func."
    )


if __name__ == "__main__":
    check()
