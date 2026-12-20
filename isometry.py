"""Length-preserving rotations and local Hessian Grams for the scale experiment."""

import numpy as np
from scipy.special import expit

from engine import rms
from geometry import jacobi, symmetric
from weighted import fit


def hessian(x, P, w, eps, skip):
    """Second derivative in fixed orthonormal directions P. Includes RMSNorm if skip."""
    A, B, C = [w["mlp." + key + "_proj.weight"].T for key in ("gate", "up", "down")]
    n, m = x.shape
    d = P.shape[1]
    i, j = np.triu_indices(d)
    if skip:
        weight = w["post_attention_layernorm.weight"]
        sq = (x * x).mean(1) + eps
        h = (x @ P) / (m * sq[:, None])
        a0 = (P.T * weight) @ A
        b0 = (P.T * weight) @ B
        t = rms(x, weight, eps)
        c = 3 * h[:, i] * h[:, j] - (P.T @ P)[i, j] / (m * sq[:, None])
    else:
        a0 = P.T @ A
        b0 = P.T @ B
        t = x
    for k in range(0, n, 12):
        sl = slice(k, k + 12)
        g, u = t[sl] @ A, t[sl] @ B
        p = expit(g)
        f = g * p
        fp = p * (1 + g * (1 - p))
        fpp = p * (1 - p) * (2 + g * (1 - 2 * p))
        if skip:
            a = a0 / np.sqrt(sq[sl, None, None])
            b = b0 / np.sqrt(sq[sl, None, None])
            da = a - g[:, None] * h[sl, :, None]
            db = b - u[:, None] * h[sl, :, None]

            def second(z, v):
                return (
                    c[sl, :, None] * v[:, None]
                    - h[sl, i, None] * z[:, j]
                    - h[sl, j, None] * z[:, i]
                )

            extra = (fp * u)[:, None] * second(a, g) + f[:, None] * second(b, u)
        else:
            da = a0[None]
            db = b0[None]
            extra = 0
        q = (
            (fpp * u)[:, None] * da[:, i] * da[:, j]
            + fp[:, None] * (da[:, i] * db[:, j] + da[:, j] * db[:, i])
            + extra
        )
        out = (q.reshape(-1, len(C)) @ C).reshape(-1, len(i), m)
        yield sl, out


def metric(x, y, P, w, eps, skip):
    n, d = len(x), P.shape[1]
    i, j = np.triu_indices(d)
    out = np.empty((n, d * d, d * d))
    for sl, t in hessian(x, P, w, eps, skip):
        H = np.empty((len(t), d, d, x.shape[1]))
        H[:, i, j] = H[:, j, i] = t
        H = H.reshape(len(t), d * d, -1)
        out[sl] = (H @ H.swapaxes(1, 2)) / (y[sl].astype("d") ** 2).sum(1)[
            :, None, None
        ]
    return out


def haar(rng, shape, d):
    q, r = np.linalg.qr(rng.normal(size=(*shape, d, d)))
    return q * np.sign(r.diagonal(axis1=-1, axis2=-2))[..., None, :]


def basis(z):
    """Return e along z and B spanning e-perp. Zero edits use the first coordinate."""
    norm = np.linalg.norm(z, axis=1)
    e = z / np.where(norm > 0, norm, 1)[:, None]
    e[norm == 0, 0] = 1
    u = e.copy()
    u[:, 0] += np.where(e[:, 0] >= 0, 1.0, -1.0)
    B = (
        np.eye(z.shape[1])[None, :, 1:]
        - 2 * u[:, :, None] * u[:, None, 1:] / (u * u).sum(1)[:, None, None]
    )
    return e, B


def E(D):
    z = D.sum(-1)
    return z[..., None] * z[..., None, :] - D @ D.swapaxes(-1, -2)


def energy(M, K):
    v = M.reshape(*M.shape[:-2], -1, 1)
    return (v.swapaxes(-1, -2) @ K @ v)[..., 0, 0] / 4


def haar_mean(D, K):
    """Exact expected surrogate over the orthogonal stabilizer of the sum, d>=3."""
    n, d, _ = D.shape
    u = d - 1
    e, B = basis(D.sum(2))
    p = e[:, :, None] * e[:, None, :]
    q = np.eye(d) - p
    A = E(D)
    v = q @ A @ e[:, :, None]
    mean = (A * p).sum((1, 2))[:, None, None] * p + (A * q).sum((1, 2))[
        :, None, None
    ] * q / u
    T = q @ A @ q - ((q * A).sum((1, 2)) / u)[:, None, None] * q
    # Isotropic second moments on e-perp and on traceless symmetric matrices there.
    V = e[:, None, :, None] * B.transpose(0, 2, 1)[:, :, None, :]
    V = V + V.swapaxes(-1, -2)
    C = symmetric(u)[:, 1:].T.reshape(-1, u, u)
    F = B[:, None] @ C[None] @ B.transpose(0, 2, 1)[:, None]
    K = np.broadcast_to(K, (n, d * d, d * d))
    return (
        energy(mean, K)
        + (v * v).sum((1, 2)) / u * energy(V, K[:, None]).sum(1)
        + (T * T).sum((1, 2)) / len(C) * energy(F, K[:, None]).sum(1)
    )


def random_controls(D, rng):
    n, d, _ = D.shape
    e, B = basis(D.sum(2))
    R = e[:, :, None] * e[:, None, :] + B @ haar(rng, (n,), d - 1) @ B.swapaxes(1, 2)
    a, Z = basis(np.ones((1, d)))
    Q = a[:, :, None] * a[:, None, :] + Z @ haar(rng, (n,), d - 1) @ Z.swapaxes(1, 2)
    return R @ D, D @ Q


def match(D, K, seed=819, draws=96, steps=56):
    """Batched search on O(d-1), initialized with the identity and random rotations."""
    n, d, _ = D.shape
    e, B = basis(D.sum(2))
    H = e[:, :, None] * e[:, None, :]
    A = E(D)
    Bt = B.swapaxes(1, 2)
    norm = np.linalg.norm(A, axis=(1, 2))
    A = A / np.maximum(norm, 1.0e-50)[:, None, None]
    K = np.broadcast_to(K, (n, d * d, d * d))
    K = K / np.maximum(np.linalg.norm(K, axis=(1, 2)), 1.0e-50)[:, None, None]
    I = np.eye(d - 1)
    O = haar(np.random.default_rng(seed), (n, draws), d - 1)
    O[:, 0] = I
    R = H[:, None] + B[:, None] @ O @ Bt[:, None]
    f = energy(R @ A[:, None] @ R.swapaxes(2, 3), K[:, None])
    O = O[np.arange(n), f.argmin(1)]
    rate = np.full((n, 1, 1), 8.0)

    def eval_o(U):
        R = H + B @ U @ Bt
        M = R @ A @ R.swapaxes(1, 2)
        W = (K @ M.reshape(n, -1, 1)).reshape(n, d, d)
        W = (W + W.swapaxes(1, 2)) / 2
        return (M * W).sum((1, 2)), M, W

    v, M, W = eval_o(O)
    for _ in range(steps):
        # Left skew gradient in the moving part of the frame, with Cayley retraction.
        G = Bt @ (W @ M - M @ W) @ B
        t = rate * (G - G.swapaxes(1, 2)) / 2
        trial = np.linalg.solve(I + t, (I - t) @ O)
        f, X, Y = eval_o(trial)
        keep = f < v
        O[keep], v[keep], M[keep], W[keep] = trial[keep], f[keep], X[keep], Y[keep]
        rate = np.clip(rate * np.where(keep, 1.28, 0.48)[:, None, None], 1.0e-5, 200.0)
    out = (H + B @ O @ Bt) @ D
    revert = energy(E(out), K) > energy(E(D), K)
    out[revert] = D[revert]
    return out


def methods(trainK, trainZ, K, z, seed):
    """Columns of each returned D are edits. No held-out responses enter frozen fits."""
    mean = trainK.mean(0)
    v = (trainZ[:, :, None] * trainZ[:, None, :]).reshape(len(trainZ), -1)
    frames = dict(
        pca=np.eye(4), raw=jacobi(mean, 4, restarts=12), motion=jacobi(v.T @ v, 4)
    )
    learned = fit({"H": trainK}, trainZ, frames)
    frames.update(learned)
    parts = {k: U[None, :, :] * (z @ U)[:, None, :] for k, U in frames.items()}
    raw = parts["raw"]
    parts["matched"] = match(raw, mean)
    parts["random"], parts["right"] = random_controls(raw, np.random.default_rng(seed))
    parts["context"] = match(raw, K)
    axes = np.stack([jacobi(C, 4, restarts=2) for C in K])
    parts["single_raw"] = axes * (z[:, None, :] @ axes)
    for key, D in parts.items():
        np.testing.assert_allclose(D.sum(-1), z, atol=1.0e-9)
        if key in ["random", "matched", "context"]:
            np.testing.assert_allclose(
                D.swapaxes(1, 2) @ D, raw.swapaxes(1, 2) @ raw, atol=1.0e-8
            )
    np.testing.assert_allclose(E(raw), E(parts["right"]), atol=1.0e-8)
    return frames, parts
