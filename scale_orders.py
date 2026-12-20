"""Local scaling check by double-precision block evaluations and Taylor coefficients."""

import numpy as np
from scipy.special import expit


def first(x, W):
    # Project a few directions in float64, without converting a whole layer at once.
    return np.hstack(
        [x @ W[j : j + 1024].astype("d").T for j in range(0, len(W), 1024)]
    )


def times(a, b, k):
    return [sum(a[i] * b[j - i] for i in range(j + 1)) for j in range(k + 1)]


def series(g, u, h, k=4):
    """Ordinary coefficient arrays. For s=expit(g), s'=g' (s-s²)."""
    a = times(g, h, k)
    b = times(u, h, k)
    s = [expit(a[0])]
    ds = []
    for j in range(k):
        ds.append(s[j] - sum(s[i] * s[j - i] for i in range(j + 1)))
        s.append(sum(i * a[i] * ds[j + 1 - i] for i in range(1, j + 2)) / (j + 1))
    return times(times(a, s, k), b, k)


def norm_series(v, p, q):
    # (1+p*t+q*t*t)^(-1/2), ordinary powers.
    return [
        v,
        -v * p / 2,
        v * (-q / 2 + 3 * p**2 / 8),
        v * (3 * p * q / 4 - 5 * p**3 / 16),
        v * (3 * q**2 / 8 - 15 * p * p * q / 16 + 35 * p**4 / 128),
    ]


def reduce(x):
    # columns are raw, left rotation, right rotation and the two antipodes.
    s = x.sum(2)
    return np.stack(
        [
            s[:, 1] - s[:, 0],
            s[:, 2] - s[:, 0],
            ((s[:, 2] - s[:, 0]) + (s[:, 4] - s[:, 3])) * 0.5,
        ],
        axis=1,
    )


def check_local(x, P, w, eps, skip, parts, depth, suite):
    ix = (
        np.array([q * 48 + j for q in range(6) for j in (0, 1)])
        if skip
        else np.arange(12)
    )
    x = x[ix].astype("d")
    D, L, R = [parts[k][ix] for k in ("raw", "random", "right")]
    center = D.sum(2, keepdims=True) / 4
    points = np.stack([D, L, R, 2 * center - D, 2 * center - R], axis=1).swapaxes(
        -1, -2
    )
    weight = w["post_attention_layernorm.weight"] if skip else np.ones(x.shape[-1])
    Z = np.vstack([x, P.T]) * weight
    A, B, C = [w["mlp." + name + "_proj.weight"] for name in ("gate", "up", "down")]
    g, u = first(Z, A), first(Z, B)
    records = []
    for start in range(0, len(x), 3):
        sl = slice(start, start + 3)
        V = points[sl]

        def args(M):
            return [M[sl, None, None, :], V @ M[len(x) :], 0, 0, 0]

        a = args(g)
        b = args(u)
        if skip:
            t = x[sl]
            m = x.shape[1]
            n = (t * t).sum(1)[:, None, None, None] + m * eps
            v = np.sqrt(m / n)
            p = 2 * (V * (t @ P)[:, None, None, :]).sum(-1, keepdims=True) / n
            q = (V * V).sum(-1, keepdims=True) / n
        else:
            v, p, q = 1.0, 0.0, 0.0
        # The skip component disappears in every contrast by construction.
        coeff = series(a, b, norm_series(v, p, q))
        Y = np.stack([reduce(coeff[j])[:, j - 2] for j in (2, 3, 4)], axis=1)
        values = [Y]
        for i in range(7):
            t = 2.0**-i
            h = v / np.sqrt(1 + p * t + q * t * t)
            t0 = (a[0] + t * a[1]) * h
            values.append(reduce((t0 * expit(t0)) * ((b[0] + t * b[1]) * h)))
        residual = first(np.concatenate(values).reshape(-1, len(g[0])), C)
        residual = residual.reshape(8, len(V), 3, -1)
        for j, key in enumerate(["length", "columns", "even"]):
            for k, case in enumerate(ix[sl]):
                expected = residual[0, k, j]
                for i in range(7):
                    t = 2.0**-i
                    observed = residual[i + 1, k, j]
                    records.append(
                        dict(
                            suite=suite,
                            block=depth,
                            id=case,
                            kind=key,
                            power=j + 2,
                            step=t,
                            norm=np.linalg.norm(observed),
                            leading=np.linalg.norm(expected),
                            remainder=np.linalg.norm(
                                observed / t ** (j + 2) - expected
                            ),
                        )
                    )
    return records


def test():
    x = np.array([0.333, 0.41])
    z = np.array([0.25, -0.13])
    v = 1.1
    p = 0.13
    q = 0.02
    a = [x, z, 0, 0, 0]
    b = [z, x, 0, 0, 0]
    C = series(a, b, norm_series(v, p, q))
    for t in (0.005, -0.005):
        h = v / np.sqrt(1 + p * t + q * t * t)
        g = (x + t * z) * h
        np.testing.assert_allclose(
            sum(c * t**i for i, c in enumerate(C)),
            g * expit(g) * (z + t * x) * h,
            atol=1.0e-13,
            rtol=0.0,
        )
    print("Fourth-order local expansion checked.")


if __name__ == "__main__":
    test()
