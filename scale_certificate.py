"""Post-fit training bounds for 7B fixed frames. No held-out responses or weights."""

import argparse
import json
from itertools import permutations

import numpy as np

from geometry import symmetric
from scale_analysis import BASE, MODELS, write
from weighted_bound import basis, certificate, inspect, lift, matrices

NAMES = ["raw", "motion", "paired", "factor", "tail_raw", "tail_factor"]


def projector(U):
    V = (U[:, None, :] * U[None, :, :]).reshape(16, 4)
    return V @ V.T


def problem(method, K, A, z):
    # Independent formula for the original risk on any supplied basis.
    E = symmetric(4)[:, 1:]
    X = (z[:, :, None] * z[:, None, :]).reshape(len(z), 16)
    if method in ("raw", "motion", "tail_raw"):
        M = {
            "raw": K.mean(0),
            "motion": X.T @ X / len(z),
            "tail_raw": A.mean(0),
        }[method]

        def direct(U):
            return np.trace((np.eye(16) - projector(U)) @ M) / 2

        C = np.kron(E.T @ M @ E, np.eye(9)) / 2
    else:
        H = K if method != "tail_factor" else A
        ind = method != "paired"

        def direct(U):
            Y = X - X @ projector(U)
            g = H.mean(0) if ind else H
            return ((Y[:, None, :] @ g @ Y[:, :, None]) / 4).mean()

        C = matrices(H, z, ind)
    return C, direct


def score(A, B):
    T = (A.T @ B) ** 2
    return max(T[np.arange(4), p].mean() for p in permutations(range(4)))


def radius(C, U, x, slack):
    # Complete the square in the certificate restricted to differences of projectors.
    _, M, L = lift(C, U)
    B = M + np.tensordot(x, L, axes=(0, 0))
    J = B[:-1, :-1]
    h = B[:-1, -1]
    mu = np.linalg.eigvalsh(J)[0]
    if mu <= 1e-10:
        return np.sqrt(6.0)
    b = np.linalg.solve(J, h)
    return min(np.sqrt(6.0), np.linalg.norm(b) + np.sqrt((max(0, h @ b) + slack) / mu))


def limits(distance, err):
    """Triangle inequality then bound the best permutation by the fourth powers."""
    a, b = max(0, distance - err), min(np.sqrt(6.0), distance + err)
    # If the sum of row deficits is below 1/2, row maxima give a permutation.
    delta = b * b / 2
    low = 1 - delta / 4
    if delta < 0.5:
        low = 1 - (1 - np.sqrt(1 - 2 * delta)) / 8
    return low, 1 - a * a / 16


def check_one(C, U, direct, x, seed):
    E, _, H = basis(4)
    Y = H.reshape(25, -1)
    assert np.linalg.eigvalsh(C)[0] >= -1.0e-10 * np.linalg.norm(C)
    np.testing.assert_allclose(U.T @ U, np.eye(4), atol=1e-10)
    fit, M, L = lift(C, U)
    B = M + np.tensordot(x, L, axes=(0, 0))
    np.testing.assert_allclose(fit, direct(U), atol=0, rtol=1e-8)
    res = inspect(C, U, x)
    rng = np.random.default_rng(seed)
    for _ in range(8):
        V = np.linalg.qr(rng.normal(size=(4, 4)))[0]
        diff = E.T @ (projector(U) - projector(V)) @ E
        u = Y @ diff.ravel()
        np.testing.assert_allclose(u @ Y, diff.ravel(), atol=1e-10)
        t = np.r_[u, 1.0]
        np.testing.assert_allclose(
            t @ B @ t - x[-1], direct(V) / fit - 1, rtol=1e-9, atol=1e-8
        )
        a, b = limits(np.linalg.norm(diff), 0)
        assert a - 1e-10 <= score(U, V) <= b + 1e-10
    for key, s in [("radius", 0.0), ("radius_001", 0.001)]:
        res[key] = radius(C, U, x, s)
    return res


def run(name, solve):
    weights = BASE / (name + "-scale-witnesses.json")
    witnesses = {} if solve else json.loads(weights.read_text())
    fields = ["raw", "motion", "factor"]
    records, overlaps = [], []
    _, F, H = basis(4)
    np.testing.assert_allclose(
        H.reshape(25, -1) @ H.reshape(25, -1).T, np.eye(25), atol=1e-10
    )
    for suite in ["semantic", "natural"]:
        with np.load(
            BASE / (name + "-" + suite + "-splits.npz"), allow_pickle=False
        ) as data:
            for label in sorted(
                (k for k in data.files if k.endswith("_frames")),
                key=lambda x: int(x[1:-7]),
            ):
                prefix = label[:-6]
                block = int(prefix[1:-1])
                base = dict(model=name, suite=suite, block=block)
                U = dict(zip(NAMES, data[label][1:], strict=True))
                K, A, z = [data[prefix + k][:96] for k in ("K", "end", "pos")]
                values = {}
                for method in NAMES:
                    C, direct = problem(method, K, A, z)
                    tag = f"{suite}-{block}-{method}"
                    if solve:
                        x = certificate(C, U[method])
                        # Store the operator itself to avoid a QR sign convention.
                        witnesses[tag] = [
                            (x[:-1] @ F.reshape(len(F), -1)).tolist(),
                            float(x[-1]),
                        ]
                    op, shift = witnesses[tag]
                    x = np.r_[F.reshape(len(F), -1) @ op, shift]
                    res = check_one(C, U[method], direct, x, 938 + block)
                    values[method] = res
                    records.append(dict(**base, method=method, **res))
                for method, ref in [
                    ("factor", "motion"),
                    ("raw", "motion"),
                    ("factor", "raw"),
                    ("tail_factor", "factor"),
                ]:
                    R, T = U[method], U[ref]
                    dist = np.linalg.norm(projector(R) - projector(T))
                    row = dict(
                        **base,
                        method=method,
                        ref=ref,
                        observed=score(R, T),
                        distance=dist,
                    )
                    for suffix in ("", "_001"):
                        key = "radius" + suffix
                        err = values[method][key] + values[ref][key]
                        a, b = limits(dist, err)
                        assert a - 1e-10 <= row["observed"] <= b + 1e-10
                        row["lower" + suffix] = a
                        row["upper" + suffix] = b
                    overlaps.append(row)
                print(
                    name,
                    suite,
                    block,
                    "largest primary gap",
                    "%.3g" % max(values[k]["rel_gap"] for k in fields),
                    "factor-motion lower",
                    "%.5f" % overlaps[-4]["lower"],
                    flush=True,
                )
    assert len(witnesses) == len(records) == 48
    if solve:
        weights.write_text(json.dumps(witnesses, sort_keys=True, indent=1) + "\n")
    return records, overlaps


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--solve",
        action="store_true",
        help="Regenerate the dual witnesses with Clarabel",
    )
    ap.add_argument("names", nargs="*")
    args = ap.parse_args()
    rows = []
    pairs = []
    for m in args.names or MODELS:
        assert m in MODELS
        r, p = run(m, args.solve)
        rows += r
        pairs += p
    if not args.names:
        write("optima", rows)
        write("overlap", pairs)
