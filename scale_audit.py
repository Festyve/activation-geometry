"""Check the scalar tables and geometric claims without model files or remote data."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from geometry import symmetric
from isometry import E, energy, haar_mean, match
from recovery import ADDED, SOURCES, eigenvalue
from scale_analysis import MODELS

BASE = Path("results")


def table(root):
    with (BASE / (root + ".csv")).open() as fp:
        return list(csv.DictReader(fp))


def check(name, suite):
    stem = name + "-" + suite
    sem = suite == "semantic"
    n = 288 if sem else 192
    rows = table(stem)
    methods = list(dict.fromkeys(q["method"] for q in rows))
    blocks = sorted({int(r["block"]) for r in rows})
    assert len(blocks) == 4 and len(methods) == 14 and len(rows) == n * 4 * 14
    corrections = table(stem + "-recovery")
    assert len(corrections) == 4 * n * 4
    assert len(table(stem + "-projection")) == 6 * n * 4
    archive = np.load(BASE / (stem + "-splits.npz"), allow_pickle=False)
    for depth in blocks:

        def val(k):
            return archive[f"b{depth}_" + k]

        K, z, U, X, tail = [val(k) for k in ("K", "pos", "frames", "edits", "end")]
        assert (
            X.shape == (120, n, 4)
            and K.shape == (n + 96, 16, 16)
            and tail.shape == (96, 16, 16)
        )
        assert_allclose(tail.trace(axis1=1, axis2=2), 1, atol=1.0e-8)
        assert_allclose(z[96:][::2], -z[96:][1::2], atol=1.0e-9)
        assert_allclose(X[0], 0)
        assert_allclose(X[1], z[96:])
        assert_allclose(np.linalg.norm(X[2], axis=1), np.linalg.norm(X[1], axis=1))
        flat = [r for r in rows if int(r["block"]) == depth]
        assert all(
            int(r["id"]) == i % n and r["method"] == methods[i // n]
            for i, r in enumerate(flat)
        )

        def col(k):
            A = np.array([float(r[k]) for r in flat]).reshape(len(methods), n)
            assert np.isfinite(A).all()
            return A

        for key in [
            "kl",
            "clean_kl",
            "local_err",
            "tail_err",
            "local_joint",
            "tail_joint",
            "share",
        ]:
            assert (col(key) >= 0).all()
        assert col("share").max() <= 1 + 1.0e-7
        for site in ["tail", "local"]:
            assert col(site + "_noise").mean() < 1.0e-5 * col(site + "_joint").mean()
        if sem:
            for field in ["clean_margin", "joint_margin", "null_margin"]:
                assert np.ptp(col(field), axis=0).max() == 0.0
        split = {
            k: X[i * 4 + 3 : i * 4 + 7].transpose(1, 2, 0)
            for i, k in enumerate(methods)
        }
        for field, gram in [
            ("training", K[:96].mean(0)),
            ("downstream", tail.mean(0)),
            ("specific", K[96:]),
        ]:
            scores = col(field)
            for i, D in enumerate(split.values()):
                assert_allclose(D.sum(2), X[1], atol=1.0e-9)
                assert_allclose(
                    energy(E(D), gram), scores[i], atol=1.0e-13, rtol=1.0e-8
                )
        for k, F in zip(
            ["pca", "raw", "motion", "paired", "factor", "tail_raw", "tail_factor"],
            U,
            strict=True,
        ):
            assert_allclose(F.T @ F, np.eye(4), atol=1.0e-9)
            assert_allclose(split[k], F * (X[1] @ F)[:, None, :], atol=1.0e-10)
        for k in ["matched", "random", "context", "tail_matched", "tail_own"]:
            ref = "tail_raw" if k == "tail_own" else "raw"

            def inner(D):
                return D.swapaxes(1, 2) @ D

            assert_allclose(inner(split[ref]), inner(split[k]), atol=1.0e-7)
        for k, g, ref in [
            ("matched", K[:96].mean(0), "raw"),
            ("context", K[96:], "raw"),
            ("tail_matched", tail.mean(0), "raw"),
            ("tail_own", tail.mean(0), "tail_raw"),
        ]:
            assert (
                energy(E(split[k]), g)
                <= energy(E(split[ref]), g) * (1 + 1.0e-7) + 1.0e-12
            ).all()
        # The primary conditional optimizer uses the training Gram and projected edit only.
        replay = match(split["raw"], K[:96].mean(0))
        assert_allclose(
            energy(E(replay), K[:96].mean(0)),
            col("training")[methods.index("matched")],
            rtol=1.0e-6,
            atol=1.0e-11,
        )
        assert_allclose(E(split["raw"]), E(split["right"]), atol=1.0e-7)
        assert_allclose(
            haar_mean(split["raw"], K[96:]),
            col("haar_specific")[0],
            rtol=1.0e-8,
            atol=1.0e-13,
        )
        extra = X[59:104]
        assert_allclose((extra[0] * X[1]).sum(1), 0, atol=1.0e-7)
        assert_allclose(
            extra[1:13] + extra[13:25],
            np.broadcast_to(extra[0], (12, n, 4)),
            atol=1.0e-10,
        )
        assert_allclose((extra[1:13] * extra[13:25]).sum(-1), 0, atol=1.0e-7)
        S = symmetric(4)[:, 1:]
        D = np.stack([extra[1:13], extra[13:25]], -1).transpose(1, 0, 2, 3)
        M = E(D).reshape(n, 12, 16) @ S / (extra[0] ** 2).sum(1)[:, None, None]
        lam = np.linalg.eigvalsh(M.transpose(0, 2, 1) @ M / 12)
        assert_allclose(lam[:, 0], eigenvalue(4), atol=1.0e-9)
        assert_allclose(lam[:, -1], 10 * eigenvalue(4), atol=1.0e-9)
        arcs = X[104:112]
        assert_allclose(((X[1] - arcs) * arcs).sum(2), 0, atol=1.0e-7)
        assert_allclose((arcs[4:] ** 2).sum((0, 2)), (X[1] ** 2).sum(1), atol=1.0e-8)
        rows2 = [q for q in corrections if int(q["block"]) == depth]
        for field in ["local", "tail"]:
            ref = col(field + "_err")
            for i, (a, k) in enumerate(zip(ADDED, SOURCES)):
                subs = [r for r in rows2 if r["method"] == a]

                def gather(s):
                    return np.array([float(r[field + "_" + s]) for r in subs])

                orig = ref[methods.index(k)]
                aligned = gather("alignment")
                assert_allclose(
                    (gather("err") - orig - gather("correction") + 2 * aligned)
                    / (orig + gather("correction") + 1.0e-28),
                    0,
                    atol=1.0e-7,
                )
    print(
        name,
        suite,
        4 * n * 24,
        "predictions and four sets of projected edits verified",
        flush=True,
    )


if __name__ == "__main__":
    for name in sys.argv[1:] or MODELS:
        v = json.loads((BASE / (name + "-scale-validation.json")).read_text())
        assert v["examples"] == 16 and v["top_agree"] >= 15
        assert max(q for k, q in v.items() if "relative" in k) < 1.0e-3
        for suite in ["semantic", "natural"]:
            check(name, suite)
