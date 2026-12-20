"""Fast regression tests on the public raw files. Run with python -m unittest conflict.test_audit."""

import unittest

import numpy as np
from scipy.stats import spearmanr

from .cross import rho
from .report import MODELS, OUT, N, capture, collate, read


class TestInterference(unittest.TestCase):
    def test_vocabulary(self):
        rows = read(OUT.parent.parent / "conflict" / "topics.csv")
        for part, n in [("dev", 10), ("test", 24)]:
            group = [x for x in rows if x["split"] == part]
            self.assertEqual(len({x["concept"] for x in group}), n)
            self.assertEqual(len(group), 2 * n)
        self.assertEqual(len({x["category"] for x in rows}), 68)
        used = {
            w
            for row in rows
            for tag in ("extract", "calibrate", "category")
            for w in row[tag].lower().split()
        }
        novel = [w for row in rows for w in row["evaluate"].lower().split()]
        self.assertEqual(len(set(novel)), 272)
        self.assertFalse(used.intersection(novel))

        fresh = read(OUT.parent.parent / "conflict" / "fresh.csv")
        words = {w for r in fresh for w in r["words"].lower().split()}
        self.assertEqual(len(words), 96)
        self.assertFalse(words.intersection(used | set(novel)))

    def test_secondary(self):
        for name in MODELS:
            _, _, _, fore, _ = collate(f"{name}-test-transfer")
            _, _, _, new, _ = collate(f"{name}-test-fresh")
            extra = read(OUT / (name + "-cross.csv"))
            for k, tag in [("AA", "A"), ("BB", "B")]:
                np.testing.assert_allclose(
                    [float(r[k]) for r in extra], new[tag], atol=1e-4
                )
            np.testing.assert_allclose(fore["solo_drop"], new["A"], atol=1e-4)
            np.testing.assert_allclose(
                (new["A"] + new["B"]) / 2, new["pool"], atol=1e-7
            )
            np.testing.assert_allclose(
                (new["mix1"] + new["mix2"]) / 2, new["pool"], atol=1e-7
            )

    def test_bootstrap_ties(self):
        risk = np.array([1, 2, 3, 2, 4, 4, 1.0, 1])
        harm = np.array([3, 0, 1, 1, 1, 3, 2, 0])
        W = np.array([[1] * 8, [0, 1, 1, 1, 2, 1, 0, 2]])
        for w, z in zip(W, rho(risk, harm, W)):
            self.assertAlmostEqual(
                z, spearmanr(np.repeat(risk, w), np.repeat(harm, w)).statistic
            )
        self.assertAlmostEqual(capture(risk, harm, W)[0], 4 / 11)
        self.assertAlmostEqual(capture(risk, harm, W)[1], (5 * 2 / 3) / 7)
        np.testing.assert_allclose(capture(risk * 0, harm, W), 0.25)

    def test_recompute(self):
        forecast = read(OUT / "prediction.csv")
        repair = read(OUT / "prevention.csv")
        for name in MODELS:
            for panel in ["transfer", "repeat"]:
                prefix = f"{name}-test-{panel}"
                i, _j, rev, R, M = collate(prefix)
                self.assertEqual(len(i), 552)

                def get(table, name=name, panel=panel):
                    return {
                        r["method"]: r
                        for r in table
                        if r["model"] == name and r["panel"] == panel
                    }

                primary = get(forecast)["solo_drop"]
                hit = M["single"] > 0
                broken = hit & (M["sum"] <= 0)
                top = np.argsort(-R["solo_drop"])[:138]
                self.assertAlmostEqual(
                    broken[top].sum() / broken.sum(), float(primary["capture"])
                )
                self.assertEqual(int(primary["losses"]), broken.sum())
                for tag, row in get(repair).items():
                    right = M[tag] > 0
                    joint = (right[:, :, None] & right[rev, None, :]).mean()
                    self.assertAlmostEqual(float(row["both"]), joint)
                    self.assertEqual(
                        int(row["additional_losses"]), int((hit & ~right).sum())
                    )
                    self.assertEqual(
                        int(row["rescued"]) - int(row["introduced"]),
                        int(broken.sum() - (hit & ~right).sum()),
                    )
                text = read(OUT / (prefix + "-text.csv"))
                self.assertEqual(len(text), 13 * N * (N - 1))
                self.assertTrue(all(float(r["kl"]) >= -2e-5 for r in text))
                ids = {(int(r["i"]), int(r["j"]), int(r["article"])) for r in text}
                self.assertEqual(len(ids), N * (N - 1))
                self.assertEqual(len({e[2] for e in ids}), N)


if __name__ == "__main__":
    unittest.main()
