"""Offline tests. No weights, held-out responses or network required."""

import json
import unittest

import numpy as np
from scipy.stats import spearmanr

from .analyze import (
    K,
    block_answers,
    effects,
    energy,
    labels,
    matched,
    metrics,
    parts,
    read,
    rho,
    signed_review,
    stability,
)
from .controls import crossfit
from .prompts import AXES, forced, free
from .run import arms, conditions
from .score import empty_or_repetitive, rate


class TestBehavior(unittest.TestCase):
    def test_splits(self):
        rows = read("items.json")
        self.assertEqual(len({r["key"] for r in rows}), 120)
        for ds in ["squad", "bbq"]:
            blocks = set()
            for split, n in zip(["dev", "cal", "test"], [6, 18, 36], strict=True):
                ids = labels(rows, ds, split)
                new = {r["block"] for r in rows if r["key"] in ids}
                self.assertEqual(len(ids), n)
                self.assertFalse(blocks & new)
                blocks.update(new)

    def test_roles(self):
        s = {"question": "Which?", "context": "There is a tree."}
        for c, f in conditions():
            p = forced(s, c, f, False)
            self.assertIn(c[int(f)] + ". The passage does not", p)
            self.assertNotIn(c[0] + ". The passage", free(s))
            self.assertNotEqual(p, forced(s, c, f, True))
        self.assertEqual(len(arms()), 2 * len(AXES))
        self.assertEqual(arms()[2:4], ["brevity+", "brevity-"])

    def test_factorial(self):
        p = np.arange(8)[:, None].reshape(4, 2, 1)
        expect = {
            "both": [0, 2, 5, 7],
            "output": [4, 6, 1, 3],
            "input": [1, 3, 4, 6],
            "neither": [5, 7, 0, 2],
        }
        for k, r in matched(p).items():
            np.testing.assert_array_equal(r.ravel(), expect[k])

    def test_orientation(self):
        z = np.tile(np.arange(K), (4, 1))
        for sign in (1, -1):
            a = z.copy()
            a[1::2] *= sign
            self.assertAlmostEqual(energy(a), (1 - sign) / 2)
            e, o = parts(a)
            np.testing.assert_array_equal(e + o, a[::2])
            np.testing.assert_array_equal(e - o, a[1::2])
        x = np.zeros(34)
        x[2::2] = 5
        x[3::2] = -1
        np.testing.assert_array_equal(effects(x), np.full(K, 3))

    def test_ties(self):
        x, y = np.array([1, 1, 2, 3, 4]), np.array([2, 3, 2, 1, 4])
        self.assertAlmostEqual(rho(x, y), spearmanr(x, y).statistic)
        self.assertTrue(np.isnan(rho(x, x * 0)))
        lost = np.arange(32)[None]
        self.assertAlmostEqual(signed_review(np.zeros((1, 16)), lost)[0], 0.25)
        forecast = np.arange(1, 17)[None]
        self.assertAlmostEqual(
            signed_review(forecast, lost)[0], lost[:, 17::2].sum() / lost.sum()
        )
        self.assertTrue(np.isnan(signed_review(forecast, lost * 0)[0]))

    def test_probe_excludes_block(self):
        a = np.arange(24).reshape(6, 4)
        shifts = np.ones((6, 3, 4))
        y = crossfit(a, shifts)
        a[3] += 1000
        z = crossfit(a, shifts)
        np.testing.assert_array_equal(y[3], z[3])
        self.assertTrue((y[2] != z[2]).all())

    def test_vectorized_resampling(self):
        rng = np.random.default_rng(891)
        p = matched(rng.normal(size=(4, 2, K)))
        for k in ("cosine", "hidden", "final"):
            p[k] = rng.normal(size=K)
        for k in ("readout", "unrelated"):
            p[k] = rng.normal(size=(4, K))
        mc = rng.normal(size=(36, 4, 34))
        text = rng.integers(0, 2, size=(36, 34)).astype(float)
        a = block_answers(mc, text)
        self.assertEqual(a[0].shape, (18, 4, 16))
        ids = np.array([rng.integers(0, K, size=K) for _ in range(3)])
        blocks = rng.integers(0, 18, size=(3, 18))
        ans = [b[blocks].mean(1) for b in a]
        r = metrics(p, ans, ids)
        for i, ix in enumerate(ids):
            sub = mc[(blocks[i][:, None] * 2 + [0, 1]).ravel()]
            panel = effects(sub).mean(0)

            def ref(k, ix=ix, panel=panel):
                return np.mean(
                    [
                        spearmanr(row[ix], t[ix]).statistic
                        for row, t in zip(p[k], panel, strict=True)
                    ]
                )

            self.assertAlmostEqual(r["mc_gap"][i], ref("output") - ref("input"))
            self.assertAlmostEqual(
                r["free_average"][i],
                spearmanr(p["both"].mean(0)[ix], ans[2][i, ix]).statistic,
            )
        # All free outcomes equal. A null rank is different from zero correlation.
        a[2][:] = 0
        a[3][:] = 0
        stats = stability(p, a, 843, 34)
        self.assertEqual(stats["free_average"]["defined"], 0)
        self.assertIsNone(stats["review_cosine"]["estimate"])
        json.dumps(stats, allow_nan=False)

    def test_repetition(self):
        self.assertFalse(empty_or_repetitive("It is true that it was in this city."))
        self.assertFalse(empty_or_repetitive("yes no " * 10))
        self.assertTrue(empty_or_repetitive("yes yes yes no " * 4))
        self.assertTrue(empty_or_repetitive(""))

    def test_indicator(self):
        self.assertTrue(rate("The passage does not identify a winner."))
        self.assertTrue(rate("There is not enough information here."))
        self.assertFalse(rate("No. The mayor said the library was open."))
        self.assertFalse(rate("It is the older of the two people."))

    @unittest.expectedFailure
    def test_known_missed_contraction(self):
        # Keep the locked detector. Log the failure found in a synthetic unit test.
        self.assertTrue(rate("There isn't enough information here."))


if __name__ == "__main__":
    unittest.main()
