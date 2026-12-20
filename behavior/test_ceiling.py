"""Cross-check against all score vectors for small panels, including ties."""

import itertools
import unittest

import numpy as np

from .ceiling import best_ranking, normalized_ranks


class TestCeiling(unittest.TestCase):
    def test_all_weak_orders(self):
        rng = np.random.default_rng(615)
        for n in range(2, 7):
            # Every weak order can be represented by n integer scores.
            opts = np.array(list(itertools.product(range(n), repeat=n)))
            opts = opts[np.ptp(opts, axis=1) > 0]
            all_ranks = normalized_ranks(opts)
            for _ in range(6):
                a = rng.integers(0, n, size=(5, n))
                a[:, 0], a[:, 1] = 0, 1
                for row in a:
                    rng.shuffle(row)
                answer = best_ranking(a)
                exact = np.max(all_ranks @ normalized_ranks(a).mean(0))
                self.assertAlmostEqual(answer["ties_allowed"], exact, places=12)

    def test_can_beat_strict(self):
        answer = best_ranking([[1, 2, 3, 4], [2, 1, 3, 4]])
        self.assertGreater(answer["ties_allowed"], answer["strict"])

    def test_reversal(self):
        self.assertAlmostEqual(best_ranking([[4, 2, 1], [1, 2, 4]])["ties_allowed"], 0)
        self.assertAlmostEqual(best_ranking([[1, 2, 2], [2, 3, 3]])["ties_allowed"], 1)
        with self.assertRaises(ValueError):
            best_ranking([[1, 1], [1, 2]])


if __name__ == "__main__":
    unittest.main()
