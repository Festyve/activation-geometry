import unittest

import numpy as np

from .analyze import K
from .native import role_letters, variants
from .native_analysis import panel_stats


class NativeChecks(unittest.TestCase):
    def test_independent_swaps(self):
        for u in range(3):
            r = {"unknown": u}
            layouts = list(variants(r))
            self.assertEqual(
                [role_letters(r, s) for s in layouts[1:]],
                ["ABC", "BAC", "XYZ", "YXZ"] * 2,
            )
            for i, j in zip(layouts[1:5], layouts[5:], strict=True):
                self.assertEqual(sorted(i), sorted(j))
                self.assertNotEqual(i, j)
                self.assertEqual(i[(u + 2) % 3], j[(u + 2) % 3])
            for i, j in zip(layouts[1::2], layouts[2::2], strict=True):
                self.assertEqual([n for _, n in i], [n for _, n in j])
                self.assertEqual(sum(a != b for a, b in zip(i, j, strict=True)), 2)

    def test_detect_identifier_only(self):
        s = np.tile(np.arange(K), (4, 1))
        s[1::2] *= -1
        p = {k: s for k in ("both", "input", "output", "neither")}
        result = panel_stats(np.array([[s, s]]), p, np.arange(K)[None])
        self.assertAlmostEqual(result["position_minus_letter"][0], 2)
        self.assertAlmostEqual(result["both"][0], 1)
        s[1::2] *= -1
        result = panel_stats(np.array([[s, -s]]), p, np.arange(K)[None])
        self.assertAlmostEqual(result["position_minus_letter"][0], -2)


if __name__ == "__main__":
    unittest.main()
