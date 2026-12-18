import unittest
from math import log2

import numpy as np

from src.metrics import Eval


class RankingTests(unittest.TestCase):
    def test_linear_contact_gain_and_stable_tie(self):
        # item_id отсортированы. При равных скорах первым идёт открытие.
        metric = Eval(np.array([0, 0]), np.array([1, 3]))
        expected = (1 + 3 / log2(3)) / (3 + 1 / log2(3))
        self.assertAlmostEqual(metric.score([0.2, 0.2])[0], expected)

    def test_equal_query_weight_and_empty_search(self):
        groups = np.array([0, 1, 1, 2, 2])
        metric = Eval(groups, np.array([1, 0, 3, 0, 0]))
        values = metric.score([1, 2, 1, 2, 1])
        np.testing.assert_allclose(values, [1, 1 / log2(3)])

    def test_eleventh_item_is_excluded(self):
        metric = Eval(np.zeros(11), np.array([0] * 10 + [3]))
        self.assertEqual(metric.report(np.zeros(11)), 0.0)
        self.assertEqual(metric.report(np.arange(11)), 1.0)

    def test_nan_is_rejected(self):
        metric = Eval(np.array([0]), np.array([1]))
        with self.assertRaises(ValueError):
            metric.score([np.nan])


if __name__ == "__main__":
    unittest.main()
