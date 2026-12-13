import unittest

import numpy as np
import pandas as pd

from src.signals import momentum_signal, rank_to_weights, resample_weights_monthly


class SignalTests(unittest.TestCase):
    def test_trailing_information_only(self):
        prices = pd.DataFrame({"A": [2, 4, 8, 10, 99, 0.1]})
        actual = momentum_signal(prices, 4, 1)
        self.assertTrue(actual.iloc[:4].isna().all().all())
        self.assertEqual(actual.A.iloc[4], 10/2 - 1)
        with self.assertRaises(ValueError):
            momentum_signal(prices, 2, 2)

    def test_ties_and_disjoint_legs(self):
        scores = pd.Series({"C": 1, "D": np.nan, "B": 4, "A": 4})
        target = rank_to_weights(scores, 1, 2)
        self.assertEqual(target.to_dict(), {"A": 1, "B": -0.5, "C": -0.5, "D": 0})
        with self.assertRaises(ValueError):
            rank_to_weights(scores, 2, 2)

    def test_inverse_volatility(self):
        scores = pd.Series([5, 6, 3, 1], index=list("ABCD"))
        vol = pd.Series([2, 1, 2, 3], index=scores.index)
        weights = rank_to_weights(scores, 2, 2, vol)
        np.testing.assert_allclose(weights, [1/3, 2/3, -0.6, -0.4])
        self.assertAlmostEqual(weights.sum(), 0)
        self.assertAlmostEqual(weights.abs().sum(), 2)

    def test_monthly_decisions_are_sparse(self):
        dates = pd.bdate_range("2021-01-29", "2021-03-02")
        scores = pd.DataFrame({"A": 1, "B": 2}, index=dates, dtype=float)
        scores.iloc[0] = np.nan
        decisions = resample_weights_monthly(scores, 1, 1)
        self.assertEqual(list(decisions.index), [pd.Timestamp("2021-02-01"), pd.Timestamp("2021-03-01")])
