import unittest

import numpy as np
import pandas as pd

from src.analysis import (
    cross_sectional_dispersion,
    dispersion_sharpe_correlation,
    forward_diagnostics,
    rolling_sharpe,
    summarize_diagnostics,
)
from src.backtest import run_backtest


class RollingTests(unittest.TestCase):
    def test_constant_returns_and_alignment(self):
        flat = pd.Series([0.1] * 5)
        self.assertTrue(rolling_sharpe(flat, window=3).isna().all())
        self.assertEqual(cross_sectional_dispersion(pd.concat([flat, flat], axis=1), 2).iloc[-1], 0)
        aligned = dispersion_sharpe_correlation(flat, pd.Series([np.inf, 2, 3], index=[2, 3, 4]))
        self.assertTrue(np.isnan(aligned["correlation"]))
        self.assertEqual(aligned["n_observations"], 2)
        self.assertEqual(aligned["aligned_data"].index.tolist(), [3, 4])

    def test_trailing_sample_sharpe(self):
        sharpe = rolling_sharpe(pd.Series([0, 0.1, 0.2]), window=3, periods_per_year=4)
        self.assertTrue(sharpe.iloc[:2].isna().all())
        self.assertAlmostEqual(sharpe.iloc[-1], 2.0)


class ForwardTests(unittest.TestCase):
    def setUp(self):
        dates = pd.to_datetime([
            "2019-12-31", "2020-01-02", "2020-01-03", "2020-02-03",
            "2020-02-04", "2020-03-02", "2020-03-03", "2020-03-04",
        ])
        self.prices = pd.DataFrame({
            "A": [100, 90, 100, 105, 110, 105, 99, 99],
            "B": [100] * 8,
            "C": [100, 110, 100, 95, 90, 95, 99, 99],
        }, index=dates)
        self.scores = pd.DataFrame({"C": 1, "A": 3, "B": 2}, index=dates[[1, 3, 5]])
        self.fills = dates[[2, 4, 6]]
        targets = pd.DataFrame({"A": 1, "B": 0, "C": -1}, index=self.scores.index)
        self.daily = run_backtest(self.prices, targets, cost_bps=10).loc[self.fills[0]:]

    def test_fill_to_fill_attribution_and_decision_time_dispersion(self):
        frame = forward_diagnostics(self.prices, self.scores, self.fills, self.daily, window=1)
        self.assertEqual(frame.index.tolist(), self.scores.index[:-1].tolist())
        self.assertEqual(frame.next_fill_date.tolist(), self.fills[1:].tolist())
        np.testing.assert_allclose(frame.rank_ic, [1, -1])
        np.testing.assert_allclose(frame.dispersion, [0.1, 0.05])
        # Enter (+1, -1) for $0.002. At the second fill (+1.10, -0.90)
        # resets to (+1.198, -1.198) for $0.000396. Only the next month
        # bears this fee. No part of the final rebalance is included.
        np.testing.assert_allclose(frame.forward_net, [0.198, -0.2 - 0.000396 / 1.198])
        self.assertAlmostEqual((frame.forward_net + 1).prod(), 1.198 * 0.8 - 0.000396)

    def test_average_ranks_for_ties_and_nan_for_flat_scores(self):
        self.scores.loc[self.scores.index[0], "B"] = 3
        self.scores.iloc[1] = 1
        frame = forward_diagnostics(self.prices, self.scores, self.fills, self.daily)
        self.assertAlmostEqual(frame.rank_ic.iloc[0], np.sqrt(3) / 2)
        self.assertTrue(np.isnan(frame.rank_ic.iloc[1]))
        self.assertTrue(frame.dispersion.isna().all())
        self.assertTrue(np.isnan(summarize_diagnostics(frame)["dispersion_corr"]))

    def test_single_fill_has_no_complete_period(self):
        frame = forward_diagnostics(self.prices, self.scores.iloc[:1], self.fills[:1], self.daily)
        self.assertTrue(frame.empty)
        stats = summarize_diagnostics(frame)
        self.assertEqual(stats["n_periods"], 0)
        self.assertTrue(np.isnan(stats["mean_rank_ic"]))

    def test_invalid_fills(self):
        for fills in [self.fills[:-1], self.fills[::-1], self.scores.index]:
            with self.assertRaises(ValueError):
                forward_diagnostics(self.prices, self.scores, fills, self.daily)


class BootstrapTests(unittest.TestCase):
    @staticmethod
    def frame(ic):
        x = np.arange(len(ic))
        return pd.DataFrame({"rank_ic": ic, "dispersion": x, "forward_net": -x})

    def test_three_month_blocks_preserve_periodic_pattern(self):
        frame = self.frame(np.tile([-1.0, 1.0, 0], 4))
        # Every contiguous three-month block has mean zero.
        stats = summarize_diagnostics(frame)
        self.assertEqual(stats["ic_ci_low"], 0)
        self.assertEqual(stats["ic_ci_high"], 0)
        self.assertAlmostEqual(stats["dispersion_corr"], -1)
        self.assertTrue(np.isnan(summarize_diagnostics(frame.iloc[:-1])["ic_ci_low"]))
        frame.loc[2, "rank_ic"] = np.nan
        self.assertTrue(np.isnan(summarize_diagnostics(frame)["ic_ci_high"]))

    def test_reproducible_interval_with_incomplete_final_block(self):
        frame = self.frame(np.linspace(-1, 1, 13))
        stats = summarize_diagnostics(frame)
        self.assertEqual(stats, summarize_diagnostics(frame))
        self.assertLess(stats["ic_ci_low"], stats["mean_rank_ic"])
        self.assertGreater(stats["ic_ci_high"], stats["mean_rank_ic"])
