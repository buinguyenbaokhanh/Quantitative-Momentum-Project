"""Small, hand-calculated trading paths for the close-to-close engine."""

import unittest

import numpy as np
import pandas as pd

from src.backtest import compute_returns, performance_summary, run_backtest


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2020-01-03", periods=5)
        self.prices = pd.DataFrame(
            {"A": [50, 100, 200, 200, 200], "B": [100, 100, 100, 150, 150]},
            index=self.days,
        )
        self.order = pd.DataFrame({"A": [1.0], "B": [-1.0]}, index=self.days[:1])

    def test_fill_at_next_close_then_hold_units(self):
        result = run_backtest(self.prices, self.order, cost_bps=0)
        # A doubles before entry, then doubles again once held. B rises
        # 50% against the original $1 short, costing $0.50 on $2 NAV.
        np.testing.assert_allclose(result.gross_return, [0, 0, 1, -0.25, 0])
        np.testing.assert_allclose(result.equity_curve, [1, 1, 2, 1.5, 1.5])
        np.testing.assert_allclose(result.net_exposure, [0, 0, 0.5, 1/3, 1/3])
        np.testing.assert_allclose(result.turnover, [0, 2, 0, 0, 0])
        np.testing.assert_array_equal(result.rebalance, [False, True, False, False, False])

    def test_repeated_target_rebalances_drift_after_old_book_pnl(self):
        orders = self.order.reindex(self.days[[0, 2]], method="ffill")
        result = run_backtest(self.prices, orders, cost_bps=0)
        # Old book at the second fill is (+2, -1.5). Reset to (+1.5, -1.5)
        # by selling $0.50 against last night's $2 NAV.
        self.assertAlmostEqual(result.short_return.iloc[3], -0.25)
        self.assertAlmostEqual(result.turnover.iloc[3], 0.25)
        self.assertAlmostEqual(result.net_exposure.iloc[3], 0)
        self.assertAlmostEqual(result.gross_exposure.iloc[3], 2)

    def test_lag_counts_sessions_and_leaves_late_orders_unfilled(self):
        orders = self.order.reindex(self.days[[0, 3]], fill_value=0)
        result = run_backtest(self.prices, orders[["B", "A"]], execution_lag=2, cost_bps=0)
        np.testing.assert_allclose(result.gross_return, [0, 0, 0, -0.5, 0])
        np.testing.assert_allclose(result.turnover, [0, 0, 2, 0, 0])

    def test_entry_borrow_exit_and_daily_accounting(self):
        orders = self.order.reindex(self.days[[0, 2]], fill_value=0)
        result = run_backtest(self.prices, orders, cost_bps=10, borrow_bps=252)
        # Entry costs $0.002. Two days of borrow on $1 cost $0.0002.
        # Closing (+2, -1.5) costs another $0.0035.
        self.assertAlmostEqual(result.net_return.iloc[1], -0.002)
        self.assertAlmostEqual(result.borrow_cost.iloc[2], 0.0001 / 0.998)
        self.assertAlmostEqual(result.transaction_cost.iloc[3], 0.0035 / 1.9979)
        self.assertAlmostEqual(result.equity_curve.iloc[-1], 1.4943)
        self.assertEqual(result.gross_exposure.iloc[3], 0)
        self.assertEqual(result.borrow_cost.iloc[4], 0)
        np.testing.assert_allclose(result.long_return + result.short_return, result.gross_return)
        np.testing.assert_allclose(result.gross_return - result.cost, result.net_return)
        np.testing.assert_allclose((1 + result.net_return).cumprod(), result.equity_curve)

    def test_missing_prices_cannot_masquerade_as_flat_returns(self):
        prices = self.prices.astype(float)
        prices.iloc[1, 0] = np.nan
        self.assertTrue(compute_returns(prices).A.iloc[1:3].isna().all())
        with self.assertRaises(ValueError):
            run_backtest(prices, self.order)

    def test_invalid_inputs(self):
        for kwargs in ({"execution_lag": 0}, {"execution_lag": 1.5},
                       {"cost_bps": -1}, {"borrow_bps": np.inf}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_backtest(self.prices, self.order, **kwargs)
        for prices in (self.prices * 0, self.prices.iloc[::-1], self.prices.iloc[[0, 0]]):
            with self.assertRaises(ValueError):
                run_backtest(prices, self.order)
        for weights in (self.order[["A"]], self.order * np.nan,
                        self.order.shift(periods=-1, freq="D"), self.order.iloc[[0, 0]]):
            with self.assertRaises(ValueError):
                run_backtest(self.prices, weights)

    def test_insolvency_stops_simulation(self):
        with self.assertRaisesRegex(ValueError, "pre-trade NAV"):
            run_backtest(self.prices, -self.order, cost_bps=0)
        with self.assertRaisesRegex(ValueError, "post-trade NAV"):
            run_backtest(self.prices, self.order, cost_bps=5000)


class SummaryTests(unittest.TestCase):
    def test_sliced_returns_rebase_and_include_first_loss(self):
        frame = pd.DataFrame({
            "equity_curve": [2, 1.6, 1.76],
            "net_return": [1, -0.2, 0.1],
            "gross_return": [1, -0.19, 0.12],
            "turnover": [2, 0.5, 0.25],
        })
        stats = performance_summary(frame.iloc[1:], periods_per_year=4)
        self.assertAlmostEqual(stats["total_return"], -0.12)
        self.assertAlmostEqual(stats["cagr"], 0.88**2 - 1)
        self.assertAlmostEqual(stats["max_drawdown"], -0.2)
        self.assertAlmostEqual(stats["annual_turnover"], 1.5)
        self.assertAlmostEqual(stats["total_cost_drag"], 0.81 * 1.12 - 0.88)

    def test_undefined_sharpe_and_empty_period(self):
        flat = pd.DataFrame({"net_return": [0] * 3, "gross_return": [0.1] * 3, "turnover": [0] * 3})
        stats = performance_summary(flat)
        self.assertTrue(np.isnan(stats["sharpe_ratio"]))
        self.assertTrue(np.isnan(stats["gross_sharpe_ratio"]))
        with self.assertRaises(ValueError):
            performance_summary(flat.iloc[:0])
