"""Optional historical cross-check using shares and cash on the frozen EPFL panel."""

import os
import unittest

import numpy as np

from src.data_loader import load_prices_csv
from src.research import Config, TICKERS, run_study


@unittest.skipUnless(os.getenv("MOMENTUM_PRICES"), "Set MOMENTUM_PRICES to the EPFL price CSV")
class HistoricalReplication(unittest.TestCase):
    def test_monthly_share_ledger(self):
        config = Config()
        prices = load_prices_csv(os.environ["MOMENTUM_PRICES"], TICKERS, config.history_start, config.end)
        daily = run_study(prices, config).daily

        # Independently identify each month's second trading session.
        assets = prices.drop(columns="SPY").sort_index(axis=1)
        second = assets.groupby(assets.index.to_period("M")).cumcount() == 1
        fills = np.flatnonzero(second & (assets.index.year >= 2015))
        self.assertEqual(len(fills), 120)
        self.assertTrue(daily.index.equals(assets.index[fills[0]:]))

        p = assets.to_numpy()
        nav, turnover = np.ones(len(p)), np.zeros(len(p))
        cash, shares = 1.0, np.zeros(p.shape[1])
        for i, stop in zip(fills, [*fills[1:], len(p)]):
            # The decision was one session earlier. Sort from highest to lowest.
            ranking = np.argsort(-p[i - 22] / p[i - 253], kind="stable")
            value = cash + shares @ p[i]
            dollars = np.zeros_like(shares)
            dollars[ranking[:8]] = value / 8
            dollars[ranking[-8:]] = -value / 8
            traded = np.abs(dollars - shares * p[i]).sum()
            turnover[i] = traded / nav[i - 1]

            # The new long and short purchase amounts cancel. Mark unchanged
            # units directly at each close until the next rebalance.
            cash = value - 0.001 * traded
            shares = dollars / p[i]
            nav[i:stop] = cash + p[i:stop] @ shares

        np.testing.assert_allclose(daily.equity_curve, nav[fills[0]:], rtol=1e-10)
        np.testing.assert_allclose(daily.turnover, turnover[fills[0]:], rtol=1e-10)
