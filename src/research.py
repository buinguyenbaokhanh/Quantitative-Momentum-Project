"""The fixed-universe experiment and its predeclared sensitivity checks."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .analysis import (
    cross_sectional_dispersion, dispersion_sharpe_correlation,
    forward_diagnostics, rolling_sharpe, summarize_diagnostics,
)
from .backtest import compute_returns, performance_summary, run_backtest
from .signals import build_weight_matrix, momentum_signal, month_starts

UNIVERSE = (
    "AAPL MSFT AMZN GOOGL META NVDA JPM V UNH HD PG MA DIS ADBE CRM NFLX XOM KO PEP WMT "
    "CAT BA GE HON MMM UPS GS BAC WFC MS PFE MRK ABBV LLY LIN APD CVX NEE DUK TSM SAP TM"
).split()
BENCHMARK = "SPY"
TICKERS = UNIVERSE + [BENCHMARK]


@dataclass(frozen=True)
class Config:
    start: str = "2015-01-01"
    split: str = "2021-12-31"
    end: str = "2024-12-31"
    side: int = 8
    lag: int = 1
    cost_bps: float = 10
    borrow_bps: float = 0

    def __post_init__(self):
        dates = pd.to_datetime([self.start, self.split, self.end], format="%Y-%m-%d")
        if not dates[0] < dates[1] < dates[2]:
            raise ValueError("Require start < split < end")
        if not 1 <= self.side <= len(UNIVERSE) // 2 or self.lag < 1:
            raise ValueError("Choose 1–21 names per side and a positive execution lag")
        rates = [self.cost_bps, self.borrow_bps]
        if not np.isfinite(rates).all() or min(rates) < 0:
            raise ValueError("Costs must be finite and nonnegative")

    @property
    def history_start(self):
        return (pd.Timestamp(self.start) - pd.DateOffset(months=15)).date().isoformat()


@dataclass
class Study:
    config: Config
    daily: pd.DataFrame
    targets: pd.DataFrame
    scores: pd.DataFrame
    intervals: pd.DataFrame
    diagnostics: dict
    summary: pd.DataFrame
    annual: pd.DataFrame
    sensitivity: pd.DataFrame


def _summaries(daily, split):
    """Use one continuous simulation and disjoint, independently rebased slices."""
    rows = []
    for period, group in (("Full", daily), ("Design", daily.loc[:split]),
                          ("Holdout", daily[daily.index > pd.Timestamp(split)])):
        if len(group) < 2:
            raise ValueError("Choose a split with at least two sessions on either side of it")
        for label, series in (("Momentum", "net_return"), ("No costs", "frictionless"),
                              (BENCHMARK, "benchmark")):
            data = group
            if label != "Momentum":
                data = pd.DataFrame({"net_return": group[series], "gross_return": group[series],
                                     "turnover": 0.0 if label == BENCHMARK else group["free_turnover"]})
            rows.append(dict(period=period, portfolio=label, start=group.index[0],
                             end=group.index[-1], sessions=len(group), **performance_summary(data)))
    return pd.DataFrame(rows)


def run_study(prices: pd.DataFrame, config: Config) -> Study:
    """Prices include pre-sample history. Only the evaluation window generates orders."""
    prices = prices.loc[:config.end, TICKERS]
    assets = prices[UNIVERSE]
    calendar = assets.index
    firsts = month_starts(calendar)
    decisions = firsts[firsts >= pd.Timestamp(config.start)]
    fill_index = calendar.get_indexer(decisions) + config.lag
    decisions = decisions[fill_index < len(calendar)]
    fills = calendar[fill_index[fill_index < len(calendar)]]
    if len(fills) < 2 or calendar.get_loc(decisions[0]) < 252:
        raise ValueError("Need 252 prior sessions and at least two monthly executions")
    scores = momentum_signal(assets).loc[decisions]
    side = config.side
    targets = build_weight_matrix(scores, side, side)

    def simulate(orders, cost=config.cost_bps, borrow=config.borrow_bps):
        path = run_backtest(assets.loc[decisions[0]:], orders, config.lag, cost, borrow)
        return path.loc[fills[0]:].copy()

    daily = simulate(targets)
    free = simulate(targets, 0, 0)
    daily["frictionless"] = free.net_return
    daily["free_turnover"] = free.turnover
    # Buying SPY at the same close avoids a year of unmatched benchmark exposure.
    daily["benchmark"] = compute_returns(prices.loc[fills[0]:, BENCHMARK]).fillna(0)
    summary = _summaries(daily, config.split)
    annual = (1 + daily[["net_return", "frictionless", "benchmark"]]).groupby(daily.index.year).prod() - 1
    annual.index.name = "year"

    asset_returns = compute_returns(assets)
    daily["dispersion"] = cross_sectional_dispersion(asset_returns)
    daily["rolling_sharpe"] = rolling_sharpe(daily.net_return)
    aligned = dispersion_sharpe_correlation(daily.dispersion, daily.rolling_sharpe)
    intervals = forward_diagnostics(assets, scores, fills, daily)
    diagnostics = summarize_diagnostics(intervals)
    diagnostics["rolling_corr"] = aligned["correlation"]
    diagnostics["rolling_pairs"] = aligned["n_observations"]

    # Vary just one decision at a time. No scenario is selected on performance.
    vol = asset_returns.rolling(63).std().loc[decisions]
    daily_scores = momentum_signal(assets).loc[decisions[0]:]
    fast_scores = momentum_signal(assets, lookback=126).loc[decisions]
    cases = {
        "Monthly baseline": daily,
        "No trading or borrow costs": free,
        "Trading +15 bps": simulate(targets, cost=config.cost_bps + 15),
        "Borrow +100 bps per year": simulate(targets, borrow=config.borrow_bps + 100),
        "Daily rebalancing": simulate(build_weight_matrix(daily_scores, side, side)),
        "6–1 momentum": simulate(build_weight_matrix(fast_scores, side, side)),
        "Inverse volatility · 63 days": simulate(build_weight_matrix(scores, side, side, vol)),
    }
    checks = []
    for case, path in cases.items():
        stats = performance_summary(path)
        holdout = performance_summary(path[path.index > pd.Timestamp(config.split)])
        checks.append(dict(scenario=case, **stats, holdout_sharpe=holdout["sharpe_ratio"]))
    sensitivity = pd.DataFrame(checks)
    return Study(config, daily, targets, scores, intervals, diagnostics, summary, annual, sensitivity)
