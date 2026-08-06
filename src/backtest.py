"""
backtest.py
A deliberately simple, from-scratch backtesting engine.

Design choices that matter for realism (call these out in your writeup):
  - Signal computed at close of day t is only tradeable at close of day t+1
    (execution_lag), since you can't react to a close price before it prints.
  - Transaction costs applied on every change in position (turnover-based).
  - Returns computed on rebalanced weights, not just buy-and-hold.
"""

import numpy as np
import pandas as pd


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily percentage returns."""
    return prices.pct_change()


def run_backtest(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    execution_lag: int = 1,
    cost_bps: float = 10,
) -> pd.DataFrame:
    """
    Simulates a portfolio given target weights.

    Parameters
    ----------
    prices : DataFrame
        Wide price matrix, index=date, columns=tickers.
    weights : DataFrame
        Target portfolio weights, same shape as prices. Weights on day t
        are assumed to be *decided* using info known at day t.
    execution_lag : int
        Number of days between signal/weight decision and actual execution.
        1 = trade at next day's close (realistic minimum).
    cost_bps : float
        Round-trip-ish transaction cost in basis points, applied to
        the traded notional (change in weight) each rebalance.

    Returns
    -------
    DataFrame with columns: gross_return, turnover, cost, net_return, equity_curve
    """
    returns = compute_returns(prices)

    # Lag weights so we only trade on info available at decision time
    lagged_weights = weights.shift(execution_lag)

    # Portfolio gross return = sum(weight_i * return_i) each day
    gross_return = (lagged_weights * returns).sum(axis=1)

    # Turnover = sum of absolute change in weights day over day
    turnover = lagged_weights.diff().abs().sum(axis=1)
    cost = turnover * (cost_bps / 10000)

    net_return = gross_return - cost

    equity_curve = (1 + net_return.fillna(0)).cumprod()

    result = pd.DataFrame({
        "gross_return": gross_return,
        "turnover": turnover,
        "cost": cost,
        "net_return": net_return,
        "equity_curve": equity_curve,
    })

    return result


def performance_summary(result: pd.DataFrame, periods_per_year: int = 252) -> dict:
    """
    Computes standard performance stats from a backtest result DataFrame.
    """
    net_returns = result["net_return"].dropna()
    gross_returns = result["gross_return"].dropna()

    total_return = result["equity_curve"].iloc[-1] - 1
    n_years = len(net_returns) / periods_per_year
    cagr = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else np.nan

    ann_vol = net_returns.std() * np.sqrt(periods_per_year)
    sharpe = (net_returns.mean() * periods_per_year) / ann_vol if ann_vol > 0 else np.nan

    # Gross (pre-cost) equivalents, to isolate signal quality from execution cost
    gross_equity = (1 + gross_returns.fillna(0)).cumprod()
    gross_total_return = gross_equity.iloc[-1] - 1
    gross_ann_vol = gross_returns.std() * np.sqrt(periods_per_year)
    gross_sharpe = (gross_returns.mean() * periods_per_year) / gross_ann_vol if gross_ann_vol > 0 else np.nan

    running_max = result["equity_curve"].cummax()
    drawdown = (result["equity_curve"] - running_max) / running_max
    max_drawdown = drawdown.min()

    win_rate = (net_returns > 0).mean()

    return {
        "total_return": total_return,
        "cagr": cagr,
        "annual_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
        "avg_daily_turnover": result["turnover"].mean(),
        "total_cost_drag": result["cost"].sum(),
        "gross_total_return": gross_total_return,
        "gross_sharpe_ratio": gross_sharpe,
    }
