"""Close-to-close portfolio accounting for sparse, dated trading decisions."""

import numpy as np
import pandas as pd


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple returns. Missing observations must never become flat returns."""
    return prices.pct_change(fill_method=None)


def _validate_panel(frame: pd.DataFrame, name: str) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"{name} needs a DatetimeIndex")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{name} dates must be unique and increasing")
    if not frame.columns.is_unique or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError(f"{name} needs unique columns and complete, finite values")


def run_backtest(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    execution_lag: int = 1,
    cost_bps: float = 10,
    borrow_bps: float = 0,
) -> pd.DataFrame:
    """Trade targets at the close, after marking the old book to market.

    Each weights row is a decision, even if identical to the last. Omit
    non-decision dates to let positions drift. A zero row closes the book.
    Lag is measured in price observations. Unfilled orders expire at sample
    end and there is no forced liquidation.

    Target notionals use NAV after borrow and before trading fees. Returns,
    turnover and costs use prior-close NAV. Exposures use closing NAV after
    trading fees. Cash and short proceeds earn zero. Borrow is annual bps on
    the previous close's short book, charged over 252 trading sessions.
    """
    if (
        isinstance(execution_lag, bool)
        or not isinstance(execution_lag, (int, np.integer))
        or execution_lag < 1
    ):
        raise ValueError("execution_lag must be a positive whole number of sessions")
    if not np.isfinite([cost_bps, borrow_bps]).all() or min(cost_bps, borrow_bps) < 0:
        raise ValueError("Cost and borrow rates must be finite and nonnegative")
    _validate_panel(prices, "Prices")
    _validate_panel(weights, "Weights")
    if prices.empty or (prices.to_numpy(dtype=float) <= 0).any():
        raise ValueError("Prices must be nonempty and strictly positive")
    if set(prices.columns) != set(weights.columns):
        raise ValueError("Each decision must specify a target for every asset")
    decision_rows = prices.index.get_indexer(weights.index)
    if (decision_rows < 0).any():
        raise ValueError("Every decision date must be a price date")

    targets = weights[prices.columns].to_numpy(dtype=float)
    orders = dict(zip(decision_rows + execution_lag, targets))
    returns = compute_returns(prices.astype(float)).to_numpy(copy=True)
    returns[0] = 0.0  # initial observation has no prior close
    positions = np.zeros(len(prices.columns))  # signed dollar notionals
    nav = 1.0
    rows = []
    for i, moves in enumerate(returns):
        # Only yesterday's holdings earn today's close-to-close return.
        short = positions < 0
        borrow = -positions[short].sum() * borrow_bps / (10_000 * 252)
        pnl = positions * moves
        long_pnl, short_pnl = pnl[~short].sum(), pnl[short].sum()
        positions += pnl
        pre_trade = nav + long_pnl + short_pnl - borrow
        if not np.isfinite(pre_trade) or pre_trade <= 0:
            raise ValueError(f"Invalid pre-trade NAV on {prices.index[i].date()}")

        traded = 0.0
        if i in orders:
            target = orders[i] * pre_trade
            traded = np.abs(target - positions).sum()
            positions = target
        fee = traded * cost_bps / 10_000
        close = pre_trade - fee
        if not np.isfinite(close) or close <= 0:
            raise ValueError(f"Invalid post-trade NAV on {prices.index[i].date()}")

        rows.append({
            "long_return": long_pnl / nav,
            "short_return": short_pnl / nav,
            "gross_return": (long_pnl + short_pnl) / nav,
            "turnover": traded / nav,
            "transaction_cost": fee / nav,
            "borrow_cost": borrow / nav,
            "cost": (fee + borrow) / nav,
            "net_return": (long_pnl + short_pnl - fee - borrow) / nav,
            "equity_curve": close,
            "gross_exposure": np.abs(positions).sum() / close,
            "net_exposure": positions.sum() / close,
            "rebalance": i in orders,
        })
        nav = close

    return pd.DataFrame(rows, index=prices.index)


def drawdown(returns: pd.Series) -> pd.Series:
    """Drawdown from the high-water mark, including initial capital of one."""
    equity = (1 + returns).cumprod()
    return equity / equity.cummax().clip(lower=1.0) - 1


def performance_summary(result: pd.DataFrame, periods_per_year: int = 252) -> dict:
    """Rebase each supplied slice to one. Sharpe assumes zero cash return.

    Gross compounds the actual book's returns before daily fees. Fees affect
    future sizing, so simulate again at zero rates for a frictionless book.
    Cost drag is the gap in compounded returns, in units of initial capital.
    """
    if result.empty or not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("A nonempty sample and positive annualization factor are required")
    fields = result[["net_return", "gross_return", "turnover"]]
    if not np.isfinite(fields.to_numpy(dtype=float)).all():
        raise ValueError("Summary requires finite returns and turnover")

    net, gross = fields["net_return"], fields["gross_return"]
    net_wealth = (1 + net).prod()
    gross_wealth = (1 + gross).prod()
    # A constant series can acquire tiny nonzero std through rounding.
    scale = np.sqrt(periods_per_year)
    annual_vol = 0.0 if len(net) > 1 and net.nunique() == 1 else net.std() * scale
    gross_vol = 0.0 if len(gross) > 1 and gross.nunique() == 1 else gross.std() * scale
    turnover = fields["turnover"].mean()
    return {
        "total_return": net_wealth - 1,
        "cagr": net_wealth ** (periods_per_year / len(net)) - 1,
        "annual_volatility": annual_vol,
        "sharpe_ratio": net.mean() * periods_per_year / annual_vol if annual_vol > 0 else np.nan,
        "max_drawdown": drawdown(net).min(),
        "win_rate": (net > 0).mean(),
        "avg_daily_turnover": turnover,
        "annual_turnover": turnover * periods_per_year,
        "total_cost_drag": gross_wealth - net_wealth,
        "gross_total_return": gross_wealth - 1,
        "gross_sharpe_ratio": gross.mean() * periods_per_year / gross_vol if gross_vol > 0 else np.nan,
    }
