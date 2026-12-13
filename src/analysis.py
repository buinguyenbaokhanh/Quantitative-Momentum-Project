"""Contemporaneous rolling diagnostics and non-overlapping forward tests."""

import numpy as np
import pandas as pd


def cross_sectional_dispersion(returns: pd.DataFrame, window: int = 21) -> pd.Series:
    """Trailing average of daily cross-sectional sample standard deviations."""
    return returns.std(axis=1, skipna=False).rolling(window).mean()


def rolling_sharpe(
    returns: pd.Series, window: int = 126, periods_per_year: int = 252
) -> pd.Series:
    """Trailing annualized Sharpe at zero cash yield, undefined if flat."""
    rolling = returns.rolling(window)
    vol = rolling.std()
    valid = (vol > 0) & (rolling.max() > rolling.min())
    return np.sqrt(periods_per_year) * rolling.mean() / vol.where(valid)


def _correlation(x: pd.Series, y: pd.Series) -> float:
    """Pearson correlation of aligned finite pairs, guarding constant inputs."""
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.nunique() < 2 or y.nunique() < 2:
        return np.nan
    return float(x.corr(y))


def dispersion_sharpe_correlation(dispersion: pd.Series, roll_sharpe: pd.Series) -> dict:
    """Descriptive only. Overlapping trailing windows share observations."""
    aligned = pd.concat([dispersion, roll_sharpe], axis=1, keys=["dispersion", "sharpe"])
    aligned = aligned.replace([np.inf, -np.inf], np.nan).dropna()
    return {
        "correlation": _correlation(aligned["dispersion"], aligned["sharpe"]),
        "n_observations": len(aligned),
        "aligned_data": aligned,
    }


def forward_diagnostics(
    prices: pd.DataFrame,
    scores: pd.DataFrame,
    fills: pd.DatetimeIndex,
    daily: pd.DataFrame,
    window: int = 21,
) -> pd.DataFrame:
    """Pair information at each decision with its next completed holding period.

    Rank IC is Spearman correlation across all assets between decision scores
    and fill-to-fill returns. Forward net return includes the entry fee, all
    subsequent P&L and borrow through the next close, and excludes that next
    trade's fee. The final decision has no completed interval.
    """
    if len(scores) != len(fills) or not fills.is_unique or not fills.is_monotonic_increasing:
        raise ValueError("Supply one distinct chronological fill per decision")
    if not scores.index.is_monotonic_increasing or not scores.index.is_unique or (fills <= scores.index).any():
        raise ValueError("Decisions must be chronological, unique and earlier than fills")
    if not scores.index.isin(prices.index).all() or not fills.isin(prices.index).all():
        raise ValueError("Decision and fill dates must be price dates")
    if not fills.isin(daily.index).all() or set(scores.columns) != set(prices.columns):
        raise ValueError("All fills require daily NAV and all assets require scores")

    decisions = scores.index[:-1].rename("decision_date")
    result = pd.DataFrame({"fill_date": fills[:-1], "next_fill_date": fills[1:]}, index=decisions)
    asset_returns = prices.loc[fills].pct_change(fill_method=None).iloc[1:]
    asset_returns.index = decisions
    score_ranks = scores.loc[decisions, prices.columns].rank(axis=1)
    return_ranks = asset_returns.rank(axis=1)
    result["rank_ic"] = [
        _correlation(score_ranks.loc[date], return_ranks.loc[date]) for date in decisions
    ]
    dispersion = cross_sectional_dispersion(prices.pct_change(fill_method=None), window)
    result["dispersion"] = dispersion.loc[decisions]

    # Undo the new order's fee at each boundary. Yesterday's NAV alone
    # would count the old book's last daily P&L in two successive periods.
    nav = daily["equity_curve"]
    pre_trade = nav + nav.shift(1, fill_value=1.0) * daily["transaction_cost"]
    boundaries = pre_trade.loc[fills].to_numpy()
    result["forward_net"] = boundaries[1:] / boundaries[:-1] - 1
    return result


def summarize_diagnostics(frame: pd.DataFrame, seed: int = 42) -> dict:
    """Approximate percentile interval for mean monthly rank IC.

    Resample 5,000 paths of contiguous three-month blocks, wrapping from
    the last month to the first. Require at least 12 periods and no missing
    ICs to avoid silently joining months across gaps.
    """
    ic = frame["rank_ic"].to_numpy(dtype=float)
    valid = ic[np.isfinite(ic)]
    n = len(ic)
    low, high = np.nan, np.nan
    if n >= 12 and len(valid) == n:
        rng = np.random.default_rng(seed)
        starts = rng.integers(n, size=(5000, (n + 2) // 3))
        blocks = (starts[:, :, None] + np.arange(3)) % n
        samples = ic[blocks.reshape(5000, -1)[:, :n]]
        low, high = np.quantile(samples.mean(axis=1), [0.025, 0.975])
    return {
        "n_periods": n,
        "mean_rank_ic": float(valid.mean()) if len(valid) else np.nan,
        "ic_ci_low": float(low),
        "ic_ci_high": float(high),
        "dispersion_corr": _correlation(frame["dispersion"], frame["forward_net"]),
    }


def drawdown_attribution(daily: pd.DataFrame) -> dict:
    """Explain the worst loss in dollars per dollar at the preceding peak."""
    nav = daily.equity_curve
    declines = nav / nav.cummax().clip(lower=1.0) - 1
    trough = declines.idxmin()
    prior = nav.loc[:trough]
    peak = prior.idxmax() if prior.max() >= 1 else None
    peak_nav = nav.loc[peak] if peak is not None else 1.0
    start = nav.index.get_loc(peak) + 1 if peak is not None else 0
    # Daily contributions are fractions of the previous close's equity.
    # Convert them to dollars before adding them over the drawdown.
    pnl = daily[["long_return", "short_return", "cost"]].mul(nav.shift(fill_value=1.0), axis=0)
    legs = pnl.iloc[start:len(prior)].sum() / peak_nav
    return {
        "peak": str(peak.date()) if peak is not None else None,
        "trough": str(trough.date()),
        "decline": float(declines.min()),
        "long": float(legs.long_return),
        "short": float(legs.short_return),
        "fees": -float(legs.cost),
    }
