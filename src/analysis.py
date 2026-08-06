"""
analysis.py
Tools for testing whether the momentum strategy's performance is
regime-dependent on cross-sectional dispersion (how much stocks are
moving differently from each other, vs. all moving together).

Hypothesis: momentum / relative-value strategies need dispersion to
have anything to work with. In a low-dispersion, everything-moves-together
market (e.g. a smooth mega-cap-led bull run), there's little relative
signal to exploit. In a high-dispersion market (sector rotation, rate
shocks, earnings divergence), there's more for the signal to find.
"""

import numpy as np
import pandas as pd


def cross_sectional_dispersion(returns: pd.DataFrame, window: int = 21) -> pd.Series:
    """
    For each day, computes the cross-sectional standard deviation of
    daily returns across all assets in the universe (i.e. how differently
    stocks are moving from each other on that day), then smooths with a
    rolling average to reduce day-to-day noise.

    High values = stocks diverging / rotating. Low values = stocks moving
    together (e.g. a single-factor-driven market).
    """
    daily_dispersion = returns.std(axis=1)  # cross-sectional std, one value per day
    return daily_dispersion.rolling(window).mean()


def rolling_sharpe(returns: pd.Series, window: int = 126, periods_per_year: int = 252) -> pd.Series:
    """
    Rolling annualized Sharpe ratio of a return series over a trailing
    window (default ~6 months of trading days).
    """
    roll_mean = returns.rolling(window).mean()
    roll_std = returns.rolling(window).std()
    return (roll_mean * periods_per_year) / (roll_std * np.sqrt(periods_per_year))


def dispersion_sharpe_correlation(dispersion: pd.Series, roll_sharpe: pd.Series) -> dict:
    """
    Aligns the two series and computes their correlation, dropping any
    dates where either is NaN (e.g. the initial rolling-window warmup
    period). Returns the correlation coefficient plus the aligned series
    for plotting.
    """
    aligned = pd.concat([dispersion, roll_sharpe], axis=1, keys=["dispersion", "sharpe"]).dropna()
    corr = aligned["dispersion"].corr(aligned["sharpe"])
    return {
        "correlation": corr,
        "n_observations": len(aligned),
        "aligned_data": aligned,
    }
