"""
signals.py
Signal construction for momentum and mean-reversion strategies.

All functions are careful to only use information available up to
time t when computing the signal at time t (no lookahead).
"""

import numpy as np
import pandas as pd


def momentum_signal(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """
    Classic 12-1 month momentum: cumulative return over `lookback` days,
    excluding the most recent `skip` days (to avoid short-term reversal
    contamination -- this is standard in academic momentum literature).

    Returns a DataFrame of signal scores (higher = stronger momentum).
    """
    # Return from t-lookback to t-skip
    past_price = prices.shift(skip)
    lookback_price = prices.shift(lookback)
    signal = (past_price / lookback_price) - 1
    return signal


def mean_reversion_signal(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Z-score of price relative to its rolling mean.
    Negative z-score (price below mean) => expect reversion upward => buy signal.
    We flip sign so higher signal = more attractive to buy.
    """
    rolling_mean = prices.rolling(window).mean()
    rolling_std = prices.rolling(window).std()
    z = (prices - rolling_mean) / rolling_std
    return -z  # flip: low price relative to mean = higher signal


def rank_to_weights(signal_row: pd.Series, n_long: int = 5, n_short: int = 5) -> pd.Series:
    """
    Convert a single day's signal scores into long/short portfolio weights.
    Top n_long names get equal positive weight, bottom n_short get equal
    negative weight (dollar-neutral). Drops NaNs before ranking.
    """
    valid = signal_row.dropna()
    if len(valid) < (n_long + n_short):
        return pd.Series(0.0, index=signal_row.index)

    ranked = valid.sort_values(ascending=False)
    longs = ranked.index[:n_long]
    shorts = ranked.index[-n_short:]

    weights = pd.Series(0.0, index=signal_row.index)
    weights[longs] = 1.0 / n_long
    weights[shorts] = -1.0 / n_short
    return weights


def build_weight_matrix(signal: pd.DataFrame, n_long: int = 5, n_short: int = 5) -> pd.DataFrame:
    """
    Apply rank_to_weights to every row (day) of the signal matrix.
    Returns a DataFrame of portfolio weights, same shape as signal.
    """
    return signal.apply(lambda row: rank_to_weights(row, n_long, n_short), axis=1)


def resample_weights_monthly(signal: pd.DataFrame, n_long: int = 5, n_short: int = 5) -> pd.DataFrame:
    """
    Momentum is a slow-moving signal -- a stock's 12-month trailing return
    barely changes day to day. Rebalancing daily mostly just pays
    transaction costs to trade noise around a signal that hasn't moved.

    This computes target weights only on the first trading day of each
    calendar month (using that day's signal values), then holds those
    weights constant until the next month's rebalance date. This is the
    standard approach in academic momentum literature and dramatically
    cuts turnover vs. daily rebalancing.

    Returns a DataFrame of weights, same shape/index as `signal`, but
    with values only changing once per month.
    """
    # Identify the first trading day of each month present in the index
    month_starts = signal.groupby(signal.index.to_period("M")).apply(lambda x: x.index.min())

    # Start all-NaN so ffill only propagates from actual rebalance rows
    # (using 0.0 as a placeholder would be ambiguous with legitimate
    # zero-weight / not-held positions computed at a rebalance date)
    weights = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)

    for rebalance_date in month_starts:
        weights.loc[rebalance_date] = rank_to_weights(signal.loc[rebalance_date], n_long, n_short)

    weights = weights.ffill().fillna(0.0)

    return weights
