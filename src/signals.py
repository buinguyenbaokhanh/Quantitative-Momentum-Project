"""Form targets on decision dates only. A missing row means keep holding."""

import numpy as np
import pandas as pd


def momentum_signal(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """Trailing return from t-lookback to t-skip, in trading sessions."""
    if not 0 <= skip < lookback:
        raise ValueError("Require 0 <= skip < lookback")
    return prices.shift(skip) / prices.shift(lookback) - 1


def mean_reversion_signal(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Negative rolling price z-score, retained for alternative experiments."""
    rolling = prices.rolling(window)
    return (rolling.mean() - prices) / rolling.std().replace(0, np.nan)


def rank_to_weights(signal_row, n_long=5, n_short=5, volatility=None):
    """Rank high to low, breaking ties by ticker. Normalize each leg separately."""
    if min(n_long, n_short) < 1 or not signal_row.index.is_unique:
        raise ValueError("Require positive leg sizes and unique tickers")
    valid = signal_row[np.isfinite(signal_row)].sort_index()
    if len(valid) < n_long + n_short:
        raise ValueError("Too few valid assets for two disjoint legs")
    ranked = valid.sort_values(ascending=False, kind="stable").index
    weights = pd.Series(0.0, index=signal_row.index)
    for leg, sign in ((ranked[:n_long], 1), (ranked[-n_short:], -1)):
        size = pd.Series(1.0, index=leg)
        if volatility is not None:
            vol = volatility.reindex(leg)
            if not np.isfinite(vol).all() or (vol <= 0).any():
                raise ValueError("Selected assets need finite, positive volatility")
            size = 1 / vol
        weights.loc[leg] = sign * size / size.sum()
    return weights


def build_weight_matrix(signal, n_long=5, n_short=5, volatility=None):
    """One explicit trade instruction per supplied row, no forward filling."""
    return pd.DataFrame([
        rank_to_weights(row, n_long, n_short, None if volatility is None else volatility.loc[d])
        for d, row in signal.iterrows()
    ], index=signal.index, columns=signal.columns)


def month_starts(index):
    """First observed session of each month on the full price calendar."""
    return index[~index.to_period("M").duplicated()]


def resample_weights_monthly(signal, n_long=5, n_short=5):
    """Return sparse monthly decisions after the initial signal warm-up."""
    monthly = signal.loc[month_starts(signal.index)].dropna(how="all")
    return build_weight_matrix(monthly, n_long, n_short)
