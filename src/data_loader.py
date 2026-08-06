"""
data_loader.py
Fetches daily OHLCV data for a universe of tickers.

Real data: uses yfinance (requires internet access - run this locally).
Synthetic fallback: generates realistic-looking price series so you can
test the rest of the pipeline without network access.
"""

import numpy as np
import pandas as pd


def fetch_price_data(tickers, start="2015-01-01", end=None, save_path=None):
    """
    Fetch adjusted close prices for a list of tickers using yfinance.

    Parameters
    ----------
    tickers : list[str]
        e.g. ["AAPL", "MSFT", "SPY", ...]
    start, end : str
        Date strings 'YYYY-MM-DD'. end=None means today.
    save_path : str or None
        If given, saves the result as CSV.

    Returns
    -------
    pd.DataFrame
        Wide-format DataFrame: index=date, columns=tickers, values=adj close.
    """
    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)

    # yfinance returns a multi-index column DataFrame when tickers > 1
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
        prices.columns = tickers

    prices = prices.dropna(how="all")

    if prices.empty:
        raise ValueError("yfinance returned no data (check network access / ticker symbols)")

    if save_path:
        prices.to_csv(save_path)

    return prices


def generate_synthetic_data(tickers, start="2015-01-01", end="2024-12-31", seed=42):
    """
    Generates synthetic daily price data for pipeline testing when
    real data isn't accessible. NOT for actual strategy conclusions -
    only to verify your code runs correctly end-to-end.

    Each ticker gets a random drift + volatility + a touch of
    autocorrelation so momentum/mean-reversion signals have *something*
    to find (again: for testing purposes, not real signal).
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)

    data = {}
    for i, ticker in enumerate(tickers):
        n = len(dates)
        drift = rng.uniform(0.0001, 0.0006)
        vol = rng.uniform(0.01, 0.025)

        # base random walk
        returns = rng.normal(drift, vol, n)

        # inject mild autocorrelation (momentum-ish) so signals aren't pure noise
        for t in range(1, n):
            returns[t] += 0.03 * returns[t - 1]

        prices = 100 * np.exp(np.cumsum(returns))
        data[ticker] = prices

    df = pd.DataFrame(data, index=dates)
    df.index.name = "Date"
    return df


if __name__ == "__main__":
    # Example universe: mix of liquid large-caps + SPY as benchmark
    UNIVERSE = [
        "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "V",
        "UNH", "HD", "PG", "MA", "DIS", "ADBE", "CRM", "NFLX",
        "XOM", "KO", "PEP", "WMT",
    ]
    BENCHMARK = "SPY"

    try:
        prices = fetch_price_data(
            UNIVERSE + [BENCHMARK],
            start="2015-01-01",
            save_path="../data/prices.csv",
        )
        print(f"Fetched real data: {prices.shape}")
    except Exception as e:
        print(f"Real fetch failed ({e}), generating synthetic data instead.")
        prices = generate_synthetic_data(UNIVERSE + [BENCHMARK])
        prices.to_csv("../data/prices_synthetic.csv")
        print(f"Generated synthetic data: {prices.shape}")
