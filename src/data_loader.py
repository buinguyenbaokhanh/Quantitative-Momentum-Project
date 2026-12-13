"""Daily adjusted closes. All public date ranges include both endpoints."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd


def _request(tickers, start, end):
    symbols = [tickers] if isinstance(tickers, str) else list(tickers)
    if not symbols or any(not isinstance(s, str) or not s.strip() for s in symbols):
        raise ValueError("Provide at least one ticker and no blank symbols")
    if len(set(symbols)) != len(symbols):
        raise ValueError("Duplicate tickers in price request")
    start, end = pd.to_datetime([start, end], format="%Y-%m-%d")
    if pd.isna(start) or pd.isna(end) or start > end:
        raise ValueError("Expected start <= end, both in YYYY-MM-DD format")
    return symbols, start, end


def _validate(prices, symbols, start, end):
    """Require a complete panel for the fixed universe. Never fill gaps."""
    if prices.empty:
        raise ValueError("No price data returned")
    if prices.columns.has_duplicates:
        raise ValueError("Duplicate ticker columns")
    missing = [s for s in symbols if s not in prices]
    if missing:
        raise ValueError(f"Missing ticker columns: {', '.join(missing)}")

    dates = pd.to_datetime(prices.index, format="%Y-%m-%d").tz_localize(None)
    if dates.hasnans or dates.has_duplicates or not dates.equals(dates.normalize()):
        raise ValueError("Expected unique, valid daily dates")
    prices = prices[symbols].set_axis(dates).sort_index().loc[start:end]
    prices = prices.rename_axis(index="Date", columns=None)
    if prices.empty:
        raise ValueError("No price data in requested range")

    # Allow weekends and US market holidays. This does not certify every
    # exchange session is present when a date is missing for all tickers.
    first, last = prices.index[0], prices.index[-1]
    if (first - start).days > 4 or (end - last).days > 4:
        raise ValueError(f"Incomplete price history: got {first.date()} to {last.date()}")
    gaps = prices.index.to_series().diff() > pd.Timedelta(days=5)
    if gaps.any():
        raise ValueError(f"Gap longer than five days before {gaps.idxmax().date()}")

    if any(pd.api.types.is_bool_dtype(dtype) for dtype in prices.dtypes):
        raise ValueError("Boolean values cannot be adjusted prices")
    prices = prices.apply(pd.to_numeric, errors="coerce").astype(float)
    invalid = ~np.isfinite(prices.values) | (prices.values <= 0)
    if invalid.any():
        i, j = np.argwhere(invalid)[0]
        raise ValueError(f"Invalid or missing price for {symbols[j]} on {prices.index[i].date()}")
    return prices


def load_prices_csv(path, tickers, start, end):
    """Read a wide CSV of adjusted closes with a YYYY-MM-DD Date column."""
    symbols, start, end = _request(tickers, start, end)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        # Check before pandas silently renames duplicate columns.
        header = next(csv.reader(stream), [])
        if "Date" not in header or len(header) != len(set(header)):
            raise ValueError("CSV needs a Date column and unique column names")
        stream.seek(0)
        try:
            prices = pd.read_csv(stream, index_col="Date", float_precision="round_trip")
        except KeyError as exc:
            raise ValueError("CSV rows must match the header") from exc
    return _validate(prices, symbols, start, end)


def fetch_price_data(tickers, start, end, save_path=None):
    """Download auto-adjusted closes. Only cache a successfully validated panel."""
    symbols, start, end = _request(tickers, start, end)
    import yfinance as yf

    raw = yf.download(
        symbols,
        start=start.date().isoformat(),
        end=(end + pd.Timedelta(days=1)).date().isoformat(),  # exclusive at Yahoo
        auto_adjust=True,
        progress=False,
    )
    if raw.empty:
        raise ValueError("yfinance returned no data. Check network access and ticker symbols.")
    if isinstance(raw.columns, pd.MultiIndex):
        for level in (0, 1):
            if "Close" in raw.columns.get_level_values(level):
                prices = raw.xs("Close", level=level, axis=1)
                break
        else:
            raise ValueError("Missing Close field in yfinance response")
    elif len(symbols) == 1 and "Close" in raw:
        prices = raw[["Close"]].rename(columns={"Close": symbols[0]})
    else:
        raise ValueError("Expected adjusted Close data for each requested ticker")
    prices = _validate(prices, symbols, start, end)
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(path, date_format="%Y-%m-%d")
    return prices


def generate_synthetic_data(tickers, start, end, seed=42):
    """Weekday test fixture with market, group and stock shocks. No market data."""
    symbols, start, end = _request(tickers, start, end)
    dates = pd.bdate_range(start, end, name="Date")
    # Independent streams keep earlier prices unchanged when extending the end.
    streams = np.random.SeedSequence(seed).spawn(7 + len(symbols))
    market = np.random.default_rng(streams[0]).normal(0.00028, 0.010, len(dates))
    groups = [np.random.default_rng(s).normal(0, 0.005, len(dates)) for s in streams[1:7]]
    series = {}
    for i, symbol in enumerate(symbols):
        returns = market
        if symbol != "SPY":
            rng = np.random.default_rng(streams[7 + i])
            returns = rng.uniform(0.7, 1.3) * market + groups[i % len(groups)]
            returns += rng.normal(0, rng.uniform(0.009, 0.019), len(dates))
        series[symbol] = 100 * np.exp(returns.cumsum())
    return _validate(pd.DataFrame(series, index=dates), symbols, start, end)
