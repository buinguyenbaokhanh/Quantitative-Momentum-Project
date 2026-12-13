"""Reproduce the historical panel from a fixed revision of the EPFL ADA dataset."""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from io import BytesIO
from urllib.error import HTTPError
from urllib.request import urlopen

import pandas as pd

from .data_loader import _request, _validate


ARCHIVE_REF = "46a90588e0e2d4859f680a4de7fc129735af6809"
_BASE = (
    "https://raw.githubusercontent.com/epfl-ada/Congressional-Stock-Trading-Behavior/"
    f"{ARCHIVE_REF}/data/stock_dataset/stocks"
)


def _download(symbol):
    """Retry transient errors only. A missing file or invalid CSV is terminal."""
    for attempt in range(3):
        try:
            with urlopen(f"{_BASE}/{symbol}.csv", timeout=20) as response:
                return response.read()
        except (OSError, HTTPException) as exc:
            permanent = isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in (408, 429)
            if permanent or attempt == 2:
                raise OSError(f"Could not download archive prices for {symbol}: {exc}") from exc
            time.sleep(2**attempt)


def _adjusted_close(symbol):
    # Each file has two header rows, one for fields and one for the ticker.
    payload = _download(symbol)
    try:
        frame = pd.read_csv(BytesIO(payload), header=[0, 1], float_precision="round_trip")
    except ValueError as exc:
        raise ValueError(f"Invalid archive CSV for {symbol}: {exc}") from exc
    fields = ["Price", "Date", "Adj Close", "Close", "High", "Low", "Open", "Volume"]
    if (frame.empty or frame.columns.get_level_values(0).tolist() != fields
            or frame.columns[0] != ("Price", "Ticker")
            or any(ticker != symbol for _, ticker in frame.columns[2:])):
        raise ValueError(f"Unexpected archive columns or ticker for {symbol}")
    frame.columns = fields
    if frame["Date"].duplicated().any():
        raise ValueError(f"Duplicate dates in archive for {symbol}")
    return frame.set_index("Date")["Adj Close"].rename(symbol)


def fetch_archive(tickers, start, end):
    """Fetch adjusted closes for an inclusive date range, retaining request order."""
    symbols, start, end = _request(tickers, start, end)
    if any(not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]*", s) for s in symbols):
        raise ValueError("Invalid archive ticker. Use uppercase US ticker symbols.")
    with ThreadPoolExecutor(max_workers=5) as pool:
        # An outer join exposes missing quotes to validation instead of dropping dates.
        prices = pd.concat(pool.map(_adjusted_close, symbols), axis=1)
    return _validate(prices, symbols, start, end)
