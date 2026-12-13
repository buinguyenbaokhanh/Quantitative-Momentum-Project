import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.data_loader import fetch_price_data, generate_synthetic_data, load_prices_csv


class PriceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "prices.csv"
        self.args = (["ABC", "SPY"], "2024-01-02", "2024-01-03")
        self.prices = pd.DataFrame(
            {"SPY": [470.15, 472.25], "ABC": [100.125, 99.5]},
            index=pd.date_range("2024-01-02", periods=2, tz="America/New_York"),
        )
        self.yf = Mock()
        patcher = patch.dict(sys.modules, yfinance=self.yf)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_yahoo_layouts_inclusive_end_and_cache_round_trip(self):
        raw = pd.concat({"Close": self.prices, "Open": self.prices - 1}, axis=1)
        for frame in [raw, raw.swaplevel(axis=1)]:
            with self.subTest(layout=frame.columns[0]):
                self.yf.download.return_value = frame
                prices = fetch_price_data(*self.args, save_path=self.path)
                kwargs = self.yf.download.call_args.kwargs
                self.assertEqual(kwargs["end"], "2024-01-04")
                self.assertTrue(kwargs["auto_adjust"])
                self.assertEqual(prices.columns.tolist(), ["ABC", "SPY"])
                self.assertEqual(prices.loc["2024-01-03", "ABC"], 99.5)
                self.assertIsNone(prices.index.tz)
                saved = load_prices_csv(self.path, *self.args)
                pd.testing.assert_frame_equal(saved, prices, check_freq=False, check_exact=True)

    def test_single_ticker_flat_response(self):
        self.yf.download.return_value = self.prices[["SPY"]].rename(columns={"SPY": "Close"})
        prices = fetch_price_data(["SPY"], *self.args[1:])
        self.assertEqual(prices["SPY"].tolist(), [470.15, 472.25])

    def test_failed_or_partial_download_preserves_existing_cache(self):
        self.path.write_text("existing data")
        for frame in [
            pd.DataFrame(),
            pd.concat({"Close": self.prices[["SPY"]]}, axis=1),
            pd.concat({"Close": self.prices.assign(ABC=np.nan)}, axis=1),
            pd.concat({"Open": self.prices}, axis=1),
        ]:
            self.yf.download.return_value = frame
            with self.assertRaises(ValueError):
                fetch_price_data(*self.args, save_path=self.path)
            self.assertEqual(self.path.read_text(), "existing data")
        self.yf.download.side_effect = ConnectionError("offline")
        with self.assertRaises(ConnectionError):
            fetch_price_data(*self.args)

    def test_csv_sorts_and_selects_requested_dates_and_symbols(self):
        self.path.write_text(
            "Date,SPY,OTHER,ABC\n2024-01-03,60,1,6\n2024-01-02,50,2,5\n2023-12-29,40,3,4\n"
        )
        prices = load_prices_csv(self.path, *self.args)
        self.assertEqual(prices.values.tolist(), [[5, 50], [6, 60]])

    def test_invalid_csv(self):
        for data in [
            "",
            "Date,ABC,ABC,SPY\n2024-01-02,1,2,3",
            "Date,ABC,SPY\n2024-01-02,1,2\n2024-01-02,3,4",
            "Date,ABC,SPY\ninvalid,1,2",
            "Date,ABC,SPY\n2024-01-02,1,2,3",
            *[f"Date,ABC,SPY\n2024-01-02,1,{p}" for p in ["", "bad", "True", "inf", "0", "-1"]],
        ]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.path.write_text(data)
                load_prices_csv(self.path, *self.args)

    def test_truncated_or_gappy_history(self):
        for dates in [["2024-01-02"], ["2024-02-01"], ["2024-01-02", "2024-02-01"]]:
            with self.subTest(dates=dates), self.assertRaises(ValueError):
                pd.DataFrame({"Date": dates, "ABC": 10}).to_csv(self.path, index=False)
                load_prices_csv(self.path, ["ABC"], "2024-01-01", "2024-02-01")

    def test_demo_is_reproducible_without_network_or_future_dates(self):
        early = generate_synthetic_data(*self.args)
        later = generate_synthetic_data(*self.args[:2], "2024-02-01")
        pd.testing.assert_frame_equal(early, later.iloc[:len(early)])
        self.yf.download.assert_not_called()
        with self.assertRaises(ValueError):
            generate_synthetic_data(["SPY", "SPY"], *self.args[1:])
