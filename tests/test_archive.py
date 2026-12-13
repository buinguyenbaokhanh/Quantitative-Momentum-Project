import unittest
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from src.archive import ARCHIVE_REF, fetch_archive


def sample(ticker, with_second=True):
    rows = [
        "Price,Date,Adj Close,Close,High,Low,Open,Volume",
        "Ticker,," + ",".join([ticker] * 6),
        "0,2024-01-02,12.345173835754395,18,19,17,18,100",
    ]
    if with_second:
        rows.append("1,2024-01-03,13,19,20,18,19,150")
    return "\n".join(rows).encode()


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.dates = ("2024-01-02", "2024-01-03")
        for name in ("urlopen", "time.sleep"):
            patcher = patch("src.archive." + name)
            self.addCleanup(patcher.stop)
            setattr(self, name.split(".")[-1], patcher.start())

    def test_pinned_url_adjustment_and_precision(self):
        def response(url, timeout):
            self.assertIn(f"/{ARCHIVE_REF}/data/stock_dataset/stocks/", url)
            self.assertGreater(timeout, 0)
            return BytesIO(sample(url.split("/")[-1].removesuffix(".csv")))

        self.urlopen.side_effect = response
        prices = fetch_archive(["SPY", "AAPL"], *self.dates)
        self.assertEqual(prices.columns.tolist(), ["SPY", "AAPL"])
        self.assertEqual(prices["AAPL"].tolist(), [12.345173835754395, 13.0])

    def test_retry_transient_failure_and_stop_after_three_attempts(self):
        self.urlopen.side_effect = [TimeoutError(), BytesIO(sample("SPY"))]
        fetch_archive(["SPY"], *self.dates)
        self.assertEqual(self.urlopen.call_count, 2)
        self.urlopen.reset_mock()
        self.urlopen.side_effect = URLError("offline")
        with self.assertRaisesRegex(OSError, "SPY"):
            fetch_archive(["SPY"], *self.dates)
        self.assertEqual(self.urlopen.call_count, 3)

    def test_permanent_error_is_not_retried(self):
        self.urlopen.side_effect = HTTPError("url", 404, "absent", {}, None)
        with self.assertRaisesRegex(OSError, "404"):
            fetch_archive(["SPY"], *self.dates)
        self.urlopen.assert_called_once()
        self.sleep.assert_not_called()

    def test_rejects_bad_symbol_before_network_access(self):
        with self.assertRaisesRegex(ValueError, "ticker"):
            fetch_archive(["../SPY"], *self.dates)
        self.urlopen.assert_not_called()

    def test_rejects_malformed_or_mislabeled_data(self):
        for data in [
            b"",
            b"<html>not a CSV</html>",
            sample("AAPL"),
            sample("SPY").replace(b"Adj Close", b"unadjusted"),
            sample("SPY").replace(b"2024-01-03", b"2024-01-02"),
        ]:
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "SPY"):
                self.urlopen.return_value = BytesIO(data)
                fetch_archive(["SPY"], *self.dates)

    def test_unmatched_session_is_not_silently_removed(self):
        def response(url, timeout):
            return BytesIO(sample("SPY") if "SPY.csv" in url else sample("AAPL", False))

        self.urlopen.side_effect = response
        with self.assertRaisesRegex(ValueError, "AAPL on 2024-01-03"):
            fetch_archive(["AAPL", "SPY"], *self.dates)
