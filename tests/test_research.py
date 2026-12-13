"""Small end-to-end experiments with deterministic, offline prices."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.analysis import drawdown_attribution
from src.data_loader import generate_synthetic_data
from src.report import write_report
from src.research import Config, TICKERS, run_study


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Config(start="2021-01-01", split="2021-03-31", end="2021-06-30")
        cls.prices = generate_synthetic_data(TICKERS, cls.cfg.history_start, cls.cfg.end)
        cls.study = run_study(cls.prices, cls.cfg)

    def test_equal_dates_and_disjoint_samples(self):
        study = self.study
        net = study.summary.query("portfolio == 'Momentum'").set_index("period")
        self.assertEqual(net.loc["Design", "end"], pd.Timestamp(self.cfg.split))
        self.assertEqual(net.loc["Holdout", "start"], pd.Timestamp("2021-04-01"))
        self.assertEqual(net.loc["Full", "sessions"], net.loc[["Design", "Holdout"], "sessions"].sum())
        wealth = 1 + net.total_return
        self.assertAlmostEqual(wealth.Full, wealth.Design * wealth.Holdout)
        self.assertEqual(study.daily.benchmark.iloc[0], 0)
        self.assertEqual(study.daily.net_return.iloc[0], -0.002)
        self.assertEqual(study.daily.rebalance.sum(), 6)
        self.assertEqual(len(study.intervals), 5)
        self.assertNotIn("SPY", study.targets.columns)

    def test_future_changes_do_not_change_past_positions_or_pnl(self):
        prices = self.prices.copy()
        prices.loc["2021-05":, "NVDA"] *= 1.15
        later = run_study(prices, self.cfg)
        for key in ["daily", "scores", "targets"]:
            pd.testing.assert_frame_equal(
                getattr(self.study, key).loc[:"2021-04"], getattr(later, key).loc[:"2021-04"]
            )

    def test_drawdown_adds_up_including_opening_fee(self):
        for frame in [self.study.daily, self.study.daily.iloc[:1]]:
            loss = drawdown_attribution(frame)
            self.assertAlmostEqual(loss["long"] + loss["short"] + loss["fees"], loss["decline"])
        self.assertIsNone(loss["peak"])
        self.assertAlmostEqual(loss["decline"], -0.002)

    def test_summary_scenarios_and_export_agree(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_report(out, self.study, self.prices, "synthetic")
            run = json.loads((out / "run.json").read_text())
            self.assertEqual(run["source"], "synthetic")
            self.assertIn("SYNTHETIC", run["label"])
            self.assertIsNone(run["diagnostics"]["ic_ci_low"])
            html = (out / "report.html").read_text(encoding="utf-8")
            self.assertNotIn("__RESULTS__", html)
            payload = json.loads(html.split('id="results">')[1].split('</script>')[0])
            self.assertEqual(len(payload["daily"]), run["sessions"])
            self.assertEqual(len(payload["orders"]), run["fills"] * self.cfg.side * 2)
            self.assertEqual(len(pd.read_csv(out / "orders.csv")), 42 * run["fills"])
            self.assertTrue((out / "performance.png").read_bytes().startswith(bytes.fromhex("89504e470d0a1a0a")))
            cover = (out / "momentum-cover.png").read_bytes()
            self.assertTrue(cover.startswith(bytes.fromhex("89504e470d0a1a0a")))
            self.assertEqual(int.from_bytes(cover[16:20], "big"), 1280)
            self.assertEqual(int.from_bytes(cover[20:24], "big"), 640)
            scenarios = pd.read_csv(out / "sensitivity.csv")
            self.assertEqual(len(scenarios), 7)
            for i, field in enumerate(["net_return", "frictionless"]):
                expected = (1 + self.study.daily[field]).prod() - 1
                self.assertAlmostEqual(scenarios.total_return[i], expected)
                self.assertAlmostEqual(payload["summary"][i]["total_return"], expected)

    def test_bad_parameters_and_history_fail(self):
        for kwargs in ({"side": 22}, {"lag": 0}, {"borrow_bps": np.nan}, {"split": "2030-01-01"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs)
        with self.assertRaisesRegex(ValueError, "252 prior sessions"):
            run_study(self.prices.loc["2020-12":], self.cfg)
