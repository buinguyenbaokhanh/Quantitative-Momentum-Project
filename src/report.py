"""Machine-readable audit trail and a self-contained, offline HTML report."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import drawdown_attribution
from .plot import plot_cover, plot_performance
from .archive import ARCHIVE_REF
from .research import Study

LABELS = {
    "archive": "Archived adjusted closes",
    "csv": "User-supplied CSV",
    "yahoo": "Yahoo Finance",
    "synthetic": "SYNTHETIC · TEST ONLY",
}


def _records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=12))


def _orders(study):
    """Emit the full ranking, including stocks with zero target weight."""
    fills = study.daily.index[study.daily.rebalance]
    rows = []
    for decision, fill in zip(study.scores.index, fills, strict=True):
        scores = study.scores.loc[decision].sort_index().sort_values(ascending=False, kind="stable")
        for rank, (ticker, score) in enumerate(scores.items(), start=1):
            rows.append((decision, fill, ticker, rank, score, study.targets.at[decision, ticker]))
    return pd.DataFrame(rows, columns=["decision", "fill", "ticker", "rank", "score", "target"])


def write_report(folder: Path, study: Study, prices, source, seed=42):
    folder.mkdir(exist_ok=True, parents=True)
    daily, orders = study.daily, _orders(study)
    study.summary.to_csv(folder / "summary.csv", index=False)
    study.annual.to_csv(folder / "annual.csv")
    study.sensitivity.to_csv(folder / "sensitivity.csv", index=False)
    daily.to_csv(folder / "daily.csv", index_label="Date")
    orders.to_csv(folder / "orders.csv", index=False)
    study.intervals.to_csv(folder / "intervals.csv")

    plot_performance(study, LABELS[source], folder / "performance.png")
    plot_cover(study, LABELS[source], folder / "momentum-cover.png")
    panel = prices.to_csv(date_format="%Y-%m-%d", lineterminator="\n", float_format="%.17g")
    metadata = {
        "source": source, "label": LABELS[source],
        "archive_ref": ARCHIVE_REF if source == "archive" else None,
        "synthetic_seed": seed if source == "synthetic" else None,
        "prices_sha256": hashlib.sha256(panel.encode()).hexdigest(),
        "symbols": list(prices.columns), "config": asdict(study.config),
        "price_start": str(prices.index[0].date()), "price_end": str(prices.index[-1].date()),
        "sessions": len(daily), "fills": len(study.targets),
        "drawdown": drawdown_attribution(daily),
        "diagnostics": {k: v if np.isfinite(v) else None for k, v in study.diagnostics.items()},
    }
    (folder / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Keep one local HTML file with no remote scripts, fonts or data requests.
    selected = orders.loc[orders.target != 0].copy()
    selected["decision"] = selected.decision.dt.strftime("%Y-%m-%d")
    selected["fill"] = selected.fill.dt.strftime("%Y-%m-%d")
    series = daily[["net_return", "frictionless", "benchmark"]].copy()
    series.insert(0, "date", daily.index.strftime("%Y-%m-%d"))
    payload = {
        **metadata, "daily": json.loads(series.to_json(orient="values", double_precision=15)),
        "summary": _records(study.summary), "scenarios": _records(study.sensitivity),
        "annual": _records(study.annual.reset_index()), "orders": _records(selected),
        "intervals": _records(study.intervals),
    }
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    (folder / "report.html").write_text(html.replace("__RESULTS__", raw), encoding="utf-8")
