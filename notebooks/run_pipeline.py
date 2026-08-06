"""
run_pipeline.py

End-to-end run of the momentum strategy:
  1. Load data (real via yfinance if you have internet, else synthetic)
  2. Split into in-sample / out-of-sample periods
  3. Build momentum signal
  4. Convert to long/short portfolio weights
  5. Backtest with realistic costs + execution lag
  6. Report performance vs benchmark, in-sample vs out-of-sample

Run from the notebooks/ folder: python run_pipeline.py
(Or paste cell-by-cell into a Jupyter notebook.)
"""

import sys
sys.path.append("../src")

import pandas as pd
import matplotlib.pyplot as plt

from data_loader import fetch_price_data, generate_synthetic_data
from signals import momentum_signal, build_weight_matrix, resample_weights_monthly
from backtest import run_backtest, performance_summary, compute_returns
from analysis import cross_sectional_dispersion, rolling_sharpe, dispersion_sharpe_correlation

# ---------------------------------------------------------------------------
# 1. CONFIG
# ---------------------------------------------------------------------------
UNIVERSE = [
    # Original mega-cap tech / consumer core
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "V",
    "UNH", "HD", "PG", "MA", "DIS", "ADBE", "CRM", "NFLX",
    "XOM", "KO", "PEP", "WMT",
    # Industrials
    "CAT", "BA", "GE", "HON", "MMM", "UPS",
    # Financials (beyond JPM)
    "GS", "BAC", "WFC", "MS",
    # Healthcare (beyond UNH)
    "PFE", "MRK", "ABBV", "LLY",
    # Materials / energy (beyond XOM)
    "LIN", "APD", "CVX",
    # Utilities
    "NEE", "DUK",
    # International ADRs (adds geographic dispersion)
    "TSM", "SAP", "TM",
]
BENCHMARK = "SPY"
START = "2015-01-01"
END = "2024-12-31"

LOOKBACK = 252   # ~12 months
SKIP = 21        # skip most recent ~1 month
N_LONG = 8
N_SHORT = 8
COST_BPS = 10
EXECUTION_LAG = 1

IN_SAMPLE_END = "2021-12-31"  # everything before this = design/tune period
                                # everything after = out-of-sample test

# ---------------------------------------------------------------------------
# 2. LOAD DATA (tries real data first, falls back to synthetic)
# ---------------------------------------------------------------------------
try:
    prices = fetch_price_data(UNIVERSE + [BENCHMARK], start=START, end=END)
    data_source = "REAL (yfinance)"
except Exception as e:
    print(f"[info] Could not fetch real data ({e}). Using synthetic data for pipeline testing.")
    prices = generate_synthetic_data(UNIVERSE + [BENCHMARK], start=START, end=END)
    data_source = "SYNTHETIC (for pipeline testing only - not real market data)"

print(f"Data source: {data_source}")
print(f"Price data shape: {prices.shape}")
print(prices.tail())

benchmark_prices = prices[BENCHMARK]
asset_prices = prices[UNIVERSE]

# ---------------------------------------------------------------------------
# 3. BUILD SIGNAL + WEIGHTS
# ---------------------------------------------------------------------------
signal = momentum_signal(asset_prices, lookback=LOOKBACK, skip=SKIP)

# Momentum is slow-moving; rebalancing monthly instead of daily cuts
# turnover (and cost drag) dramatically while barely changing the signal
# itself. See src/signals.py:resample_weights_monthly for details.
weights = resample_weights_monthly(signal, n_long=N_LONG, n_short=N_SHORT)

# ---------------------------------------------------------------------------
# 4. BACKTEST — FULL PERIOD
# ---------------------------------------------------------------------------
result = run_backtest(asset_prices, weights, execution_lag=EXECUTION_LAG, cost_bps=COST_BPS)
stats = performance_summary(result)

print("\n=== FULL PERIOD PERFORMANCE (momentum strategy) ===")
for k, v in stats.items():
    print(f"{k:>22}: {v:.4f}")

# Benchmark buy-and-hold for comparison
bench_returns = benchmark_prices.pct_change()
bench_equity = (1 + bench_returns.fillna(0)).cumprod()
bench_sharpe = (bench_returns.mean() * 252) / (bench_returns.std() * (252 ** 0.5))
print(f"\nBenchmark ({BENCHMARK}) Sharpe: {bench_sharpe:.4f}")
print(f"Benchmark total return: {bench_equity.iloc[-1] - 1:.4f}")

# ---------------------------------------------------------------------------
# 5. IN-SAMPLE VS OUT-OF-SAMPLE SPLIT (overfitting check)
# ---------------------------------------------------------------------------
in_sample_result = result.loc[:IN_SAMPLE_END]
out_sample_result = result.loc[IN_SAMPLE_END:]

print("\n=== IN-SAMPLE PERFORMANCE ===")
for k, v in performance_summary(in_sample_result).items():
    print(f"{k:>22}: {v:.4f}")

print("\n=== OUT-OF-SAMPLE PERFORMANCE ===")
for k, v in performance_summary(out_sample_result).items():
    print(f"{k:>22}: {v:.4f}")

# ---------------------------------------------------------------------------
# 6. PLOT EQUITY CURVE VS BENCHMARK
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(result.index, result["equity_curve"], label="Momentum strategy (net of costs)")
ax.plot(bench_equity.index, bench_equity.values, label=f"{BENCHMARK} buy & hold")
ax.axvline(pd.Timestamp(IN_SAMPLE_END), color="gray", linestyle="--", alpha=0.6, label="In-sample / out-of-sample split")
ax.set_title(f"Momentum Strategy vs {BENCHMARK} — {data_source}")
ax.set_ylabel("Growth of $1")
ax.legend()
plt.tight_layout()
plt.savefig("../outputs/equity_curve.png", dpi=150)
print("\nSaved plot to outputs/equity_curve.png")

# ---------------------------------------------------------------------------
# 7. DISPERSION HYPOTHESIS TEST
#    Does the strategy do better when the market shows more cross-sectional
#    dispersion (stocks moving differently from each other), and worse when
#    everything moves together (e.g. a smooth single-factor bull market)?
# ---------------------------------------------------------------------------
asset_returns = compute_returns(asset_prices)

dispersion = cross_sectional_dispersion(asset_returns, window=21)
strat_rolling_sharpe = rolling_sharpe(result["net_return"], window=126)

corr_result = dispersion_sharpe_correlation(dispersion, strat_rolling_sharpe)

print("\n=== DISPERSION HYPOTHESIS TEST ===")
print(f"Correlation (21d dispersion vs 126d rolling Sharpe): {corr_result['correlation']:.4f}")
print(f"Observations: {corr_result['n_observations']}")
print("Interpretation: positive correlation supports the hypothesis that")
print("this strategy performs better in higher-dispersion (rotational)")
print("markets and worse in low-dispersion (trending-together) markets.")

# Two-panel chart: equity curve on top, dispersion + rolling Sharpe below
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9), sharex=True,
                                  gridspec_kw={"height_ratios": [1.2, 1]})

# Use plain matplotlib .plot() (not pandas' .plot()) in both panels --
# mixing pandas' date-axis converter with matplotlib's on a shared x-axis
# causes misalignment between panels.
ax1.plot(result.index, result["equity_curve"], label="Momentum strategy (net of costs)", color="tab:blue")
ax1.plot(bench_equity.index, bench_equity.values, label=f"{BENCHMARK} buy & hold", color="tab:orange")
ax1.axvline(pd.Timestamp(IN_SAMPLE_END), color="gray", linestyle="--", alpha=0.6, label="In-sample / out-of-sample split")
ax1.set_title(f"Momentum Strategy vs {BENCHMARK} — {data_source}")
ax1.set_ylabel("Growth of $1")
ax1.legend(loc="upper left")

aligned = corr_result["aligned_data"]
ax2b = ax2.twinx()
ax2.plot(aligned.index, aligned["dispersion"], color="tab:green", label="21d cross-sectional dispersion", alpha=0.8)
ax2b.plot(aligned.index, aligned["sharpe"], color="tab:purple", label="126d rolling strategy Sharpe", alpha=0.8)
ax2.axvline(pd.Timestamp(IN_SAMPLE_END), color="gray", linestyle="--", alpha=0.6)
ax2.set_ylabel("Dispersion (daily std)", color="tab:green")
ax2b.set_ylabel("Rolling Sharpe", color="tab:purple")
ax2.set_title(f"Dispersion vs Rolling Sharpe (correlation: {corr_result['correlation']:.2f})")

lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2b.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

plt.tight_layout()
plt.savefig("../outputs/dispersion_analysis.png", dpi=150)
print("Saved plot to outputs/dispersion_analysis.png")
