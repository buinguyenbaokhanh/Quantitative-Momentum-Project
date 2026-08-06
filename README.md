# Momentum-Based Long/Short Equity Strategy

A from-scratch backtesting project testing the classic "12-1 month momentum"
hypothesis: stocks that have outperformed over the trailing year (excluding
the most recent month) tend to keep outperforming over the next period.

**TL;DR**: On this universe and period, momentum did not beat a simple
SPY buy-and-hold, even after fixing a real cost-drag bug. The project's
value is less "the strategy works" and more a demonstration of rigorous,
honest backtesting: catching a lookahead-free signal, diagnosing why
performance was weak, isolating cost from signal quality, and testing
(and rejecting) a specific hypothesis for an anomaly in the results.

## Hypothesis

Cross-sectional momentum: ranking a universe of liquid large-cap stocks by
their trailing 12-month return (skipping the most recent month to avoid
short-term reversal effects), going long the top names and short the
bottom names, dollar-neutral, rebalanced monthly.

## Project structure

```
quant-momentum-project/
├── data/                          # cached price data (CSV)
├── notebooks/
│   └── run_pipeline.py            # end-to-end script: data -> signal -> backtest -> report
├── src/
│   ├── data_loader.py             # fetches OHLCV data (yfinance), synthetic fallback
│   ├── signals.py                 # momentum & mean-reversion signal construction
│   ├── backtest.py                # backtest engine with costs, execution lag, stats
│   └── analysis.py                # dispersion-vs-performance hypothesis test
├── outputs/
│   ├── equity_curve.png           # strategy vs SPY
│   └── dispersion_analysis.png    # dispersion hypothesis test chart
└── README.md
```

## Methodology

1. **Universe**: 41 liquid US stocks spanning tech, industrials, financials,
   healthcare, materials, energy, utilities, and international ADRs
   (TSM, SAP, TM), plus SPY as benchmark. Broadened from an initial 20-name
   mega-cap-tech-heavy universe partway through the project — see Results.
2. **Signal**: 12-month return excluding the most recent month, computed
   using only information available up to each date (no lookahead).
3. **Portfolio construction**: equal-weighted long top 8 / short bottom 8,
   dollar-neutral.
4. **Rebalancing**: monthly (first trading day of each month). Originally
   daily — changed after diagnosing excessive cost drag (see Results).
5. **Execution**: signal computed at close of day t, traded at close of
   day t+1 (1-day execution lag) — you cannot react to a closing price
   before it exists.
6. **Costs**: 10 bps per unit of turnover, applied at each rebalance.
7. **Evaluation**: Sharpe ratio, CAGR, max drawdown, win rate, gross
   (pre-cost) vs. net (post-cost) returns, vs. SPY buy-and-hold benchmark.
8. **Overfitting check**: results are split into an in-sample period
   (2015–2021) and an out-of-sample period (2022–2024) and reported
   separately.
9. **Regime test**: tests whether strategy performance correlates with
   cross-sectional market dispersion (see Results).

## Running it

```bash
pip install -r requirements.txt
cd notebooks
python run_pipeline.py
```

By default this attempts to pull real data via `yfinance`. If that fails
(no internet access, rate limits, etc.), it automatically falls back to
synthetic price data so the full pipeline can still be verified end-to-end
— synthetic results are clearly labeled and should never be used to draw
real conclusions about the strategy.

## Results

All numbers below are from a real `yfinance` run, 2015-01-01 to 2024-12-31.

### Full period, net of costs

| Metric | Momentum strategy | SPY buy & hold |
|---|---|---|
| Total return | 8.0% | 240.8% |
| Sharpe ratio | 0.15 | 0.79 |
| Max drawdown | -55.6% | — |

The strategy substantially underperformed the benchmark.

### Diagnosing why: cost drag vs. weak signal

The first version of this backtest rebalanced daily and looked even worse
(Sharpe 0.19, ~45% of cumulative return lost to transaction costs alone).
Momentum is a slow-moving signal — a stock's trailing-12-month return
barely changes day to day — so daily rebalancing was mostly paying costs
to trade noise. Switching to monthly rebalancing cut average daily
turnover roughly 5x (0.18 → 0.04) and cost drag from ~45% to ~10% of
cumulative return.

That fix mattered, but it revealed rather than solved the core issue:
**gross (pre-cost) Sharpe is still only 0.19** — meaning even with zero
transaction costs, this signal shows little edge on this universe and
period. The 20→41 name universe expansion (adding industrials,
financials, healthcare, materials, utilities, and international names
to reduce mega-cap-tech concentration) did not meaningfully change this.

### An unexplained anomaly: in-sample vs out-of-sample flip

| Period | Net Sharpe | Gross Sharpe |
|---|---|---|
| In-sample (2015–2021) | 0.04 | 0.09 |
| Out-of-sample (2022–2024) | 0.37 | 0.42 |

The strategy performed meaningfully better out-of-sample than in-sample —
the opposite of the overfitting pattern you'd normally worry about, which
is itself worth flagging rather than just celebrating.

**Hypothesis tested**: maybe this reflects a dispersion-regime effect —
momentum needs stocks to diverge from each other to have anything to
trade on, and 2015–2021 was a long, low-dispersion, mega-cap-led bull
run while 2022–2024 brought more sector rotation and volatility.

**Result: rejected.** Correlation between 21-day cross-sectional
dispersion and 126-day rolling strategy Sharpe was **0.03** — essentially
zero (see `outputs/dispersion_analysis.png`). Visually, dispersion spikes
(e.g. the 2020 COVID crash, 2018 selloff) do not consistently line up
with periods of stronger or weaker rolling Sharpe.

**Honest conclusion**: the in-sample/out-of-sample performance flip is
real but its cause is not explained by market-wide dispersion. It remains
an open question — plausible remaining explanations include chance
(single historical path), the specific composition of the expanded
universe, or a lookback-window effect not tested here. This is reported
as an unresolved finding rather than forced into a tidy narrative.

## Known limitations / next steps

- No survivorship-bias correction: the universe is today's well-known
  large caps, not the actual index membership at each historical date.
- Equal weighting ignores volatility differences across names — a
  volatility-scaled or risk-parity weighting scheme is a natural extension.
- Transaction cost model is a flat bps assumption; real costs vary with
  liquidity and trade size.
- No slippage/market-impact model beyond the flat cost assumption.
- Only one in-sample/out-of-sample split point was tested; the
  out-of-sample strength should be checked against other split dates
  (e.g. isolating 2022's rate-hike shock from 2023–2024) before treating
  it as a robust, repeatable effect.
- The dispersion hypothesis was one specific explanation tested and
  rejected — other regime variables (interest rate direction, VIX level,
  sector rotation breadth) were not tested and remain open.

## Stack

Python, pandas, numpy, yfinance, matplotlib.
