# Does 12–1 momentum survive trading costs?

A monthly portfolio bought the eight strongest and sold short the eight weakest stocks in a fixed universe of 42 US-listed equities. From January 2015 through December 2024, **$1 grew to $1.10 after costs**. Removing fees raised it to $1.25. The largest loss came from the short positions.

[Interactive report](results/report.html) · [Results by period](results/summary.csv) · [Sensitivity tests](results/sensitivity.csv) · [All 120 rebalances](results/orders.csv) · [Project cover](results/momentum-cover.png)

To explore the report, download `results/report.html` and open it locally in a browser. It works offline. Switch between growth and drawdown, compare periods, or select a rebalance to see the rankings behind the trades.

![Long–short momentum over 2015–2024, with 10.12% cumulative return after costs and 25.21% with no costs](results/momentum-cover.png)

## What the backtest found

| 5 Jan 2015 – 31 Dec 2024 | Total return | CAGR | Annual volatility | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|---:|
| Momentum after costs | 10.12% | 0.97% | 23.93% | 0.16 | −59.55% |
| Momentum without costs | 25.21% | 2.28% | 23.88% | 0.21 | −58.27% |
| SPY buy and hold | 245.82% | 13.24% | 17.61% | 0.79 | −33.72% |

SPY shows what owning the broad market returned over the same dates. It carries different risk from a portfolio targeting equal long and short dollar exposure. Daily net strategy returns had a correlation of just 0.039 with SPY.

![Growth of one dollar for net momentum, a zero-cost simulation and SPY, with the strategy drawdown below](results/performance.png)

**Where did the drawdown come from?** From the peak on 13 October 2020 to the trough on 23 March 2023, short holdings lost 64.41% of peak capital. Long holdings added 6.65% and fees took 1.79%. Those contributions sum to the 59.55% decline. The portfolio remained below its peak at the end of 2024.

**How much did trading matter?** Rebalancing daily increased annual turnover from 12.8× to 64.9× capital and reduced cumulative net return to −36.09%. Monthly trading saved money, but the result remained sensitive to plausible changes in the cost assumptions.

| One change from the monthly baseline | Total return | Sharpe | Holdout Sharpe |
|---|---:|---:|---:|
| Baseline, 10 bps per dollar traded | 10.12% | 0.16 | 0.26 |
| No trading or borrow fees | 25.21% | 0.21 | 0.32 |
| Raise trading cost to 25 bps | −9.24% | 0.08 | 0.20 |
| Add 1% annual short borrow | −0.46% | 0.12 | 0.22 |
| Rebalance daily | −36.09% | −0.08 | 0.16 |
| Use a 126-session lookback, still skip 21 | 43.26% | 0.27 | 0.52 |
| Size each leg by inverse 63-session volatility | 4.61% | 0.14 | 0.33 |

The six-month lookback did better in this comparison. Selecting it after seeing the results would require a fresh test on unseen data.

## Did the signal predict returns?

For each completed holding period, the study compares all 42 stocks’ momentum ranks with their subsequent return ranks, measured from one execution close to the next. The mean Spearman rank correlation (information coefficient) was **0.027** over 119 periods. Its approximate 95% interval was **−0.024 to 0.080**. This sample leaves considerable uncertainty about the sign of the effect.

The interval uses 5,000 circular block bootstrap samples of three consecutive months at a time, with seed 42. The final open position contributes to portfolio performance, but has no next fill for this diagnostic. The [monthly observations](results/intervals.csv) contain the decision and execution dates.

The original project asked whether dispersion might explain better results in later years. Net Sharpe increased from **0.11 in 2015–2021** to **0.26 in 2022–2024**. Annual net returns in the later period were **+22.84%, −31.78%, +32.26%**. The aggregate masks substantial swings.

- The correlation of 21-session dispersion with trailing 126-session Sharpe was **0.017**. These windows overlap.
- The correlation of dispersion known at each decision with the next holding period’s net return was **−0.001**. Dispersion is the trailing average of daily cross-sectional return standard deviations.

Neither measure provides much evidence of a linear relationship here. The 2022–2024 holdout was examined in the earlier project, so it is a historical comparison and cannot serve as a fresh validation sample.

## Reproduce the study

Use Python 3.10+ from the repository root. The reference run used Python 3.12, NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8.

```bash
python -m pip install -r requirements.txt
python -m src --save-prices data/prices.csv
```

Open `outputs/archive/report.html`. The first run downloads the **Adj Close** field from [a pinned revision of the EPFL ADA price archive](https://github.com/epfl-ada/Congressional-Stock-Trading-Behavior/tree/46a90588e0e2d4859f680a4de7fc129735af6809/data/stock_dataset/stocks), which [documents Yahoo Finance as the source](https://github.com/epfl-ada/Congressional-Stock-Trading-Behavior/blob/46a90588e0e2d4859f680a4de7fc129735af6809/README.md). Only derived results are committed here. Compare the price panel fingerprint with [run.json](results/run.json) to check the inputs.

```bash
# Repeat offline from a saved panel, or change one assumption
python -m src --csv data/prices.csv
python -m src --csv data/prices.csv --borrow-bps 100 --output outputs/borrow

# Optional fresh Yahoo download. Historical adjustments may change.
python -m pip install yfinance
python -m src --source yahoo --end 2025-12-31

# Network-free smoke test with explicitly simulated prices
python -m src --source synthetic
python -m src --help
```

CSV inputs need a `Date` column (YYYY-MM-DD) and one adjusted-close column per [ticker](src/research.py), including SPY. Supply 15 months before the requested start for signal history. The default panel spans 1 October 2013 through 31 December 2024. The loader rejects duplicate dates, missing quotes, invalid prices and major gaps. A session absent for the entire universe can still escape detection. A failed download stops the run.

## Portfolio accounting

1. **Signal.** On the first trading day of each month, rank stocks by $P_{t-21}/P_{t-252}-1$. Break ties alphabetically. Exclude SPY. Equal-weight each side at 100% of pre-fee equity, for 200% gross exposure at sizing.
2. **Execution.** Decide at close $t$, fill at close $t+1$. The old positions earn the return into that close. The new positions first earn the return from $t+1$ to $t+2$. The first signal was 2 January 2015 and the first fill was 5 January. The benchmark starts at that same fill close.
3. **Holdings.** Mark positions to market between trades. Weights drift, so even unchanged rankings can require trades at the next rebalance. Dollar neutrality at sizing does not imply beta neutrality. The final book is marked to market with no forced sale.
4. **Costs.** Charge 10 bps on the absolute dollar value bought and sold, including opening trades. The opening $2 of gross trades per $1 of capital costs 0.20%. Borrow defaults to zero and accrues on the prior short balance at the annual rate divided by 252. Cash and short proceeds earn zero. A separate simulation with both fees removed measures the effect of costs on future sizing.
5. **Evaluation.** Annualize using 252 sessions and a zero risk-free rate. The split date belongs only to the design period. Rebase each slice to one, preserve positions across the split and include initial capital in the drawdown calculation. Holding-period net returns include the opening fee and end immediately before the next fee.

The [daily ledger](results/daily.csv) separates long and short contributions, turnover, trading costs, borrow and exposures. In [summary.csv](results/summary.csv), gross statistics compound daily P&L before fees on the **actual** positions. The separate “No costs” rows rerun the entire portfolio. Those values differ slightly because fees affect future position sizes.

## Verification

```bash
python -m unittest discover -v
# Optional independent replication after saving the default archive prices
MOMENTUM_PRICES=data/prices.csv python -m unittest tests.test_replication -v
```

The offline tests cover timing, missing data, turnover, cash flows, split boundaries, future-price changes, rank diagnostics and report generation. The [independent replication](tests/test_replication.py) calculates monthly share counts and cash directly, then checks every session’s equity and traded notional against the engine.

### What changed from the first version

The earlier simulation credited positions with the move into their entry close, held weights constant between rebalances and reused cumulative wealth when reporting a later slice. This version corrects those three issues, removes overlap at the split and loads pre-2015 history. It preserves all **42** stocks in the original code. The earlier README counted 41. These methodological and data changes make the two sets of figures different experiments.

### Limits

The fixed universe reflects hindsight and can suffer from survivorship bias. The model assumes fractional positions, available stock borrow and fills at adjusted closing prices. It omits liquidity limits, market impact, recalls, collateral constraints and taxes. The next useful test would use point-in-time membership, delisting returns and historical borrow rates with the rules frozen in advance.
