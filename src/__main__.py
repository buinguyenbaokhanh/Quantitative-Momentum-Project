"""Run from the repository root with python -m src --help."""

import argparse
from pathlib import Path

from .archive import fetch_archive
from .data_loader import fetch_price_data, generate_synthetic_data, load_prices_csv
from .report import write_report
from .research import Config, TICKERS, run_study

ROOT = Path(__file__).resolve().parents[1]


def parser():
    cli = argparse.ArgumentParser(description="Reproduce the 12–1 momentum experiment.")
    data = cli.add_mutually_exclusive_group()
    data.add_argument("--source", choices=("archive", "yahoo", "synthetic"), default="archive",
                      help="Pinned archive (default), live Yahoo, or simulated test prices")
    data.add_argument("--csv", type=Path, help="Local adjusted closes, including 15 months of history")
    cli.add_argument("--save-prices", type=Path, help="Write validated prices for offline reruns")
    cli.add_argument("--output", type=Path, help="Report folder (default: outputs/<source>)")
    cli.add_argument("--start", default=Config.start, help="First eligible decision, inclusive")
    cli.add_argument("--end", default=Config.end, help="Final session, inclusive")
    cli.add_argument("--split", default=Config.split, help="Last design date, inclusive")
    cli.add_argument("--side", type=int, default=Config.side, help="Number of stocks per leg")
    cli.add_argument("--lag", type=int, default=Config.lag, help="Sessions from signal to close fill")
    cli.add_argument("--cost-bps", type=float, default=Config.cost_bps, help="Bps per dollar traded")
    cli.add_argument("--borrow-bps", type=float, default=Config.borrow_bps, help="Annual short fee in bps")
    cli.add_argument("--seed", type=int, default=42, help="Synthetic price seed")
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    source = "csv" if args.csv else args.source
    out = args.output or ROOT / "outputs" / source
    try:
        config = Config(args.start, args.split, args.end, args.side, args.lag,
                        args.cost_bps, args.borrow_bps)
        request = TICKERS, config.history_start, config.end
        if source == "csv":
            prices = load_prices_csv(args.csv, *request)
        elif source == "synthetic":
            print("SYNTHETIC TEST ONLY · These are simulated prices.")
            prices = generate_synthetic_data(*request, seed=args.seed)
        elif source == "yahoo":
            prices = fetch_price_data(*request)
        else:
            if config.end > "2024-12-31" or config.history_start < "2013-01-02":
                raise ValueError("Archive supports full-universe history from 2013-01-02 to 2024-12-31. "
                                 "Use --source yahoo or --csv for other dates.")
            prices = fetch_archive(*request)
        if args.save_prices:
            args.save_prices.parent.mkdir(parents=True, exist_ok=True)
            prices.to_csv(args.save_prices, date_format="%Y-%m-%d")
        study = run_study(prices, config)
        write_report(out, study, prices, source, args.seed)
    except ImportError as exc:
        cli.error(f"{exc}. Install yfinance to use --source yahoo.")
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
    print(f"\n{source.upper()} · {len(prices.columns)-1} stocks + SPY · {len(study.targets)} fills")
    fields = ["period", "portfolio", "total_return", "cagr", "sharpe_ratio", "max_drawdown"]
    print(study.summary[fields].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nOpen {out / 'report.html'}")


if __name__ == "__main__":
    main()
