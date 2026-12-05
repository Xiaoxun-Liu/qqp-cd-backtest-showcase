"""Run the SMA crossover example on synthetic prices and save an equity chart.

The chart and the metrics file are synthetic test output. They are not market
results and they are not a recommendation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from causal_backtest import Config, SmaCrossover, run_comparison  # noqa: E402
from make_synthetic_prices import (  # noqa: E402
    DEFAULT_END,
    DEFAULT_SEED,
    DEFAULT_START,
    DEFAULT_SYMBOL,
    make_prices,
    read_prices,
)

HERE = Path(__file__).resolve().parent


def plot_equity(comparison, path: Path, fast: int, slow: int, fee_bps: float, slippage_bps: float) -> None:
    curves = {
        comparison.buy_and_hold.code: (comparison.buy_and_hold, "Buy and hold", "#4C78A8", 1.7),
        comparison.dca.code: (comparison.dca, "DCA, same starting cash", "#F58518", 1.7),
        comparison.strategy.code: (comparison.strategy, f"SMA {fast}/{slow}", "#2E7D32", 2.3),
    }
    fig, ax = plt.subplots(figsize=(11.4, 6.3))
    for _code, (run, label, color, width) in curves.items():
        ax.plot(
            pd.to_datetime(run.equity["date"]),
            run.equity["equity"],
            label=label,
            color=color,
            linewidth=width,
        )
    ax.set_title(
        "causal-backtest showcase: SMA crossover vs buy-and-hold and DCA\n"
        f"Synthetic prices only. Next-open fills, {fee_bps:g} bp commission, "
        f"{slippage_bps:g} bp slippage."
    )
    ax.set_ylabel("Portfolio value (same starting cash)")
    ax.set_xlabel("Session")
    ax.grid(alpha=0.28)
    ax.legend(frameon=False, loc="upper left")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def metrics_payload(comparison, args, symbol: str, sessions: int) -> dict:
    def book(run):
        return {"code": run.code, "description": run.description, **run.metrics}

    return {
        "data_class": "SYNTHETIC_TEST_ONLY",
        "disclaimer": "Seeded synthetic prices on NYSE session dates. Not market data and not a recommendation.",
        "symbol": symbol,
        "sessions": sessions,
        "seed": args.seed,
        "start": args.start,
        "end": args.end,
        "strategy": f"SMA_{args.fast}_{args.slow}",
        "costs": {
            "initial_cash": args.cash,
            "commission_bps": args.fee_bps,
            "slippage_bps": args.slippage_bps,
        },
        "window": {"start": comparison.window_start, "end": comparison.window_end},
        "buy_and_hold": book(comparison.buy_and_hold),
        "dca": book(comparison.dca),
        "sma_crossover": book(comparison.strategy),
    }


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the synthetic SMA crossover example.")
    parser.add_argument("--input", default=None, help="Optional JSON from make_synthetic_prices.py")
    parser.add_argument("--symbol", default=DEFAULT_SYMBOL)
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--fast", type=int, default=20)
    parser.add_argument("--slow", type=int, default=50)
    parser.add_argument("--cash", type=float, default=10_000.0)
    parser.add_argument("--fee-bps", type=float, default=1.0)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--chart", default=str(HERE / "equity_curve.png"))
    parser.add_argument("--metrics", default=str(HERE / "example_metrics.json"))
    args = parser.parse_args()

    if args.input:
        prices = read_prices(Path(args.input), args.symbol)
    else:
        prices = make_prices(args.start, args.end, args.seed, args.symbol)
    comparison = run_comparison(
        prices,
        SmaCrossover(args.fast, args.slow),
        Config(
            initial_cash=args.cash,
            commission_bps=args.fee_bps,
            slippage_bps=args.slippage_bps,
        ),
    )
    chart_path = Path(args.chart)
    metrics_path = Path(args.metrics)
    plot_equity(comparison, chart_path, args.fast, args.slow, args.fee_bps, args.slippage_bps)
    payload = _json_ready(metrics_payload(comparison, args, args.symbol, len(prices)))
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"window {comparison.window_start} through {comparison.window_end}")
    for run in (comparison.strategy, comparison.buy_and_hold, comparison.dca):
        metrics = run.metrics
        print(
            f"{run.code:16} ending {metrics['ending_value']:12.2f}  "
            f"return {metrics['total_return_pct']:8.2f}%  "
            f"maxDD {metrics['max_drawdown_pct']:8.2f}%  "
            f"sharpe {metrics['sharpe_rf0']}"
        )
    print(f"chart {_display_path(chart_path)}")
    print(f"metrics {_display_path(metrics_path)}")


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(Path.cwd()))
    except ValueError:
        return path.name


if __name__ == "__main__":
    main()
