"""Build a synthetic daily OHLCV series on real NYSE session dates.

The path is a seeded random walk with a slow seasonal swing. It is labeled
test data. It is not a market price, and it is not linked to a listed product.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from causal_backtest.backtest import exchange_sessions, validate_bars

DEFAULT_START = "2018-01-02"
DEFAULT_END = "2024-12-31"
DEFAULT_SEED = 4
DEFAULT_SYMBOL = "SYNTH"


def make_prices(
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    seed: int = DEFAULT_SEED,
    symbol: str = DEFAULT_SYMBOL,
) -> pd.DataFrame:
    """Return one synthetic OHLCV frame indexed in time order."""
    sessions = exchange_sessions(pd.Timestamp(start), pd.Timestamp(end))
    if len(sessions) < 3:
        raise ValueError("date range does not cover three NYSE sessions")
    rng = np.random.default_rng(seed)
    count = len(sessions)
    step = np.arange(count, dtype=float)
    # Drift plus a random walk. The swing is small next to the noise so an
    # SMA crossover is an ordinary example, not a path built for it to win.
    drift = 0.00025 * step
    cycle = 0.04 * np.sin(2.0 * np.pi * step / 210.0)
    noise = np.cumsum(rng.normal(0.0, 0.012, count))
    close = np.exp(np.log(50.0) + drift + cycle + noise)
    gap = rng.normal(0.0, 0.002, count)
    open_px = np.empty(count, dtype=float)
    open_px[0] = close[0] * np.exp(gap[0])
    open_px[1:] = close[:-1] * np.exp(gap[1:])
    high = np.maximum(open_px, close) * (1.0 + rng.uniform(0.001, 0.012, count))
    low = np.minimum(open_px, close) * (1.0 - rng.uniform(0.001, 0.012, count))
    volume = rng.integers(100_000, 2_000_000, count)
    frame = pd.DataFrame(
        {
            "date": sessions.strftime("%Y-%m-%d"),
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume.astype(int),
            "symbol": symbol,
        }
    )
    validate_bars(frame)
    return frame


def write_prices(frame: pd.DataFrame, path: Path, symbol: str = DEFAULT_SYMBOL) -> None:
    """Write `{symbol: [bar, ...]}` JSON. Volume is an int; dates are strings."""
    rows = []
    for record in frame.drop(columns=["symbol"], errors="ignore").to_dict(orient="records"):
        rows.append(
            {
                "date": str(record["date"]),
                "open": float(record["open"]),
                "high": float(record["high"]),
                "low": float(record["low"]),
                "close": float(record["close"]),
                "volume": int(record["volume"]),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({symbol: rows}), encoding="utf-8")


def read_prices(path: Path, symbol: str | None = None) -> pd.DataFrame:
    """Read a JSON object of symbol -> bars, or a single-symbol file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError("expected a JSON object of symbol -> bars")
    key = symbol or next(iter(payload))
    if key not in payload:
        raise ValueError(f"symbol {key} is not in {path.name}")
    frame = pd.DataFrame(payload[key])
    frame["symbol"] = key
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Write synthetic NYSE-session OHLCV.")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--symbol", default=DEFAULT_SYMBOL)
    parser.add_argument(
        "--output",
        default="examples/synthetic_prices.json",
        help="Destination JSON path",
    )
    args = parser.parse_args()
    frame = make_prices(args.start, args.end, args.seed, args.symbol)
    destination = Path(args.output)
    write_prices(frame, destination, args.symbol)
    print(
        f"Wrote {len(frame)} synthetic {args.symbol} sessions "
        f"({frame.iloc[0]['date']} through {frame.iloc[-1]['date']}) to {destination}"
    )


if __name__ == "__main__":
    main()
