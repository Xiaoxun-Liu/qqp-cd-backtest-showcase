"""Checks that a strategy does not read the future.

`assert_prefix_stable` recomputes features on truncated histories. A causal
column at index t is identical whether or not bars after t exist.
`assert_execution_causal` applies the same idea to fills, cash, and equity.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from causal_backtest.backtest import Config, simulate
from causal_backtest.strategies import Strategy


def assert_prefix_stable(
    bars: pd.DataFrame,
    strategy: Strategy,
    columns: Sequence[str],
    cutoffs: Sequence[int] | None = None,
) -> None:
    """Raise AssertionError if a feature or target at t changes once later bars exist."""
    frame = bars.reset_index(drop=True)
    n = len(frame)
    if n < 3:
        raise ValueError("need at least three bars")
    full = strategy.prepare(frame.copy()).reset_index(drop=True)
    if len(full) != n:
        raise AssertionError("prepare() changed the number of bars")
    for col in columns:
        if col not in full.columns:
            raise AssertionError(f"prepare() did not create column {col}")
    chosen = list(cutoffs) if cutoffs is not None else _default_cutoffs(n)
    for cutoff in chosen:
        if cutoff < 0 or cutoff >= n:
            raise ValueError(f"cutoff {cutoff} is outside 0..{n - 1}")
        prefix = strategy.prepare(frame.iloc[: cutoff + 1].copy()).reset_index(drop=True)
        if len(prefix) != cutoff + 1:
            raise AssertionError("prepare() changed the prefix length")
        for col in columns:
            left = prefix.iloc[-1][col]
            right = full.iloc[cutoff][col]
            if not _same(left, right):
                raise AssertionError(
                    f"{col} at index {cutoff} is {left!r} on the prefix and {right!r} on the full series"
                )
        left_target = strategy.target(prefix.iloc[-1])
        right_target = strategy.target(full.iloc[cutoff])
        if left_target != right_target:
            raise AssertionError(
                f"target at index {cutoff} is {left_target!r} on the prefix and {right_target!r} on the full series"
            )


def assert_execution_causal(
    bars: pd.DataFrame,
    strategy: Strategy,
    config: Config | None = None,
    cutoffs: Sequence[int] | None = None,
) -> None:
    """Raise if equity or trades on or before T change when bars after T are included."""
    config = config or Config()
    frame = bars.reset_index(drop=True)
    full = strategy.prepare(frame.copy()).reset_index(drop=True)
    ready = np.asarray(strategy.features_ready(full), dtype=bool)
    if ready.shape[0] != len(full) or not ready.any():
        raise AssertionError("features_ready() did not mark a usable prefix")
    first_ready = int(np.flatnonzero(ready)[0])
    start_idx = first_ready + 1
    if start_idx >= len(full) - 1:
        raise ValueError("series is too short to test execution causality")
    start_date = _date_text(full.iloc[start_idx]["date"])
    end_date = _date_text(full.iloc[-1]["date"])
    full_eq, full_trades = simulate(
        full,
        _window_config(config, start_date, end_date),
        strategy=strategy,
    )
    n = len(full)
    if cutoffs is None:
        mid = start_idx + (n - 1 - start_idx) // 2
        chosen = [mid, n - 1]
    else:
        chosen = list(cutoffs)
    for cutoff in chosen:
        if cutoff <= start_idx or cutoff >= n:
            raise ValueError(f"cutoff {cutoff} is outside the testable range")
        prefix_bars = frame.iloc[: cutoff + 1].copy()
        prefix = strategy.prepare(prefix_bars).reset_index(drop=True)
        prefix_end = _date_text(prefix.iloc[-1]["date"])
        equity, trades = simulate(
            prefix,
            _window_config(config, start_date, prefix_end),
            strategy=strategy,
        )
        sliced = full_eq.loc[full_eq["date"] <= prefix_end].reset_index(drop=True)
        equity = equity.reset_index(drop=True)
        if not sliced["date"].equals(equity["date"]):
            raise AssertionError(f"equity dates diverged at cutoff {cutoff}")
        for col in ("equity", "cash", "shares", "exposure"):
            if not np.allclose(
                sliced[col].to_numpy(dtype=float),
                equity[col].to_numpy(dtype=float),
                rtol=1e-10,
                atol=1e-8,
            ):
                raise AssertionError(f"{col} changed when bars after cutoff {cutoff} were included")
        left = [_trade_key(row) for row in trades]
        right = [_trade_key(row) for row in full_trades if row["date"] <= prefix_end]
        if left != right:
            raise AssertionError(f"trades changed when bars after cutoff {cutoff} were included")


def _window_config(config: Config, start: str, end: str) -> Config:
    return Config(
        initial_cash=config.initial_cash,
        commission_bps=config.commission_bps,
        slippage_bps=config.slippage_bps,
        first_trade_date=start,
        last_trade_date=end,
    )


def _default_cutoffs(n: int) -> list[int]:
    raw = [n // 5, n // 2, (3 * n) // 4, n - 1]
    return sorted({c for c in raw if 0 <= c < n})


def _date_text(value: object) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _trade_key(row: dict) -> tuple:
    quantity = None if row["quantity"] is None else round(float(row["quantity"]), 8)
    fill = None if row["fill_price"] is None else round(float(row["fill_price"]), 8)
    return (row["date"], row["side"], quantity, fill, row["signal_date"])


def _same(left: object, right: object) -> bool:
    left_missing = pd.isna(left)
    right_missing = pd.isna(right)
    if isinstance(left_missing, (bool, np.bool_)) and isinstance(right_missing, (bool, np.bool_)):
        if bool(left_missing) and bool(right_missing):
            return True
        if bool(left_missing) or bool(right_missing):
            return False
    if isinstance(left, (bool, np.bool_)) or isinstance(right, (bool, np.bool_)):
        return bool(left) == bool(right)
    try:
        return bool(np.isclose(float(left), float(right), rtol=1e-11, atol=1e-11))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return left == right
