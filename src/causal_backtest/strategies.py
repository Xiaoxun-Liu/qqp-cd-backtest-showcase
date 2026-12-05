"""Strategy interface and two generic examples.

A strategy sees a completed session and returns the position it wants.
The engine fills that decision at the next session's open.

`target` returns:
- `1` to be long,
- `0` to be flat,
- `None` to keep the position already held.

Positions are long-only and unlevered: the account is either fully invested
or fully in cash. There is no short sale and no borrowed money.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd

from causal_backtest.indicators import rsi, sma


class Strategy(Protocol):
    """Object the engine knows how to run.

    `prepare` may add columns. A column at row t may depend only on bars
    at rows 0..t. `features_ready` is true on rows where those columns are
    defined. `target` reads a single row and returns 1, 0, or None.
    """

    code: str
    description: str

    def prepare(self, bars: pd.DataFrame) -> pd.DataFrame: ...

    def features_ready(self, featured: pd.DataFrame) -> pd.Series: ...

    def target(self, row: Mapping[str, Any]) -> int | None: ...


def resolve_signal(*, entry: bool, exit_signal: bool) -> int | None:
    """Collapse an entry flag and an exit flag into one target.

    When both are true on the same completed bar, the result is flat.
    Leaving the market wins over entering it.
    """
    if exit_signal:
        return 0
    if entry:
        return 1
    return None


def _finite(value: object) -> bool:
    try:
        return bool(np.isfinite(float(value)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


@dataclass
class SmaCrossover:
    """Hold when the fast average is above the slow average.

    Both averages are simple moving averages of the completed close.
    Once both are defined, every bar states a desired position, so the
    account switches between fully long and fully flat.
    """

    fast: int = 20
    slow: int = 50

    def __post_init__(self) -> None:
        if self.fast < 1 or self.slow <= self.fast:
            raise ValueError("require 1 <= fast < slow")

    @property
    def code(self) -> str:
        return f"SMA_{self.fast}_{self.slow}"

    @property
    def description(self) -> str:
        return (
            f"Long when SMA({self.fast}) is above SMA({self.slow}); otherwise flat. "
            "The decision uses the completed close and fills at the next open."
        )

    def prepare(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        out["sma_fast"] = sma(out["close"], self.fast)
        out["sma_slow"] = sma(out["close"], self.slow)
        return out

    def features_ready(self, featured: pd.DataFrame) -> pd.Series:
        return featured["sma_fast"].notna() & featured["sma_slow"].notna()

    def target(self, row: Mapping[str, Any]) -> int | None:
        fast = row["sma_fast"]
        slow = row["sma_slow"]
        if not (_finite(fast) and _finite(slow)):
            return None
        return 1 if float(fast) > float(slow) else 0


@dataclass
class RsiThreshold:
    """Enter when RSI is at or below `oversold`, exit when it is at or above `overbought`.

    Between the two thresholds the previous position is kept (`None`).
    If a bar satisfies both flags, `resolve_signal` returns flat.
    """

    period: int = 14
    oversold: float = 30.0
    overbought: float = 70.0

    def __post_init__(self) -> None:
        if self.period < 1:
            raise ValueError("period must be positive")
        if not (0.0 <= self.oversold <= 100.0 and 0.0 <= self.overbought <= 100.0):
            raise ValueError("RSI thresholds must lie in [0, 100]")

    @property
    def code(self) -> str:
        return f"RSI_{self.period}_{self.oversold:g}_{self.overbought:g}"

    @property
    def description(self) -> str:
        return (
            f"Long when RSI({self.period}) is at or below {self.oversold:g}; "
            f"flat when it is at or above {self.overbought:g}; hold in between. "
            "A same-bar conflict resolves to flat."
        )

    def prepare(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        out["rsi"] = rsi(out["close"], self.period)
        return out

    def features_ready(self, featured: pd.DataFrame) -> pd.Series:
        return featured["rsi"].notna()

    def target(self, row: Mapping[str, Any]) -> int | None:
        value = row["rsi"]
        if not _finite(value):
            return None
        reading = float(value)
        return resolve_signal(
            entry=reading <= self.oversold,
            exit_signal=reading >= self.overbought,
        )
