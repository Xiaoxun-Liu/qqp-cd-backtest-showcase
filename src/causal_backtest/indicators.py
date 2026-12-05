"""Causal price indicators.

Every value at index t is a function of closes at indexes 0..t only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(close: pd.Series, window: int) -> pd.Series:
    """Simple moving average. The first `window - 1` values are missing."""
    if window < 1:
        raise ValueError("window must be positive")
    return close.astype(float).rolling(window, min_periods=window).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder relative strength index.

    The first reading is at index `period` (one extra bar beyond `period`
    because the calculation starts from close-to-close changes). Flat changes
    produce 50. A streak of gains with no losses produces 100.
    """
    if period < 1:
        raise ValueError("period must be positive")
    values = close.astype(float).to_numpy()
    out = np.full(values.shape, np.nan, dtype=float)
    if len(values) <= period:
        return pd.Series(out, index=close.index, name="rsi")
    delta = np.diff(values)
    gain = np.clip(delta, 0.0, None)
    loss = np.clip(-delta, 0.0, None)
    avg_gain = float(gain[:period].mean())
    avg_loss = float(loss[:period].mean())
    out[period] = _rsi_from_averages(avg_gain, avg_loss)
    for i in range(period, len(delta)):
        avg_gain = (avg_gain * (period - 1) + float(gain[i])) / period
        avg_loss = (avg_loss * (period - 1) + float(loss[i])) / period
        out[i + 1] = _rsi_from_averages(avg_gain, avg_loss)
    return pd.Series(out, index=close.index, name="rsi")


def _rsi_from_averages(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0.0 and avg_gain == 0.0:
        return 50.0
    if avg_loss == 0.0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))
