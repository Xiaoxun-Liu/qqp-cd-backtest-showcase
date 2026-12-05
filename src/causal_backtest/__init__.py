"""Causal daily backtests with next-open fills."""

from causal_backtest.backtest import (
    BUY_AND_HOLD,
    DCA,
    Comparison,
    Config,
    RunResult,
    align_weekly_features,
    completed_weeks,
    performance,
    run_comparison,
    simulate,
    validate_bars,
)
from causal_backtest.causality import assert_execution_causal, assert_prefix_stable
from causal_backtest.indicators import rsi, sma
from causal_backtest.strategies import RsiThreshold, SmaCrossover, Strategy, resolve_signal

__all__ = [
    "BUY_AND_HOLD",
    "DCA",
    "Comparison",
    "Config",
    "RsiThreshold",
    "RunResult",
    "SmaCrossover",
    "Strategy",
    "align_weekly_features",
    "assert_execution_causal",
    "assert_prefix_stable",
    "completed_weeks",
    "performance",
    "resolve_signal",
    "rsi",
    "run_comparison",
    "simulate",
    "sma",
    "validate_bars",
]
