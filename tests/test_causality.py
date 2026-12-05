"""No-lookahead checks for indicators, weekly availability, and fills."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from causal_backtest import (  # noqa: E402
    Config,
    RsiThreshold,
    SmaCrossover,
    align_weekly_features,
    assert_execution_causal,
    assert_prefix_stable,
    completed_weeks,
    rsi,
    simulate,
    sma,
)
from causal_backtest.backtest import exchange_sessions  # noqa: E402


def _bars(closes, dates=None, opens=None) -> pd.DataFrame:
    closes = np.asarray(closes, dtype=float)
    if dates is None:
        dates = pd.bdate_range("2024-01-02", periods=len(closes))
    if opens is None:
        opens = closes
    opens = np.asarray(opens, dtype=float)
    high = np.maximum(opens, closes) + 1.0
    low = np.minimum(opens, closes) * 0.99
    return pd.DataFrame(
        {
            "date": pd.to_datetime(dates).strftime("%Y-%m-%d"),
            "open": opens,
            "high": high,
            "low": low,
            "close": closes,
            "volume": np.full(len(closes), 1_000),
        }
    )


def _sessions(start: str, end: str, closes=None) -> pd.DataFrame:
    dates = exchange_sessions(pd.Timestamp(start), pd.Timestamp(end))
    if closes is None:
        closes = np.linspace(100.0, 100.0 + len(dates) - 1.0, len(dates))
    return _bars(closes, dates=dates)


class _ColumnTarget:
    """Test strategy: a precomputed target column, ready on every row."""

    code = "COLUMN"
    description = "Read a target column that the test wrote."

    def __init__(self, column: str = "want"):
        self.column = column

    def prepare(self, bars: pd.DataFrame) -> pd.DataFrame:
        return bars

    def features_ready(self, featured: pd.DataFrame) -> pd.Series:
        return pd.Series(True, index=featured.index)

    def target(self, row):
        value = row[self.column]
        if pd.isna(value):
            return None
        return int(value)


class _CenteredMean:
    """Intentionally peeks two bars ahead. The prefix check must reject it."""

    code = "CENTER"
    description = "Centered mean, used only to prove the lookahead check fires."

    def prepare(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        out["mid"] = out["close"].rolling(5, center=True).mean()
        return out

    def features_ready(self, featured: pd.DataFrame) -> pd.Series:
        return featured["mid"].notna()

    def target(self, row):
        if pd.isna(row["mid"]):
            return None
        return 1 if float(row["mid"]) > float(row["close"]) else 0


class _WeeklyUp:
    code = "WEEK_UP"
    description = "Long after a completed week closes above its open."

    def prepare(self, bars: pd.DataFrame) -> pd.DataFrame:
        weeks, _meta = completed_weeks(bars)
        if len(weeks):
            weeks = weeks.copy()
            weeks["week_up"] = weeks["close"] > weeks["open"]
        return align_weekly_features(bars, weeks, ["week_up"])

    def features_ready(self, featured: pd.DataFrame) -> pd.Series:
        return pd.Series(True, index=featured.index)

    def target(self, row):
        flag = row["week_up"]
        if pd.isna(flag):
            return 0
        return 1 if bool(flag) else 0


class TestIndicators(unittest.TestCase):
    def test_sma_window_and_prefix(self):
        close = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        out = sma(close, 3)
        self.assertTrue(np.isnan(out.iloc[0]))
        self.assertTrue(np.isnan(out.iloc[1]))
        self.assertAlmostEqual(out.iloc[2], 2.0)
        self.assertAlmostEqual(out.iloc[4], 4.0)
        full = sma(close, 3)
        prefix = sma(close.iloc[:4], 3)
        self.assertAlmostEqual(prefix.iloc[-1], full.iloc[3])

    def test_rsi_bounds_and_prefix(self):
        flat = rsi(pd.Series([100.0] * 30), 14)
        self.assertTrue(np.isnan(flat.iloc[13]))
        self.assertAlmostEqual(flat.iloc[14], 50.0)
        rising = rsi(pd.Series(np.arange(1.0, 40.0)), 14)
        self.assertAlmostEqual(rising.iloc[-1], 100.0)
        rng = np.random.default_rng(1)
        close = pd.Series(100.0 + np.cumsum(rng.normal(0.0, 1.0, 80)))
        full = rsi(close, 14)
        for cutoff in (20, 40, 79):
            prefix = rsi(close.iloc[: cutoff + 1], 14)
            self.assertAlmostEqual(prefix.iloc[-1], full.iloc[cutoff])

    def test_strategy_columns_are_prefix_stable(self):
        rng = np.random.default_rng(2)
        closes = 50.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, 90)))
        bars = _bars(closes)
        assert_prefix_stable(bars, SmaCrossover(5, 12), ["sma_fast", "sma_slow"])
        assert_prefix_stable(bars, RsiThreshold(period=8), ["rsi"])

    def test_centered_mean_is_rejected(self):
        closes = np.arange(1.0, 41.0)
        with self.assertRaises(AssertionError):
            assert_prefix_stable(_bars(closes), _CenteredMean(), ["mid"])


class TestWeeklyAvailability(unittest.TestCase):
    def test_incomplete_week_is_not_available_early(self):
        full = _sessions("2026-10-19", "2026-11-06")
        partial = full.loc[full["date"] <= "2026-11-05"].copy()
        _weeks, meta = completed_weeks(partial)
        self.assertEqual(meta["completed_weeks"], 2)
        self.assertIn("2026-11-02", meta["incomplete_weeks"])
        aligned = align_weekly_features(partial, _weeks, [])
        self.assertEqual(aligned.loc[aligned["date"] == "2026-11-02", "week_start"].iloc[0], "2026-10-26")
        self.assertNotEqual(aligned.loc[aligned["date"] == "2026-11-05", "week_start"].iloc[0], "2026-11-02")
        weeks_full, meta_full = completed_weeks(full)
        self.assertEqual(meta_full["completed_weeks"], 3)
        aligned_full = align_weekly_features(full, weeks_full, [])
        self.assertEqual(aligned_full.loc[aligned_full["date"] == "2026-11-06", "week_start"].iloc[0], "2026-11-02")

    def test_week_signal_fills_on_the_next_session(self):
        bars = _sessions("2026-10-19", "2026-11-09")
        featured = _WeeklyUp().prepare(bars)
        _equity, trades = simulate(featured, Config(initial_cash=10_000), strategy=_WeeklyUp())
        buys = [row for row in trades if row["side"] == "BUY"]
        self.assertEqual(len(buys), 1)
        self.assertEqual(buys[0]["signal_date"], "2026-10-23")
        self.assertEqual(buys[0]["date"], "2026-10-26")
        self.assertNotIn("2026-10-23", [row["date"] for row in buys])

    def test_missing_week_confirmation_stays_flat(self):
        bars = _sessions("2026-10-19", "2026-10-30")
        featured = _WeeklyUp().prepare(bars)
        featured["week_up"] = False
        _equity, trades = simulate(featured, Config(), strategy=_ColumnTarget("week_up"))
        self.assertEqual(trades, [])


class TestExecutionCausality(unittest.TestCase):
    def test_close_signal_fills_the_next_open(self):
        bars = _bars([100, 100, 100, 100], opens=[100, 100, 110, 120])
        bars["want"] = [0, 1, 1, 1]
        _equity, trades = simulate(bars, Config(), strategy=_ColumnTarget("want"))
        buys = [row for row in trades if row["side"] == "BUY"]
        self.assertEqual(len(buys), 1)
        self.assertEqual(buys[0]["signal_date"], bars.iloc[1]["date"])
        self.assertEqual(buys[0]["date"], bars.iloc[2]["date"])
        self.assertAlmostEqual(buys[0]["fill_price"], 110.0)

    def test_last_close_has_no_fill(self):
        bars = _bars([100, 100, 100, 100])
        bars["want"] = [0, 0, 0, 1]
        _equity, trades = simulate(bars, Config(), strategy=_ColumnTarget("want"))
        self.assertEqual(trades, [])

    def test_future_bars_do_not_change_past_equity(self):
        rng = np.random.default_rng(3)
        closes = 40.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, 100)))
        bars = _bars(closes)
        strategy = SmaCrossover(4, 10)
        assert_execution_causal(bars, strategy, Config(initial_cash=5_000, commission_bps=1, slippage_bps=2))
        mutated = bars.copy()
        mutated.loc[mutated.index[-15] :, ["open", "high", "low", "close"]] *= 1.4
        full = strategy.prepare(bars)
        changed = strategy.prepare(mutated)
        cutoff = len(bars) - 16
        self.assertAlmostEqual(full.iloc[cutoff]["sma_fast"], changed.iloc[cutoff]["sma_fast"])
        self.assertEqual(strategy.target(full.iloc[cutoff]), strategy.target(changed.iloc[cutoff]))


if __name__ == "__main__":
    unittest.main()
