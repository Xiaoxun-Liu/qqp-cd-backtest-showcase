"""Accounting, costs, benchmarks, and bar validation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from causal_backtest import (  # noqa: E402
    Config,
    RsiThreshold,
    SmaCrossover,
    performance,
    resolve_signal,
    run_comparison,
    simulate,
    validate_bars,
)
from make_synthetic_prices import make_prices  # noqa: E402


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


class _Flags:
    code = "FLAGS"
    description = "Entry and exit flags. A conflict resolves to flat."

    def prepare(self, bars: pd.DataFrame) -> pd.DataFrame:
        return bars

    def features_ready(self, featured: pd.DataFrame) -> pd.Series:
        return pd.Series(True, index=featured.index)

    def target(self, row):
        return resolve_signal(entry=bool(row["entry"]), exit_signal=bool(row["exit_signal"]))


class TestValidation(unittest.TestCase):
    def test_gap_is_reported_and_not_filled(self):
        bars = _bars([100, 101, 102], dates=["2026-11-02", "2026-11-04", "2026-11-05"])
        valid, quality = validate_bars(bars)
        self.assertEqual(len(valid), 3)
        self.assertIn("2026-11-03", quality["missing_exchange_sessions"])

    def test_duplicate_dates_rejected(self):
        bars = _bars([100, 101, 102])
        bars.loc[2, "date"] = bars.loc[1, "date"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_bars(bars, strict_calendar=False)

    def test_ohlc_containment_rejected(self):
        bars = _bars([100, 101, 102])
        bars.loc[1, "high"] = 90
        with self.assertRaisesRegex(ValueError, "OHLC"):
            validate_bars(bars, strict_calendar=False)

    def test_non_exchange_date_rejected(self):
        bars = _bars([100, 101], dates=["2026-11-06", "2026-11-07"])
        with self.assertRaisesRegex(ValueError, "non-exchange"):
            validate_bars(bars)

    def test_negative_cash_and_costs_rejected(self):
        with self.assertRaisesRegex(ValueError, "initial_cash"):
            Config(initial_cash=0)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            Config(slippage_bps=-1)


class TestCostsAndBenchmarks(unittest.TestCase):
    def test_buy_and_hold_mark_and_costs(self):
        bars = _bars([100, 101, 102, 103, 104])
        plain, trades = simulate(bars, Config(initial_cash=10_000), benchmark="BUY_AND_HOLD")
        costly, _costly_trades = simulate(
            bars,
            Config(initial_cash=10_000, commission_bps=10, slippage_bps=10),
            benchmark="BUY_AND_HOLD",
        )
        self.assertAlmostEqual(plain.iloc[-1]["equity"], 10_400.0)
        self.assertEqual(len(trades), 1)
        self.assertAlmostEqual(trades[0]["fill_price"], 100.0)
        self.assertLess(costly.iloc[-1]["equity"], plain.iloc[-1]["equity"])
        metrics = performance(plain, trades, 10_000)
        self.assertAlmostEqual(metrics["total_return_pct"], 4.0)
        self.assertEqual(metrics["max_drawdown_pct"], 0.0)
        self.assertIsNone(metrics["closed_win_rate_pct"])
        self.assertEqual(metrics["sell_orders"], 0)

    def test_slippage_moves_the_fill_against_the_book(self):
        bars = _bars([100, 100, 100, 100])
        bars["entry"] = [True, False, False, False]
        bars["exit_signal"] = [False, True, False, False]
        _equity, trades = simulate(bars, Config(slippage_bps=100), strategy=_Flags())
        self.assertAlmostEqual(trades[0]["fill_price"], 101.0)
        self.assertAlmostEqual(trades[1]["fill_price"], 99.0)
        self.assertEqual(trades[0]["side"], "BUY")
        self.assertEqual(trades[1]["side"], "SELL")
        self.assertLess(trades[1]["signal_date"], trades[1]["date"])

    def test_round_trip_costs_reduce_flat_prices(self):
        bars = _bars([100, 100, 100, 100])
        bars["entry"] = [True, False, False, False]
        bars["exit_signal"] = [False, True, False, False]
        free, _free_trades = simulate(bars, Config(initial_cash=10_000), strategy=_Flags())
        paid, _paid_trades = simulate(
            bars,
            Config(initial_cash=10_000, commission_bps=10, slippage_bps=10),
            strategy=_Flags(),
        )
        self.assertAlmostEqual(free.iloc[-1]["equity"], 10_000.0)
        self.assertLess(paid.iloc[-1]["equity"], free.iloc[-1]["equity"])

    def test_exit_wins_when_entry_and_exit_conflict(self):
        self.assertEqual(resolve_signal(entry=True, exit_signal=True), 0)
        self.assertEqual(resolve_signal(entry=True, exit_signal=False), 1)
        self.assertEqual(resolve_signal(entry=False, exit_signal=False), None)
        conflict = RsiThreshold(period=3, oversold=80, overbought=20)
        self.assertEqual(conflict.target({"rsi": 50}), 0)
        self.assertEqual(conflict.target({"rsi": 10}), 1)
        neutral = RsiThreshold()
        self.assertIsNone(neutral.target({"rsi": 50}))
        self.assertEqual(neutral.target({"rsi": 25}), 1)
        self.assertEqual(neutral.target({"rsi": 75}), 0)

    def test_conflict_while_long_sells_next_open(self):
        bars = _bars([100, 100, 100, 100, 100])
        bars["entry"] = [True, False, True, False, False]
        bars["exit_signal"] = [False, False, True, False, False]
        _equity, trades = simulate(bars, Config(), strategy=_Flags())
        self.assertEqual([row["side"] for row in trades], ["BUY", "SELL"])
        self.assertEqual(trades[1]["signal_date"], bars.iloc[2]["date"])
        self.assertEqual(trades[1]["date"], bars.iloc[3]["date"])

    def test_dca_uses_the_same_cash_and_does_not_add_money(self):
        bars = _bars([100, 100, 100, 100], dates=["2026-10-29", "2026-10-30", "2026-11-02", "2026-11-03"])
        equity, trades = simulate(bars, Config(initial_cash=1_000), benchmark="DCA")
        self.assertEqual(len(trades), 2)
        self.assertAlmostEqual(sum(-row["cash_flow"] for row in trades), 1_000.0)
        self.assertAlmostEqual(equity.iloc[-1]["equity"], 1_000.0)
        self.assertAlmostEqual(equity.iloc[-1]["cash"] + equity.iloc[-1]["shares"] * 100.0, 1_000.0)

    def test_dividends_pay_shares_already_held(self):
        bars = _bars([100, 99, 100], dates=["2026-10-28", "2026-10-29", "2026-10-30"])
        bars["dividend"] = [2.0, 0.0, 0.0]
        entry_day, entry_trades = simulate(bars, Config(initial_cash=10_000), benchmark="BUY_AND_HOLD")
        self.assertAlmostEqual(entry_day.iloc[-1]["equity"], 10_000.0)
        self.assertEqual(sum(row["side"] == "DIVIDEND" for row in entry_trades), 0)

        later = _bars([100, 99, 100], dates=["2026-10-28", "2026-10-29", "2026-10-30"])
        later["dividend"] = [0.0, 2.0, 0.0]
        held, held_trades = simulate(later, Config(initial_cash=10_000), benchmark="BUY_AND_HOLD")
        self.assertAlmostEqual(held.iloc[-1]["equity"], 10_200.0)
        self.assertAlmostEqual(held.iloc[-1]["shares"], 100.0)
        dividends = [row for row in held_trades if row["side"] == "DIVIDEND"]
        self.assertEqual(len(dividends), 1)
        self.assertAlmostEqual(dividends[0]["cash_flow"], 200.0)

    def test_flat_book_does_not_collect_dividends(self):
        bars = _bars([100, 100, 100])
        bars["dividend"] = [5.0, 5.0, 5.0]
        bars["entry"] = [False, False, False]
        bars["exit_signal"] = [False, False, False]
        equity, trades = simulate(bars, Config(initial_cash=10_000), strategy=_Flags())
        self.assertEqual(trades, [])
        self.assertAlmostEqual(equity.iloc[-1]["equity"], 10_000.0)


class TestComparison(unittest.TestCase):
    def test_window_starts_after_warmup_and_books_share_dates(self):
        prices = make_prices("2020-01-02", "2021-12-31", seed=7)
        sma_run = run_comparison(prices, SmaCrossover(10, 30), Config(initial_cash=10_000, commission_bps=1, slippage_bps=5))
        self.assertEqual(sma_run.window_start, prices.iloc[30]["date"])
        self.assertEqual(sma_run.window_end, prices.iloc[-1]["date"])
        self.assertEqual(
            sma_run.strategy.equity["date"].tolist(),
            sma_run.buy_and_hold.equity["date"].tolist(),
        )
        self.assertEqual(
            sma_run.strategy.equity["date"].tolist(),
            sma_run.dca.equity["date"].tolist(),
        )
        for trade in sma_run.strategy.trades:
            if trade["side"] in ("BUY", "SELL"):
                self.assertLess(trade["signal_date"], trade["date"])
        self.assertGreater(sma_run.buy_and_hold.metrics["average_exposure_pct"], 99.0)
        self.assertIn("excess_vs_buy_and_hold_pp", sma_run.strategy.metrics)
        self.assertIn("excess_vs_dca_pp", sma_run.strategy.metrics)

        rsi_run = run_comparison(prices, RsiThreshold(period=14), Config())
        self.assertEqual(rsi_run.window_start, prices.iloc[15]["date"])

    def test_missing_session_refuses_the_comparison(self):
        prices = make_prices("2021-01-04", "2021-06-30", seed=1)
        gapped = prices.drop(index=40).reset_index(drop=True)
        with self.assertRaisesRegex(ValueError, "missing"):
            run_comparison(gapped, SmaCrossover(5, 15), Config())
        run_comparison(gapped, SmaCrossover(5, 15), Config(), allow_gaps=True)

    def test_no_fill_session_after_warmup_raises(self):
        prices = make_prices("2024-01-02", "2024-02-15", seed=1).iloc[:5].copy()
        with self.assertRaisesRegex(ValueError, "warmup"):
            run_comparison(prices, SmaCrossover(2, 5), Config())


if __name__ == "__main__":
    unittest.main()
