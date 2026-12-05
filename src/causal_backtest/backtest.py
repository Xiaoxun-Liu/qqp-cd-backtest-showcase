"""Causal daily backtest engine.

Session order, for every bar inside the comparison window:

1. Credit a cash dividend to shares that were already held at the prior close.
   The share count does not change.
2. Fill an order that was queued by an earlier close. The fill price is this
   session's open, shifted by slippage. Commission is charged on the traded
   notional.
3. Mark equity at this session's close: cash plus shares times close.
4. Ask the strategy for the position it wants, using only information in this
   row. If that position differs from the current holding, queue an order for
   the next session's open.

The last close is a mark. An order needs a later open, so a decision on the
final session does not trade.

Buy-and-hold and monthly DCA run on the same dates and the same starting cash.
They are schedules, not strategy signals. Cash that is not invested earns zero.
The book is long-only and unlevered, and it may hold fractional shares.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from causal_backtest.strategies import Strategy

BUY_AND_HOLD = "BUY_AND_HOLD"
DCA = "DCA"
BENCHMARKS: dict[str, str] = {
    BUY_AND_HOLD: (
        "Invest all starting cash at the first open of the comparison window "
        "and hold through the last close."
    ),
    DCA: (
        "Split the same starting cash evenly across the calendar months in the "
        "window and buy on the first session of each month. No cash is added later."
    ),
}
_REQUIRED = ("date", "open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class Config:
    """Shared cash and cost assumptions for every book in a comparison."""

    initial_cash: float = 10_000.0
    commission_bps: float = 0.0
    slippage_bps: float = 0.0
    first_trade_date: str | None = None
    last_trade_date: str | None = None

    def __post_init__(self) -> None:
        if self.initial_cash <= 0:
            raise ValueError("initial_cash must be positive")
        if self.commission_bps < 0 or self.slippage_bps < 0:
            raise ValueError("commission_bps and slippage_bps must be nonnegative")


@dataclass
class RunResult:
    code: str
    description: str
    equity: pd.DataFrame
    trades: list[dict[str, Any]]
    metrics: dict[str, Any]


@dataclass
class Comparison:
    strategy: RunResult
    buy_and_hold: RunResult
    dca: RunResult
    window_start: str
    window_end: str
    quality: dict[str, Any]

    def equity_frame(self) -> pd.DataFrame:
        """Stack the three equity curves with a `book` column."""
        frames = []
        for run in (self.buy_and_hold, self.dca, self.strategy):
            part = run.equity.loc[:, ["date", "equity"]].copy()
            part["book"] = run.code
            frames.append(part)
        return pd.concat(frames, ignore_index=True)


def exchange_sessions(first: pd.Timestamp, last: pd.Timestamp) -> pd.DatetimeIndex:
    """NYSE sessions from `first` through `last`, inclusive, as naive dates."""
    calendar = xcals.get_calendar("XNYS")
    sessions = calendar.sessions_in_range(
        pd.Timestamp(first).normalize(),
        pd.Timestamp(last).normalize(),
    )
    if getattr(sessions, "tz", None) is not None:
        sessions = sessions.tz_convert("UTC").tz_localize(None)
    return pd.DatetimeIndex(pd.to_datetime(sessions)).normalize()


def validate_bars(df: pd.DataFrame, *, strict_calendar: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Check a daily OHLCV frame and report missing NYSE sessions.

    Missing sessions are reported and left absent. They are not invented.
    When `strict_calendar` is true, a date that is not an NYSE session raises.
    """
    missing_cols = [col for col in _REQUIRED if col not in df.columns]
    if missing_cols:
        raise ValueError(f"missing columns {missing_cols}")
    if len(df) < 2:
        raise ValueError("at least two completed daily bars are required")
    frame = df.copy().reset_index(drop=True)
    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("invalid dates")
    dates = dates.dt.normalize()
    if dates.duplicated().any():
        raise ValueError("duplicate session dates")
    if not dates.is_monotonic_increasing:
        raise ValueError("dates must be oldest to newest")
    frame["date"] = dates.dt.strftime("%Y-%m-%d")
    for col in ("open", "high", "low", "close", "volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
        values = frame[col].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite {col}")
    prices = frame.loc[:, ["open", "high", "low", "close"]]
    if (prices <= 0).any().any() or (frame["volume"] < 0).any():
        raise ValueError("nonpositive price or negative volume")
    upper = prices.loc[:, ["open", "close", "low"]].max(axis=1)
    lower = prices.loc[:, ["open", "close", "high"]].min(axis=1)
    if ((frame["high"] < upper) | (frame["low"] > lower)).any():
        raise ValueError("invalid OHLC high/low containment")
    if "dividend" in frame.columns:
        frame["dividend"] = pd.to_numeric(frame["dividend"], errors="coerce")
        if frame["dividend"].isna().any() or (frame["dividend"] < 0).any():
            raise ValueError("invalid dividends")
    actual = pd.DatetimeIndex(dates)
    expected = exchange_sessions(actual[0], actual[-1])
    invalid = actual.difference(expected)
    missing = expected.difference(actual)
    if strict_calendar and len(invalid):
        sample = [str(stamp.date()) for stamp in invalid[:5]]
        raise ValueError(f"non-exchange dates in bars: {sample}")
    quality = {
        "bars": int(len(frame)),
        "first": frame.iloc[0]["date"],
        "last": frame.iloc[-1]["date"],
        "missing_exchange_sessions": [str(stamp.date()) for stamp in missing],
        "non_exchange_dates": [str(stamp.date()) for stamp in invalid],
        "calendar": "XNYS",
    }
    keep = ["date", "open", "high", "low", "close", "volume"]
    if "dividend" in frame.columns:
        keep.append("dividend")
    return frame.loc[:, keep].copy(), quality


def completed_weeks(daily: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate daily bars into weeks that contain every NYSE session of that week.

    `week_start` is the Monday label. `available_date` is the last NYSE session
    of that week. The weekly bar is known once that session has closed, and
    not before.
    """
    frame = daily.copy()
    frame["_dt"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["_dt"].isna().any():
        raise ValueError("invalid dates")
    frame = frame.sort_values("_dt").reset_index(drop=True)
    frame["_week"] = frame["_dt"].dt.to_period("W-SUN").dt.start_time
    weekly: list[dict[str, Any]] = []
    incomplete: list[str] = []
    for week_start, group in frame.groupby("_week", sort=True):
        start = pd.Timestamp(week_start)
        expected = exchange_sessions(start, start + pd.Timedelta(days=6))
        actual = pd.DatetimeIndex(pd.to_datetime(group["_dt"])).normalize()
        label = start.strftime("%Y-%m-%d")
        if len(expected) == 0 or set(actual) != set(expected):
            incomplete.append(label)
            continue
        ordered = group.sort_values("_dt")
        last = pd.Timestamp(ordered["_dt"].iloc[-1])
        weekly.append(
            {
                "week_start": label,
                "available_date": last.strftime("%Y-%m-%d"),
                "open": float(ordered["open"].iloc[0]),
                "high": float(ordered["high"].max()),
                "low": float(ordered["low"].min()),
                "close": float(ordered["close"].iloc[-1]),
                "volume": float(ordered["volume"].sum()) if "volume" in ordered else float("nan"),
            }
        )
    meta = {
        "completed_weeks": len(weekly),
        "incomplete_weeks": incomplete,
        "week_date_label": "week-start Monday",
        "available_date_label": "last NYSE session of that week, after the close",
    }
    if not weekly:
        return pd.DataFrame(columns=["week_start", "available_date", "open", "high", "low", "close", "volume"]), meta
    return pd.DataFrame(weekly), meta


def align_weekly_features(
    daily: pd.DataFrame,
    weekly: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Attach weekly columns on and after each week's `available_date`.

    Alignment is a backward as-of merge. A daily bar earlier than the week's
    last session does not see that week.
    """
    out = daily.copy().reset_index(drop=True)
    out["_dt"] = pd.to_datetime(out["date"])
    if not out["_dt"].is_monotonic_increasing:
        raise ValueError("daily bars must be sorted oldest to newest")
    drop_cols = [col for col in ["week_start", *columns] if col in out.columns]
    if drop_cols:
        out = out.drop(columns=drop_cols)
    if weekly.empty:
        out["week_start"] = pd.NA
        for col in columns:
            out[col] = np.nan
        return out.drop(columns=["_dt"])
    right = weekly.copy()
    right["_dt"] = pd.to_datetime(right["available_date"])
    right = right.loc[:, ["_dt", "week_start", *columns]].sort_values("_dt")
    merged = pd.merge_asof(out.sort_values("_dt"), right, on="_dt", direction="backward")
    return merged.drop(columns=["_dt"]).reset_index(drop=True)


def simulate(
    data: pd.DataFrame,
    config: Config,
    *,
    strategy: Strategy | None = None,
    benchmark: str | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run one book. Pass a strategy or a benchmark name, not both."""
    if (strategy is None) == (benchmark is None):
        raise ValueError("pass exactly one of strategy or benchmark")
    if benchmark is not None and benchmark not in BENCHMARKS:
        raise ValueError("benchmark must be BUY_AND_HOLD or DCA")
    frame = _simulation_frame(data)
    n = len(frame)
    if n < 2:
        raise ValueError("at least two sessions are required")
    dates = pd.to_datetime(frame["date"])
    date_text = frame["date"].astype(str).tolist()
    opens = frame["open"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    dividends = frame["dividend"].to_numpy(dtype=float)
    records = frame.to_dict("records")

    active = np.ones(n, dtype=bool)
    if config.first_trade_date:
        active &= dates >= pd.Timestamp(config.first_trade_date)
    if config.last_trade_date:
        active &= dates <= pd.Timestamp(config.last_trade_date)
    chosen = np.flatnonzero(active)
    if len(chosen) == 0:
        raise ValueError("no sessions inside the backtest window")
    first = int(chosen[0])
    end = int(chosen[-1])

    code = strategy.code if strategy is not None else str(benchmark)
    cash = float(config.initial_cash)
    shares = 0.0
    fee_rate = config.commission_bps / 10_000.0
    slip = config.slippage_bps / 10_000.0
    month_starts: set[int] = set()
    month_budget = 0.0
    if benchmark == DCA:
        seen: set[tuple[int, int]] = set()
        starts: list[int] = []
        for i in range(first, end + 1):
            key = (int(dates.iloc[i].year), int(dates.iloc[i].month))
            if key not in seen:
                seen.add(key)
                starts.append(i)
        month_starts = set(starts)
        month_budget = cash / len(starts)

    pending_action: int | None = None
    pending_signal: str | None = None
    if strategy is not None and first > 0:
        initial = _normalize_target(strategy.target(records[first - 1]))
        if initial == 1:
            pending_action = 1
            pending_signal = date_text[first - 1]

    entry_spend = 0.0
    entry_dividends = 0.0
    entry_date: str | None = None
    equity_rows: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []

    for i in range(first, end + 1):
        # Dividend first: only shares carried in from the prior close are paid.
        # A buy at today's open does not receive today's dividend. A sell at
        # today's open does, because the shares were held at the prior close.
        dividend = float(dividends[i])
        if shares > 1e-12 and dividend > 0:
            credited = shares * dividend
            cash += credited
            entry_dividends += credited
            trades.append(
                _trade(
                    date_text[i],
                    code,
                    "DIVIDEND",
                    shares,
                    None,
                    credited,
                    0.0,
                    None,
                    None,
                    entry_date,
                )
            )

        action: int | str | None = None
        signal_date: str | None = None
        if benchmark == BUY_AND_HOLD and i == first:
            action = 1
        elif benchmark == DCA and i in month_starts:
            action = "dca_buy"
        elif pending_action is not None:
            action = pending_action
            signal_date = pending_signal
        pending_action = None
        pending_signal = None

        if action in (1, "dca_buy") and cash > 1e-8:
            spend = min(cash, month_budget) if action == "dca_buy" else cash
            fill = float(opens[i] * (1.0 + slip))
            quantity = spend / (fill * (1.0 + fee_rate))
            commission = quantity * fill * fee_rate
            shares += quantity
            cash -= spend
            if entry_date is None:
                entry_date = date_text[i]
            entry_spend += spend
            trades.append(
                _trade(
                    date_text[i],
                    code,
                    "BUY",
                    quantity,
                    fill,
                    -spend,
                    commission,
                    None,
                    signal_date,
                    entry_date,
                )
            )
        elif action == 0 and shares > 1e-12:
            fill = float(opens[i] * (1.0 - slip))
            gross = shares * fill
            commission = gross * fee_rate
            net = gross - commission
            realized = net - entry_spend + entry_dividends
            trades.append(
                _trade(
                    date_text[i],
                    code,
                    "SELL",
                    shares,
                    fill,
                    net,
                    commission,
                    realized,
                    signal_date,
                    entry_date,
                )
            )
            cash += net
            shares = 0.0
            entry_spend = 0.0
            entry_dividends = 0.0
            entry_date = None

        close_px = float(closes[i])
        portfolio = cash + shares * close_px
        exposure = (shares * close_px / portfolio) if portfolio else 0.0
        equity_rows.append(
            {
                "date": date_text[i],
                "equity": float(portfolio),
                "cash": float(cash),
                "shares": float(shares),
                "exposure": float(exposure),
            }
        )

        if strategy is not None and i < end:
            decision = _normalize_target(strategy.target(records[i]))
            in_market = shares > 1e-12
            if decision is not None and in_market != bool(decision):
                pending_action = decision
                pending_signal = date_text[i]

    return pd.DataFrame(equity_rows), trades


def performance(equity: pd.DataFrame, trades: list[dict[str, Any]], capital: float) -> dict[str, Any]:
    """Summarize a marked equity curve. Open positions are not forced closed."""
    if equity.empty:
        raise ValueError("no equity series")
    if capital <= 0:
        raise ValueError("capital must be positive")
    series = equity["equity"].astype(float)
    ending = float(series.iloc[-1])
    total = ending / capital - 1.0
    start = pd.Timestamp(equity.iloc[0]["date"])
    finish = pd.Timestamp(equity.iloc[-1]["date"])
    years = (finish - start).days / 365.25
    if years > 0 and ending > 0:
        cagr: float | None = (ending / capital) ** (1.0 / years) - 1.0
    else:
        cagr = None
    drawdown = series / series.cummax() - 1.0
    returns = series.pct_change()
    returns.iloc[0] = series.iloc[0] / capital - 1.0
    returns = returns.dropna()
    if len(returns) > 1:
        volatility = float(returns.std(ddof=1))
        annual_vol: float | None = volatility * np.sqrt(252.0)
        if volatility > 1e-12:
            sharpe: float | None = float(np.sqrt(252.0) * returns.mean() / volatility)
        else:
            sharpe = None
    else:
        annual_vol = None
        sharpe = None
    buys = sum(row["side"] == "BUY" for row in trades)
    sells = [row for row in trades if row["side"] == "SELL"]
    wins = [row for row in sells if row["realized_pnl"] is not None and row["realized_pnl"] > 0]
    return {
        "total_return_pct": round(total * 100.0, 4),
        "cagr_pct": None if cagr is None or not np.isfinite(cagr) else round(cagr * 100.0, 4),
        "max_drawdown_pct": round(float(drawdown.min()) * 100.0, 4),
        "annual_volatility_pct": None if annual_vol is None else round(annual_vol * 100.0, 4),
        "sharpe_rf0": None if sharpe is None or not np.isfinite(sharpe) else round(sharpe, 4),
        "buy_orders": int(buys),
        "sell_orders": int(len(sells)),
        "completed_round_trips": int(len(sells)),
        "closed_win_rate_pct": None if not sells else round(100.0 * len(wins) / len(sells), 2),
        "average_exposure_pct": round(float(equity["exposure"].mean()) * 100.0, 2),
        "start_date": str(equity.iloc[0]["date"]),
        "end_date": str(equity.iloc[-1]["date"]),
        "ending_value": round(ending, 2),
    }


def run_comparison(
    bars: pd.DataFrame,
    strategy: Strategy,
    config: Config | None = None,
    *,
    allow_gaps: bool = False,
) -> Comparison:
    """Run `strategy`, buy-and-hold, and DCA on one shared window and cash pile.

    The window starts on the session after the strategy's features first become
    ready, so the two schedules do not invest during warmup while the strategy
    cannot yet decide. The decision from that last warmup close can fill on
    the first open of the window.
    """
    config = config or Config()
    _require_strategy(strategy)
    clean, quality = validate_bars(bars, strict_calendar=True)
    if quality["missing_exchange_sessions"] and not allow_gaps:
        count = len(quality["missing_exchange_sessions"])
        raise ValueError(
            f"missing {count} exchange sessions; a later row would be treated as the next open. "
            "Pass allow_gaps=True only when that is acceptable."
        )
    featured = strategy.prepare(clean.copy())
    if "date" not in featured.columns:
        raise ValueError("prepare() must keep a date column")
    featured = featured.reset_index(drop=True)
    if len(featured) != len(clean):
        raise ValueError("prepare() must return one row per input bar")
    featured_dates = pd.to_datetime(featured["date"]).dt.strftime("%Y-%m-%d")
    if featured_dates.tolist() != clean["date"].tolist():
        raise ValueError("prepare() must keep the session dates in order")
    ready = np.asarray(strategy.features_ready(featured), dtype=bool)
    if ready.shape[0] != len(featured):
        raise ValueError("features_ready() must label every bar")
    if not ready.any():
        raise ValueError("strategy features never become ready")
    dates = pd.to_datetime(clean["date"])
    start_idx = int(np.flatnonzero(ready)[0]) + 1
    if config.first_trade_date is not None:
        user_start = pd.Timestamp(config.first_trade_date)
        later = np.flatnonzero((np.arange(len(clean)) >= start_idx) & (dates >= user_start))
        if len(later) == 0:
            raise ValueError("no sessions on or after first_trade_date once features are ready")
        start_idx = int(later[0])
    if start_idx >= len(clean):
        raise ValueError("no session remains after warmup for a fill")
    end_idx = len(clean) - 1
    if config.last_trade_date is not None:
        user_end = pd.Timestamp(config.last_trade_date)
        eligible = np.flatnonzero((np.arange(len(clean)) >= start_idx) & (dates <= user_end))
        if len(eligible) == 0:
            raise ValueError("no sessions inside the requested end date")
        end_idx = int(eligible[-1])
    window = Config(
        initial_cash=config.initial_cash,
        commission_bps=config.commission_bps,
        slippage_bps=config.slippage_bps,
        first_trade_date=clean.iloc[start_idx]["date"],
        last_trade_date=clean.iloc[end_idx]["date"],
    )
    strategy_equity, strategy_trades = simulate(featured, window, strategy=strategy)
    hold_equity, hold_trades = simulate(featured, window, benchmark=BUY_AND_HOLD)
    dca_equity, dca_trades = simulate(featured, window, benchmark=DCA)
    strategy_metrics = performance(strategy_equity, strategy_trades, config.initial_cash)
    hold_metrics = performance(hold_equity, hold_trades, config.initial_cash)
    dca_metrics = performance(dca_equity, dca_trades, config.initial_cash)
    strategy_metrics["excess_vs_buy_and_hold_pp"] = round(
        strategy_metrics["total_return_pct"] - hold_metrics["total_return_pct"],
        4,
    )
    strategy_metrics["excess_vs_dca_pp"] = round(
        strategy_metrics["total_return_pct"] - dca_metrics["total_return_pct"],
        4,
    )
    return Comparison(
        strategy=RunResult(strategy.code, strategy.description, strategy_equity, strategy_trades, strategy_metrics),
        buy_and_hold=RunResult(BUY_AND_HOLD, BENCHMARKS[BUY_AND_HOLD], hold_equity, hold_trades, hold_metrics),
        dca=RunResult(DCA, BENCHMARKS[DCA], dca_equity, dca_trades, dca_metrics),
        window_start=window.first_trade_date or "",
        window_end=window.last_trade_date or "",
        quality=quality,
    )


def _require_strategy(strategy: Strategy) -> None:
    for name in ("code", "description", "prepare", "features_ready", "target"):
        if not hasattr(strategy, name):
            raise TypeError(f"strategy is missing {name}")


def _normalize_target(decision: object) -> int | None:
    if decision is None:
        return None
    if isinstance(decision, (bool, np.bool_)):
        return int(decision)
    if isinstance(decision, (int, np.integer)):
        value = int(decision)
        if value not in (0, 1):
            raise ValueError("target must return 1, 0, or None")
        return value
    raise ValueError("target must return 1, 0, or None")


def _simulation_frame(data: pd.DataFrame) -> pd.DataFrame:
    required = ("date", "open", "high", "low", "close")
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    frame = data.copy().reset_index(drop=True)
    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("invalid dates")
    if dates.duplicated().any():
        raise ValueError("duplicate session dates")
    if not dates.is_monotonic_increasing:
        raise ValueError("dates must be oldest to newest")
    frame["date"] = dates.dt.strftime("%Y-%m-%d")
    for col in ("open", "high", "low", "close"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
        values = frame[col].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"invalid {col}")
    if "dividend" in frame.columns:
        frame["dividend"] = pd.to_numeric(frame["dividend"], errors="coerce")
        if frame["dividend"].isna().any() or (frame["dividend"] < 0).any():
            raise ValueError("invalid dividends")
    else:
        frame["dividend"] = 0.0
    return frame


def _trade(
    date: str,
    book: str,
    side: str,
    quantity: float,
    fill_price: float | None,
    cash_flow: float,
    fee: float,
    realized_pnl: float | None,
    signal_date: str | None,
    entry_date: str | None,
) -> dict[str, Any]:
    return {
        "date": date,
        "book": book,
        "side": side,
        "quantity": float(quantity),
        "fill_price": None if fill_price is None else float(fill_price),
        "cash_flow": float(cash_flow),
        "fee": float(fee),
        "realized_pnl": None if realized_pnl is None else float(realized_pnl),
        "signal_date": signal_date,
        "entry_date": entry_date,
    }

