# causal-backtest showcase

A daily backtest engine that fills a signal from the close of session *t* at the open of session *t+1*, then compares that book with buy-and-hold and monthly DCA on the same cash and the same dates.

The built-in examples are an SMA crossover and an RSI threshold. Both use the same strategy interface, so a different rule can be attached without changing the accounting. The engine does not download prices, does not connect to a broker, and does not place orders.

The chart below is a seeded synthetic path on NYSE session dates. It is not a market result and it is not a recommendation.

## Design

```mermaid
flowchart TD
    A["Completed session t"] --> B["Strategy reads only that row"]
    B --> C{"Target: long, flat, or hold"}
    C -->|"position changes"| D["Queue an order"]
    C -->|"hold, or already there"| E["Keep cash and shares"]
    D --> F["Session t+1 open"]
    F --> G["Slippage, then commission"]
    G --> H["Update cash and shares"]
    H --> I["Mark equity at the close of t+1"]
    I --> J["Metrics versus buy-and-hold and DCA"]
```

Each session inside the comparison window is processed in this order:

1. Credit a cash dividend to shares that were already held at the prior close. The share count does not change.
2. Fill the order queued by an earlier close, at this session's open.
3. Mark equity at this close: `equity = cash + shares * close`.
4. Let the strategy read this completed row. If the desired position differs from the current holding, queue an order for the next open.

The last close is only a mark. A decision on the final session has no later open, so it does not trade. Cash that is not invested earns zero. The book is long-only and unlevered: it is either fully invested or fully in cash, and it may hold fractional shares.

Higher-timeframe inputs go through the same rule. A week is built only when every NYSE session in that week is present. Its features become visible on the last session of the week, after that close, and a trade still waits for the next open.

```mermaid
sequenceDiagram
    participant Daily bars
    participant Completed week
    participant Book
    Daily bars->>Completed week: Last NYSE session of the week closes
    Completed week->>Book: Weekly columns become visible
    Book->>Daily bars: Order fills at the next session open
```

## Fills, fees, and slippage

Costs are basis points. One basis point is `1/10000` of the traded price or notional. Slippage is applied to the open before commission.

```text
buy fill   = open * (1 + slippage_bps / 10000)
shares     = spend / (buy fill * (1 + commission_bps / 10000))

sell fill  = open * (1 - slippage_bps / 10000)
proceeds   = shares * sell fill * (1 - commission_bps / 10000)
```

A buy spends cash (the whole cash balance for a signal, or that month's slice for DCA). A sell adds the proceeds. The `fee` column on a trade is the commission component; slippage is already inside the fill price.

Dividends are optional. If a bar carries a `dividend` value, holders from the prior close receive `shares * dividend` in cash on that session. Buying at the open of that session does not receive it. Selling at that open does, because the shares were held at the prior close. The cash is not used to buy more shares.

### Shared window

Buy-and-hold, DCA, and the strategy see the same dates and the same starting cash.

- **Buy and hold** invests all cash at the first open of the window and holds through the last close. There is no closing sell. The ending value is a mark.
- **DCA** splits that same cash evenly across the calendar months in the window and buys on the first in-window session of each month. No cash is added later. Uninvested cash earns zero.
- **The strategy** may be long or flat. `1` means be long, `0` means be flat, and `None` means keep the current position. When an entry flag and an exit flag are both true on the same bar, the target is flat.

The window starts on the session after the strategy's features first become ready. The two schedules therefore do not invest during warmup while the strategy cannot yet decide. The decision from that last warmup close is allowed to fill on the first open of the window, which is the same open buy-and-hold uses.

Bars are checked against the NYSE calendar. A date that is not a session is rejected. A missing session is reported and is not invented. `run_comparison` refuses a series with missing sessions, because the next row would be treated as the next open. Pass `allow_gaps=True` only when that is acceptable.

### Metrics

| Field | Meaning |
| --- | --- |
| Total return | Ending equity divided by starting cash, minus one |
| CAGR | That growth over the calendar span of the equity curve, using a 365.25-day year |
| Max drawdown | Lowest close-to-close equity relative to its running peak |
| Annual volatility | Standard deviation of daily equity returns, times `sqrt(252)` |
| Sharpe | Mean daily return divided by that standard deviation, times `sqrt(252)`, with a risk-free rate of zero |
| Closed win rate | Share of sell trades with positive realized PnL. Empty when nothing has been sold |
| Average exposure | Mean of `shares * close / equity` across the window |
| Excess | Strategy total return minus the benchmark total return, in percentage points |

Daily returns include the move from starting cash to the first close. An open position at the end is not counted as a win or a loss.

## How to add a strategy

Implement three methods. `prepare` may add columns, and the value at row *t* may depend only on bars `0..t`. `features_ready` marks rows where those columns are defined. `target` reads one row.

```python
import math

import pandas as pd
from causal_backtest import Config, run_comparison
from causal_backtest.indicators import sma

class SmaCrossover:
    def __init__(self, fast: int = 20, slow: int = 50):
        self.fast = fast
        self.slow = slow

    code = "SMA_20_50"
    description = "Long when the fast average is above the slow average."

    def prepare(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        out["sma_fast"] = sma(out["close"], self.fast)
        out["sma_slow"] = sma(out["close"], self.slow)
        return out

    def features_ready(self, featured: pd.DataFrame) -> pd.Series:
        return featured["sma_fast"].notna() & featured["sma_slow"].notna()

    def target(self, row):
        fast, slow = row["sma_fast"], row["sma_slow"]
        if not (math.isfinite(float(fast)) and math.isfinite(float(slow))):
            return None
        return 1 if float(fast) > float(slow) else 0

result = run_comparison(prices, SmaCrossover(), Config(initial_cash=10_000, commission_bps=1, slippage_bps=5))
```

`SmaCrossover` and `RsiThreshold` in `src/causal_backtest/strategies.py` are the shipped versions of this interface. `resolve_signal(entry=..., exit_signal=...)` is the helper that turns two flags into `1`, `0`, or `None`, with a same-bar conflict resolving to flat.

`assert_prefix_stable` reruns `prepare` on truncated histories. A causal column at index *t* matches whether or not later bars exist. A centered rolling mean fails that check. `assert_execution_causal` applies the same idea to cash, shares, equity, and trades.

## How to run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python examples/make_synthetic_prices.py --output examples/synthetic_prices.json
python examples/run_example.py
```

`run_example.py` builds the default synthetic series in memory, so the JSON step is optional. Useful flags:

```bash
python examples/run_example.py \
  --fast 20 --slow 50 \
  --cash 10000 --fee-bps 1 --slippage-bps 5 \
  --chart examples/equity_curve.png \
  --metrics examples/example_metrics.json
```

Input bars need `date`, `open`, `high`, `low`, `close`, and `volume`, oldest first, one completed regular session per row. `dividend` is optional and must be zero or positive.

To run a series you already have:

```python
import pandas as pd
from causal_backtest import Config, RsiThreshold, run_comparison

prices = pd.read_csv("prices.csv")
result = run_comparison(
    prices,
    RsiThreshold(period=14, oversold=30, overbought=70),
    Config(initial_cash=10_000, commission_bps=1, slippage_bps=2),
)
print(result.strategy.metrics)
print(result.buy_and_hold.metrics)
print(result.dca.metrics)
```

## Example on synthetic prices

`examples/make_synthetic_prices.py` builds one symbol, `SYNTH`, on real NYSE sessions from 2018-01-02 through 2024-12-31. The path is a seeded random walk (seed 4) with a small seasonal swing. The level is not a listed price.

The comparison uses SMA(20) / SMA(50), a starting cash of $10,000, 1 bp of commission, and 5 bp of slippage. The 50-day average first exists on the close before 2018-03-15, so all three books start on the open of 2018-03-15 and run through 2024-12-31.

![Equity curves on synthetic prices](examples/equity_curve.png)

Flat stretches in the SMA line are sessions spent entirely in cash. On this draw the crossover lags buy-and-hold: it is an interface example, and the path was not built for it to win.

| Book | Ending value | Total return | CAGR | Max drawdown | Annual vol | Sharpe | Avg. exposure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMA 20/50 | 13,931.40 | 39.31% | 5.00% | -48.44% | 14.77% | 0.40 | 58.09% |
| Buy and hold | 23,173.80 | 131.74% | 13.16% | -36.43% | 19.08% | 0.74 | 100% |
| DCA | 17,805.59 | 78.06% | 8.86% | -15.09% | 11.03% | 0.83 | 51.74% |

The SMA book placed 21 buys and 21 sells. 38.1% of those closed round trips had positive realized PnL. Its total return was 92.42 percentage points below buy-and-hold and 38.74 percentage points below DCA. Buy-and-hold and DCA never sell, so their closed win rate is left empty. Full figures are in `examples/example_metrics.json`.

## Tests

```bash
python -m unittest discover -s tests -v
```

26 tests, all passing. They lock the behavior above:

- SMA and RSI at index *t* match a run that never saw bars after *t*. A centered rolling mean is rejected.
- Equity and trades on or before *T* match a run that stopped at *T*.
- A signal dated on one close fills at the next open. The final close does not fill.
- A same-bar entry and exit resolves to a sell when the book is long.
- Commission and slippage reduce a round trip on a flat price path, and slippage moves buys above the open and sells below it.
- DCA spends the original cash across two months and does not add outside money.
- A dividend on the entry session is not paid. A later dividend is paid in cash to shares already held, without buying more shares. A flat book collects nothing.
- A missing NYSE session is reported and left absent. A Saturday is rejected. Duplicate dates and a high below the close are rejected.
- An incomplete week is not treated as available. A weekly flag known on Friday 2026-10-23 fills on Monday 2026-10-26.
- The comparison window starts the session after the slow average (or the RSI) is defined, and the three books share those dates.

## Layout

```text
src/causal_backtest/
  backtest.py        validation, weekly alignment, fills, metrics, comparison
  causality.py       prefix and execution checks
  indicators.py      SMA and Wilder RSI
  strategies.py      strategy interface, SMA crossover, RSI threshold
examples/
  make_synthetic_prices.py
  run_example.py
  equity_curve.png
  example_metrics.json
tests/
  test_causality.py
  test_engine.py
```

## Assumptions

- One row is one completed NYSE regular session. The engine does not model auctions, halts, or partial bars.
- Orders are market orders at the next open. There are no limit prices, stops, or volume caps.
- The position is all cash or all shares. There is no short sale and no borrowed money.
- Fractional shares are allowed. Uninvested cash earns zero.
- Buy-and-hold and DCA are schedules. They are not signals from the strategy.
- Sharpe uses a zero risk-free rate and 252-day annualization of the equity curve. It is a description of that curve.
