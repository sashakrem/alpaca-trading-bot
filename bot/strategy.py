"""Trading rules. The same `decide` function drives both the backtest and the
live bot, so what you test is exactly what trades.

Long-only rules (evaluated on each *closed* bar):
  BUY   when flat, the MACD line crosses above its signal line, and RSI < rsi_entry_max
        (momentum is turning up but the move isn't already overextended).
  SELL  when long and any of:
          - price falls stop_loss below the entry price   (risk control)
          - RSI rises above rsi_exit                       (take profit when overbought)
          - the MACD line crosses below its signal line    (momentum has turned)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .indicators import macd, rsi


@dataclass(frozen=True)
class Params:
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    rsi_entry_max: float = 60.0
    rsi_exit: float = 70.0
    stop_loss: float = 0.03   # 3%

    @property
    def warmup(self) -> int:
        return self.macd_slow + self.macd_signal + self.rsi_period


def compute_signals(close: pd.Series, p: Params = Params()) -> pd.DataFrame:
    m = macd(close, p.macd_fast, p.macd_slow, p.macd_signal)
    df = pd.DataFrame({"close": close, "rsi": rsi(close, p.rsi_period)}).join(m)
    above = df["macd"] > df["signal"]
    prev_above = above.shift(1, fill_value=False)
    df["cross_up"] = above & ~prev_above
    df["cross_down"] = ~above & prev_above
    df.iloc[: p.warmup, df.columns.get_indexer(["cross_up", "cross_down"])] = False
    return df


def decide(row, in_position: bool, entry_price: float, p: Params = Params()):
    """Return (action, reason) for one closed bar. action in {BUY, SELL, HOLD}."""
    if pd.isna(row["rsi"]):
        return "HOLD", "warming up"
    r = row["rsi"]
    if not in_position:
        if row["cross_up"] and r < p.rsi_entry_max:
            return "BUY", f"MACD crossed above signal, RSI {r:.1f} < {p.rsi_entry_max:g}"
        return "HOLD", f"flat, RSI {r:.1f}, MACD hist {row['hist']:+.3f}"
    if row["close"] <= entry_price * (1 - p.stop_loss):
        return "SELL", f"stop-loss: {row['close']:.2f} <= {entry_price * (1 - p.stop_loss):.2f}"
    if r > p.rsi_exit:
        return "SELL", f"RSI {r:.1f} > {p.rsi_exit:g} (overbought)"
    if row["cross_down"]:
        return "SELL", "MACD crossed below signal"
    return "HOLD", f"long, RSI {r:.1f}, MACD hist {row['hist']:+.3f}"
