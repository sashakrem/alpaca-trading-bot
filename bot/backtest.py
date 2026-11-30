"""Event-by-event backtest using the live bot's exact decision function."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .strategy import Params, compute_signals, decide


def backtest_symbol(close: pd.Series, p: Params = Params(), cost_bps: float = 2.0):
    """Simulate one symbol. Returns (per-bar strategy returns, trades DataFrame).

    Timing: the decision at bar t is made on t's close and filled at that close;
    the position then earns the return from t to t+1. No future data is used.
    cost_bps is charged on every buy and every sell (slippage + fees).
    """
    sig = compute_signals(close, p)
    n = len(sig)
    pos = np.zeros(n)
    in_pos, entry, entry_time = False, np.nan, None
    trades = []
    for i, (ts, row) in enumerate(sig.iterrows()):
        action, reason = decide(row, in_pos, entry, p)
        if action == "BUY":
            in_pos, entry, entry_time = True, row["close"], ts
        elif action == "SELL":
            trades.append({"entry_time": entry_time, "exit_time": ts, "entry": entry,
                           "exit": row["close"], "return": row["close"] / entry - 1 - 2 * cost_bps / 1e4,
                           "bars_held": sig.index.get_loc(ts) - sig.index.get_loc(entry_time),
                           "exit_reason": ("stop-loss" if reason.startswith("stop") else
                                           "RSI overbought" if reason.startswith("RSI") else "MACD cross down")})
            in_pos, entry = False, np.nan
        pos[i] = 1.0 if in_pos else 0.0

    pos = pd.Series(pos, index=sig.index)
    bar_ret = close.pct_change().fillna(0.0)
    turnover = pos.diff().abs().fillna(pos.iloc[0])
    strat = pos.shift(1, fill_value=0.0) * bar_ret - turnover * cost_bps / 1e4
    return strat, pd.DataFrame(trades), pos


def metrics(ret: pd.Series, bars_per_year: float, position: pd.Series | None = None) -> dict:
    eq = (1 + ret).cumprod()
    years = len(ret) / bars_per_year
    sd = ret.std()
    out = {
        "total_return": eq.iloc[-1] - 1,
        "cagr": eq.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan,
        "ann_vol": sd * np.sqrt(bars_per_year),
        "sharpe": ret.mean() / sd * np.sqrt(bars_per_year) if sd > 0 else np.nan,
        "max_drawdown": (eq / eq.cummax() - 1).min(),
    }
    if position is not None:
        out["time_in_market"] = position.mean()
    return out


def bars_per_year(index: pd.DatetimeIndex) -> float:
    span_years = (index[-1] - index[0]).days / 365.25
    return len(index) / span_years if span_years > 0 else 252.0
