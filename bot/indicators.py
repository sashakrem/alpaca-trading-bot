"""Technical indicators, implemented from their definitions (no TA library).

All functions are causal: the value at bar t uses only bars <= t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ema(x: pd.Series, span: int) -> pd.Series:
    """Exponential moving average: e_t = a*x_t + (1-a)*e_{t-1}, a = 2/(span+1).

    This is a first-order linear recurrence (a discrete low-pass filter);
    its impulse response decays geometrically with ratio (1-a).
    """
    return x.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index, in [0, 100].

    RSI = 100 - 100 / (1 + RS),  RS = avg_gain / avg_loss,
    where averages use Wilder smoothing (an EMA with a = 1/period).
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    out = out.where(avg_loss != 0, 100.0)                         # only gains
    out = out.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)   # flat
    return out.where(avg_gain.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD line = EMA_fast - EMA_slow; signal = EMA of the MACD line; hist = line - signal."""
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})
