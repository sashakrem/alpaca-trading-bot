import numpy as np
import pandas as pd
import pytest

from bot.backtest import backtest_symbol
from bot.indicators import ema, macd, rsi
from bot.strategy import Params, compute_signals


def series(values):
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=len(values), freq="h"), dtype=float)


def test_ema_matches_recurrence():
    x = series(np.random.default_rng(0).normal(size=200).cumsum())
    a, e = 2 / 11, [x.iloc[0]]
    for v in x.iloc[1:]:
        e.append(a * v + (1 - a) * e[-1])
    assert np.allclose(ema(x, 10).values, e)


def test_rsi_extremes_and_bounds():
    assert rsi(series(np.arange(1, 60))).dropna().eq(100).all()          # only gains
    assert rsi(series(np.arange(60, 1, -1))).dropna().eq(0).all()        # only losses
    r = rsi(series(100 + np.random.default_rng(1).normal(size=500).cumsum())).dropna()
    assert r.between(0, 100).all()


def test_macd_hist_definition():
    x = series(100 + np.random.default_rng(2).normal(size=300).cumsum())
    m = macd(x)
    assert np.allclose(m["hist"], m["macd"] - m["signal"])


def test_no_lookahead():
    """Signals up to bar k must not change when future bars are appended."""
    x = series(100 + np.random.default_rng(3).normal(size=600).cumsum())
    full = compute_signals(x)
    part = compute_signals(x.iloc[:400])
    pd.testing.assert_frame_equal(full.iloc[:400], part)


def test_backtest_flat_price_only_loses_costs():
    x = series(np.full(300, 50.0))
    ret, trades, _ = backtest_symbol(x, Params(), cost_bps=2.0)
    assert ret.sum() <= 0 and ret.sum() == pytest.approx(-len(trades) * 2 * 2e-4)


def test_stop_loss_caps_trade_loss():
    rng = np.random.default_rng(4)
    x = series(100 * np.exp(np.cumsum(rng.normal(0, 0.003, 3000))))
    _, trades, _ = backtest_symbol(x, Params(stop_loss=0.03), cost_bps=0)
    stops = trades[trades["exit_reason"] == "stop-loss"]
    # exit happens on the first close at or below the stop, so loss ~ 3% + one bar's move
    assert (stops["return"] > -0.03 - 0.02).all()
