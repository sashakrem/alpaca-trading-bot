"""Alpaca clients and bar data."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "data"
TIMEFRAMES = {"1Day": (1, "Day"), "1Hour": (1, "Hour"), "30Min": (30, "Minute"), "15Min": (15, "Minute")}


def _keys():
    from dotenv import load_dotenv
    load_dotenv()
    key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        raise SystemExit("Missing ALPACA_API_KEY / ALPACA_SECRET_KEY. Copy .env.example to .env "
                         "and paste your PAPER trading keys.")
    return key, secret


def trading_client():
    from alpaca.trading.client import TradingClient
    return TradingClient(*_keys(), paper=True)  # paper=True: can never touch real money


def data_client():
    from alpaca.data.historical import StockHistoricalDataClient
    return StockHistoricalDataClient(*_keys())


def bar_length(timeframe: str) -> pd.Timedelta:
    n, unit = TIMEFRAMES[timeframe]
    return pd.Timedelta(**{{"Day": "days", "Hour": "hours", "Minute": "minutes"}[unit]: n})


def fetch_closes(symbols, timeframe="1Hour", start=None, end=None, feed="iex",
                 cache=False, client=None) -> pd.DataFrame:
    """Closing prices (one column per symbol), regular trading hours only,
    with only fully *completed* bars."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    now = datetime.now(timezone.utc)
    end = pd.Timestamp(end or now)
    start = pd.Timestamp(start or (now - timedelta(days=90)))
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    cache_file = CACHE_DIR / f"{'_'.join(sorted(symbols))}_{timeframe}_{start.date()}_{end.date()}_{feed}.csv"
    if cache and cache_file.exists():
        return pd.read_csv(cache_file, index_col=0, parse_dates=True)

    n, unit = TIMEFRAMES[timeframe]
    req = StockBarsRequest(
        symbol_or_symbols=list(symbols),
        timeframe=TimeFrame(n, getattr(TimeFrameUnit, unit)),
        start=start.to_pydatetime(), end=end.to_pydatetime(),
        adjustment=Adjustment.ALL, feed=DataFeed(feed),
    )
    bars = (client or data_client()).get_stock_bars(req).df
    if bars.empty:
        raise SystemExit(f"No bars returned for {symbols} ({timeframe}, {start.date()}..{end.date()}).")
    closes = bars["close"].unstack(level="symbol")
    idx = pd.DatetimeIndex(closes.index).tz_convert("America/New_York")
    closes.index = idx

    blen = bar_length(timeframe)
    if timeframe != "1Day":
        # keep bars overlapping 9:30-16:00 ET
        tod = idx - idx.normalize()
        rth = (tod < pd.Timedelta(hours=16)) & (tod + blen > pd.Timedelta(hours=9, minutes=30))
        closes = closes[rth]
    # drop a bar that hasn't finished yet
    if timeframe != "1Day" and len(closes) and closes.index[-1] + blen > pd.Timestamp(now).tz_convert("America/New_York"):
        closes = closes.iloc[:-1]
    closes = closes.ffill().dropna()
    closes.index = closes.index.tz_localize(None)

    if cache:
        CACHE_DIR.mkdir(exist_ok=True)
        closes.to_csv(cache_file)
    return closes
