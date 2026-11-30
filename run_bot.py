"""Run the RSI + MACD bot on your Alpaca PAPER account.

    python run_bot.py --status        # account value, positions, recent orders
    python run_bot.py --once          # check signals once, trade if needed, exit
    python run_bot.py --once --dry-run
    python run_bot.py                 # keep running: checks right after every bar closes

Every check is appended to logs/decisions.csv, so you have a record of what
the bot saw and why it acted.
"""
import argparse
import csv
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

import config
from bot.data import bar_length, data_client, fetch_closes, trading_client
from bot.strategy import compute_signals, decide

LOG = Path("logs") / "decisions.csv"
FIELDS = ["time_utc", "symbol", "bar_time", "close", "rsi", "macd_hist", "in_position",
          "action", "reason", "qty", "order_id", "dry_run"]


def log(row):
    LOG.parent.mkdir(exist_ok=True)
    new = not LOG.exists()
    with LOG.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def status(tc):
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest
    a = tc.get_account()
    eq, last = float(a.equity), float(a.last_equity)
    print(f"Paper account {a.account_number}: equity ${eq:,.2f} (today {eq - last:+,.2f}), cash ${float(a.cash):,.2f}")
    pos = tc.get_all_positions()
    print("Positions:" if pos else "Positions: none")
    for p in pos:
        print(f"  {p.symbol:5} {float(p.qty):>8g} @ {float(p.avg_entry_price):.2f}  "
              f"now {float(p.current_price):.2f}  P&L {float(p.unrealized_pl):+,.2f} ({float(p.unrealized_plpc):+.2%})")
    orders = tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.ALL, limit=5))
    if orders:
        print("Recent orders:")
        for o in orders:
            print(f"  {o.submitted_at:%Y-%m-%d %H:%M} {o.side.value:4} {o.symbol:5} qty {o.qty}  {o.status.value}")


def check_once(tc, dc, dry_run=False):
    from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
    from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest

    clock = tc.get_clock()
    if not clock.is_open:
        print(f"Market closed; next open {clock.next_open:%a %Y-%m-%d %H:%M %Z}. Showing signals only.")
        dry_run = True

    equity = float(tc.get_account().equity)
    positions = {p.symbol: p for p in tc.get_all_positions()}
    lookback = {"1Day": 200, "1Hour": 60, "30Min": 30, "15Min": 20}[config.TIMEFRAME]
    closes = fetch_closes(config.SYMBOLS, config.TIMEFRAME, feed=config.FEED, client=dc,
                          start=datetime.now(timezone.utc) - timedelta(days=lookback))

    for sym in config.SYMBOLS:
        if sym not in closes:
            print(f"{sym}: no data"); continue
        sig = compute_signals(closes[sym], config.PARAMS)
        row = sig.iloc[-1]
        pos = positions.get(sym)
        in_pos = pos is not None and float(pos.qty) > 0
        entry = float(pos.avg_entry_price) if in_pos else float("nan")
        action, reason = decide(row, in_pos, entry, config.PARAMS)

        open_orders = tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[sym]))
        if action != "HOLD" and open_orders:
            action, reason = "HOLD", f"order already pending ({reason})"

        qty, order_id = 0, ""
        if action == "BUY":
            qty = int(equity * config.ALLOCATION / len(config.SYMBOLS) // row["close"])
            if qty < 1:
                action, reason = "HOLD", "not enough equity for 1 share"
            elif not dry_run:
                o = tc.submit_order(MarketOrderRequest(symbol=sym, qty=qty, side=OrderSide.BUY,
                                                       time_in_force=TimeInForce.DAY))
                order_id = str(o.id)
        elif action == "SELL":
            qty = int(float(pos.qty))
            if not dry_run:
                order_id = str(tc.close_position(sym).id)

        tag = " (dry run)" if dry_run and action != "HOLD" else ""
        print(f"{sig.index[-1]:%m-%d %H:%M} {sym:5} {row['close']:9.2f}  {action:4}{tag}  {reason}"
              + (f"  qty {qty}" if action != "HOLD" else ""))
        log({"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "symbol": sym,
             "bar_time": sig.index[-1], "close": round(row["close"], 4), "rsi": round(row["rsi"], 2),
             "macd_hist": round(row["hist"], 5), "in_position": in_pos, "action": action,
             "reason": reason, "qty": qty, "order_id": order_id, "dry_run": dry_run})
    return clock


def seconds_until_next_check(clock):
    """Sleep until just after the next bar closes (or the next market open)."""
    now = pd.Timestamp.now(tz="America/New_York")
    if not clock.is_open:
        nxt = pd.Timestamp(clock.next_open).tz_convert("America/New_York") + bar_length(config.TIMEFRAME)
    elif config.TIMEFRAME == "1Day":
        nxt = pd.Timestamp(clock.next_close).tz_convert("America/New_York") - pd.Timedelta(minutes=5)
        if nxt <= now:
            nxt = now + pd.Timedelta(hours=1)
    else:
        blen = bar_length(config.TIMEFRAME)
        nxt = now.floor(blen) + blen
    return max(30.0, (nxt - now).total_seconds() + 60)  # +60s so the bar is published


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="decide but don't place orders")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    tc, dc = trading_client(), data_client()
    if args.status:
        return status(tc)
    if args.once:
        check_once(tc, dc, args.dry_run)
        return
    print(f"Bot running on {config.SYMBOLS}, {config.TIMEFRAME} bars. Ctrl+C to stop.")
    while True:
        try:
            clock = check_once(tc, dc, args.dry_run)
            wait = seconds_until_next_check(clock)
        except Exception as e:  # network hiccups shouldn't kill the bot
            print(f"error: {e!r}; retrying in 5 min")
            wait = 300
        print(f"next check in {wait / 60:.0f} min\n")
        time.sleep(wait)


if __name__ == "__main__":
    main()
