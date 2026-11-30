"""Backtest the RSI + MACD strategy and compare it with buy-and-hold.

    python run_backtest.py --demo              # synthetic prices, no API keys needed
    python run_backtest.py                     # SPY, QQQ hourly, last 3 years
    python run_backtest.py --timeframe 1Day --start 2018-01-01
"""
import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import config
from bot.backtest import backtest_symbol, bars_per_year, metrics


def synthetic_prices(symbols, n_days=750, bars_per_day=7, seed=7):
    """Hourly geometric random walks with alternating trend/chop regimes."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-03", periods=n_days)
    idx = pd.DatetimeIndex([d + pd.Timedelta(hours=9 + h) for d in days for h in range(bars_per_day)])
    out = {}
    for s in symbols:
        regime = np.repeat(rng.choice([-1, 0, 1], size=n_days // 40 + 1, p=[0.25, 0.35, 0.4]), 40 * bars_per_day)[: len(idx)]
        r = rng.normal(0.00012 * regime, 0.004)
        out[s] = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame(out, index=idx)


def fmt(m):
    return (f"{m['total_return']:+8.1%} {m['cagr']:+7.1%} {m['sharpe']:7.2f} "
            f"{m['max_drawdown']:8.1%} {m.get('time_in_market', 1.0):7.0%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--symbols", nargs="+", default=config.SYMBOLS)
    ap.add_argument("--timeframe", default=config.TIMEFRAME)
    ap.add_argument("--start", default=str(date.today() - timedelta(days=3 * 365)))
    ap.add_argument("--cost-bps", type=float, default=2.0, help="cost per buy/sell in basis points")
    args = ap.parse_args()

    if args.demo:
        prices = synthetic_prices(args.symbols)
    else:
        from bot.data import fetch_closes
        prices = fetch_closes(args.symbols, args.timeframe, start=args.start, feed=config.FEED, cache=True)

    bpy = bars_per_year(prices.index)
    print(f"{prices.index[0]:%Y-%m-%d} -> {prices.index[-1]:%Y-%m-%d}, {len(prices)} {args.timeframe} bars, "
          f"cost {args.cost_bps:g} bps/side{'  [SYNTHETIC DATA]' if args.demo else ''}\n")
    print(f"{'':16}{'total':>8} {'CAGR':>7} {'Sharpe':>7} {'max DD':>8} {'in mkt':>7}  trades  win%  avg trade")

    strat_rets, bh_rets, all_trades, positions = {}, {}, [], {}
    for s in prices.columns:
        close = prices[s]
        ret, trades, pos = backtest_symbol(close, config.PARAMS, args.cost_bps)
        bh = close.pct_change().fillna(0.0)
        strat_rets[s], bh_rets[s], positions[s] = ret, bh, pos
        if len(trades):
            trades.insert(0, "symbol", s)
            all_trades.append(trades)
        win = (trades["return"] > 0).mean() if len(trades) else np.nan
        avg = trades["return"].mean() if len(trades) else np.nan
        print(f"{s + ' strategy':16}{fmt(metrics(ret, bpy, pos))}  {len(trades):6d}  {win:4.0%}  {avg:+8.2%}")
        print(f"{s + ' buy & hold':16}{fmt(metrics(bh, bpy))}")

    port = pd.DataFrame(strat_rets).mean(axis=1)
    port_bh = pd.DataFrame(bh_rets).mean(axis=1)
    print(f"\n{'PORTFOLIO strat':16}{fmt(metrics(port, bpy, pd.DataFrame(positions).mean(axis=1)))}")
    print(f"{'PORTFOLIO b&h':16}{fmt(metrics(port_bh, bpy))}")

    out = Path("results")
    out.mkdir(exist_ok=True)
    trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    trades.to_csv(out / "trades.csv", index=False)
    if len(trades):
        print("\nExit reasons:", trades["exit_reason"].value_counts().to_dict())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    first = prices.columns[0]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7), sharex=False)
    x = np.arange(len(port))
    a1.plot(x, (1 + port).cumprod(), label="RSI + MACD strategy", color="#2563eb")
    a1.plot(x, (1 + port_bh).cumprod(), label="Buy & hold", color="#9ca3af")
    a1.set_title("Equal-weight portfolio growth of $1")
    a1.legend(frameon=False)
    a2.plot(x, prices[first].values, color="#374151", lw=0.8)
    t = trades[trades["symbol"] == first] if len(trades) else trades
    loc = prices.index.get_indexer
    if len(t):
        a2.scatter(loc(pd.to_datetime(t["entry_time"])), t["entry"], marker="^", color="#16a34a", s=25, label="buy", zorder=3)
        a2.scatter(loc(pd.to_datetime(t["exit_time"])), t["exit"], marker="v", color="#dc2626", s=25, label="sell", zorder=3)
        a2.legend(frameon=False)
    a2.set_title(f"{first}: trades")
    for a in (a1, a2):
        ticks = np.linspace(0, len(prices) - 1, 6).astype(int)
        a.set_xticks(ticks, [f"{prices.index[i]:%Y-%m}" for i in ticks])
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "backtest.png", dpi=130)
    print(f"\nSaved {out / 'backtest.png'} and {out / 'trades.csv'}")


if __name__ == "__main__":
    main()
