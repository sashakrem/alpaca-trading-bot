# Alpaca RSI + MACD Trading Bot

An automated momentum trading bot for SPY and QQQ that runs on Alpaca's paper-trading API.
It includes a backtester that uses **the exact same decision function** as the live bot, so
what gets tested is what trades.

## Strategy

Signals are computed on each completed hourly bar:

| | Rule |
|---|---|
| **Buy** | MACD line crosses above its signal line **and** RSI < 60 (momentum turning up, not yet overextended) |
| **Sell** | price ≤ entry × (1 − 3%) (stop-loss) **or** RSI > 70 (overbought) **or** MACD crosses below signal |

Indicators are implemented from their definitions in `bot/indicators.py`, not pulled from a TA library:
- **EMA** is the first-order linear recurrence `e_t = a·x_t + (1−a)·e_{t−1}`, with `a = 2/(span+1)`.
- **RSI** is `100 − 100/(1 + avg_gain/avg_loss)` with Wilder smoothing (`a = 1/14`).
- **MACD** is `EMA₁₂ − EMA₂₆`, with signal line `EMA₉(MACD)`.

## Engineering details
- **No look-ahead:** a test confirms that signals up to bar *k* are identical whether or not future bars exist.
- **One decision function** (`strategy.decide`) for both backtest and live, so they can't drift apart.
- **Only completed bars** are used, and only regular trading hours.
- **Transaction costs** are charged on every fill in the backtest. Results are always reported against buy-and-hold.
- **Live safety:** paper endpoint only, skips symbols with pending orders, survives network errors,
  and logs every decision with its reason to `logs/decisions.csv`.

## Setup
```bash
git clone https://github.com/sashakrem/alpaca-trading-bot && cd alpaca-trading-bot
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # paste your PAPER keys into .env
python -m pytest                                        # 6 tests, no keys needed
```

## Usage
```bash
python run_backtest.py --demo        # synthetic data, no keys
python run_backtest.py               # real SPY/QQQ hourly data, last 3 years -> results/backtest.png
python run_bot.py --status           # account, positions, recent orders
python run_bot.py --once --dry-run   # what would it do right now?
python run_bot.py --once             # check once and trade on paper
python run_bot.py                    # run continuously; checks right after each hourly bar closes
```
Settings (symbols, timeframe, allocation, RSI/MACD parameters) live in `config.py`.

## Results
*(fill in after running)*: backtest vs buy-and-hold table, `results/backtest.png`, and the
live paper-trading record from `logs/decisions.csv` with the dates it ran.

## Limitations
- **Fill price:** backtest fills at the signal bar's close. Live fills come a minute or so later at market price.
- **Data feed:** the free IEX feed covers one exchange, so hourly closes differ slightly from consolidated prices.
- **No tuning to the data:** parameters are textbook defaults. Tuning them on the same data you test on would overstate performance.
