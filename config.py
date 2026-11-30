"""Edit these to change what the bot trades."""
from bot.strategy import Params

SYMBOLS = ["SPY", "QQQ"]       # liquid ETFs: tight spreads, no single-company surprises
TIMEFRAME = "1Hour"            # "1Day", "1Hour", "30Min", "15Min"
ALLOCATION = 0.90              # fraction of account equity to deploy, split equally across symbols
FEED = "iex"                   # free real-time feed; "sip" needs a paid plan for recent data
PARAMS = Params()              # RSI/MACD settings, see bot/strategy.py
