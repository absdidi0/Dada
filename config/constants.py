class OrderType:
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"

class OrderSide:
    BUY = "buy"
    SELL = "sell"

class PositionSide:
    LONG = "long"
    SHORT = "short"

class TimeFrame:
    M1 = "M1"
    M5 = "M5"
    M15 = "M15"
    M30 = "M30"
    H1 = "H1"
    H4 = "H4"
    D1 = "D1"

class Regime:
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    RANGING = "ranging"
    VOLATILE = "volatile"
    CALM = "calm"

class StrategyType:
    TREND = "trend"
    REVERSION = "reversion"
    BREAKOUT = "breakout"
    MOMENTUM = "momentum"
    SCALPING = "scalping"

COLUMNS = {
    "time": "time",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    "tick_volume": "tick_volume",
    "spread": "spread",
}

SIGNAL_COLUMNS = ["signal", "strength", "confidence", "timestamp"]

FEATURE_GROUPS = ["technical", "statistical", "volume", "price_action"]

VALIDATION_THRESHOLDS = {
    "min_sharpe_ratio": 1.0,
    "min_win_rate": 0.45,
    "max_drawdown": 0.20,
    "min_trades": 100,
    "min_profit_factor": 1.2,
}
