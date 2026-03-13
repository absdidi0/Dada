import pandas as pd
import numpy as np
from typing import Optional


def SMA(close: pd.Series, period: int) -> pd.Series:
    return close.rolling(window=period).mean()


def EMA(close: pd.Series, period: int) -> pd.Series:
    return close.ewm(span=period, adjust=False).mean()


def RSI(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def MACD(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = EMA(close, fast)
    ema_slow = EMA(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = EMA(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def ATR(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()


def Bollinger_Bands(close: pd.Series, period: int = 20, std_dev: float = 2.0):
    sma = SMA(close, period)
    std = close.rolling(window=period).std()
    upper = sma + (std * std_dev)
    lower = sma - (std * std_dev)
    return upper, sma, lower


def Stochastic(high: pd.Series, low: pd.Series, close: pd.Series, 
              period: int = 14, smooth_k: int = 3, smooth_d: int = 3):
    lowest_low = low.rolling(window=period).min()
    highest_high = high.rolling(window=period).max()
    k = 100 * ((close - lowest_low) / (highest_high - lowest_low))
    d = k.rolling(window=smooth_d).mean()
    return k, d


def ADX(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
    plus_dm = high.diff()
    minus_dm = -low.diff()
    
    plus_dm[plus_dm < 0] = 0
    minus_dm[minus_dm < 0] = 0
    
    tr = ATR(high, low, close, period)
    
    plus_di = 100 * (plus_dm.rolling(window=period).mean() / tr)
    minus_di = 100 * (minus_dm.rolling(window=period).mean() / tr)
    
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
    adx = dx.rolling(window=period).mean()
    
    return adx, plus_di, minus_di


def Ichimoku(high: pd.Series, low: pd.Series, close: pd.Series):
    nine_period = 9
    twenty_six_period = 26
    fifty_two_period = 52
    
    conversion_line = (high.rolling(window=nine_period).max() + 
                      low.rolling(window=nine_period).min()) / 2
    base_line = (high.rolling(window=twenty_six_period).max() + 
                low.rolling(window=twenty_six_period).min()) / 2
    leading_span_a = ((conversion_line + base_line) / 2).shift(twenty_six_period)
    leading_span_b = ((high.rolling(window=fifty_two_period).max() + 
                      low.rolling(window=fifty_two_period).min()) / 2).shift(twenty_six_period)
    lagging_span = close.shift(-twenty_six_period)
    
    return conversion_line, base_line, leading_span_a, leading_span_b, lagging_span


def Supertrend(high: pd.Series, low: pd.Series, close: pd.Series, 
               period: int = 10, multiplier: float = 3.0):
    atr = ATR(high, low, close, period)
    
    hl_avg = (high + low) / 2
    upper_band = hl_avg + (multiplier * atr)
    lower_band = hl_avg - (multiplier * atr)
    
    supertrend = pd.Series(index=close.index, dtype=float)
    direction = pd.Series(1, index=close.index)
    
    for i in range(1, len(close)):
        if close.iloc[i] > upper_band.iloc[i-1]:
            direction.iloc[i] = 1
        elif close.iloc[i] < lower_band.iloc[i-1]:
            direction.iloc[i] = -1
        else:
            direction.iloc[i] = direction.iloc[i-1]
        
        if direction.iloc[i] == 1:
            supertrend.iloc[i] = lower_band.iloc[i]
        else:
            supertrend.iloc[i] = upper_band.iloc[i]
    
    return supertrend, direction


def VWAP(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    typical_price = (high + low + close) / 3
    vwap = (typical_price * volume).cumsum() / volume.cumsum()
    return vwap


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    for period in [9, 14, 20, 21, 50, 100, 200]:
        df[f'sma_{period}'] = SMA(df['close'], period)
        df[f'ema_{period}'] = EMA(df['close'], period)
    
    df['rsi_14'] = RSI(df['close'], 14)
    df['rsi_21'] = RSI(df['close'], 21)
    
    macd, signal, hist = MACD(df['close'])
    df['macd'] = macd
    df['macd_signal'] = signal
    df['macd_hist'] = hist
    
    df['atr_14'] = ATR(df['high'], df['low'], df['close'], 14)
    df['atr_21'] = ATR(df['high'], df['low'], df['close'], 21)
    
    upper, middle, lower = Bollinger_Bands(df['close'])
    df['bb_upper'] = upper
    df['bb_middle'] = middle
    df['bb_lower'] = lower
    df['bb_width'] = (upper - lower) / middle
    
    k, d = Stochastic(df['high'], df['low'], df['close'])
    df['stoch_k'] = k
    df['stoch_d'] = d
    
    adx, plus_di, minus_di = ADX(df['high'], df['low'], df['close'])
    df['adx'] = adx
    df['plus_di'] = plus_di
    df['minus_di'] = minus_di
    
    df['vwap'] = VWAP(df['high'], df['low'], df['close'], df['volume'])
    
    df['returns'] = df['close'].pct_change()
    df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
    
    return df
