import pandas as pd
import numpy as np
from typing import Optional, Dict, Tuple


class TrendStrategy:
    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'fast_ma': 9, 'slow_ma': 21, 'atr_period': 14}
        try:
            fast_col = f'ema_{params["fast_ma"]}'
            slow_col = f'ema_{params["slow_ma"]}'
            if fast_col not in df.columns:
                fast_col = 'close'
                df = df.copy()
                df[fast_col] = df['close'].ewm(span=params["fast_ma"]).mean()
            if slow_col not in df.columns:
                slow_col = 'close_slow'
                df = df.copy()
                df[slow_col] = df['close'].ewm(span=params["slow_ma"]).mean()
            fast = df[fast_col]
            slow = df[slow_col]
        except Exception:
            return pd.Series(0, index=df.index)
        signal = pd.Series(0, index=df.index)
        signal[fast > slow] = 1
        signal[fast < slow] = -1
        return signal


class ReversionStrategy:
    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'rsi_period': 14, 'oversold': 30, 'overbought': 70}
        try:
            if 'rsi_14' not in df.columns:
                close = df['close']
                delta = close.diff()
                gain  = delta.clip(lower=0).rolling(14).mean()
                loss  = (-delta.clip(upper=0)).rolling(14).mean()
                rs    = gain / (loss + 1e-8)
                rsi   = 100 - (100 / (1 + rs))
            else:
                rsi = df['rsi_14']
            signal = pd.Series(0, index=df.index)
            signal[rsi < params['oversold']]  =  1
            signal[rsi > params['overbought']] = -1
            return signal
        except Exception:
            return pd.Series(0, index=df.index)


class BreakoutStrategy:
    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'lookback': 20, 'atr_multiplier': 2}
        
        rolling_max = df['high'].rolling(params['lookback']).max()
        rolling_min = df['low'].rolling(params['lookback']).min()
        
        signal = pd.Series(0, index=df.index)
        signal[df['close'] > rolling_max.shift(1)] = 1
        signal[df['close'] < rolling_min.shift(1)] = -1
        
        return signal


class MomentumStrategy:
    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'rsi_period': 14, 'macd_fast': 12, 'macd_slow': 26}
        try:
            rsi_col  = 'rsi_14' if 'rsi_14' in df.columns else None
            macd_col = next((c for c in ['macd_12_26_9', 'macd'] if c in df.columns), None)
            sig_col  = next((c for c in ['macd_signal_12_26_9', 'macd_signal'] if c in df.columns), None)

            signal = pd.Series(0, index=df.index)
            if rsi_col and macd_col and sig_col:
                rsi  = df[rsi_col]
                macd = df[macd_col]
                msig = df[sig_col]
                signal[(rsi < 50) & (macd > msig)] =  1
                signal[(rsi > 50) & (macd < msig)] = -1
            elif macd_col and sig_col:
                macd = df[macd_col]
                msig = df[sig_col]
                signal[macd > msig] =  1
                signal[macd < msig] = -1
            return signal
        except Exception:
            return pd.Series(0, index=df.index)


class ScalpingStrategy:
    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'ema_fast': 5, 'ema_slow': 13, 'atr_multiplier': 1.5}
        try:
            fast_col = 'ema_5'  if 'ema_5'  in df.columns else None
            slow_col = 'ema_13' if 'ema_13' in df.columns else None
            close    = df['close']

            if fast_col is None:
                ema_fast = close.ewm(span=5,  adjust=False).mean()
            else:
                ema_fast = df[fast_col]
            if slow_col is None:
                ema_slow = close.ewm(span=13, adjust=False).mean()
            else:
                ema_slow = df[slow_col]

            signal = pd.Series(0, index=df.index)
            signal[(ema_fast > ema_slow) & (close > df['open'])] =  1
            signal[(ema_fast < ema_slow) & (close < df['open'])] = -1
            return signal
        except Exception:
            return pd.Series(0, index=df.index)


class CompositeStrategy:
    @staticmethod
    def generate_signal(df: pd.DataFrame, weights: Dict = None) -> pd.Series:
        if weights is None:
            weights = {'trend': 0.3, 'reversion': 0.3, 'momentum': 0.4}
        
        signals = {
            'trend': TrendStrategy.generate_signal(df),
            'reversion': ReversionStrategy.generate_signal(df),
            'momentum': MomentumStrategy.generate_signal(df),
        }
        
        composite = pd.Series(0, index=df.index)
        
        for name, weight in weights.items():
            if name in signals:
                composite += signals[name] * weight
        
        signal = pd.Series(0, index=df.index)
        signal[composite > 0.3] = 1
        signal[composite < -0.3] = -1
        
        return signal


STRATEGY_REGISTRY = {
    'trend': TrendStrategy,
    'reversion': ReversionStrategy,
    'breakout': BreakoutStrategy,
    'momentum': MomentumStrategy,
    'scalping': ScalpingStrategy,
    'composite': CompositeStrategy,
}


def get_strategy(name: str):
    return STRATEGY_REGISTRY.get(name, TrendStrategy)


def generate_signal(df: pd.DataFrame, strategy_name: str = 'trend', 
                   params: Dict = None) -> pd.Series:
    strategy = get_strategy(strategy_name)
    
    if strategy_name == 'composite':
        return strategy.generate_signal(df, params)
    
    return strategy.generate_signal(df, params)


# ── دمج الاستراتيجيات المتقدمة ────────────────────────────────

def _load_advanced():
    try:
        from strategies.advanced_strategies import (
            ADVANCED_STRATEGY_REGISTRY, generate_advanced_signal
        )
        return ADVANCED_STRATEGY_REGISTRY, generate_advanced_signal
    except Exception:
        return {}, None

_ADV_REG, _ADV_GEN = _load_advanced()
STRATEGY_REGISTRY.update(_ADV_REG)


# override generate_signal لدعم الاستراتيجيات المتقدمة
_original_generate_signal = generate_signal

def generate_signal(df, strategy_name='trend', params=None):
    if strategy_name in _ADV_REG and _ADV_GEN:
        return _ADV_GEN(df, strategy_name, params)
    return _original_generate_signal(df, strategy_name, params)
