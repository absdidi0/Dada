"""
Feature Factory — مُصلَح
يضمن وجود جميع الأعمدة بالأسماء الصحيحة التي تتوقعها الاستراتيجيات
"""

import pandas as pd
import numpy as np
from typing import List, Optional
from features.technical import add_all_indicators
from features.statistical import add_statistical_features
from utils.logger import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = [
    'open', 'high', 'low', 'close', 'volume',
    'sma_9', 'sma_14', 'sma_20', 'sma_21', 'sma_50',
    'ema_5', 'ema_9', 'ema_13', 'ema_14', 'ema_20', 'ema_21', 'ema_50',
    'rsi_14', 'rsi_21',
    'macd', 'macd_signal', 'macd_hist',
    'macd_12_26_9', 'macd_hist_12_26_9',
    'atr_14', 'atr_21',
    'bb_upper', 'bb_middle', 'bb_lower', 'bb_width', 'bb_position_20',
    'stoch_k', 'stoch_d', 'stoch_k_14', 'stoch_d_14',
    'adx', 'adx_14', 'plus_di', 'minus_di',
    'volume_ratio_20', 'vwap',
    'returns', 'log_returns',
    'mean_20', 'std_20', 'zscore_20', 'momentum_10', 'roc_10',
]


class FeatureFactory:

    @staticmethod
    def create_features(df: pd.DataFrame,
                        include_technical: bool = True,
                        include_statistical: bool = True) -> pd.DataFrame:
        df = df.copy()
        if include_technical:
            df = add_all_indicators(df)
        if include_statistical:
            df = add_statistical_features(df)
        df = FeatureFactory._normalize_column_names(df)
        df = FeatureFactory._ensure_required_columns(df)
        df = df.ffill().fillna(0)
        return df

    @staticmethod
    def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
        alias_map = {
            'macd':        'macd_12_26_9',
            'macd_hist':   'macd_hist_12_26_9',
            'macd_signal': 'macd_signal_12_26_9',
            'stoch_k':     'stoch_k_14',
            'stoch_d':     'stoch_d_14',
            'adx':         'adx_14',
        }
        for src, dst in alias_map.items():
            if src in df.columns and dst not in df.columns:
                df[dst] = df[src]
            elif dst in df.columns and src not in df.columns:
                df[src] = df[dst]

        close = df['close'] if 'close' in df.columns else pd.Series(1.0, index=df.index)
        for span, name in [(5, 'ema_5'), (13, 'ema_13'), (14, 'ema_14')]:
            if name not in df.columns:
                df[name] = close.ewm(span=span, adjust=False).mean()
        return df

    @staticmethod
    def _ensure_required_columns(df: pd.DataFrame) -> pd.DataFrame:
        close = df['close'] if 'close' in df.columns else pd.Series(1.0, index=df.index)
        high  = df['high']  if 'high'  in df.columns else close
        low   = df['low']   if 'low'   in df.columns else close
        vol   = df['volume'] if 'volume' in df.columns else pd.Series(1.0, index=df.index)

        if 'bb_position_20' not in df.columns:
            if 'bb_upper' in df.columns and 'bb_lower' in df.columns:
                bb_range = (df['bb_upper'] - df['bb_lower']).replace(0, np.nan)
                df['bb_position_20'] = (close - df['bb_lower']) / bb_range
            else:
                sma20 = close.rolling(20).mean()
                std20 = close.rolling(20).std()
                df['bb_position_20'] = (close - (sma20 - 2*std20)) / (4*std20 + 1e-10)

        if 'volume_ratio_20' not in df.columns:
            df['volume_ratio_20'] = vol / (vol.rolling(20).mean().replace(0, np.nan))

        for col, func in [('mean_20', lambda: close.rolling(20).mean()),
                          ('std_20',  lambda: close.rolling(20).std()),
                          ('momentum_10', lambda: close.pct_change(10)),
                          ('roc_10', lambda: close.pct_change(10) * 100)]:
            if col not in df.columns:
                df[col] = func()

        if 'zscore_20' not in df.columns:
            df['zscore_20'] = (close - df['mean_20']) / (df['std_20'].replace(0, np.nan))

        if 'vwap' not in df.columns:
            typical = (high + low + close) / 3
            df['vwap'] = (typical * vol).cumsum() / vol.cumsum()

        if 'returns' not in df.columns:
            df['returns'] = close.pct_change()
        if 'log_returns' not in df.columns:
            df['log_returns'] = np.log(close / close.shift(1))

        if 'hour' not in df.columns:
            if 'time' in df.columns:
                df['hour'] = pd.to_datetime(df['time']).dt.hour
            elif isinstance(df.index, pd.DatetimeIndex):
                df['hour'] = df.index.hour
            else:
                df['hour'] = 12

        return df

    @staticmethod
    def create_ml_features(df: pd.DataFrame, target_col: str = 'close',
                           lookback: int = 20, forward: int = 1) -> pd.DataFrame:
        df = df.copy()
        for col in [target_col, 'high', 'low', 'volume']:
            if col not in df.columns:
                continue
            for lag in range(1, lookback + 1):
                df[f'{col}_lag_{lag}'] = df[col].shift(lag)
        for col in [target_col, 'volume']:
            if col not in df.columns:
                continue
            df[f'{col}_sma_diff_{lookback}'] = df[col] - df[col].rolling(lookback).mean()
            df[f'{col}_sma_ratio_{lookback}'] = df[col] / df[col].rolling(lookback).mean()
        df['target'] = df[target_col].shift(-forward)
        df['target_return'] = df[target_col].pct_change(forward).shift(-forward)
        df['future_return_label'] = 0
        df.loc[df['target_return'] > 0.0005, 'future_return_label'] = 1
        df.loc[df['target_return'] < -0.0005, 'future_return_label'] = -1
        df['future_return'] = df['target_return']
        return df.dropna(subset=['target'])

    @staticmethod
    def get_feature_columns(df: pd.DataFrame, exclude: List[str] = None) -> List[str]:
        if exclude is None:
            exclude = ['time', 'target', 'target_return', 'future_return_label', 'future_return']
        return [c for c in df.columns
                if c not in exclude and df[c].dtype in [np.float64, np.int64, float, int]]

    @staticmethod
    def validate_for_strategy(df: pd.DataFrame, strategy_name: str) -> tuple:
        requirements = {
            'trend':        ['ema_9', 'ema_21'],
            'reversion':    ['rsi_14'],
            'breakout':     ['high', 'low', 'close'],
            'momentum':     ['rsi_14', 'macd', 'macd_signal'],
            'scalping':     ['ema_5', 'ema_13', 'atr_14'],
            'microstructure': ['close', 'volume'],
            'fractal_chaos':  ['close'],
            'vol_surfing':    ['close', 'high', 'low'],
            'order_flow':     ['open', 'high', 'low', 'close', 'volume'],
            'kalman':         ['close'],
            'entropy':        ['close'],
            'mtf_confluence': ['close'],
            'macro_gold':     ['close'],
            'market_memory':  ['close'],
            'liquidity':      ['high', 'low', 'close'],
            'ultra':          ['open', 'high', 'low', 'close', 'volume'],
        }
        required = requirements.get(strategy_name, ['close'])
        missing = [c for c in required if c not in df.columns]
        return len(missing) == 0, missing

    @staticmethod
    def normalize_features(df: pd.DataFrame, columns: List[str] = None) -> pd.DataFrame:
        df = df.copy()
        if columns is None:
            columns = FeatureFactory.get_feature_columns(df)
        for col in columns:
            if col in df.columns:
                mean = df[col].mean()
                std = df[col].std()
                if std > 0:
                    df[col] = (df[col] - mean) / std
        return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    return FeatureFactory.create_features(df)

def create_ml_features(df: pd.DataFrame, target_col: str = 'close') -> pd.DataFrame:
    return FeatureFactory.create_ml_features(df, target_col)

def validate_for_strategy(df: pd.DataFrame, strategy_name: str) -> tuple:
    return FeatureFactory.validate_for_strategy(df, strategy_name)
