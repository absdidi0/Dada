import pandas as pd
import numpy as np
from typing import Optional


def rolling_mean(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period).mean()


def rolling_std(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period).std()


def z_score(series: pd.Series, period: int = 20) -> pd.Series:
    mean = rolling_mean(series, period)
    std = rolling_std(series, period)
    return (series - mean) / std


def rolling_correlation(series1: pd.Series, series2: pd.Series, period: int = 20) -> pd.Series:
    return series1.rolling(window=period).corr(series2)


def rolling_skew(series: pd.Series, period: int = 20) -> pd.Series:
    return series.rolling(window=period).skew()


def rolling_kurtosis(series: pd.Series, period: int = 20) -> pd.Series:
    return series.rolling(window=period).kurt()


def entropy(series: pd.Series, period: int = 20, bins: int = 10) -> pd.Series:
    def calc_entropy(x):
        hist, _ = np.histogram(x, bins=bins)
        hist = hist / hist.sum()
        hist = hist[hist > 0]
        return -np.sum(hist * np.log2(hist))
    
    return series.rolling(window=period).apply(calc_entropy)


def rolling_percentile(series: pd.Series, period: int = 20, percentile: float = 0.5) -> pd.Series:
    return series.rolling(window=period).quantile(percentile)


def rolling_median(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period).median()


def rolling_max(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period).max()


def rolling_min(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period).min()


def rolling_range(series: pd.Series, period: int) -> pd.Series:
    return rolling_max(series, period) - rolling_min(series, period)


def rate_of_change(series: pd.Series, period: int = 1) -> pd.Series:
    return ((series - series.shift(period)) / series.shift(period)) * 100


def momentum(series: pd.Series, period: int = 10) -> pd.Series:
    return series - series.shift(period)


def true_range_percentage(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = np.maximum(
        high - low,
        np.maximum(
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        )
    )
    return (tr / close) * 100


def add_statistical_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    for period in [10, 20, 50, 100]:
        df[f'mean_{period}'] = rolling_mean(df['close'], period)
        df[f'std_{period}'] = rolling_std(df['close'], period)
        df[f'zscore_{period}'] = z_score(df['close'], period)
        df[f'skew_{period}'] = rolling_skew(df['close'], period)
        df[f'kurtosis_{period}'] = rolling_kurtosis(df['close'], period)
    
    df['correlation_5_20'] = rolling_correlation(
        df['close'].rolling(5).mean(),
        df['close'].rolling(20).mean(),
        20
    )
    
    for period in [10, 20, 50]:
        df[f'roc_{period}'] = rate_of_change(df['close'], period)
        df[f'momentum_{period}'] = momentum(df['close'], period)
        df[f'max_{period}'] = rolling_max(df['close'], period)
        df[f'min_{period}'] = rolling_min(df['close'], period)
        df[f'range_{period}'] = rolling_range(df['close'], period)
    
    df['high_low_spread'] = (df['high'] - df['low']) / df['close']
    df['close_position'] = (df['close'] - df['low']) / (df['high'] - df['low'])
    
    return df
