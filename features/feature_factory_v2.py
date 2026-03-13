import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class FeatureFactory:
    def __init__(self):
        self.feature_cache = {}
    
    def add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        df['return_1'] = df['close'].pct_change(1)
        df['return_5'] = df['close'].pct_change(5)
        df['return_10'] = df['close'].pct_change(10)
        df['return_15'] = df['close'].pct_change(15)
        df['return_20'] = df['close'].pct_change(20)
        df['return_30'] = df['close'].pct_change(30)
        df['return_60'] = df['close'].pct_change(60)
        
        for window in [5, 10, 20, 30, 50, 100, 200]:
            df[f'close_sma_{window}'] = df['close'].rolling(window).mean()
            df[f'close_ema_{window}'] = df['close'].ewm(span=window, adjust=False).mean()
            df[f'close_std_{window}'] = df['close'].rolling(window).std()
            df[f'close_var_{window}'] = df['close'].rolling(window).var()
            df[f'return_vol_{window}'] = df['return_1'].rolling(window).std()
        
        for window in [10, 20, 30, 50]:
            df[f'high_max_{window}'] = df['high'].rolling(window).max()
            df[f'low_min_{window}'] = df['low'].rolling(window).min()
            df[f'close_position_{window}'] = (df['close'] - df[f'low_min_{window}']) / \
                                             (df[f'high_max_{window}'] - df[f'low_min_{window}'] + 1e-10)
        
        return df
    
    def add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        if 'volume' in df.columns:
            for window in [5, 10, 20, 50]:
                df[f'volume_sma_{window}'] = df['volume'].rolling(window).mean()
                df[f'volume_ema_{window}'] = df['volume'].ewm(span=window).mean()
                df[f'volume_std_{window}'] = df['volume'].rolling(window).std()
                df[f'volume_ratio_{window}'] = df['volume'] / (df[f'volume_sma_{window}'] + 1)
            
            df['volume_price_trend'] = df['volume'] * np.sign(df['close'].diff())
            df['volume_accum'] = (df['volume'] * np.sign(df['close'].diff())).rolling(20).sum()
        
        return df
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        for period in [7, 9, 14, 21, 28]:
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / (loss + 1e-10)
            df[f'rsi_{period}'] = 100 - (100 / (1 + rs))
        
        for fast, slow, signal in [(12, 26, 9), (8, 21, 5), (5, 13, 3)]:
            ema_fast = df['close'].ewm(span=fast, adjust=False).mean()
            ema_slow = df['close'].ewm(span=slow, adjust=False).mean()
            macd = ema_fast - ema_slow
            signal_line = macd.ewm(span=signal, adjust=False).mean()
            histogram = macd - signal_line
            
            df[f'macd_{fast}_{slow}_{signal}'] = macd
            df[f'macd_signal_{fast}_{slow}_{signal}'] = signal_line
            df[f'macd_hist_{fast}_{slow}_{signal}'] = histogram
        
        for period in [7, 10, 14, 21, 28]:
            tr1 = df['high'] - df['low']
            tr2 = abs(df['high'] - df['close'].shift(1))
            tr3 = abs(df['low'] - df['close'].shift(1))
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            df[f'atr_{period}'] = tr.rolling(period).mean()
            df[f'atr_ratio_{period}'] = df[f'atr_{period}'] / df['close']
        
        for period in [10, 14, 20, 30, 50]:
            sma = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            df[f'bb_upper_{period}'] = sma + (2 * std)
            df[f'bb_lower_{period}'] = sma - (2 * std)
            df[f'bb_middle_{period}'] = sma
            df[f'bb_width_{period}'] = (df[f'bb_upper_{period}'] - df[f'bb_lower_{period}']) / sma
            df[f'bb_position_{period}'] = (df['close'] - df[f'bb_lower_{period}']) / \
                                          (df[f'bb_upper_{period}'] - df[f'bb_lower_{period}'] + 1e-10)
        
        for period in [9, 14, 21]:
            lowest_low = df['low'].rolling(period).min()
            highest_high = df['high'].rolling(period).max()
            k = 100 * ((df['close'] - lowest_low) / (highest_high - lowest_low + 1e-10))
            d = k.rolling(3).mean()
            df[f'stoch_k_{period}'] = k
            df[f'stoch_d_{period}'] = d
        
        for period in [14, 21, 28]:
            plus_dm = df['high'].diff()
            minus_dm = -df['low'].diff()
            plus_dm[plus_dm < 0] = 0
            minus_dm[minus_dm < 0] = 0
            
            tr = df[f'atr_{period}']
            plus_di = 100 * (plus_dm.rolling(period).mean() / tr)
            minus_di = 100 * (minus_dm.rolling(period).mean() / tr)
            dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
            adx = dx.rolling(period).mean()
            
            df[f'adx_{period}'] = adx
            df[f'plus_di_{period}'] = plus_di
            df[f'minus_di_{period}'] = minus_di
        
        for period in [9, 20, 50]:
            conversion = (df['high'].rolling(period).max() + df['low'].rolling(period).min()) / 2
            base = (df['high'].rolling(26).max() + df['low'].rolling(26).min()) / 2
            span_a = ((conversion + base) / 2).shift(26)
            span_b = ((df['high'].rolling(52).max() + df['low'].rolling(52).min()) / 2).shift(26)
            
            df[f'ichimoku_conversion_{period}'] = conversion
            df[f'ichimoku_base_{period}'] = base
            df[f'ichimoku_span_a_{period}'] = span_a
            df[f'ichimoku_span_b_{period}'] = span_b
        
        for period in [10, 20, 30]:
            factor = 3
            hl_avg = (df['high'] + df['low']) / 2
            upper = hl_avg + (factor * df[f'atr_{period}'])
            lower = hl_avg - (factor * df[f'atr_{period}'])
            
            direction = pd.Series(1, index=df.index)
            for i in range(1, len(df)):
                if df['close'].iloc[i] > upper.iloc[i-1]:
                    direction.iloc[i] = -1
                elif df['close'].iloc[i] < lower.iloc[i-1]:
                    direction.iloc[i] = 1
                else:
                    direction.iloc[i] = direction.iloc[i-1]
            
            df[f'supertrend_{period}'] = lower.where(direction == 1, upper)
            df[f'supertrend_dir_{period}'] = direction
        
        return df
    
    def add_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        for col in ['close', 'volume', 'return_1']:
            if col not in df.columns and col != 'return_1':
                continue
            
            series = df[col] if col != 'return_1' else df.get('return_1', df['close'].pct_change())
            
            for window in [5, 10, 20, 50]:
                df[f'{col}_skew_{window}'] = series.rolling(window).skew()
                df[f'{col}_kurt_{window}'] = series.rolling(window).kurt()
                
                mean = series.rolling(window).mean()
                std = series.rolling(window).std()
                df[f'{col}_zscore_{window}'] = (series - mean) / (std + 1e-10)
                
                df[f'{col}_rank_{window}'] = series.rolling(window).apply(
                    lambda x: pd.Series(x).rank().iloc[-1] / len(x), raw=False
                )
                
                df[f'{col}_quantile_25_{window}'] = series.rolling(window).quantile(0.25)
                df[f'{col}_quantile_75_{window}'] = series.rolling(window).quantile(0.75)
                df[f'{col}_iqr_{window}'] = df[f'{col}_quantile_75_{window}'] - df[f'{col}_quantile_25_{window}']
        
        if 'close' in df.columns:
            for w1, w2 in [(5, 20), (10, 50), (20, 100)]:
                df[f'close_corr_{w1}_{w2}'] = df['close'].rolling(w1).corr(df['close'].rolling(w2))
        
        return df
    
    def add_microstructure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        df['spread'] = (df['high'] - df['low']) / df['close']
        df['body'] = abs(df['close'] - df['open']) / df['close']
        df['upper_shadow'] = (df['high'] - df[['close', 'open']].max(axis=1)) / df['close']
        df['lower_shadow'] = (df[['close', 'open']].min(axis=1) - df['low']) / df['close']
        
        df['is_doji'] = (abs(df['close'] - df['open']) < (df['high'] - df['low']) * 0.1).astype(int)
        df['is_hammer'] = ((df['lower_shadow'] > df['body'] * 2) & 
                          (df['upper_shadow'] < df['body'])).astype(int)
        df['is_shooting_star'] = ((df['upper_shadow'] > df['body'] * 2) & 
                                  (df['lower_shadow'] < df['body'])).astype(int)
        
        for n in [3, 5, 7, 9]:
            bullish = (df['close'] > df['open']).astype(int)
            df[f'bullish_streak_{n}'] = bullish.rolling(n).sum()
            
            df[f'consecutive_up_{n}'] = (df['close'] > df['close'].shift(1)).rolling(n).sum()
            df[f'consecutive_down_{n}'] = (df['close'] < df['close'].shift(1)).rolling(n).sum()
        
        return df
    
    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        if 'time' in df.columns:
            dt = pd.to_datetime(df['time'])
        else:
            dt = df.index if df.index.dtype == 'datetime64[ns]' else pd.to_datetime(df.index)
        
        df['hour'] = dt.hour
        df['dayofweek'] = dt.dayofweek
        df['day'] = dt.day
        df['month'] = dt.month
        df['week'] = dt.isocalendar().week
        
        df['is_london_session'] = ((df['hour'] >= 7) & (df['hour'] < 16)).astype(int)
        df['is_ny_session'] = ((df['hour'] >= 13) & (df['hour'] < 22)).astype(int)
        df['is_tokyo_session'] = ((df['hour'] >= 0) & (df['hour'] < 9)).astype(int)
        df['is_overlap'] = ((df['hour'] >= 13) & (df['hour'] < 16)).astype(int)
        
        df['is_monday'] = (df['dayofweek'] == 0).astype(int)
        df['is_friday'] = (df['dayofweek'] == 4).astype(int)
        df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
        
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
        
        return df
    
    def add_lagged_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        for col in ['close', 'volume']:
            if col not in df.columns:
                continue
            for lag in [1, 2, 3, 5, 10, 15, 20, 30, 60]:
                df[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        return df
    
    def add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        if 'rsi_14' in df.columns and 'macd_12_26_9' in df.columns:
            df['rsi_macd_interact'] = df['rsi_14'] * df['macd_12_26_9']
        
        if 'atr_14' in df.columns and 'volume_sma_20' in df.columns:
            df['atr_volume_interact'] = df['atr_14'] * df['volume_sma_20']
        
        if 'adx_14' in df.columns and 'rsi_14' in df.columns:
            df['trend_strength'] = df['adx_14'] * (df['rsi_14'] - 50)
        
        return df
    
    def build_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Building complete feature set...")
        
        df = self.add_price_features(df)
        logger.info("  ✓ Price features")
        
        df = self.add_volume_features(df)
        logger.info("  ✓ Volume features")
        
        df = self.add_technical_indicators(df)
        logger.info("  ✓ Technical indicators")
        
        df = self.add_statistical_features(df)
        logger.info("  ✓ Statistical features")
        
        df = self.add_microstructure_features(df)
        logger.info("  ✓ Microstructure features")
        
        df = self.add_time_features(df)
        logger.info("  ✓ Time features")
        
        df = self.add_lagged_features(df)
        logger.info("  ✓ Lagged features")
        
        df = self.add_interaction_features(df)
        logger.info("  ✓ Interaction features")
        
        df = df.ffill().fillna(0)
        
        logger.info(f"Total features: {len(df.columns)}")
        
        return df
    
    def get_feature_names(self) -> List[str]:
        return [col for col in self.feature_cache.keys()]


feature_factory = FeatureFactory()
