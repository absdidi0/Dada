import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from scipy import stats
from utils.logger import get_logger

logger = get_logger(__name__)


class AlphaScanner:
    @staticmethod
    def calculate_ic(predictions: pd.Series, actual: pd.Series) -> float:
        if len(predictions) < 10:
            return 0.0
        correlation = predictions.corr(actual)
        return correlation if not np.isnan(correlation) else 0.0
    
    @staticmethod
    def calculate_sharpe(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
        if len(returns) < 2 or returns.std() == 0:
            return 0.0
        excess_returns = returns - risk_free_rate / 252
        return np.sqrt(252) * excess_returns.mean() / returns.std()
    
    @staticmethod
    def calculate_returns(df: pd.DataFrame, signal_col: str, price_col: str = 'close') -> pd.Series:
        returns = df[price_col].pct_change()
        signal = df[signal_col].shift(1)
        strategy_returns = returns * signal
        return strategy_returns.dropna()
    
    @staticmethod
    def rank_features(df: pd.DataFrame, feature_cols: List[str], 
                     target_col: str = 'returns') -> pd.DataFrame:
        results = []
        
        for col in feature_cols:
            if col not in df.columns:
                continue
            
            ic = AlphaScanner.calculate_ic(df[col].shift(1), df[target_col])
            sharpe = AlphaScanner.calculate_sharpe(
                AlphaScanner.calculate_returns(df, col)
            )
            
            results.append({
                'feature': col,
                'ic': ic,
                'abs_ic': abs(ic),
                'sharpe': sharpe,
                'rank': 0
            })
        
        results_df = pd.DataFrame(results)
        if not results_df.empty:
            results_df = results_df.sort_values('abs_ic', ascending=False)
            results_df['rank'] = range(1, len(results_df) + 1)
        
        return results_df
    
    @staticmethod
    def scan_alphas(df: pd.DataFrame, min_ic: float = 0.02, 
                   min_sharpe: float = 0.5) -> pd.DataFrame:
        feature_cols = [col for col in df.columns 
                       if col not in ['time', 'open', 'high', 'low', 'close', 'volume']]
        
        ranked = AlphaScanner.rank_features(df, feature_cols)
        
        valid_alphas = ranked[(ranked['abs_ic'] >= min_ic) & (ranked['sharpe'] >= min_sharpe)]
        
        logger.info(f"Found {len(valid_alphas)} valid alphas out of {len(ranked)} features")
        
        return valid_alphas


class AlphaGenerator:
    @staticmethod
    def generate_basic_alphas(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        df['alpha_rsi'] = (50 - df['rsi_14']) / 100
        df['alpha_ma_cross'] = (df['ema_9'] - df['ema_21']) / df['ema_21']
        df['alpha_bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        df['alpha_macd_signal'] = df['macd_hist'] / df['close']
        df['alpha_adx_trend'] = df['adx'] / 100
        df['alpha_momentum'] = df['momentum_10'] / df['close']
        df['alpha_volatility'] = df['atr_14'] / df['close']
        
        return df
    
    @staticmethod
    def combine_alphas(alphas: pd.DataFrame, weights: Dict[str, float] = None) -> pd.Series:
        if weights is None:
            weights = {col: 1.0 / len(alphas.columns) for col in alphas.columns}
        
        combined = pd.Series(0, index=alphas.index)
        
        for col, weight in weights.items():
            if col in alphas.columns:
                combined += alphas[col] * weight
        
        return combined


scanner = AlphaScanner()
alpha_generator = AlphaGenerator()
