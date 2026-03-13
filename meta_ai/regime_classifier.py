import pandas as pd
import numpy as np
from typing import Optional
from config.constants import Regime
from utils.logger import get_logger

logger = get_logger(__name__)


class RegimeClassifier:
    def __init__(self):
        self.current_regime = Regime.RANGING
    
    def calculate_regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        df['returns'] = df['close'].pct_change()
        df['volatility'] = df['returns'].rolling(20).std() * np.sqrt(252)
        df['trend'] = df['close'].pct_change(20)
        df['adx'] = df.get('adx', pd.Series(50, index=df.index))
        
        return df
    
    def classify_by_rules(self, df: pd.DataFrame) -> pd.Series:
        df = self.calculate_regime_features(df)
        
        regime = pd.Series(Regime.RANGING, index=df.index)
        
        trend_up = (df['trend'] > 0.02) & (df['adx'] > 25)
        trend_down = (df['trend'] < -0.02) & (df['adx'] > 25)
        
        volatile = df['volatility'] > df['volatility'].quantile(0.75)
        calm = df['volatility'] < df['volatility'].quantile(0.25)
        
        regime[trend_up & volatile] = Regime.TRENDING_UP
        regime[trend_down & volatile] = Regime.TRENDING_DOWN
        regime[trend_up & calm] = Regime.TRENDING_UP
        regime[trend_down & calm] = Regime.TRENDING_DOWN
        regime[volatile & ~trend_up & ~trend_down] = Regime.VOLATILE
        regime[calm & ~trend_up & ~trend_down] = Regime.CALM
        
        return regime
    
    def get_current_regime(self, df: pd.DataFrame) -> str:
        regimes = self.classify_by_rules(df)
        return regimes.iloc[-1]
    
    def get_regime_weights(self, regime: str) -> dict:
        weights = {
            Regime.TRENDING_UP: {'trend': 0.5, 'momentum': 0.3, 'reversion': 0.1, 'scalping': 0.1},
            Regime.TRENDING_DOWN: {'trend': 0.5, 'momentum': 0.3, 'reversion': 0.1, 'scalping': 0.1},
            Regime.RANGING: {'reversion': 0.4, 'scalping': 0.3, 'trend': 0.2, 'momentum': 0.1},
            Regime.VOLATILE: {'scalping': 0.4, 'reversion': 0.3, 'momentum': 0.2, 'trend': 0.1},
            Regime.CALM: {'trend': 0.4, 'momentum': 0.3, 'reversion': 0.2, 'scalping': 0.1},
        }
        
        return weights.get(regime, weights[Regime.RANGING])


class HMMRegimeClassifier:
    def __init__(self, n_states: int = 3):
        self.n_states = n_states
        self.model = None
    
    def fit(self, df: pd.DataFrame):
        try:
            from hmmlearn import hmm
            
            features = df[['returns', 'volume']].fillna(0)
            
            self.model = hmm.GaussianHMM(n_components=self.n_states, 
                                         covariance_type="full",
                                         n_iter=100)
            self.model.fit(features)
            
            logger.info("HMM model fitted successfully")
            
        except ImportError:
            logger.warning("hmmlearn not installed, using rule-based classifier")
            self.model = None
    
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            rc = RegimeClassifier()
            return rc.classify_by_rules(df).values
        
        features = df[['returns', 'volume']].fillna(0)
        return self.model.predict(features)


regime_classifier = RegimeClassifier()
