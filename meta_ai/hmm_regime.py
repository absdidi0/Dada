import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from utils.logger import get_logger

logger = get_logger(__name__)


class HiddenMarkovModel:
    def __init__(self, n_states: int = 4, n_iter: int = 100):
        self.n_states = n_states
        self.n_iter = n_iter
        self.model = None
        self.scaler = StandardScaler()
        self.fitted = False
    
    def _create_features(self, df: pd.DataFrame) -> np.ndarray:
        features = []
        
        if 'close' in df.columns:
            returns = df['close'].pct_change().fillna(0)
            features.append(returns.values)
            
            vol = returns.rolling(10).std().fillna(0).values
            features.append(vol)
        
        if 'volume' in df.columns:
            vol = df['volume'].fillna(df['volume'].mean()).values
            vol_norm = (vol - np.nanmean(vol)) / (np.nanstd(vol) + 1e-10)
            features.append(vol_norm)
        
        if 'atr_14' in df.columns and 'close' in df.columns:
            vol_ratio = (df['atr_14'] / df['close']).fillna(0).values
            features.append(vol_ratio)
        
        X = np.column_stack(features)
        X = np.nan_to_num(X, nan=0, posinf=0, neginf=0)
        
        return X
    
    def fit(self, df: pd.DataFrame) -> 'HiddenMarkovModel':
        logger.info(f"Fitting HMM with {self.n_states} states...")
        
        X = self._create_features(df)
        X_scaled = self.scaler.fit_transform(X)
        
        try:
            self.model = GaussianMixture(
                n_components=self.n_states,
                covariance_type='full',
                n_init=3,
                max_iter=self.n_iter,
                random_state=42
            )
            self.model.fit(X_scaled)
            self.fitted = True
            logger.info("HMM fitted successfully")
        except Exception as e:
            logger.error(f"HMM fitting error: {e}")
            self.fitted = False
        
        return self
    
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            logger.warning("HMM not fitted, returning default regime")
            return np.zeros(len(df))
        
        X = self._create_features(df)
        X_scaled = self.scaler.transform(X)
        
        states = self.model.predict(X_scaled)
        
        return states
    
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return np.zeros((len(df), self.n_states))
        
        X = self._create_features(df)
        X_scaled = self.scaler.transform(X)
        
        return self.model.predict_proba(X_scaled)
    
    def get_regime_names(self) -> List[str]:
        return [f'regime_{i}' for i in range(self.n_states)]
    
    def get_regime_characteristics(self, df: pd.DataFrame) -> Dict:
        states = self.predict(df)
        
        characteristics = {}
        
        for state in range(self.n_states):
            mask = states == state
            
            if mask.sum() == 0:
                continue
            
            regime_df = df[mask]
            
            avg_return = regime_df['close'].pct_change().mean() if 'close' in regime_df.columns else 0
            avg_vol = regime_df['close'].pct_change().std() if 'close' in regime_df.columns else 0
            
            if avg_return > 0.001 and avg_vol < 0.01:
                name = "Strong Uptrend"
            elif avg_return < -0.001 and avg_vol < 0.01:
                name = "Strong Downtrend"
            elif avg_vol > 0.015:
                name = "High Volatility"
            else:
                name = "Consolidation"
            
            characteristics[state] = {
                'name': name,
                'avg_return': avg_return,
                'avg_volatility': avg_vol,
                'frequency': mask.sum() / len(df)
            }
        
        return characteristics


class RegimeClassifierAdvanced:
    def __init__(self):
        self.hmm = HiddenMarkovModel(n_states=4)
        self.current_regime = 0
        self.regime_history = []
    
    def fit(self, df: pd.DataFrame) -> 'RegimeClassifierAdvanced':
        self.hmm.fit(df)
        return self
    
    def classify(self, df: pd.DataFrame) -> pd.Series:
        states = self.hmm.predict(df)
        
        characteristics = self.hmm.get_regime_characteristics(df)
        
        regime_labels = []
        for state in states:
            if state in characteristics:
                regime_labels.append(characteristics[state]['name'])
            else:
                regime_labels.append('Unknown')
        
        self.current_regime = states[-1] if len(states) > 0 else 0
        self.regime_history = states.tolist()
        
        return pd.Series(regime_labels, index=df.index)
    
    def get_current_regime(self) -> str:
        characteristics = self.hmm.get_regime_characteristics(pd.DataFrame())
        
        if self.current_regime in characteristics:
            return characteristics[self.current_regime]['name']
        
        return 'Unknown'
    
    def get_regime_probability(self, df: pd.DataFrame) -> pd.DataFrame:
        proba = self.hmm.predict_proba(df)
        
        return pd.DataFrame(
            proba,
            columns=self.hmm.get_regime_names(),
            index=df.index
        )


regime_classifier_advanced = RegimeClassifierAdvanced()
