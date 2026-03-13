import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from utils.logger import get_logger

logger = get_logger(__name__)


class Ensemble:
    def __init__(self, models: List = None, weights: List[float] = None):
        self.models = models or []
        self.weights = weights or [1.0 / len(self.models)] if self.models else []
    
    def add_model(self, model, weight: float = 1.0):
        self.models.append(model)
        self.weights.append(weight)
        self._normalize_weights()
    
    def _normalize_weights(self):
        total = sum(self.weights)
        if total > 0:
            self.weights = [w / total for w in self.weights]
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.models:
            return np.zeros(len(X))
        
        predictions = []
        
        for model in self.models:
            if hasattr(model, 'predict'):
                pred = model.predict(X)
                predictions.append(pred)
            elif callable(model):
                pred = model(X)
                predictions.append(pred)
        
        if not predictions:
            return np.zeros(len(X))
        
        ensemble_pred = np.average(predictions, axis=0, weights=self.weights)
        
        return ensemble_pred
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probas = []
        
        for model in self.models:
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X)
                probas.append(proba)
        
        if not probas:
            return np.zeros((len(X), 2))
        
        return np.average(probas, axis=0, weights=self.weights)


class StackingEnsemble:
    def __init__(self, base_models: List, meta_model):
        self.base_models = base_models
        self.meta_model = meta_model
        self.is_fitted = False
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        base_predictions = []
        
        for model in self.base_models:
            if hasattr(model, 'fit'):
                model.fit(X, y)
                pred = model.predict(X)
                base_predictions.append(pred)
        
        meta_features = np.column_stack(base_predictions)
        
        self.meta_model.fit(meta_features, y)
        
        self.is_fitted = True
        
        logger.info("Stacking ensemble fitted successfully")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Ensemble not fitted")
        
        base_predictions = []
        
        for model in self.base_models:
            pred = model.predict(X)
            base_predictions.append(pred)
        
        meta_features = np.column_stack(base_predictions)
        
        return self.meta_model.predict(meta_features)


class VotingEnsemble:
    def __init__(self, models: List, voting: str = 'soft'):
        self.models = models
        self.voting = voting
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predictions = []
        
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        if self.voting == 'hard':
            return np.round(np.mean(predictions, axis=0))
        
        probas = np.mean(predictions, axis=0)
        
        return np.argmax(probas, axis=1)


ensemble = Ensemble()
