"""
signal_models/ensemble_signal.py
=================================
يُغلّف EnsembleSystem تحت SignalModelBase.
"""

from typing import Tuple, Dict
import pandas as pd
from signal_models.base import SignalModelBase
from meta_ai.ensemble_learning import ensemble_system
from utils.logger import get_logger

logger = get_logger(__name__)


class EnsembleSignalModel(SignalModelBase):

    @property
    def name(self) -> str:
        return 'ensemble_stacking'

    @property
    def model_type(self) -> str:
        return 'ml'

    def is_ready(self) -> bool:
        return (hasattr(ensemble_system, 'base_models') and
                bool(ensemble_system.base_models))

    def predict(self, df: pd.DataFrame) -> Tuple[int, float]:
        try:
            return ensemble_system.predict_signal(df)
        except Exception as e:
            logger.debug(f"EnsembleSignalModel.predict: {e}")
            return 0, 0.5

    def train(self, df: pd.DataFrame, **kwargs) -> Dict:
        return ensemble_system.train(df, **kwargs)

    def get_metrics(self) -> Dict:
        return ensemble_system.get_stats() if hasattr(ensemble_system, 'get_stats') else {}


class AlphaSignalModel(SignalModelBase):
    """يُغلّف AlphaMiner تحت SignalModelBase"""

    @property
    def name(self) -> str:
        return 'alpha_miner'

    @property
    def model_type(self) -> str:
        return 'alpha'

    def is_ready(self) -> bool:
        from alpha.alpha_miner import alpha_miner
        return bool(alpha_miner.valid_alphas)

    def predict(self, df: pd.DataFrame) -> Tuple[int, float]:
        from alpha.alpha_miner import alpha_miner
        try:
            return alpha_miner.get_latest_signal(df)
        except Exception as e:
            logger.debug(f"AlphaSignalModel.predict: {e}")
            return 0, 0.5

    def train(self, df: pd.DataFrame, **kwargs) -> Dict:
        from alpha.alpha_miner import alpha_miner
        result_df = alpha_miner.discover(df)
        report    = alpha_miner.get_edge_report()
        return report

    def get_metrics(self) -> Dict:
        from alpha.alpha_miner import alpha_miner
        return alpha_miner.get_edge_report()


class PPOSignalModel(SignalModelBase):
    """يُغلّف PPOSelector تحت SignalModelBase"""

    @property
    def name(self) -> str:
        return 'ppo_strategy_selector'

    @property
    def model_type(self) -> str:
        return 'rl'

    def is_ready(self) -> bool:
        from meta_ai.ppo_agent import ppo_selector
        return hasattr(ppo_selector, 'strategies')

    def predict(self, df: pd.DataFrame) -> Tuple[int, float]:
        from meta_ai.ppo_agent import ppo_selector
        from meta_ai.regime_classifier import RegimeClassifier
        from strategies.templates import generate_signal
        try:
            # Use actual regime instead of hardcoded 'ranging'
            clf = RegimeClassifier()
            regime = str(clf.get_current_regime(df)).lower().replace('regime.', '')
            strategy, conf = ppo_selector.select(df, regime=regime)
            sig = int(generate_signal(df, strategy).iloc[-1])
            return sig, float(conf)
        except Exception as e:
            logger.debug(f"PPOSignalModel.predict: {e}")
            return 0, 0.5

    def get_metrics(self) -> Dict:
        from meta_ai.ppo_agent import ppo_selector
        return {'strategies': getattr(ppo_selector, 'strategies', [])}
