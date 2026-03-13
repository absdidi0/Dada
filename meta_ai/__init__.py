"""
meta_ai — وحدة الذكاء الاصطناعي المتكاملة
تُصدِّر جميع المكونات وتتأكد من تهيئتها صحيحة
"""

from meta_ai.ensemble import Ensemble, StackingEnsemble, VotingEnsemble
from meta_ai.ensemble_learning import EnsembleSystem, EnsembleRegressor, ensemble_system
from meta_ai.hmm_regime import HiddenMarkovModel, RegimeClassifierAdvanced, regime_classifier_advanced
from meta_ai.regime_classifier import RegimeClassifier, regime_classifier
from meta_ai.strategy_selector import StrategySelector, selector
from meta_ai.auto_optimizer import AutoOptimizer, auto_optimizer
from meta_ai.online_learning import OnlineLearningSystem, online_learning_system
from meta_ai.parallel_engine import ParallelEngine, parallel_engine
from meta_ai.self_evolving import SelfEvolvingSystem, self_evolving_system

# PPO و TFT — lazy init (ثقيلة وتحتاج PyTorch)
def get_ppo_agent(state_dim: int = 20):
    from meta_ai.ppo_agent import create_ppo_agent
    return create_ppo_agent(state_dim)

def get_tft_model(n_features: int, historical: int = 72, future: int = 24):
    from meta_ai.tft_model import create_tft_model
    return create_tft_model(n_features, historical, future)

__all__ = [
    'Ensemble', 'StackingEnsemble', 'VotingEnsemble',
    'EnsembleSystem', 'EnsembleRegressor', 'ensemble_system',
    'HiddenMarkovModel', 'RegimeClassifierAdvanced', 'regime_classifier_advanced',
    'RegimeClassifier', 'regime_classifier',
    'StrategySelector', 'selector',
    'AutoOptimizer', 'auto_optimizer',
    'OnlineLearningSystem', 'online_learning_system',
    'ParallelEngine', 'parallel_engine',
    'SelfEvolvingSystem', 'self_evolving_system',
    'get_ppo_agent', 'get_tft_model',
]
