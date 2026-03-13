"""
Strategy Selector — مُحسَّن
يربط Regime Classifier + Online Learning + PPO لاختيار أفضل استراتيجية
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional

from config.constants import Regime   # ← الـ import في الأعلى (إصلاح Bug)
from meta_ai.regime_classifier import regime_classifier
from utils.logger import get_logger

logger = get_logger(__name__)


class StrategySelector:
    def __init__(self):
        self.active_strategies = {}
        self.performance_history: Dict[str, List[float]] = {}
        self._ppo_agent = None   # lazy init

    def _get_ppo(self):
        if self._ppo_agent is None:
            try:
                from meta_ai.ppo_agent import create_ppo_agent
                self._ppo_agent = create_ppo_agent(state_dim=20)
            except Exception as e:
                logger.warning(f"PPO init failed: {e}")
        return self._ppo_agent

    def select_strategy(self, df: pd.DataFrame,
                        available_strategies: List[str],
                        use_ppo: bool = True) -> str:
        regime = regime_classifier.get_current_regime(df)
        weights = regime_classifier.get_regime_weights(regime)

        # دمج أداء الاستراتيجيات الأخيرة
        final_weights = {}
        for strategy, base_w in weights.items():
            if strategy not in available_strategies:
                continue
            perf_boost = 0.0
            if strategy in self.performance_history and self.performance_history[strategy]:
                recent = self.performance_history[strategy][-20:]
                perf_boost = float(np.clip(np.mean(recent) * 0.1, -0.1, 0.1))
            final_weights[strategy] = base_w + perf_boost

        if not final_weights:
            return available_strategies[0] if available_strategies else 'trend'

        # PPO override عند وجود ثقة عالية
        if use_ppo:
            ppo = self._get_ppo()
            if ppo is not None:
                try:
                    ppo_strategy = ppo.select(df, regime=str(regime), deterministic=True)
                    if ppo_strategy in available_strategies:
                        logger.debug(f"PPO selected: {ppo_strategy}")
                        return ppo_strategy
                except Exception:
                    pass

        best = max(final_weights, key=final_weights.get)
        logger.info(f"Regime: {regime}, Selected: {best}, Weights: {final_weights}")
        return best

    def should_trade(self, df: pd.DataFrame,
                     strategy_performance: Dict) -> bool:
        regime = regime_classifier.get_current_regime(df)

        if regime == Regime.VOLATILE:
            return strategy_performance.get('sharpe', 0) > 1.0

        if regime == Regime.CALM:
            return True

        return strategy_performance.get('sharpe', 0) > 0.3

    def update_performance(self, strategy_name: str, returns: pd.Series):
        if len(returns) < 2:
            return
        sharpe = (np.sqrt(252) * returns.mean() / returns.std()
                  if returns.std() > 0 else 0)

        if strategy_name not in self.performance_history:
            self.performance_history[strategy_name] = []
        self.performance_history[strategy_name].append(float(sharpe))

        # تحديث PPO
        ppo = self._get_ppo()
        if ppo is not None:
            try:
                reward = float(returns.mean())
                ppo.update_performance(strategy_name, reward)
            except Exception:
                pass

    def get_strategy_score(self, strategy_name: str) -> float:
        if strategy_name not in self.performance_history:
            return 0.5
        return float(np.mean(self.performance_history[strategy_name][-20:]))

    def get_all_scores(self) -> Dict[str, float]:
        return {n: self.get_strategy_score(n)
                for n in self.performance_history}


selector = StrategySelector()
