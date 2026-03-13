"""
signal_models/combiner.py — Signal Combiner
=============================================
يجمع إشارات من عدة SignalModelBase بتصويت مرجّح.
مستقل تماماً عن الـ broker والـ execution.
"""

from typing import List, Tuple, Dict, Optional
import numpy as np
from signal_models.base import SignalModelBase
from utils.logger import get_logger

logger = get_logger(__name__)


class SignalCombiner:
    """
    يجمع إشارات من N نماذج بأوزان قابلة للتخصيص.

    طرق الدمج:
        'weighted_vote'  — الإجماع المرجّح (افتراضي)
        'majority'       — أغلبية بسيطة
        'unanimous'      — إجماع كامل (محافظ)
    """

    def __init__(self,
                 models:         List[SignalModelBase],
                 weights:        Optional[List[float]] = None,
                 method:         str   = 'weighted_vote',
                 require_agree:  int   = 2,
                 min_confidence: float = 0.50):
        self.models         = models
        self.weights        = weights or [1.0] * len(models)
        self.method         = method
        self.require_agree  = require_agree
        self.min_confidence = min_confidence

        # normalize weights
        total = sum(self.weights) + 1e-10
        self.weights = [w / total for w in self.weights]

    def predict(self, df) -> Tuple[int, float, List[Dict]]:
        """
        يُنتج الإشارة النهائية.
        Returns: (signal, confidence, votes_detail)
        """
        votes = []
        for model, weight in zip(self.models, self.weights):
            if not model.is_ready():
                votes.append({'model': model.name, 'signal': 0,
                               'confidence': 0.5, 'weight': weight, 'ready': False})
                continue
            try:
                sig, conf = model.predict(df)
                votes.append({'model': model.name, 'signal': int(sig),
                               'confidence': float(conf), 'weight': weight, 'ready': True})
            except Exception as e:
                logger.debug(f"SignalCombiner: {model.name} error: {e}")
                votes.append({'model': model.name, 'signal': 0,
                               'confidence': 0.5, 'weight': weight, 'ready': False})

        if self.method == 'weighted_vote':
            final_sig, final_conf = self._weighted_vote(votes)
        elif self.method == 'majority':
            final_sig, final_conf = self._majority(votes)
        elif self.method == 'unanimous':
            final_sig, final_conf = self._unanimous(votes)
        else:
            final_sig, final_conf = self._weighted_vote(votes)

        # confidence gate
        if final_conf < self.min_confidence:
            return 0, final_conf, votes

        return final_sig, final_conf, votes

    def _weighted_vote(self, votes: List[Dict]) -> Tuple[int, float]:
        buy_w  = sum(v['weight'] * v['confidence'] for v in votes if v['signal'] > 0)
        sell_w = sum(v['weight'] * v['confidence'] for v in votes if v['signal'] < 0)
        total  = buy_w + sell_w + 1e-10

        n_agree_buy  = sum(1 for v in votes if v['signal'] > 0)
        n_agree_sell = sum(1 for v in votes if v['signal'] < 0)

        if n_agree_buy >= self.require_agree and buy_w > sell_w:
            return 1, float(buy_w / total)
        elif n_agree_sell >= self.require_agree and sell_w > buy_w:
            return -1, float(sell_w / total)
        return 0, 0.5

    def _majority(self, votes: List[Dict]) -> Tuple[int, float]:
        sigs = [v['signal'] for v in votes if v['ready']]
        if not sigs:
            return 0, 0.5
        buy  = sigs.count(1)
        sell = sigs.count(-1)
        if buy > sell and buy >= self.require_agree:
            return 1, buy / len(sigs)
        elif sell > buy and sell >= self.require_agree:
            return -1, sell / len(sigs)
        return 0, 0.5

    def _unanimous(self, votes: List[Dict]) -> Tuple[int, float]:
        ready = [v for v in votes if v['ready']]
        if not ready:
            return 0, 0.5
        sigs = [v['signal'] for v in ready]
        if all(s == 1 for s in sigs):
            return 1, float(np.mean([v['confidence'] for v in ready]))
        elif all(s == -1 for s in sigs):
            return -1, float(np.mean([v['confidence'] for v in ready]))
        return 0, 0.5
