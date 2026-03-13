"""
alpha_models/base.py — Alpha Model Interface
=============================================
AlphaModel = نموذج يُنتج إشارة مستمرة (ليس -1/0/1)
مبنية على IC-tested factors.

مختلف عن SignalModel:
  SignalModel → -1/0/1 (قرار تداول)
  AlphaModel  → قيمة مستمرة تعبّر عن قوة الـ edge
"""

from abc import ABC, abstractmethod
from typing import Dict, Tuple
import pandas as pd


class AlphaModelBase(ABC):

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def compute(self, df: pd.DataFrame) -> pd.Series:
        """
        يُنتج alpha series — قيم مستمرة على كامل df.
        양수 = bullish edge | سالب = bearish edge
        """

    @abstractmethod
    def get_ic(self) -> float:
        """آخر OOS IC محسوب"""

    @abstractmethod
    def get_tstat(self) -> float:
        """t-statistic للـ IC"""

    def is_valid(self, min_ic: float = 0.03, min_tstat: float = 2.0) -> bool:
        return abs(self.get_ic()) >= min_ic and abs(self.get_tstat()) >= min_tstat
