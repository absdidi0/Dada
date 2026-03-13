"""
signal_models/base.py — Abstract Signal Model Interface
========================================================
فصل واضح بين:
  feature_engineering → signal_models → execution

كل signal model يأخذ DataFrame جاهز بالـ features
ويُعيد (signal: int, confidence: float).

لا يعرف شيئاً عن الـ exchange أو الـ execution.
"""

from abc import ABC, abstractmethod
from typing import Tuple, Dict, Optional
import pandas as pd
import numpy as np


class SignalModelBase(ABC):
    """
    Abstract base لكل signal models.
    Input:  DataFrame بأعمدة features جاهزة
    Output: (signal: -1/0/1, confidence: 0.0-1.0)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """اسم النموذج — يُستخدم في الـ registry"""

    @property
    @abstractmethod
    def model_type(self) -> str:
        """نوع النموذج: 'ml' | 'alpha' | 'rule' | 'rl'"""

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> Tuple[int, float]:
        """
        يُنتج إشارة للشمعة الأخيرة.
        Returns: (signal, confidence)
          signal:     -1 = sell | 0 = flat | 1 = buy
          confidence:  0.0 → 1.0
        """

    @abstractmethod
    def is_ready(self) -> bool:
        """هل النموذج مدرّب وجاهز للتنبؤ؟"""

    # Optional — ليست إلزامية
    def train(self, df: pd.DataFrame, **kwargs) -> Dict:
        """تدريب النموذج — يُعيد metrics"""
        return {}

    def get_metrics(self) -> Dict:
        """آخر metrics معروفة"""
        return {}

    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name}, ready={self.is_ready()})"
