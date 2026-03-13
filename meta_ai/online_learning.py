"""
Online Learning Module — التعلم المستمر
يتعلم البوت من كل صفقة جديدة ويحدّث نماذجه تلقائياً دون إعادة تدريب كامل
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Deque
from collections import deque
from datetime import datetime
import json
import threading
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier, PassiveAggressiveClassifier
from sklearn.naive_bayes import GaussianNB
import warnings
warnings.filterwarnings('ignore')

from utils.logger import get_logger

logger = get_logger(__name__)


class ExponentialWeightedStats:
    """إحصائيات متحركة بأوزان أسية — تُعطي أهمية أكبر للبيانات الحديثة"""

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha          # معدل التحديث (0.01=بطيء, 0.2=سريع)
        self.mean = None
        self.variance = None
        self.n = 0

    def update(self, value: float):
        if self.mean is None:
            self.mean = value
            self.variance = 0.0
        else:
            delta = value - self.mean
            self.mean += self.alpha * delta
            self.variance = (1 - self.alpha) * (self.variance + self.alpha * delta ** 2)
        self.n += 1

    @property
    def std(self) -> float:
        return np.sqrt(self.variance) if self.variance else 1.0

    def normalize(self, value: float) -> float:
        if self.std < 1e-10:
            return 0.0
        return (value - self.mean) / self.std


class ReplayBuffer:
    """ذاكرة تجارب محدودة الحجم لإعادة التدريب على البيانات المهمة"""

    def __init__(self, capacity: int = 5000):
        self.capacity = capacity
        self.buffer: Deque = deque(maxlen=capacity)
        self.priorities: Deque = deque(maxlen=capacity)

    def add(self, features: np.ndarray, label: int, reward: float):
        priority = abs(reward) + 0.01   # أولوية أعلى للتجارب ذات المكافأة الكبيرة
        self.buffer.append((features, label, reward))
        self.priorities.append(priority)

    def sample(self, n: int) -> List[Tuple]:
        if len(self.buffer) < n:
            return list(self.buffer)
        priorities = np.array(self.priorities)
        probs = priorities / priorities.sum()
        indices = np.random.choice(len(self.buffer), size=n, replace=False, p=probs)
        return [list(self.buffer)[i] for i in indices]

    def __len__(self):
        return len(self.buffer)


class OnlineModel:
    """نموذج واحد قادر على التحديث التدريجي"""

    def __init__(self, name: str, model):
        self.name = name
        self.model = model
        self.scaler = StandardScaler()
        self.fitted = False
        self.n_updates = 0
        self.performance_history: Deque = deque(maxlen=200)
        self.weight = 1.0            # وزن النموذج في التصويت المرجح
        self.feature_stats: List[ExponentialWeightedStats] = []

    def partial_fit(self, X: np.ndarray, y: np.ndarray, classes: np.ndarray = None):
        """تحديث تدريجي بدون إعادة تدريب كامل"""
        try:
            if not self.fitted:
                # أول تدريب — نهيئ الـ stats لكل feature
                self.feature_stats = [ExponentialWeightedStats() for _ in range(X.shape[1])]
                for j in range(X.shape[1]):
                    for val in X[:, j]:
                        self.feature_stats[j].update(val)
                X_scaled = self._scale(X)
                kw = {'classes': classes} if classes is not None else {}
                self.model.partial_fit(X_scaled, y, **kw)
                self.fitted = True
            else:
                # تحديث stats
                for j in range(min(X.shape[1], len(self.feature_stats))):
                    for val in X[:, j]:
                        self.feature_stats[j].update(val)
                X_scaled = self._scale(X)
                kw = {'classes': classes} if classes is not None else {}
                self.model.partial_fit(X_scaled, y, **kw)
            self.n_updates += 1
        except Exception as e:
            logger.warning(f"[OnlineModel:{self.name}] partial_fit error: {e}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return np.zeros(len(X))
        try:
            X_scaled = self._scale(X)
            return self.model.predict(X_scaled)
        except Exception as e:
            logger.warning(f"[OnlineModel:{self.name}] predict error: {e}")
            return np.zeros(len(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return np.full((len(X), 3), 1/3)
        try:
            X_scaled = self._scale(X)
            if hasattr(self.model, 'predict_proba'):
                return self.model.predict_proba(X_scaled)
            # للنماذج التي لا تدعم predict_proba
            preds = self.model.predict(X_scaled)
            proba = np.zeros((len(preds), 3))
            for i, p in enumerate(preds):
                idx = int(p) + 1   # -1→0, 0→1, 1→2
                proba[i, idx] = 1.0
            return proba
        except Exception as e:
            logger.warning(f"[OnlineModel:{self.name}] predict_proba error: {e}")
            return np.full((len(X), 3), 1/3)

    def record_performance(self, correct: bool, reward: float):
        """تسجيل أداء النموذج لضبط وزنه"""
        score = reward if correct else -abs(reward) * 0.5
        self.performance_history.append(score)
        # تحديث الوزن بناءً على متوسط الأداء الأخير
        if len(self.performance_history) >= 20:
            recent = list(self.performance_history)[-50:]
            avg = np.mean(recent)
            # وزن بين 0.1 و 3.0
            self.weight = float(np.clip(1.0 + avg * 10, 0.1, 3.0))

    def _scale(self, X: np.ndarray) -> np.ndarray:
        """تطبيع باستخدام الإحصائيات المتحركة"""
        if not self.feature_stats:
            return X
        X_scaled = X.copy().astype(float)
        for j in range(min(X.shape[1], len(self.feature_stats))):
            X_scaled[:, j] = self.feature_stats[j].normalize(X[:, j])
        return np.nan_to_num(X_scaled, nan=0, posinf=3, neginf=-3)

    @property
    def recent_accuracy(self) -> float:
        if len(self.performance_history) < 5:
            return 0.5
        recent = list(self.performance_history)[-30:]
        return float(np.mean([1 if s > 0 else 0 for s in recent]))


class OnlineLearningSystem:
    """
    نظام التعلم المستمر الرئيسي
    - يتعلم من كل شمعة/صفقة جديدة
    - يُحدّث النماذج تدريجياً (partial_fit)
    - يُوازن بين النماذج بناءً على أدائها الأخير
    - يحتفظ بـ Replay Buffer للبيانات المهمة
    """

    CLASSES = np.array([-1, 0, 1])

    def __init__(self, n_features: int = 20, buffer_capacity: int = 5000,
                 min_samples_before_predict: int = 50):
        self.n_features = n_features
        self.min_samples = min_samples_before_predict
        self.replay_buffer = ReplayBuffer(buffer_capacity)
        self.lock = threading.Lock()

        self.models: Dict[str, OnlineModel] = {
            'sgd_log': OnlineModel('sgd_log',
                SGDClassifier(loss='modified_huber', learning_rate='adaptive',
                              eta0=0.01, random_state=42, max_iter=1000)),
            'sgd_svm': OnlineModel('sgd_svm',
                SGDClassifier(loss='hinge', learning_rate='adaptive',
                              eta0=0.01, random_state=42, max_iter=1000)),
            'pa_classifier': OnlineModel('pa_classifier',
                PassiveAggressiveClassifier(C=0.1, random_state=42,
                                            max_iter=1000, tol=1e-3)),
            'naive_bayes': OnlineModel('naive_bayes', GaussianNB(var_smoothing=1e-8)),
        }

        self.total_updates = 0
        self.prediction_log: Deque = deque(maxlen=1000)
        self.regime_performance: Dict[str, List[float]] = {}
        self._last_features: Optional[np.ndarray] = None
        self._last_prediction: Optional[int] = None

        logger.info(f"OnlineLearningSystem initialized with {len(self.models)} models")

    # ───────────────────────────────────────────────
    #  واجهة رئيسية
    # ───────────────────────────────────────────────

    def update(self, features: np.ndarray, label: int, reward: float,
               regime: str = 'unknown'):
        """
        تحديث لحظي بعد معرفة نتيجة الصفقة/الشمعة
        label: -1 (هبوط), 0 (محايد), 1 (صعود)
        reward: العائد الفعلي (يمكن أن يكون سالباً)
        """
        if features is None or len(features) == 0:
            return

        features = np.array(features, dtype=float).reshape(1, -1)
        # إضافة للـ replay buffer
        self.replay_buffer.add(features[0], label, reward)

        # تحديث كل نموذج
        with self.lock:
            for model in self.models.values():
                model.partial_fit(features, np.array([label]), classes=self.CLASSES)

            # إعادة تدريب على عينات من الـ replay buffer كل 100 تحديث
            self.total_updates += 1
            if self.total_updates % 100 == 0 and len(self.replay_buffer) >= 50:
                self._replay_train()

        # تسجيل أداء النماذج
        if self._last_features is not None and self._last_prediction is not None:
            correct = (self._last_prediction == label)
            for model in self.models.values():
                model.record_performance(correct, reward)

        # تتبع الأداء حسب الـ regime
        if regime not in self.regime_performance:
            self.regime_performance[regime] = []
        self.regime_performance[regime].append(float(reward))

        self._last_features = features
        self._last_prediction = label

    def predict(self, features: np.ndarray) -> Tuple[int, float]:
        """
        تنبؤ بالاتجاه مع درجة ثقة
        Returns: (signal: -1/0/1, confidence: 0-1)
        """
        if self.total_updates < self.min_samples:
            return 0, 0.0

        features = np.array(features, dtype=float).reshape(1, -1)

        votes = {-1: 0.0, 0: 0.0, 1: 0.0}
        total_weight = 0.0

        with self.lock:
            for model in self.models.values():
                if not model.fitted:
                    continue
                try:
                    proba = model.predict_proba(features)[0]
                    # proba shape: (3,) → indices 0,1,2 → classes -1,0,1
                    for i, cls in enumerate([-1, 0, 1]):
                        if i < len(proba):
                            votes[cls] += proba[i] * model.weight
                    total_weight += model.weight
                except Exception as e:
                    logger.debug(f"predict error {model.name}: {e}")

        if total_weight == 0:
            return 0, 0.0

        # تطبيع
        for k in votes:
            votes[k] /= total_weight

        best_signal = max(votes, key=votes.get)
        confidence = votes[best_signal]

        # تسجيل للمراجعة
        self.prediction_log.append({
            'timestamp': datetime.now().isoformat(),
            'signal': best_signal,
            'confidence': confidence,
            'votes': dict(votes)
        })

        confidence = 0.0 if (confidence is None or (isinstance(confidence, float) and (confidence != confidence))) else confidence
        return int(best_signal), float(np.clip(confidence, 0.0, 1.0))

    def batch_update(self, df: pd.DataFrame, feature_cols: List[str],
                     label_col: str = 'future_return_label',
                     reward_col: str = 'future_return'):
        """تحديث دفعي من DataFrame تاريخي لتهيئة النماذج"""
        if feature_cols and label_col in df.columns:
            available = [c for c in feature_cols if c in df.columns]
            X = df[available].fillna(0).values
            y = df[label_col].values
            r = df[reward_col].values if reward_col in df.columns else np.zeros(len(df))

            for i in range(len(X)):
                self.update(X[i], int(y[i]), float(r[i]))

            logger.info(f"Batch update complete: {len(X)} samples, "
                        f"{self.total_updates} total updates")

    # ───────────────────────────────────────────────
    #  إعادة التدريب من الذاكرة
    # ───────────────────────────────────────────────

    def _replay_train(self, n_samples: int = 200):
        """إعادة تدريب على عينات مهمة من الـ replay buffer"""
        samples = self.replay_buffer.sample(n_samples)
        if not samples:
            return
        X = np.array([s[0] for s in samples])
        y = np.array([s[1] for s in samples])
        for model in self.models.values():
            model.partial_fit(X, y, classes=self.CLASSES)

    # ───────────────────────────────────────────────
    #  تقارير وإحصائيات
    # ───────────────────────────────────────────────

    def get_model_stats(self) -> Dict:
        stats = {}
        for name, model in self.models.items():
            stats[name] = {
                'fitted': model.fitted,
                'n_updates': model.n_updates,
                'weight': round(model.weight, 4),
                'recent_accuracy': round(model.recent_accuracy, 4),
            }
        return stats

    def get_regime_performance(self) -> Dict:
        result = {}
        for regime, rewards in self.regime_performance.items():
            if rewards:
                result[regime] = {
                    'mean_reward': round(float(np.mean(rewards[-50:])), 6),
                    'win_rate': round(float(np.mean([r > 0 for r in rewards[-50:]])), 4),
                    'n_samples': len(rewards),
                }
        return result

    def get_best_model(self) -> str:
        if not self.models:
            return 'sgd_log'
        return max(self.models.items(),
                   key=lambda x: x[1].recent_accuracy)[0]

    def save_state(self, filepath: str):
        import pickle
        state = {
            'total_updates': self.total_updates,
            'models': {n: m.model for n, m in self.models.items()
                       if m.fitted},
            'feature_stats': {n: m.feature_stats for n, m in self.models.items()},
            'weights': {n: m.weight for n, m in self.models.items()},
            'regime_performance': self.regime_performance,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        logger.info(f"Online learning state saved → {filepath}")

    def load_state(self, filepath: str):
        import pickle
        try:
            with open(filepath, 'rb') as f:
                state = pickle.load(f)
            self.total_updates = state.get('total_updates', 0)
            for name, model_obj in state.get('models', {}).items():
                if name in self.models:
                    self.models[name].model = model_obj
                    self.models[name].fitted = True
                    self.models[name].feature_stats = state['feature_stats'].get(name, [])
                    self.models[name].weight = state['weights'].get(name, 1.0)
            self.regime_performance = state.get('regime_performance', {})
            logger.info(f"Online learning state loaded ← {filepath} "
                        f"({self.total_updates} updates)")
        except Exception as e:
            logger.warning(f"Could not load online learning state: {e}")


# ── Singleton ──
online_learning_system = OnlineLearningSystem()


# ── Auto-Save/Load Manager ────────────────────────────────────

class OnlineLearningManager:
    """
    يضمن حفظ وتحميل حالة Online Learning تلقائياً
    استخدم هذا بدلاً من online_learning_system مباشرة
    """
    DEFAULT_PATH = "data/online_learning_state.pkl"

    def __init__(self, state_path: str = None):
        self.state_path = state_path or self.DEFAULT_PATH
        self.system = OnlineLearningSystem()
        self._auto_save_every = 200      # احفظ كل 200 تحديث
        self._last_save_updates = 0

    def startup(self) -> bool:
        """استدعِ هذا عند بدء البوت — يحمّل الحالة المحفوظة"""
        import os
        if os.path.exists(self.state_path):
            self.system.load_state(self.state_path)
            logger.info(f"Online learning resumed: "
                        f"{self.system.total_updates} previous updates loaded")
            return True
        logger.info("Online learning: starting fresh (no saved state)")
        return False

    def update(self, features, label: int, reward: float, regime: str = 'unknown'):
        """تحديث + حفظ تلقائي دوري"""
        self.system.update(features, label, reward, regime)
        # حفظ تلقائي
        updates = self.system.total_updates
        if updates - self._last_save_updates >= self._auto_save_every:
            self.save()
            self._last_save_updates = updates

    def predict(self, features):
        return self.system.predict(features)

    def save(self):
        import os
        os.makedirs(os.path.dirname(self.state_path)
                    if '/' in self.state_path else '.', exist_ok=True)
        self.system.save_state(self.state_path)

    def shutdown(self):
        """استدعِ هذا عند إيقاف البوت — يحفظ الحالة النهائية"""
        self.save()
        logger.info(f"Online learning state saved on shutdown "
                    f"({self.system.total_updates} total updates)")

    def get_stats(self):
        return self.system.get_model_stats()


# Singleton مع auto-save
ol_manager = OnlineLearningManager()
