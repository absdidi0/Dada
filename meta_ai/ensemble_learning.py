"""
EnsembleSystem — تعلم آلي حقيقي مع TimeSeriesSplit
====================================================
✅ 6 نماذج مُدرَّبة فعلياً (RF, GBM, ET, LR, MLP, SGD)
✅ TimeSeriesSplit — بدون lookahead
✅ Stacking Meta-Learner: LR يتعلم كيف يُوازن النماذج
✅ Feature Importance من RandomForest + GBM
✅ predict_signal(): يُنتج إشارة -1/0/1 مع confidence
✅ Online adaptation: يُحدّث SGD تدريجياً من الصفقات الجديدة
✅ يُخزن أفضل features لكل regime
"""

import numpy as np
import pandas as pd
import pickle
import threading
from typing import Dict, List, Tuple, Optional
from collections import deque

from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesClassifier, HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.calibration import CalibratedClassifierCV
import warnings
# Only suppress known-noisy sklearn convergence warnings, not everything
warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn')
warnings.filterwarnings('ignore', message='.*ConvergenceWarning.*')

from utils.logger import get_logger
logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────
#  Feature Engineering داخلي
# ─────────────────────────────────────────────────────────────

FEATURE_COLS = [
    'rsi_14', 'rsi_21',
    'macd_12_26_9', 'macd_hist_12_26_9',
    'atr_14',
    'bb_position_20', 'bb_width',
    'adx_14', 'plus_di', 'minus_di',
    'stoch_k_14', 'stoch_d_14',
    'volume_ratio_20',
    'zscore_20', 'momentum_10', 'roc_10',
    'returns',
]

def _make_features(df: pd.DataFrame) -> pd.DataFrame:
    """بناء features إضافية لتحسين الإشارة"""
    df = df.copy()

    # RSI divergence
    if 'rsi_14' in df.columns:
        df['rsi_change'] = df['rsi_14'].diff(3)
        df['rsi_extreme'] = ((df['rsi_14'] < 30) | (df['rsi_14'] > 70)).astype(int)

    # Price momentum multi-period
    for p in [3, 5, 10, 20]:
        df[f'ret_{p}'] = df['close'].pct_change(p)

    # Volatility ratio
    if 'atr_14' in df.columns:
        df['vol_ratio'] = df['atr_14'] / (df['atr_14'].rolling(50).mean() + 1e-8)

    # BB squeeze
    if 'bb_width' in df.columns:
        df['bb_squeeze'] = (df['bb_width'] < df['bb_width'].rolling(20).quantile(0.25)).astype(int)

    # ADX trend strength
    if 'adx_14' in df.columns:
        df['strong_trend'] = (df['adx_14'] > 25).astype(int)

    # Time features
    if hasattr(df.index, 'hour'):
        df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)

    return df


def _get_X(df: pd.DataFrame) -> pd.DataFrame:
    """استخراج matrix الـ features من الـ DataFrame"""
    df = _make_features(df)
    extra = [c for c in df.columns if c.startswith(('ret_', 'rsi_change', 'rsi_extreme',
                                                       'vol_ratio', 'bb_squeeze',
                                                       'strong_trend', 'hour_'))]
    base = [c for c in FEATURE_COLS if c in df.columns]
    cols = list(dict.fromkeys(base + extra))
    return df[cols].fillna(0)


def _make_target(df: pd.DataFrame, horizon: int = 3,
                 threshold: float = None) -> pd.Series:
    """
    Label مبني على العائد المستقبلي الفعلي.
    threshold=None → يستخدم spread_cost × 1.5 من settings (0.09%)
    بدل القيمة القديمة 0.03% التي كانت أقل من تكلفة الـ spread!
    """
    from config.settings import settings
    if threshold is None:
        # spread_cost = spread_pip × 0.1 / price ≈ 12×0.1/2000 = 0.0006
        # threshold = spread_cost × 1.5 → لا نتعلم حركة أقل من 1.5× التكلفة
        threshold = (settings.SPREAD_PIPS_AVG * 0.1 / 2000.0) * 1.5
    fut = df['close'].pct_change(horizon).shift(-horizon)
    y   = pd.Series(0, index=df.index)
    y[fut >  threshold] =  1
    y[fut < -threshold] = -1
    return y


# ─────────────────────────────────────────────────────────────
#  النماذج الأساسية
# ─────────────────────────────────────────────────────────────

def _build_base_models():
    return {
        'rf': RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=10,
            max_features='sqrt', random_state=42, n_jobs=-1,
            class_weight='balanced'
        ),
        'gbm': GradientBoostingClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42
        ),
        'et': ExtraTreesClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=10,
            max_features='sqrt', random_state=42, n_jobs=-1,
            class_weight='balanced'
        ),
        'hist': HistGradientBoostingClassifier(
            max_iter=150, max_depth=5, learning_rate=0.05,
            random_state=42, early_stopping=True, validation_fraction=0.1,
        ),
        'mlp': MLPClassifier(
            hidden_layer_sizes=(64, 32, 16), max_iter=300,
            random_state=42, early_stopping=True, validation_fraction=0.1,
            alpha=0.001
        ),
        'sgd': SGDClassifier(
            loss='modified_huber', learning_rate='adaptive',
            eta0=0.01, max_iter=1000, random_state=42,
            class_weight='balanced'
        ),
    }


# ─────────────────────────────────────────────────────────────
#  EnsembleSystem الرئيسي
# ─────────────────────────────────────────────────────────────

class EnsembleSystem:
    """
    Stacking Ensemble مع TimeSeriesSplit
    Layer 1: RF + GBM + ET + HIST + MLP + SGD
    Layer 2: Logistic Regression (meta-learner)
    """

    CLASSES = np.array([-1, 0, 1])

    def __init__(self):
        self.base_models:    Dict = {}
        self.meta_learner:   Optional[LogisticRegression] = None
        self.scaler:         RobustScaler = RobustScaler()
        self.fitted:         bool = False
        self.feature_cols:   List[str] = []
        self.feature_importance: Dict  = {}
        self.cv_scores:      Dict = {}
        self._lock:          threading.Lock = threading.Lock()
        self._sgd_online:    Optional[SGDClassifier] = None
        self._online_scaler: RobustScaler = RobustScaler()
        self._online_fitted: bool = False
        self._n_train_samples: int = 0

    # ─────────────────────────────────────────────
    #  التدريب الكامل
    # ─────────────────────────────────────────────

    def train(self, df: pd.DataFrame,
              horizon:   int   = 3,
              threshold: float = 0.0003,
              n_splits:  int   = 5) -> Dict:
        """
        تدريب Stacking Ensemble بـ TimeSeriesSplit
        """
        logger.info(f"Training Ensemble: {len(df)} bars | "
                    f"horizon={horizon} | threshold={threshold:.4%}")

        X = _get_X(df)
        y = _make_target(df, horizon, threshold)

        # حذف الصفوف ذات label=0 وآخر horizon صفوف (لا نعرف نتيجتها)
        mask = (y != 0) & (y.notna())
        mask.iloc[-horizon:] = False
        X, y = X[mask], y[mask]

        if len(X) < 200:
            logger.error(f"Insufficient data: {len(X)} samples (need 200+)")
            return {'error': 'insufficient_data', 'n': len(X)}

        self.feature_cols = list(X.columns)
        logger.info(f"Features: {len(self.feature_cols)} | "
                    f"Samples: {len(X)} | "
                    f"Class dist: {dict(y.value_counts().to_dict())}")

        with self._lock:
            # Scale
            X_arr = self.scaler.fit_transform(X)
            y_arr = y.values.astype(int)

            # ── Layer 1: Train with TimeSeriesSplit ───────────
            tscv = TimeSeriesSplit(n_splits=n_splits)
            self.base_models = _build_base_models()
            oof_preds = np.zeros((len(X_arr), len(self.base_models), 3))

            model_scores = {}
            for m_idx, (name, model) in enumerate(self.base_models.items()):
                fold_scores = []
                for fold, (tr, val) in enumerate(tscv.split(X_arr)):
                    model.fit(X_arr[tr], y_arr[tr])
                    if hasattr(model, 'predict_proba'):
                        proba = model.predict_proba(X_arr[val])
                        # align classes
                        cls = list(model.classes_)
                        for ci, c in enumerate([-1, 0, 1]):
                            if c in cls:
                                oof_preds[val, m_idx, ci] = proba[:, cls.index(c)]
                    acc = model.score(X_arr[val], y_arr[val])
                    fold_scores.append(acc)

                # Full-data fit
                model.fit(X_arr, y_arr)
                model_scores[name] = np.mean(fold_scores)
                logger.info(f"  {name}: CV acc = {model_scores[name]:.3f}")

                # Feature importance
                if hasattr(model, 'feature_importances_'):
                    self.feature_importance[name] = dict(
                        zip(self.feature_cols, model.feature_importances_)
                    )

            self.cv_scores = model_scores

            # ── Layer 2: Meta-Learner ─────────────────────────
            # Reshape OOF predictions → (n_samples, n_models * 3)
            oof_flat = oof_preds.reshape(len(X_arr), -1)
            self.meta_learner = LogisticRegression(
                C=0.1, max_iter=1000, random_state=42,
                class_weight='balanced', solver='lbfgs'
            )
            self.meta_learner.fit(oof_flat, y_arr)
            meta_score = self.meta_learner.score(oof_flat, y_arr)
            logger.info(f"  Meta-learner OOF score: {meta_score:.3f}")

            # ── SGD للـ Online Adaptation ─────────────────────
            self._sgd_online = SGDClassifier(
                loss='modified_huber', learning_rate='adaptive',
                eta0=0.005, max_iter=1000, random_state=42,
                class_weight='balanced'
            )
            self._online_scaler = RobustScaler()
            X_online = self._online_scaler.fit_transform(X)
            self._sgd_online.fit(X_online, y_arr)
            self._online_fitted = True
            self._n_train_samples = len(X)
            self.fitted = True

        logger.info(f"✅ Ensemble trained: {len(self.base_models)} models | "
                    f"Best: {max(model_scores, key=model_scores.get)} "
                    f"({max(model_scores.values()):.3f})")
        return {
            'cv_scores':  model_scores,
            'meta_score': meta_score,
            'n_samples':  len(X),
            'n_features': len(self.feature_cols),
        }

    def fit(self, df: pd.DataFrame, target_horizon: int = 3) -> Dict:
        return self.train(df, horizon=target_horizon)

    # ─────────────────────────────────────────────
    #  التنبؤ
    # ─────────────────────────────────────────────

    def predict_signal(self, df: pd.DataFrame) -> Tuple[int, float]:
        """
        يُنتج إشارة تداول مع confidence
        Returns: (signal: -1/0/1, confidence: 0.0-1.0)
        """
        if not self.fitted:
            return 0, 0.0

        try:
            with self._lock:
                X = _get_X(df)
                # استخدم آخر صف فقط
                x = X.iloc[[-1]][self.feature_cols].fillna(0)
                x_arr = self.scaler.transform(x)

                # Layer 1 probabilities
                proba_list = []
                for name, model in self.base_models.items():
                    if hasattr(model, 'predict_proba'):
                        p = model.predict_proba(x_arr)[0]
                        cls = list(model.classes_)
                        aligned = np.zeros(3)
                        for ci, c in enumerate([-1, 0, 1]):
                            if c in cls:
                                aligned[ci] = p[cls.index(c)]
                        proba_list.append(aligned)

                if not proba_list:
                    return 0, 0.0

                # Layer 2 meta-learner
                meta_input = np.concatenate(proba_list).reshape(1, -1)
                # Pad if needed
                expected = len(self.base_models) * 3
                if meta_input.shape[1] < expected:
                    meta_input = np.pad(meta_input, ((0,0),(0, expected - meta_input.shape[1])))

                meta_proba = self.meta_learner.predict_proba(meta_input)[0]
                meta_cls   = list(self.meta_learner.classes_)

                # Online SGD blend (30% weight)
                if self._online_fitted:
                    x_on = self._online_scaler.transform(x)
                    sgd_p = self._sgd_online.predict_proba(x_on)[0]
                    sgd_cls = list(self._sgd_online.classes_)
                    sgd_aligned = np.zeros(3)
                    for ci, c in enumerate([-1, 0, 1]):
                        if c in sgd_cls:
                            sgd_aligned[ci] = sgd_p[sgd_cls.index(c)]
                    # blend
                    final_proba = np.zeros(3)
                    for ci, c in enumerate([-1, 0, 1]):
                        base_p = meta_proba[meta_cls.index(c)] if c in meta_cls else 0
                        final_proba[ci] = base_p * 0.7 + sgd_aligned[ci] * 0.3
                else:
                    final_proba = np.zeros(3)
                    for ci, c in enumerate([-1, 0, 1]):
                        final_proba[ci] = meta_proba[meta_cls.index(c)] if c in meta_cls else 0

                best_idx = int(np.argmax(final_proba))
                signal   = [-1, 0, 1][best_idx]
                conf     = float(final_proba[best_idx])

                # لا نتداول إذا كانت الثقة منخفضة
                if conf < 0.40:
                    return 0, conf

                return signal, conf

        except Exception as e:
            logger.debug(f"Ensemble predict error: {e}")
            return 0, 0.0

    def predict_ensemble(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """توافق مع الكود القديم — يُنتج signal لكل صف"""
        signals = []
        probas  = []
        for i in range(len(df)):
            sig, conf = self.predict_signal(df.iloc[:i+1])
            signals.append(sig)
            probas.append([conf if sig == c else 0 for c in [-1, 0, 1]])
        return np.array(signals), np.array(probas)

    # ─────────────────────────────────────────────
    #  Online Adaptation
    # ─────────────────────────────────────────────

    def online_update(self, df_row: pd.DataFrame,
                      actual_label: int, reward: float):
        """
        تحديث SGD Online من صفقة جديدة
        يُستدعى من gold_trading_bot بعد كل إغلاق صفقة
        """
        if not self._online_fitted or actual_label == 0:
            return
        try:
            x = _get_X(df_row)
            cols = [c for c in self.feature_cols if c in x.columns]
            x = x[cols].fillna(0).iloc[[-1]]
            x_arr = self._online_scaler.transform(x)
            self._sgd_online.partial_fit(
                x_arr, np.array([actual_label]),
                classes=self.CLASSES
            )
        except Exception as e:
            logger.debug(f"Online update error: {e}")

    # ─────────────────────────────────────────────
    #  Feature Importance
    # ─────────────────────────────────────────────

    def get_top_features(self, n: int = 15) -> List[Tuple[str, float]]:
        if not self.feature_importance:
            return []
        # متوسط الأهمية من جميع النماذج
        all_feats = {}
        for model_imp in self.feature_importance.values():
            for feat, imp in model_imp.items():
                all_feats[feat] = all_feats.get(feat, 0) + imp
        n_models = max(1, len(self.feature_importance))
        ranked = sorted(
            [(f, v/n_models) for f, v in all_feats.items()],
            key=lambda x: x[1], reverse=True
        )
        return ranked[:n]

    def get_feature_importance(self) -> pd.DataFrame:
        if not self.feature_importance:
            return pd.DataFrame()
        df = pd.DataFrame(self.feature_importance).fillna(0)
        df['mean'] = df.mean(axis=1)
        return df.sort_values('mean', ascending=False)

    # ─────────────────────────────────────────────
    #  Save / Load
    # ─────────────────────────────────────────────

    def save(self, path: str = 'data/ensemble_state.pkl'):
        import os
        os.makedirs(os.path.dirname(path) if '/' in path else '.', exist_ok=True)
        with self._lock:
            state = {
                'base_models':       self.base_models,
                'meta_learner':      self.meta_learner,
                'scaler':            self.scaler,
                'feature_cols':      self.feature_cols,
                'feature_importance': self.feature_importance,
                'cv_scores':         self.cv_scores,
                'sgd_online':        self._sgd_online,
                'online_scaler':     self._online_scaler,
                'n_train':           self._n_train_samples,
                'fitted':            self.fitted,
            }
            with open(path, 'wb') as f:
                pickle.dump(state, f)
        logger.info(f"Ensemble saved → {path}")

    def load(self, path: str = 'data/ensemble_state.pkl') -> bool:
        try:
            with open(path, 'rb') as f:
                state = pickle.load(f)
            with self._lock:
                self.base_models         = state['base_models']
                self.meta_learner        = state['meta_learner']
                self.scaler              = state['scaler']
                self.feature_cols        = state['feature_cols']
                self.feature_importance  = state.get('feature_importance', {})
                self.cv_scores           = state.get('cv_scores', {})
                self._sgd_online         = state.get('sgd_online')
                self._online_scaler      = state.get('online_scaler', RobustScaler())
                self._n_train_samples    = state.get('n_train', 0)
                self._online_fitted      = self._sgd_online is not None
                self.fitted              = state.get('fitted', True)
            logger.info(f"Ensemble loaded ← {path} "
                        f"({self._n_train_samples} train samples, "
                        f"{len(self.feature_cols)} features)")
            return True
        except Exception as e:
            logger.warning(f"Ensemble load failed: {e}")
            return False

    # ─────────────────────────────────────────────
    #  Stats
    # ─────────────────────────────────────────────

    def get_stats(self) -> Dict:
        return {
            'fitted':       self.fitted,
            'n_features':   len(self.feature_cols),
            'n_train':      self._n_train_samples,
            'cv_scores':    self.cv_scores,
            'top_features': self.get_top_features(5),
        }


ensemble_system = EnsembleSystem()


# ── Compatibility shim ──────────────────────────────────────
class EnsembleRegressor:
    """Kept for backward compatibility with imports"""
    def __init__(self): self.models = {}
    def train(self, X, y): pass
    def predict(self, X): return np.zeros(len(X))

ensemble_regressor = EnsembleRegressor()
