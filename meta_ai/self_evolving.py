"""
Self-Evolving Trading System — النظام ذاتي التطور
الدماغ الرئيسي الذي يربط كل المكونات:
- يراقب الأداء باستمرار
- يُحدّث نماذج الـ ML عبر Online Learning
- يُعيد تحسين المعاملات تلقائياً عند تراجع الأداء
- يكتشف استراتيجيات جديدة ليلاً (Nightly Alpha Factory)
- يُوازن بين الاستراتيجيات بناءً على الـ Regime الحالي
"""

import numpy as np
import pandas as pd
import threading
import time
import json
import os
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from collections import deque
from dataclasses import dataclass, field

from utils.logger import get_logger
from meta_ai.online_learning import OnlineLearningSystem, online_learning_system
from meta_ai.hmm_regime import RegimeClassifierAdvanced
from meta_ai.ensemble_learning import EnsembleSystem

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────
#  هياكل البيانات
# ─────────────────────────────────────────────────────────────

@dataclass
class StrategyRecord:
    """سجل أداء استراتيجية واحدة"""
    name: str
    params: Dict = field(default_factory=dict)
    sharpe_history: deque = field(default_factory=lambda: deque(maxlen=100))
    win_rate_history: deque = field(default_factory=lambda: deque(maxlen=100))
    active: bool = True
    last_optimized: Optional[datetime] = None
    generation: int = 0          # كم مرة تطورت

    @property
    def current_sharpe(self) -> float:
        if not self.sharpe_history:
            return 0.0
        return float(np.mean(list(self.sharpe_history)[-20:]))

    @property
    def current_win_rate(self) -> float:
        if not self.win_rate_history:
            return 0.5
        return float(np.mean(list(self.win_rate_history)[-20:]))

    def add_result(self, sharpe: float, win_rate: float):
        self.sharpe_history.append(sharpe)
        self.win_rate_history.append(win_rate)

    def is_degrading(self, threshold: float = -0.5) -> bool:
        """هل أداء الاستراتيجية يتراجع؟"""
        if len(self.sharpe_history) < 10:
            return False
        recent = list(self.sharpe_history)[-10:]
        older = list(self.sharpe_history)[-20:-10] if len(self.sharpe_history) >= 20 else recent
        return float(np.mean(recent)) - float(np.mean(older)) < threshold


@dataclass
class SystemState:
    """الحالة الكاملة للنظام في لحظة معينة"""
    timestamp: str = ""
    current_regime: str = "ranging"
    active_strategy: str = "trend"
    online_updates: int = 0
    total_trades: int = 0
    portfolio_return: float = 0.0
    last_nightly_run: Optional[str] = None
    evolution_count: int = 0


# ─────────────────────────────────────────────────────────────
#  النظام الرئيسي
# ─────────────────────────────────────────────────────────────

class SelfEvolvingSystem:
    """
    النظام ذاتي التطور — يعمل باستمرار في الخلفية
    
    دورة حياته:
    1. [لحظي]  يستقبل بيانات جديدة → يُحدّث Online Learning
    2. [كل ساعة] يُقيّم أداء الاستراتيجيات → يُعيد التوازن
    3. [عند التراجع] يُشغّل إعادة التحسين (Optuna)
    4. [كل ليلة] يُشغّل Nightly Alpha Factory
    5. [تلقائياً] يكتشف ويتبنى استراتيجيات أفضل
    """

    def __init__(self,
                 performance_window: int = 50,
                 degradation_threshold: float = -0.3,
                 reoptimize_after_n_bars: int = 500):

        self.performance_window = performance_window
        self.degradation_threshold = degradation_threshold
        self.reoptimize_interval = reoptimize_after_n_bars

        # مكونات النظام
        self.online_learner: OnlineLearningSystem = online_learning_system
        self.regime_classifier = RegimeClassifierAdvanced()
        self.ensemble: Optional[EnsembleSystem] = None

        # سجلات الاستراتيجيات
        self.strategy_records: Dict[str, StrategyRecord] = {
            name: StrategyRecord(name=name)
            for name in ['trend', 'reversion', 'breakout', 'momentum', 'scalping']
        }

        # حالة النظام
        self.state = SystemState(timestamp=datetime.now().isoformat())
        self.bars_since_reoptimize = 0
        self.total_bars = 0

        # تاريخ الأداء الكلي
        self.equity_curve: deque = deque(maxlen=10000)
        self.equity_curve.append(1.0)

        # أفضل الـ alphas المكتشفة
        self.discovered_alphas: List[Dict] = []

        # مسار حفظ الحالة
        self.state_file = "data/evolving_state.json"

        # Thread للتشغيل في الخلفية
        self._background_thread: Optional[threading.Thread] = None
        self._running = False

        # قفل للتزامن
        self._lock = threading.Lock()

        logger.info("SelfEvolvingSystem initialized")

    # ─────────────────────────────────────────────
    #  الحلقة الرئيسية
    # ─────────────────────────────────────────────

    def process_bar(self, df: pd.DataFrame,
                    strategy_name: str,
                    signal: pd.Series,
                    actual_return: float) -> Dict:
        """
        تُستدعى مع كل شمعة جديدة
        Returns: dict يحتوي على التوصية الحالية
        """
        with self._lock:
            self.total_bars += 1
            self.bars_since_reoptimize += 1

            # 1. تحديث Regime
            try:
                self.regime_classifier.hmm.fit(df.tail(200))
                regime_series = self.regime_classifier.classify(df.tail(50))
                current_regime = regime_series.iloc[-1] if len(regime_series) > 0 else 'ranging'
            except Exception:
                current_regime = self.state.current_regime
            self.state.current_regime = str(current_regime)

            # 2. استخراج features للـ Online Learning
            features = self._extract_features(df)

            # 3. تحويل الـ return إلى label
            label = 1 if actual_return > 0.0002 else (-1 if actual_return < -0.0002 else 0)

            # 4. تحديث Online Learning
            self.online_learner.update(
                features=features,
                label=label,
                reward=actual_return,
                regime=str(current_regime)
            )
            self.state.online_updates = self.online_learner.total_updates

            # 5. تحديث سجل الاستراتيجية
            if strategy_name in self.strategy_records:
                returns_series = df['close'].pct_change() * signal.shift(1)
                returns_series = returns_series.dropna()
                if len(returns_series) > 10:
                    sharpe = float(np.sqrt(252) * returns_series.mean() /
                                   returns_series.std()) if returns_series.std() > 0 else 0
                    win_rate = float((returns_series > 0).mean())
                    self.strategy_records[strategy_name].add_result(sharpe, win_rate)

            # 6. تحديث equity curve
            self.equity_curve.append(
                self.equity_curve[-1] * (1 + actual_return)
            )

            # 7. هل يجب إعادة التحسين؟
            should_reoptimize = (
                self.bars_since_reoptimize >= self.reoptimize_interval or
                self.strategy_records[strategy_name].is_degrading(self.degradation_threshold)
            )

            # 8. اختيار أفضل استراتيجية
            best_strategy = self._select_best_strategy(str(current_regime))

            # 9. تنبؤ Online Learning
            ol_signal, ol_confidence = self.online_learner.predict(features)

            return {
                'recommended_strategy': best_strategy,
                'current_regime': str(current_regime),
                'ol_signal': ol_signal,
                'ol_confidence': ol_confidence,
                'should_reoptimize': should_reoptimize,
                'total_bars': self.total_bars,
                'online_updates': self.state.online_updates,
                'strategy_sharpes': {
                    n: round(r.current_sharpe, 3)
                    for n, r in self.strategy_records.items()
                },
            }

    def trigger_reoptimization(self, df: pd.DataFrame,
                                strategy_name: str) -> Dict:
        """
        إعادة تحسين معاملات الاستراتيجية باستخدام Optuna
        تُستدعى عند اكتشاف تراجع في الأداء
        """
        logger.info(f"Re-optimizing {strategy_name} (generation "
                    f"{self.strategy_records[strategy_name].generation + 1})...")

        try:
            from meta_ai.auto_optimizer import AutoOptimizer
            from strategies.templates import generate_signal

            optimizer = AutoOptimizer(n_trials=50)

            param_space = self._get_param_space(strategy_name)

            def strategy_func(df_inner, params):
                return generate_signal(df_inner, strategy_name, params)

            best_params = optimizer.optimize_strategy_params(df, strategy_func, param_space)

            if best_params:
                self.strategy_records[strategy_name].params = best_params
                self.strategy_records[strategy_name].generation += 1
                self.strategy_records[strategy_name].last_optimized = datetime.now()
                self.state.evolution_count += 1
                self.bars_since_reoptimize = 0

                logger.info(f"{strategy_name} evolved to generation "
                            f"{self.strategy_records[strategy_name].generation}: {best_params}")

                return {'status': 'success', 'best_params': best_params,
                        'generation': self.strategy_records[strategy_name].generation}

        except Exception as e:
            logger.warning(f"Re-optimization failed for {strategy_name}: {e}")

        return {'status': 'failed', 'best_params': {}}

    # ─────────────────────────────────────────────
    #  Nightly Alpha Factory
    # ─────────────────────────────────────────────

    def run_nightly_alpha_factory(self, df: pd.DataFrame,
                                   macro_df: Optional[pd.DataFrame] = None) -> List[Dict]:
        """
        المصنع الليلي لاكتشاف الـ Alphas
        يعمل كل ليلة لاكتشاف استراتيجيات جديدة ودمج بيانات الاقتصاد الكلي
        """
        logger.info("=== Nightly Alpha Factory Started ===")
        start_time = time.time()
        new_alphas = []

        # دمج البيانات الاقتصادية الكلية إن وجدت
        if macro_df is not None and not macro_df.empty:
            df = self._merge_macro_data(df, macro_df)
            logger.info(f"Added {len(macro_df.columns)} macro features from FRED")

        # 1. Alpha Mining بالخوارزميات الجينية
        try:
            from alpha.alpha_miner import AlphaMiner
            from meta_ai.parallel_engine import parallel_engine

            miner = AlphaMiner(target_alphas=500)
            candidate_alphas = miner.generate_indicator_alphas(df)
            candidate_alphas += miner.generate_pair_alphas(df)

            # إضافة alphas خاصة بالاقتصاد الكلي
            if macro_df is not None:
                macro_alphas = self._generate_macro_alphas(df)
                candidate_alphas += macro_alphas
                logger.info(f"Generated {len(macro_alphas)} macro-based alphas")

            # تقييم متوازٍ
            alpha_exprs = [(f"alpha_{i}", str(a[0])) for i, a in enumerate(candidate_alphas)]
            results = parallel_engine.run_parallel_alpha_scan(df, alpha_exprs, min_ic=0.015)

            for r in results[:20]:   # أفضل 20
                new_alphas.append({
                    'id': r.alpha_id,
                    'expression': r.expression,
                    'ic': r.ic,
                    'sharpe': r.sharpe,
                    'discovered_at': datetime.now().isoformat(),
                })

        except Exception as e:
            logger.warning(f"Alpha mining error: {e}")

        # 2. استراتيجيات FRED الاقتصادية
        try:
            if macro_df is not None and not macro_df.empty:
                fred_alphas = self._discover_fred_strategies(df, macro_df)
                new_alphas.extend(fred_alphas)
                logger.info(f"Discovered {len(fred_alphas)} FRED-based alphas")
        except Exception as e:
            logger.warning(f"FRED alpha discovery error: {e}")

        # 3. إعادة تدريب Ensemble إذا كانت هناك بيانات كافية
        try:
            if len(df) > 500:
                if self.ensemble is None:
                    self.ensemble = EnsembleSystem()
                train_results = self.ensemble.train(df)
                fitted = sum(1 for v in train_results.values() if v.get('fitted'))
                logger.info(f"Ensemble retrained: {fitted} models fitted")
        except Exception as e:
            logger.warning(f"Ensemble retraining error: {e}")

        # حفظ النتائج
        self.discovered_alphas = (self.discovered_alphas + new_alphas)[-200:]
        self.state.last_nightly_run = datetime.now().isoformat()

        elapsed = time.time() - start_time
        logger.info(f"=== Nightly Alpha Factory Done: {len(new_alphas)} alphas "
                    f"in {elapsed:.1f}s ===")

        return new_alphas

    def schedule_nightly(self, df_provider: callable,
                          macro_provider: Optional[callable] = None,
                          run_hour: int = 2):
        """
        جدولة التشغيل الليلي تلقائياً
        df_provider: دالة تُعيد آخر DataFrame
        """
        def nightly_loop():
            while self._running:
                now = datetime.now()
                if now.hour == run_hour and now.minute < 5:
                    logger.info("Nightly factory trigger (scheduled)")
                    try:
                        df = df_provider()
                        macro_df = macro_provider() if macro_provider else None
                        self.run_nightly_alpha_factory(df, macro_df)
                        self.save_state()
                    except Exception as e:
                        logger.error(f"Nightly factory error: {e}")
                    time.sleep(300)   # انتظر 5 دقائق لتجنب التشغيل المزدوج
                time.sleep(60)

        self._running = True
        self._background_thread = threading.Thread(
            target=nightly_loop, daemon=True, name="NightlyAlphaFactory"
        )
        self._background_thread.start()
        logger.info(f"Nightly Alpha Factory scheduled at {run_hour:02d}:00")

    def stop_background(self):
        self._running = False
        if self._background_thread:
            self._background_thread.join(timeout=5)

    # ─────────────────────────────────────────────
    #  FRED + Alpha Mining Integration
    # ─────────────────────────────────────────────

    def _generate_macro_alphas(self, df: pd.DataFrame) -> List[Tuple[str, pd.Series]]:
        """
        توليد Alphas مرتبطة بالاقتصاد الكلي
        يبحث عن علاقات بين التضخم/الفائدة وحركة الذهب
        """
        alphas = []
        macro_cols = ['interest_rate', 'inflation', 'dxy', 'vix', 'unemployment']
        available = [c for c in macro_cols if c in df.columns]

        for col in available:
            series = df[col].ffill()

            # Alpha 1: اتجاه البيانات الاقتصادية
            trend = series.diff(5).fillna(0)
            alphas.append((f'macro_trend_{col}', trend))

            # Alpha 2: انحراف عن المتوسط
            zscore = ((series - series.rolling(20).mean()) /
                      (series.rolling(20).std() + 1e-8)).fillna(0)
            alphas.append((f'macro_zscore_{col}', zscore))

            # Alpha 3: العلاقة مع سعر الذهب (تأخير 1-5 أيام)
            for lag in [1, 3, 5]:
                lagged = series.shift(lag).fillna(0)
                # علاقة عكسية مع الدولار، طردية مع التضخم
                if col == 'dxy':
                    alphas.append((f'macro_dxy_lag{lag}', -lagged))
                elif col == 'inflation':
                    alphas.append((f'macro_inflation_lag{lag}', lagged))
                elif col == 'interest_rate':
                    # الفائدة المرتفعة تُضغط على الذهب
                    rate_change = series.diff(1).shift(lag).fillna(0)
                    alphas.append((f'macro_rate_change_lag{lag}', -rate_change))

        # Alpha الكبير: نموذج الاقتصاد الكلي المركّب
        if 'inflation' in df.columns and 'interest_rate' in df.columns:
            real_rate = df['inflation'].ffill() - df['interest_rate'].ffill()
            alphas.append(('macro_real_rate', real_rate.fillna(0)))

        if 'dxy' in df.columns and 'vix' in df.columns:
            crisis_signal = -(df['dxy'].pct_change(5) * df['vix'].pct_change(5)).fillna(0)
            alphas.append(('macro_crisis_signal', crisis_signal))

        return alphas

    def _discover_fred_strategies(self, df: pd.DataFrame,
                                   macro_df: pd.DataFrame) -> List[Dict]:
        """اكتشاف استراتيجيات مرتبطة ببيانات FRED"""
        results = []

        macro_cols = [c for c in macro_df.columns if c in df.columns]
        if not macro_cols:
            return results

        for col in macro_cols:
            try:
                macro_series = df[col].ffill().fillna(0)
                gold_returns = df['close'].pct_change()

                # قياس العلاقة الحالية
                if len(macro_series.dropna()) < 30:
                    continue

                # Correlation مع لاگ مختلف
                best_lag = 0
                best_corr = 0
                for lag in range(0, 6):
                    corr = float(macro_series.shift(lag).corr(gold_returns))
                    if abs(corr) > abs(best_corr):
                        best_corr = corr
                        best_lag = lag

                if abs(best_corr) > 0.05:
                    results.append({
                        'id': f'fred_{col}_lag{best_lag}',
                        'expression': f'{col}_lag{best_lag}',
                        'ic': best_corr,
                        'sharpe': best_corr * 2,   # تقريبي
                        'macro_source': col,
                        'lag': best_lag,
                        'discovered_at': datetime.now().isoformat(),
                        'type': 'macro_corr'
                    })

            except Exception as e:
                logger.debug(f"FRED alpha for {col}: {e}")

        results.sort(key=lambda x: abs(x['ic']), reverse=True)
        return results[:10]

    # ─────────────────────────────────────────────
    #  اختيار الاستراتيجية
    # ─────────────────────────────────────────────

    def _select_best_strategy(self, regime: str) -> str:
        """
        اختيار أفضل استراتيجية بناءً على:
        1. الـ Regime الحالي
        2. أداء الاستراتيجيات الأخيرة
        3. تنبؤ Online Learning
        """
        # أوزان الـ Regime
        regime_weights = {
            'Strong Uptrend': {'trend': 0.5, 'momentum': 0.3, 'breakout': 0.1, 'reversion': 0.05, 'scalping': 0.05},
            'Strong Downtrend': {'trend': 0.5, 'momentum': 0.3, 'breakout': 0.1, 'reversion': 0.05, 'scalping': 0.05},
            'High Volatility': {'scalping': 0.4, 'reversion': 0.3, 'momentum': 0.2, 'trend': 0.05, 'breakout': 0.05},
            'Consolidation': {'reversion': 0.4, 'scalping': 0.3, 'trend': 0.2, 'momentum': 0.05, 'breakout': 0.05},
        }

        # أوزان افتراضية
        weights = regime_weights.get(regime, {
            'trend': 0.25, 'reversion': 0.25, 'breakout': 0.2,
            'momentum': 0.15, 'scalping': 0.15
        })

        # تعديل الأوزان بناءً على الأداء الأخير
        final_scores = {}
        for strategy, base_weight in weights.items():
            record = self.strategy_records.get(strategy)
            performance_boost = 0.0
            if record and len(record.sharpe_history) >= 5:
                recent_sharpe = record.current_sharpe
                performance_boost = np.clip(recent_sharpe * 0.1, -0.15, 0.15)
            final_scores[strategy] = base_weight + performance_boost

        best = max(final_scores, key=final_scores.get)
        self.state.active_strategy = best
        return best

    def _extract_features(self, df: pd.DataFrame,
                           n_features: int = 20) -> np.ndarray:
        """استخراج features من آخر شمعة"""
        features = []
        last = df.iloc[-1]

        cols = ['rsi_14', 'macd_12_26_9', 'atr_14', 'bb_position_20',
                'adx_14', 'stoch_k_14', 'volume_ratio_20']

        for col in cols:
            if col in df.columns:
                val = float(last[col]) if not pd.isna(last[col]) else 0.0
                features.append(np.tanh(val / 50))
            else:
                features.append(0.0)

        # Returns على فترات مختلفة
        for period in [1, 5, 10, 20]:
            if len(df) > period and 'close' in df.columns:
                ret = float(df['close'].pct_change(period).iloc[-1])
                features.append(np.tanh(ret * 100))
            else:
                features.append(0.0)

        # Volatility
        if len(df) > 20 and 'close' in df.columns:
            vol = float(df['close'].pct_change().rolling(20).std().iloc[-1])
            features.append(np.tanh(vol * 100))
        else:
            features.append(0.0)

        # Macro features
        for col in ['interest_rate', 'inflation', 'dxy', 'vix']:
            if col in df.columns:
                val = float(last[col]) if not pd.isna(last[col]) else 0.0
                features.append(np.tanh(val / 10))
            else:
                features.append(0.0)

        # Padding
        while len(features) < n_features:
            features.append(0.0)

        return np.array(features[:n_features], dtype=np.float32)

    def _merge_macro_data(self, df: pd.DataFrame,
                           macro_df: pd.DataFrame) -> pd.DataFrame:
        """دمج بيانات الاقتصاد الكلي مع بيانات الأسعار"""
        try:
            if 'time' in df.columns:
                df = df.copy()
                df['_date'] = pd.to_datetime(df['time']).dt.date
            elif isinstance(df.index, pd.DatetimeIndex):
                df = df.copy()
                df['_date'] = df.index.date
            else:
                return df

            macro_copy = macro_df.copy()
            macro_copy.index = pd.to_datetime(macro_copy.index)
            macro_copy['_date'] = macro_copy.index.date

            merged = df.merge(macro_copy.reset_index(drop=True),
                              on='_date', how='left')
            merged = merged.drop(columns=['_date'], errors='ignore')
            merged = merged.ffill().bfill()
            return merged
        except Exception as e:
            logger.warning(f"Macro merge error: {e}")
            return df

    def _get_param_space(self, strategy_name: str) -> Dict:
        """فضاء المعاملات لكل استراتيجية"""
        spaces = {
            'trend': {
                'fast_ma': {'type': 'int', 'min': 5, 'max': 20},
                'slow_ma': {'type': 'int', 'min': 20, 'max': 100},
            },
            'reversion': {
                'rsi_period': {'type': 'int', 'min': 7, 'max': 21},
                'oversold': {'type': 'int', 'min': 20, 'max': 40},
                'overbought': {'type': 'int', 'min': 60, 'max': 80},
            },
            'breakout': {
                'lookback': {'type': 'int', 'min': 10, 'max': 50},
                'atr_multiplier': {'type': 'float', 'min': 1.0, 'max': 3.0},
            },
            'momentum': {
                'rsi_period': {'type': 'int', 'min': 7, 'max': 21},
                'macd_fast': {'type': 'int', 'min': 8, 'max': 16},
                'macd_slow': {'type': 'int', 'min': 20, 'max': 35},
            },
            'scalping': {
                'ema_fast': {'type': 'int', 'min': 3, 'max': 8},
                'ema_slow': {'type': 'int', 'min': 8, 'max': 20},
            },
        }
        return spaces.get(strategy_name, {})

    # ─────────────────────────────────────────────
    #  حفظ وتحميل الحالة
    # ─────────────────────────────────────────────

    def save_state(self, filepath: str = None):
        filepath = filepath or self.state_file
        os.makedirs(os.path.dirname(filepath) if '/' in filepath else '.', exist_ok=True)
        try:
            state_dict = {
                'system_state': self.state.__dict__,
                'strategy_params': {
                    n: r.params for n, r in self.strategy_records.items()
                },
                'strategy_generations': {
                    n: r.generation for n, r in self.strategy_records.items()
                },
                'discovered_alphas': self.discovered_alphas[-50:],
                'total_bars': self.total_bars,
                'evolution_count': self.state.evolution_count,
                'saved_at': datetime.now().isoformat(),
            }
            with open(filepath, 'w') as f:
                json.dump(state_dict, f, indent=2)
            logger.info(f"System state saved → {filepath}")
        except Exception as e:
            logger.warning(f"Could not save system state: {e}")

    def load_state(self, filepath: str = None):
        filepath = filepath or self.state_file
        try:
            with open(filepath, 'r') as f:
                state_dict = json.load(f)
            for k, v in state_dict.get('system_state', {}).items():
                setattr(self.state, k, v)
            for name, params in state_dict.get('strategy_params', {}).items():
                if name in self.strategy_records:
                    self.strategy_records[name].params = params
            for name, gen in state_dict.get('strategy_generations', {}).items():
                if name in self.strategy_records:
                    self.strategy_records[name].generation = gen
            self.discovered_alphas = state_dict.get('discovered_alphas', [])
            self.total_bars = state_dict.get('total_bars', 0)
            self.state.evolution_count = state_dict.get('evolution_count', 0)
            logger.info(f"System state loaded ← {filepath} "
                        f"(evolution_count={self.state.evolution_count})")
        except Exception as e:
            logger.info(f"No previous state found ({e}), starting fresh")

    # ─────────────────────────────────────────────
    #  تقارير
    # ─────────────────────────────────────────────

    def get_full_report(self) -> Dict:
        equity = list(self.equity_curve)
        total_return = (equity[-1] / equity[0] - 1) if len(equity) > 1 else 0

        return {
            'timestamp': datetime.now().isoformat(),
            'current_regime': self.state.current_regime,
            'active_strategy': self.state.active_strategy,
            'evolution_count': self.state.evolution_count,
            'online_updates': self.state.online_updates,
            'total_bars': self.total_bars,
            'portfolio_return': round(total_return, 4),
            'last_nightly_run': self.state.last_nightly_run,
            'strategies': {
                n: {
                    'sharpe': round(r.current_sharpe, 3),
                    'win_rate': round(r.current_win_rate, 3),
                    'generation': r.generation,
                    'degrading': r.is_degrading(),
                }
                for n, r in self.strategy_records.items()
            },
            'online_models': self.online_learner.get_model_stats(),
            'discovered_alphas_count': len(self.discovered_alphas),
        }


# ── Singleton ──
self_evolving_system = SelfEvolvingSystem()
