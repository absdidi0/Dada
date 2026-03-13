"""
Unit Tests — شاملة
تعمل بدون MT5 أو بيانات خارجية (تستخدم بيانات اصطناعية)
تشغيل: python -m pytest tests/test_all.py -v
"""

import sys
import unittest
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


# ── مولّد بيانات اصطناعية ─────────────────────────────────────

def make_ohlcv(n: int = 500, start_price: float = 2000.0,
               seed: int = 42) -> pd.DataFrame:
    """يولّد بيانات OHLCV واقعية لأغراض الاختبار"""
    np.random.seed(seed)
    times = [datetime(2023, 1, 1) + timedelta(minutes=5*i) for i in range(n)]
    prices = [start_price]
    for _ in range(n - 1):
        prices.append(prices[-1] * (1 + np.random.normal(0, 0.002)))

    df = pd.DataFrame()
    df['time'] = times
    df['open']  = prices
    df['close'] = [p * (1 + np.random.normal(0, 0.001)) for p in prices]
    df['high']  = [max(o, c) * (1 + abs(np.random.normal(0, 0.001)))
                   for o, c in zip(df['open'], df['close'])]
    df['low']   = [min(o, c) * (1 - abs(np.random.normal(0, 0.001)))
                   for o, c in zip(df['open'], df['close'])]
    df['volume'] = np.random.randint(100, 10000, n).astype(float)
    df['tick_volume'] = df['volume']
    df['spread'] = 0.3
    return df


# ═════════════════════════════════════════════════════════════
# 1. Features
# ═════════════════════════════════════════════════════════════

class TestFeatureFactory(unittest.TestCase):

    def setUp(self):
        self.df_raw = make_ohlcv(300)

    def test_create_features_returns_dataframe(self):
        from features.factory import create_features
        df = create_features(self.df_raw)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertGreater(len(df.columns), 10)

    def test_required_columns_present(self):
        from features.factory import create_features, REQUIRED_COLUMNS
        df = create_features(self.df_raw)
        core = ['rsi_14', 'macd', 'atr_14', 'ema_9', 'ema_21',
                'bb_upper', 'stoch_k_14', 'adx_14', 'volume_ratio_20',
                'bb_position_20', 'macd_12_26_9']
        for col in core:
            self.assertIn(col, df.columns, f"Missing column: {col}")

    def test_alias_columns_synced(self):
        """stoch_k و stoch_k_14 يجب أن يكونا متزامنين"""
        from features.factory import create_features
        df = create_features(self.df_raw)
        if 'stoch_k' in df.columns and 'stoch_k_14' in df.columns:
            pd.testing.assert_series_equal(
                df['stoch_k'].reset_index(drop=True),
                df['stoch_k_14'].reset_index(drop=True),
                check_names=False
            )

    def test_no_all_nan_columns(self):
        from features.factory import create_features
        df = create_features(self.df_raw)
        numeric = df.select_dtypes(include=[np.number])
        all_nan = [c for c in numeric.columns if numeric[c].isna().all()]
        self.assertEqual(all_nan, [], f"All-NaN columns: {all_nan}")

    def test_validate_for_strategy(self):
        from features.factory import create_features, validate_for_strategy
        df = create_features(self.df_raw)
        for strat in ['trend', 'reversion', 'breakout', 'momentum', 'scalping']:
            valid, missing = validate_for_strategy(df, strat)
            self.assertTrue(valid, f"{strat} missing: {missing}")


# ═════════════════════════════════════════════════════════════
# 2. Strategies
# ═════════════════════════════════════════════════════════════

class TestStrategies(unittest.TestCase):

    def setUp(self):
        from features.factory import create_features
        self.df = create_features(make_ohlcv(300))

    def _check_signal(self, signal, df):
        self.assertEqual(len(signal), len(df))
        self.assertTrue(signal.isin([-1, 0, 1]).all(),
                        f"Signal has invalid values: {signal.unique()}")

    def test_trend(self):
        from strategies.templates import generate_signal
        self._check_signal(generate_signal(self.df, 'trend'), self.df)

    def test_reversion(self):
        from strategies.templates import generate_signal
        self._check_signal(generate_signal(self.df, 'reversion'), self.df)

    def test_breakout(self):
        from strategies.templates import generate_signal
        self._check_signal(generate_signal(self.df, 'breakout'), self.df)

    def test_momentum(self):
        from strategies.templates import generate_signal
        self._check_signal(generate_signal(self.df, 'momentum'), self.df)

    def test_scalping(self):
        from strategies.templates import generate_signal
        self._check_signal(generate_signal(self.df, 'scalping'), self.df)

    def test_advanced_kalman(self):
        from strategies.advanced_strategies import AdaptiveKalmanStrategy
        sig = AdaptiveKalmanStrategy.generate_signal(self.df)
        self._check_signal(sig, self.df)

    def test_advanced_order_flow(self):
        from strategies.advanced_strategies import OrderFlowImbalanceStrategy
        sig = OrderFlowImbalanceStrategy.generate_signal(self.df)
        self._check_signal(sig, self.df)

    def test_advanced_entropy(self):
        from strategies.advanced_strategies import InformationEntropyStrategy
        sig = InformationEntropyStrategy.generate_signal(self.df)
        self._check_signal(sig, self.df)

    def test_advanced_vol_surfing(self):
        from strategies.advanced_strategies import VolatilityRegimeSurfingStrategy
        sig = VolatilityRegimeSurfingStrategy.generate_signal(self.df)
        self._check_signal(sig, self.df)

    def test_advanced_liquidity(self):
        from strategies.advanced_strategies import LiquidityVacuumStrategy
        sig = LiquidityVacuumStrategy.generate_signal(self.df)
        self._check_signal(sig, self.df)

    def test_advanced_market_memory(self):
        from strategies.advanced_strategies import MarketMemoryStrategy
        sig = MarketMemoryStrategy.generate_signal(self.df)
        self._check_signal(sig, self.df)

    def test_ultra_composite(self):
        from strategies.advanced_strategies import UltraCompositeStrategy
        sig = UltraCompositeStrategy.generate_signal(self.df)
        self._check_signal(sig, self.df)

    def test_fallback_on_missing_column(self):
        """الاستراتيجية لا تنكسر إذا غاب عمود"""
        from strategies.templates import generate_signal
        df_minimal = self.df[['open', 'high', 'low', 'close', 'volume']].copy()
        try:
            sig = generate_signal(df_minimal, 'trend')
        except Exception as e:
            self.fail(f"Strategy crashed on minimal df: {e}")


# ═════════════════════════════════════════════════════════════
# 3. Risk Manager
# ═════════════════════════════════════════════════════════════

class TestRiskManager(unittest.TestCase):

    def setUp(self):
        from portfolio.risk_manager import RiskManager
        self.rm = RiskManager(
            max_daily_loss=0.05,
            max_drawdown=0.15,
            max_positions=3
        )
        self.rm.current_capital = 10000.0
        self.rm.peak_capital = 10000.0

    def test_can_trade_initial(self):
        result = self.rm.can_trade(current_pnl=0, current_positions=0)
        self.assertTrue(result['can_trade'])

    def test_daily_loss_limit(self):
        result = self.rm.can_trade(current_pnl=-600, current_positions=0)
        self.assertFalse(result['can_trade'])
        self.assertFalse(result['daily_ok'])

    def test_max_positions_limit(self):
        result = self.rm.can_trade(current_pnl=0, current_positions=3)
        self.assertFalse(result['can_trade'])
        self.assertFalse(result['position_ok'])

    def test_drawdown_limit(self):
        self.rm.current_capital = 8400.0   # -16% drawdown
        result = self.rm.can_trade(current_pnl=0, current_positions=0)
        self.assertFalse(result['can_trade'])
        self.assertFalse(result['drawdown_ok'])

    def test_reset_daily(self):
        self.rm.can_trade(current_pnl=-600)   # تجاوز الحد
        self.rm.reset_daily()
        result = self.rm.can_trade(current_pnl=0, current_positions=0)
        self.assertTrue(result['can_trade'])

    def test_update_capital(self):
        self.rm.update_capital(500)
        self.assertAlmostEqual(self.rm.current_capital, 10500.0)

    def test_peak_capital_tracking(self):
        self.rm.update_capital(1000)
        self.assertEqual(self.rm.peak_capital, 10000.0)   # peak لا يتغير لأن update لا يُحدثه تلقائياً
        self.rm.check_drawdown()   # يُحدث peak


# ═════════════════════════════════════════════════════════════
# 4. Position Sizing
# ═════════════════════════════════════════════════════════════

class TestPositionSizing(unittest.TestCase):

    def test_atr_based_size(self):
        from portfolio.position_sizing import PositionSizing
        size = PositionSizing.atr_based_size(
            capital=10000, risk_per_trade=0.02,
            entry_price=2000, atr=10, atr_multiplier=2.0
        )
        self.assertGreater(size, 0)
        self.assertAlmostEqual(size, 10.0)   # 200 risk / (10*2)

    def test_kelly_criterion(self):
        from portfolio.position_sizing import PositionSizing
        kelly = PositionSizing.kelly_criterion(
            win_rate=0.55, avg_win=150, avg_loss=100
        )
        self.assertGreater(kelly, 0)
        self.assertLessEqual(kelly, 0.25)   # capped at 25%

    def test_zero_stop_returns_zero(self):
        from portfolio.position_sizing import PositionSizing
        size = PositionSizing.fixed_size(
            capital=10000, risk_per_trade=0.02,
            entry_price=2000, stop_loss=2000   # SL = Entry
        )
        self.assertEqual(size, 0)


# ═════════════════════════════════════════════════════════════
# 5. Executor Risk Integration
# ═════════════════════════════════════════════════════════════

class TestExecutorRisk(unittest.TestCase):

    def setUp(self):
        from execution.executor import Executor
        self.executor = Executor()
        self.executor.risk_manager.current_capital = 10000.0
        self.executor.risk_manager.peak_capital = 10000.0

    def test_sl_tp_buy(self):
        sl, tp = self.executor._calculate_sl_tp('buy', 2000.0, 10.0)
        self.assertLess(sl, 2000.0)    # SL أسفل السعر
        self.assertGreater(tp, 2000.0) # TP أعلى السعر

    def test_sl_tp_sell(self):
        sl, tp = self.executor._calculate_sl_tp('sell', 2000.0, 10.0)
        self.assertGreater(sl, 2000.0)  # SL أعلى السعر
        self.assertLess(tp, 2000.0)     # TP أسفل السعر

    def test_position_size_positive(self):
        size = self.executor._calculate_position_size(2000.0, 1980.0, 10.0)
        self.assertGreater(size, 0)

    def test_circuit_breaker_activates(self):
        self.executor._consecutive_errors = 5
        self.executor._activate_circuit_breaker()
        check = self.executor._check_circuit_breaker()
        self.assertFalse(check['ok'])

    def test_risk_limit_blocks_trade(self):
        """التداول يُمنع عند الوصول لحد الخسارة"""
        from features.factory import create_features
        df = create_features(make_ohlcv(100))
        # إجبار Risk Manager على رفض التداول
        self.executor.risk_manager.daily_pnl = -1000.0  # خسارة 10% > 6% limit
        result = self.executor.run_execution_cycle(df, 'TEST', 'trend')
        self.assertIn(result['action'], ['none', 'error'])


# ═════════════════════════════════════════════════════════════
# 6. Online Learning
# ═════════════════════════════════════════════════════════════

class TestOnlineLearning(unittest.TestCase):

    def setUp(self):
        from meta_ai.online_learning import OnlineLearningSystem
        self.ol = OnlineLearningSystem(min_samples_before_predict=5)

    def test_update_doesnt_crash(self):
        features = np.random.randn(20)
        self.ol.update(features, label=1, reward=0.01)
        self.assertEqual(self.ol.total_updates, 1)

    def test_predict_before_min_samples(self):
        features = np.random.randn(20)
        signal, confidence = self.ol.predict(features)
        self.assertEqual(signal, 0)
        self.assertEqual(confidence, 0.0)

    def test_predict_after_training(self):
        for i in range(20):
            features = np.random.randn(20)
            label = 1 if np.random.random() > 0.5 else -1
            self.ol.update(features, label, reward=0.01 * label)
        signal, confidence = self.ol.predict(np.random.randn(20))
        self.assertIn(signal, [-1, 0, 1])
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)

    def test_model_stats(self):
        for _ in range(10):
            self.ol.update(np.random.randn(20), 1, 0.01)
        stats = self.ol.get_model_stats()
        self.assertIsInstance(stats, dict)
        self.assertGreater(len(stats), 0)

    def test_save_load(self):
        import tempfile, os
        for _ in range(10):
            self.ol.update(np.random.randn(20), 1, 0.01)
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            path = f.name
        try:
            self.ol.save_state(path)
            from meta_ai.online_learning import OnlineLearningSystem
            ol2 = OnlineLearningSystem()
            ol2.load_state(path)
            self.assertEqual(ol2.total_updates, self.ol.total_updates)
        finally:
            os.unlink(path)


# ═════════════════════════════════════════════════════════════
# 7. Regime Detection
# ═════════════════════════════════════════════════════════════

class TestRegimeDetection(unittest.TestCase):

    def setUp(self):
        from features.factory import create_features
        self.df = create_features(make_ohlcv(300))

    def test_rule_based_classifier(self):
        from meta_ai.regime_classifier import RegimeClassifier
        rc = RegimeClassifier()
        regime = rc.get_current_regime(self.df)
        self.assertIsNotNone(regime)

    def test_regime_weights_coverage(self):
        from meta_ai.regime_classifier import RegimeClassifier
        from config.constants import Regime
        rc = RegimeClassifier()
        for r in [Regime.TRENDING_UP, Regime.TRENDING_DOWN,
                  Regime.RANGING, Regime.VOLATILE, Regime.CALM]:
            weights = rc.get_regime_weights(r)
            self.assertIsInstance(weights, dict)
            self.assertAlmostEqual(sum(weights.values()), 1.0, places=2)


# ═════════════════════════════════════════════════════════════
# 8. Backtesting
# ═════════════════════════════════════════════════════════════

class TestBacktesting(unittest.TestCase):

    def setUp(self):
        from features.factory import create_features
        self.df = create_features(make_ohlcv(500))

    def test_backtest_returns_metrics(self):
        from backtesting.engine import backtest_engine
        from strategies.templates import generate_signal
        signal = generate_signal(self.df, 'trend')
        results = backtest_engine.run(self.df, signal, 'test_trend')
        self.assertIn('total_return', results)
        self.assertIn('n_trades', results)

    def test_backtest_all_strategies(self):
        from backtesting.engine import backtest_engine
        from strategies.templates import generate_signal
        for strat in ['trend', 'reversion', 'breakout', 'momentum']:
            signal = generate_signal(self.df, strat)
            results = backtest_engine.run(self.df, signal, strat)
            self.assertIsInstance(results, dict)


# ═════════════════════════════════════════════════════════════
# 9. Error Recovery
# ═════════════════════════════════════════════════════════════

class TestErrorRecovery(unittest.TestCase):

    def setUp(self):
        from execution.executor import Executor
        self.ex = Executor()

    def test_handle_error_increments_counter(self):
        self.ex._handle_error(ValueError("test"), "SYM", "test")
        self.assertEqual(self.ex._consecutive_errors, 1)

    def test_circuit_breaker_after_max_errors(self):
        for i in range(5):
            self.ex._handle_error(Exception(f"err{i}"), "SYM", "test")
        self.assertTrue(self.ex._circuit_breaker_active)

    def test_circuit_breaker_resets(self):
        self.ex._activate_circuit_breaker()
        from datetime import timedelta
        self.ex._circuit_breaker_until = (
            datetime.now() - timedelta(seconds=1)
        )
        result = self.ex._check_circuit_breaker()
        self.assertTrue(result['ok'])
        self.assertFalse(self.ex._circuit_breaker_active)

    def test_safe_generate_signal_fallback(self):
        """إذا غابت أعمدة الاستراتيجية → fallback بدون crash"""
        df = make_ohlcv(100)  # بدون features
        result = self.ex._safe_generate_signal(df, 'scalping')
        # يجب أن يعيد إما None أو Series — لا يُرمي exception


# ═════════════════════════════════════════════════════════════
# Runner
# ═════════════════════════════════════════════════════════════

def run_all_tests(verbosity: int = 2) -> bool:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    test_classes = [
        TestFeatureFactory,
        TestStrategies,
        TestRiskManager,
        TestPositionSizing,
        TestExecutorRisk,
        TestOnlineLearning,
        TestRegimeDetection,
        TestBacktesting,
        TestErrorRecovery,
    ]

    for cls in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)

    print(f"\n{'='*60}")
    print(f"Tests: {result.testsRun} | "
          f"Passed: {result.testsRun - len(result.failures) - len(result.errors)} | "
          f"Failed: {len(result.failures)} | "
          f"Errors: {len(result.errors)}")
    print(f"{'='*60}")

    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
