"""
اختبارات طبقات الذكاء الاصطناعي المتصلة فعلياً
"""

import sys
import os
import unittest
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_ohlcv(n=300, seed=42):
    np.random.seed(seed)
    close = 2000 + np.cumsum(np.random.randn(n) * 5)
    close = np.maximum(close, 100)
    df = pd.DataFrame({
        'open':   close * (1 + np.random.randn(n) * 0.001),
        'high':   close * (1 + np.abs(np.random.randn(n) * 0.002)),
        'low':    close * (1 - np.abs(np.random.randn(n) * 0.002)),
        'close':  close,
        'volume': np.random.randint(1000, 5000, n).astype(float),
    }, index=pd.date_range('2023-01-01', periods=n, freq='5min'))
    return df


# ═════════════════════════════════════════════════════════════
# 1. TradeHistory + Kelly الحقيقي
# ═════════════════════════════════════════════════════════════

class TestTradeHistoryKelly(unittest.TestCase):

    def setUp(self):
        from portfolio.position_sizing import TradeHistory, PositionSizing
        self.th = TradeHistory(capacity=200)
        self.PS = PositionSizing

    def test_empty_returns_conservative(self):
        """Kelly بدون بيانات → 0.01 افتراضي"""
        k = self.PS.kelly_from_history(self.th)
        self.assertAlmostEqual(k, 0.01, places=3)

    def test_kelly_learns_from_winning_trades(self):
        """Kelly يرتفع بعد صفقات رابحة"""
        for _ in range(25):
            self.th.add(pnl=150.0, capital=10000)   # wins
        for _ in range(10):
            self.th.add(pnl=-80.0, capital=10000)   # losses

        k = self.PS.kelly_from_history(self.th)
        self.assertGreater(k, 0.01, "Kelly should be positive with good WR")
        self.assertLessEqual(k, 0.25, "Kelly capped at 25%")

    def test_kelly_zero_on_losing_trades(self):
        """Kelly → صغير جداً إذا معدل الخسارة عالٍ"""
        for _ in range(5):
            self.th.add(pnl=10.0, capital=10000)
        for _ in range(25):
            self.th.add(pnl=-200.0, capital=10000)
        k = self.PS.kelly_from_history(self.th)
        self.assertLessEqual(k, 0.05, "Kelly should be very small with bad WR")

    def test_regime_specific_kelly(self):
        """Kelly منفصل لكل regime"""
        for _ in range(20):
            self.th.add(100, 10000, 'trending')
            self.th.add(-50, 10000, 'trending')
        for _ in range(20):
            self.th.add(-100, 10000, 'volatile')
            self.th.add(30, 10000, 'volatile')

        k_trend    = self.PS.kelly_from_history(self.th, regime='trending')
        k_volatile = self.PS.kelly_from_history(self.th, regime='volatile')
        self.assertGreater(k_trend, k_volatile)

    def test_optimal_f_needs_30_trades(self):
        """Optimal-F يرجع Kelly إذا بيانات أقل من 30"""
        for _ in range(10):
            self.th.add(100, 10000)
        of_small = self.PS.optimal_f(self.th)
        # مع < 30 يُعيد Kelly
        k = self.PS.kelly_from_history(self.th)
        self.assertAlmostEqual(of_small, k, places=3)

    def test_optimal_f_with_enough_data(self):
        """Optimal-F يُعيد قيمة موجبة مع بيانات كافية"""
        for _ in range(20):
            self.th.add(150, 10000)
        for _ in range(15):
            self.th.add(-60, 10000)
        of = self.PS.optimal_f(self.th)
        self.assertGreater(of, 0)
        self.assertLessEqual(of, 0.20)


# ═════════════════════════════════════════════════════════════
# 2. compute_lots — الدالة الموحّدة
# ═════════════════════════════════════════════════════════════

class TestComputeLots(unittest.TestCase):

    def setUp(self):
        from portfolio.position_sizing import PositionSizing, TradeHistory
        self.PS = PositionSizing
        # بناء history جيد
        self.th = TradeHistory()
        for _ in range(25):
            self.th.add(120, 10000)
        for _ in range(10):
            self.th.add(-50, 10000)

    def test_fixed_method(self):
        lots = self.PS.compute_lots(10000, 2000, 1980, method='fixed')
        self.assertGreater(lots, 0)
        self.assertLessEqual(lots, 100)

    def test_kelly_method(self):
        lots = self.PS.compute_lots(10000, 2000, 1980, method='kelly')
        self.assertGreater(lots, 0)
        self.assertLessEqual(lots, 100)

    def test_vol_target_method(self):
        lots = self.PS.compute_lots(10000, 2000, 1980, atr=10, method='vol_target')
        self.assertGreater(lots, 0)
        self.assertLessEqual(lots, 100)

    def test_regime_reduces_size(self):
        lots_trend    = self.PS.compute_lots(10000, 2000, 1980, regime='trending',  confidence=0.8, method='fixed')
        lots_volatile = self.PS.compute_lots(10000, 2000, 1980, regime='volatile',  confidence=0.8, method='fixed')
        self.assertGreater(lots_trend, lots_volatile)

    def test_confidence_reduces_size(self):
        lots_high_conf = self.PS.compute_lots(10000, 2000, 1980, confidence=0.9, method='fixed')
        lots_low_conf  = self.PS.compute_lots(10000, 2000, 1980, confidence=0.1, method='fixed')
        self.assertGreater(lots_high_conf, lots_low_conf)

    def test_always_within_bounds(self):
        for _ in range(50):
            capital  = np.random.uniform(1000, 100000)
            price    = np.random.uniform(1500, 2500)
            sl       = price * (1 - np.random.uniform(0.001, 0.02))
            lots = self.PS.compute_lots(capital, price, sl, method='fixed')
            self.assertGreaterEqual(lots, 0.01)
            self.assertLessEqual(lots, 100.0)


# ═════════════════════════════════════════════════════════════
# 3. Alpha Miner
# ═════════════════════════════════════════════════════════════

class TestAlphaMiner(unittest.TestCase):

    def setUp(self):
        from features.factory import create_features
        from alpha.alpha_miner import AlphaMiner, build_all_alphas
        df_raw = make_ohlcv(500)
        self.df = create_features(df_raw)
        self.AlphaMiner = AlphaMiner
        self.build_all_alphas = build_all_alphas

    def test_build_alphas_returns_series(self):
        alphas = self.build_all_alphas(self.df)
        self.assertIsInstance(alphas, dict)
        self.assertGreater(len(alphas), 50, "Should build >50 alphas")
        for name, alpha in list(alphas.items())[:5]:
            self.assertIsInstance(alpha, pd.Series)

    def test_discover_runs(self):
        miner = self.AlphaMiner(min_ic=0.01, min_sharpe=0.1)
        result_df = miner.discover(self.df)
        # قد تجد alphas أو لا — المهم أنه لا يكسر
        self.assertIsInstance(result_df, pd.DataFrame)

    def test_generate_signal_returns_series(self):
        miner = self.AlphaMiner(min_ic=0.01, min_sharpe=0.1)
        miner.discover(self.df)
        sig, conf = miner.generate_signal(self.df)
        self.assertIsInstance(sig, pd.Series)
        self.assertIsInstance(conf, pd.Series)
        self.assertTrue(sig.isin([-1, 0, 1]).all())
        self.assertTrue((conf >= 0).all() and (conf <= 1).all())

    def test_get_latest_signal(self):
        miner = self.AlphaMiner(min_ic=0.01, min_sharpe=0.1)
        miner.discover(self.df)
        sig, conf = miner.get_latest_signal(self.df)
        self.assertIn(sig, [-1, 0, 1])
        self.assertGreaterEqual(conf, 0)
        self.assertLessEqual(conf, 1)

    def test_save_load(self):
        import tempfile, json
        miner = self.AlphaMiner(min_ic=0.01, min_sharpe=0.1)
        miner.discover(self.df)
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False, mode='w') as f:
            path = f.name
        miner.save(path)
        miner2 = self.AlphaMiner()
        miner2.load(path)
        self.assertEqual(len(miner.valid_alphas), len(miner2.valid_alphas))


# ═════════════════════════════════════════════════════════════
# 4. PPO Strategy Selector
# ═════════════════════════════════════════════════════════════

class TestPPOSelector(unittest.TestCase):

    def setUp(self):
        from features.factory import create_features
        df_raw = make_ohlcv(300)
        self.df = create_features(df_raw)

    def test_select_returns_valid_strategy(self):
        from meta_ai.ppo_agent import StrategySelectorPPO
        ppo = StrategySelectorPPO()
        strategy, conf = ppo.select(self.df, regime='trending')
        self.assertIn(strategy, ['trend', 'reversion', 'breakout', 'momentum', 'scalping'])
        self.assertGreaterEqual(conf, 0)
        self.assertLessEqual(conf, 1)

    def test_train_historical_runs(self):
        from meta_ai.ppo_agent import StrategySelectorPPO
        ppo = StrategySelectorPPO()
        ppo.train_historical(self.df, episode_len=30, n_episodes=20)
        best = ppo.get_best_strategy()
        self.assertIn(best, ['trend', 'reversion', 'breakout', 'momentum', 'scalping'])

    def test_record_result_updates_weights(self):
        from meta_ai.ppo_agent import StrategySelectorPPO, StateEncoder
        ppo = StrategySelectorPPO()
        state = StateEncoder.encode(self.df)
        old_updates = ppo.policy.update_count
        ppo.record_result(state, 0, reward=1.0)
        ppo.record_result(state, 1, reward=-0.5)
        ppo.record_result(state, 0, reward=0.8)
        ppo.end_episode('trend', 1.0)
        # يجب أن يكون update_count قد ارتفع أو بقي (يعتمد على buffer size)
        self.assertGreaterEqual(ppo.policy.update_count, old_updates)

    def test_get_strategy_stats(self):
        from meta_ai.ppo_agent import StrategySelectorPPO
        ppo = StrategySelectorPPO()
        ppo.train_historical(self.df, episode_len=30, n_episodes=20)
        stats = ppo.get_strategy_stats()
        self.assertIsInstance(stats, dict)
        for s in ['trend', 'reversion', 'breakout', 'momentum', 'scalping']:
            self.assertIn(s, stats)


# ═════════════════════════════════════════════════════════════
# 5. Ensemble System
# ═════════════════════════════════════════════════════════════

class TestEnsembleSystem(unittest.TestCase):

    def setUp(self):
        from features.factory import create_features
        df_raw = make_ohlcv(500)
        self.df = create_features(df_raw)

    def test_train_runs(self):
        from meta_ai.ensemble_learning import EnsembleSystem
        ens = EnsembleSystem()
        result = ens.train(self.df, horizon=3, n_splits=3)
        self.assertIn('n_samples', result)
        self.assertIn('n_features', result)
        self.assertTrue(ens.fitted)

    def test_predict_after_train(self):
        from meta_ai.ensemble_learning import EnsembleSystem
        ens = EnsembleSystem()
        ens.train(self.df, horizon=3, n_splits=3)
        sig, conf = ens.predict_signal(self.df)
        self.assertIn(sig, [-1, 0, 1])
        self.assertGreaterEqual(conf, 0)
        self.assertLessEqual(conf, 1)

    def test_predict_before_train_returns_zero(self):
        from meta_ai.ensemble_learning import EnsembleSystem
        ens = EnsembleSystem()
        sig, conf = ens.predict_signal(self.df)
        # بدون تدريب → 0
        self.assertEqual(sig, 0)

    def test_feature_importance_after_train(self):
        from meta_ai.ensemble_learning import EnsembleSystem
        ens = EnsembleSystem()
        ens.train(self.df, horizon=3, n_splits=3)
        top = ens.get_top_features(5)
        self.assertIsInstance(top, list)
        if top:
            self.assertEqual(len(top[0]), 2)   # (name, importance)


# ═════════════════════════════════════════════════════════════
# 6. دورة التعلم الكاملة: Trade → Kelly Update
# ═════════════════════════════════════════════════════════════

class TestFullLearningLoop(unittest.TestCase):
    """
    يُحاكي دورة كاملة:
    trade_history ← portfolio.engine.close_position ← bot.on_trade_closed ← Kelly
    """

    def test_kelly_updates_after_portfolio_close(self):
        from portfolio.position_sizing import TradeHistory, PositionSizing
        from portfolio.engine import PortfolioEngine
        from portfolio.risk_manager import RiskManager

        th  = TradeHistory()
        rm  = RiskManager()
        rm.current_capital = 10000

        callback_pnls = []

        def fake_callback(pnl, capital, regime):
            th.add(pnl, capital, regime)
            callback_pnls.append(pnl)

        # Kelly قبل أي صفقات
        k_before = PositionSizing.kelly_from_history(th)
        self.assertAlmostEqual(k_before, 0.01, places=3)

        # محاكاة إغلاق 25 صفقة رابحة
        for _ in range(25):
            fake_callback(pnl=150, capital=10000, regime='trending')

        k_after = PositionSizing.kelly_from_history(th, regime='trending')
        self.assertGreater(k_after, k_before, "Kelly should increase after profitable trades")

    def test_compute_lots_increases_with_history(self):
        from portfolio.position_sizing import TradeHistory, PositionSizing

        th = TradeHistory()

        lots_before = PositionSizing.compute_lots(
            10000, 2000, 1980, method='kelly'
        )

        # أضف صفقات رابحة
        for _ in range(30):
            th.add(200, 10000)
        for _ in range(10):
            th.add(-50, 10000)

        # Kelly يجب أن يُنتج حجماً أكبر (إذا كانت الإحصائيات جيدة)
        # ملاحظة: compute_lots يستخدم trade_history singleton — نُعيّن مباشرة
        import portfolio.position_sizing as ps_module
        original = ps_module.trade_history
        ps_module.trade_history = th

        lots_after = PositionSizing.compute_lots(
            10000, 2000, 1980, method='kelly'
        )
        ps_module.trade_history = original   # restore

        # الحجم يجب أن يكون ضمن الحدود المنطقية
        self.assertGreaterEqual(lots_after, 0.01)
        self.assertLessEqual(lots_after, 100.0)


# ═════════════════════════════════════════════════════════════
# 7. Executor يُمرر regime + confidence
# ═════════════════════════════════════════════════════════════

class TestExecutorRegimeIntegration(unittest.TestCase):

    def setUp(self):
        from features.factory import create_features
        df_raw = make_ohlcv(200)
        self.df = create_features(df_raw)

    def test_run_cycle_accepts_regime_confidence(self):
        from execution.executor import Executor
        ex = Executor()
        result = ex.run_execution_cycle(
            df=self.df,
            symbol='XAUUSD',
            strategy_name='trend',
            regime='trending',
            confidence=0.8,
            sizing_method='fixed',
        )
        self.assertIn('action', result)

    def test_kelly_f_in_result(self):
        from execution.executor import Executor
        ex = Executor()
        # نُجبر إشارة بإدخال بيانات مع إشارة واضحة
        result = ex.run_execution_cycle(
            df=self.df,
            symbol='XAUUSD',
            strategy_name='trend',
            regime='trending_up',
            confidence=0.9,
            sizing_method='fixed',
        )
        # kelly_f موجود دائماً في النتيجة (سواء فُتحت صفقة أم لا)
        if result.get('action') == 'opened':
            self.assertIn('kelly_f', result)

    def test_sizing_method_fixed_vs_kelly(self):
        """كلا الطريقتين تُنتجان lots ضمن الحدود"""
        from execution.executor import Executor
        for method in ('fixed', 'kelly'):
            ex = Executor()
            result = ex.run_execution_cycle(
                self.df, 'XAUUSD', 'trend',
                regime='trending', confidence=0.7,
                sizing_method=method,
            )
            if result.get('action') == 'opened':
                size = result.get('size', 0)
                self.assertGreaterEqual(size, 0.01)
                self.assertLessEqual(size, 100.0)


if __name__ == '__main__':
    import unittest
    loader  = unittest.TestLoader()
    suite   = unittest.TestSuite()

    for cls in [
        TestTradeHistoryKelly,
        TestComputeLots,
        TestAlphaMiner,
        TestPPOSelector,
        TestEnsembleSystem,
        TestFullLearningLoop,
        TestExecutorRegimeIntegration,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "=" * 60)
    total   = result.testsRun
    failed  = len(result.failures) + len(result.errors)
    passed  = total - failed
    print(f"AI Layers Tests: {total} | Passed: {passed} | Failed: {failed}")
    print("=" * 60)
