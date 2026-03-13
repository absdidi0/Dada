"""
GoldTradingBot — v5.0 — النظام المتكامل الحقيقي
================================================
✅ Kelly/OptF/VolTarget متصل بالصفقات الفعلية
✅ on_trade_closed → Kelly يتعلم بعد كل صفقة
✅ lots محسوبة بـ Kelly يُمرَّر للـ executor
✅ PPO يتدرب على بيانات تاريخية حقيقية
✅ Ensemble يتدرب بـ TimeSeriesSplit الحقيقي
✅ AlphaMiner يكتشف ويختار أفضل alphas بـ IC
✅ تصويت ثلاثي مرجح: PPO + Ensemble + AlphaMiner
✅ Online Adaptation بعد كل دورة
✅ regime يُمرَّر لكل طبقة
✅ on_trade_closed يُغذّي: Kelly + PPO + Ensemble
"""

import time
import signal
import atexit
import numpy as np
import pandas as pd
from datetime import datetime, date
from typing import Dict, Optional
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.settings import settings, validate_settings
from data.manager import data_manager
from features.factory import create_features
from execution.executor import executor
from execution.mt5_connector import mt5_connector
from meta_ai.online_learning import ol_manager
from meta_ai.ensemble_learning import ensemble_system
from meta_ai.ppo_agent import ppo_selector, StateEncoder
from alpha.alpha_miner import alpha_miner
from meta_ai.regime_classifier import RegimeClassifier
from portfolio.position_sizing import trade_history, PositionSizing
from portfolio.engine import portfolio_engine
from strategies.templates import generate_signal
from monitoring.alerts import send_telegram_message
from utils.logger import setup_logger, get_logger
from utils.database import db
from validation.training_pipeline import training_pipeline
from model_registry.registry import model_registry
from signal_models.ensemble_signal import EnsembleSignalModel, AlphaSignalModel, PPOSignalModel
from signal_models.combiner import SignalCombiner
from portfolio.risk_controller import risk_controller

setup_logger()
logger = get_logger(__name__)

# ── ثوابت التصويت ─────────────────────────────────────────
MIN_ENSEMBLE_CONF  = 0.40
MIN_ALPHA_CONF     = 0.45
REQUIRE_AGREEMENT  = True   # ≥ 2 من 3 للإشارة
SIZING_METHOD      = 'kelly'   # 'kelly' | 'optimal_f' | 'vol_target' | 'fixed'


class GoldTradingBot:
    def __init__(self):
        self.symbol         = getattr(settings, 'DEFAULT_SYMBOL', 'XAUUSD')
        self.timeframe      = settings.DEFAULT_TIMEFRAME or 'M5'
        self.strategy       = 'trend'
        self.running        = False
        self.cycle_interval = 60

        self._last_trade_date: Optional[date] = None
        self._self_evolving = None
        self.regime_clf     = RegimeClassifier()
        self._current_regime = 'ranging'

        # PPO state (لتسجيل النتيجة بعد الإغلاق)
        self._ppo_last_state:    Optional[np.ndarray] = None
        self._ppo_last_action:   Optional[int]        = None
        self._ppo_last_strategy: Optional[str]        = None

        # ── ربط callback الإغلاق ─────────────────────────
        portfolio_engine.set_on_close_callback(self.on_trade_closed)

        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGINT,  self._on_signal)
        atexit.register(self._on_exit)
        logger.info("GoldTradingBot v5.0 created")

    # ─────────────────────────────────────────────
    #  التهيئة
    # ─────────────────────────────────────────────

    def initialize(self) -> bool:
        logger.info("=" * 60)
        logger.info("Initializing Gold AI Trading System v5.0")
        logger.info("=" * 60)

        validate_settings()

        try:
            db.initialize_schema()
            logger.info("✓ Database ready")
        except Exception as e:
            logger.warning(f"DB init: {e}")

        if not self._connect_mt5():
            return False

        # Online Learning
        ol_manager.startup()
        logger.info("✓ Online Learning ready")

        # Self-Evolving
        try:
            from meta_ai.self_evolving import self_evolving_system
            self_evolving_system.load_state()
            self._self_evolving = self_evolving_system
            logger.info("✓ Self-Evolving loaded")
        except Exception as e:
            logger.warning(f"Self-Evolving: {e}")

        # جلب بيانات تاريخية للتدريب
        df_train = self._fetch_data(n_bars=3000)

        if df_train is not None and len(df_train) > 500:
            self._train_all_models(df_train)
        else:
            logger.warning("Insufficient data — loading saved models")
            self._load_saved_models()

        logger.info("✓ System Ready — all AI layers active")
        return True

    def _train_all_models(self, df: pd.DataFrame):
        """تدريب حقيقي لكل النماذج بالبيانات التاريخية"""
        logger.info(f"Training on {len(df)} bars...")

        # ── 1. Ensemble Stacking ──────────────────────────
        logger.info("  [1/3] Training Ensemble Stacking (RF+GBM+ET+MLP+SGD)...")
        try:
            result = ensemble_system.train(df, horizon=3, n_splits=5)
            n_samples  = result.get('n_samples',  0)
            n_features = result.get('n_features', 0)
            cv_scores  = result.get('cv_scores',  {})
            # طباعة أداء كل نموذج
            for model, score in cv_scores.items():
                logger.info(f"      {model}: CV={score:.4f}")
            logger.info(
                f"  ✓ Ensemble: {n_samples} samples | "
                f"{n_features} features | "
                f"Mean CV={np.mean(list(cv_scores.values())):.4f}"
            )
            ensemble_system.save()
        except Exception as e:
            logger.warning(f"  Ensemble training: {e}")

        # ── 2. Alpha Miner ────────────────────────────────
        logger.info("  [2/3] Running Alpha Miner (IC-tested alphas)...")
        try:
            alpha_df = alpha_miner.discover(df)
            if not alpha_df.empty:
                edge = alpha_miner.get_edge_report()
                cols = [c for c in ['name','oos_ic','t_stat','consistency'] if c in alpha_df.columns]
                top5 = alpha_df.head(5)[cols].to_string(index=False)
                logger.info(
                    f"  ✅ Alpha Miner OOS Edge:\n"
                    f"     Valid={edge['n_valid']}/{edge['n_candidates']} | "
                    f"BonfIC={edge['bonf_ic_threshold']:.4f} | "
                    f"CostThr={edge['cost_adj_threshold']:.4f}\n"
                    f"     AvgIC={edge['avg_oos_ic']:.4f} | "
                    f"AvgTstat={edge['avg_tstat']:.2f} | "
                    f"Consistency={edge['avg_consistency']:.3f}\n"
                    f"{top5}"
                )
            else:
                logger.warning("  ⚠️ Alpha Miner: 0 alphas passed OOS filter")
            alpha_miner.save()
        except Exception as e:
            logger.warning(f"  Alpha Miner: {e}")

        # ── 3. PPO Historical Training ────────────────────
        logger.info("  [3/3] Training PPO Strategy Selector...")
        try:
            ppo_selector.train_historical(df, episode_len=60, n_episodes=500)
            ppo_selector.save()
            best = ppo_selector.get_best_strategy()
            stats = ppo_selector.get_strategy_stats()
            for strat, s in stats.items():
                logger.info(f"      {strat}: sharpe={s['sharpe']:.3f} n={s['n_episodes']}")
            logger.info(
                f"  ✓ PPO: best={best} | "
                f"updates={ppo_selector.policy.update_count}"
            )
        except Exception as e:
            logger.warning(f"  PPO training: {e}")

    def _run_training_pipeline(self, df: pd.DataFrame, run_wf: bool = False) -> Dict:
        """
        يُشغّل TrainingPipeline الكامل:
        features → alpha → ensemble → ppo → walk_forward → registry → go/no-go
        """
        logger.info("🔄 TrainingPipeline: starting full pipeline...")
        try:
            report = training_pipeline.run(df, run_wf=run_wf, register=True)
            go = report.get('go_live', False)
            status = '🚀 GO' if go else '🛑 NO-GO'
            logger.info(f"TrainingPipeline done: {status}")
            if report.get('go_reasons_fail'):
                for r in report['go_reasons_fail']:
                    logger.warning(f"  ❌ {r}")
            return report
        except Exception as e:
            logger.warning(f"TrainingPipeline error: {e}")
            return {'go_live': False, 'error': str(e)}

    def _load_saved_models(self):
        ensemble_system.load()
        alpha_miner.load()
        ppo_selector.load()
        logger.info("✓ Saved models loaded")

    def _connect_mt5(self) -> bool:
        for i in range(3):
            try:
                if mt5_connector.connect():
                    acc = mt5_connector.account_info
                    logger.info(
                        f"✓ MT5: Login={acc.get('login')} "
                        f"Balance=${acc.get('balance', 0):.2f}"
                    )
                    return True
            except Exception as e:
                logger.warning(f"Connect {i+1}: {e}")
            time.sleep(5)
        return False

    # ─────────────────────────────────────────────
    #  الدورة الرئيسية
    # ─────────────────────────────────────────────

    def run_cycle(self):
        logger.info("─" * 55)
        logger.info(f"Cycle @ {datetime.now().strftime('%H:%M:%S')}")

        # Daily reset
        today = date.today()
        if self._last_trade_date != today:
            executor.reset_daily_counters()
            self._last_trade_date = today

        if not self._check_mt5():
            return

        df = self._fetch_data()
        if df is None or len(df) < 100:
            return
        self._last_df = df  # يُحفظ لاستخدامه في on_trade_closed

        # ── Regime ───────────────────────────────────────
        regime = self._get_regime(df)
        self._current_regime = regime
        portfolio_engine.set_regime(regime)

        # ── Signal Models — عبر SignalCombiner ────────────
        # كل نموذج مستقل خلف SignalModelBase interface
        # SignalCombiner يجمعها بتصويت مرجّح

        # PPO: نحتاج ppo_strategy للـ self_evolving و logging
        ppo_strategy, ppo_conf = ppo_selector.select(
            df, regime=regime,
            portfolio_pnl=executor.get_risk_summary().get('daily_pnl', 0),
            explore=True,
        )
        self._ppo_last_state    = StateEncoder.encode(df, regime)
        self._ppo_last_action   = ppo_selector.strategies.index(ppo_strategy)
        self._ppo_last_strategy = ppo_strategy

        # SignalCombiner: يجمع PPO + Ensemble + AlphaMiner
        if not hasattr(self, '_signal_combiner'):
            from signal_models.ensemble_signal import EnsembleSignalModel, AlphaSignalModel, PPOSignalModel
            from signal_models.combiner import SignalCombiner
            self._signal_combiner = SignalCombiner(
                models        = [PPOSignalModel(), EnsembleSignalModel(), AlphaSignalModel()],
                weights       = [0.35, 0.40, 0.25],
                method        = 'weighted_vote',
                require_agree = 2,
                min_confidence= 0.50,
            )

        final_signal, final_conf, vote_details = self._signal_combiner.predict(df)

        # استخرج الإشارات الفردية للـ logging
        ens_signal   = next((v['signal'] for v in vote_details if 'ensemble' in v['model']), 0)
        ens_conf     = next((v['confidence'] for v in vote_details if 'ensemble' in v['model']), 0.5)
        alpha_signal = next((v['signal'] for v in vote_details if 'alpha' in v['model']), 0)
        alpha_conf   = next((v['confidence'] for v in vote_details if 'alpha' in v['model']), 0.5)
        strategy_signal = next((v['signal'] for v in vote_details if 'ppo' in v['model']), 0)

        logger.info(
            f"SignalCombiner | PPO={ppo_strategy}({strategy_signal:+d}/{ppo_conf:.2f}) | "
            f"Ens={ens_signal:+d}/{ens_conf:.2f} | "
            f"Alpha={alpha_signal:+d}/{alpha_conf:.2f} | "
            f"→ Final={final_signal:+d}/{final_conf:.2f} | "
            f"Regime={regime}"
        )

        # ── Self-Evolving ─────────────────────────────────
        if self._self_evolving:
            self._run_self_evolving(df, ppo_strategy, pd.Series(final_signal, index=df.index[-1:]))

        # ── تنفيذ — final_signal من التصويت يتحكم فعلاً ──────
        result = executor.run_execution_cycle(
            df              = df,
            symbol          = self.symbol,
            strategy_name   = ppo_strategy,
            regime          = regime,
            confidence      = final_conf,
            sizing_method   = SIZING_METHOD,
            override_signal = final_signal,   # ← التصويت الثلاثي يصل هنا
        )

        action = result.get('action', 'none')

        # لوغ تفصيلي للـ sizing
        if action == 'opened':
            kelly_f = result.get('kelly_f', 0)
            size    = result.get('size', 0)
            logger.info(
                f"✅ Trade opened | Lots={size:.2f} | "
                f"Kelly_f={kelly_f:.4f} | "
                f"History_n={len(trade_history)}"
            )

        # ── SL/TP monitoring — use live price from MT5 ────
        try:
            price_now = mt5_connector.get_current_price(self.symbol)
            if not price_now or price_now <= 0:
                price_now = float(df['close'].iloc[-1])
        except Exception:
            price_now = float(df['close'].iloc[-1])
        executor.check_and_close_stops({self.symbol: price_now})

        # ── Online Learning ───────────────────────────────
        self._update_online_learning(df, action)

        # ── DB ────────────────────────────────────────────
        risk = executor.get_risk_summary()
        try:
            db.log_equity(risk['capital'], risk.get('drawdown_pct', 0) / 100)
            db.log_signal(self.symbol, ppo_strategy, final_signal, final_conf, regime, ens_signal, ens_conf)
        except Exception:
            pass

        logger.info(
            f"Capital=${risk['capital']:,.2f} | "
            f"DD={risk['drawdown_pct']:.1f}% | "
            f"Kelly={PositionSizing.kelly_from_history():.4f} | "
            f"Trades={risk['daily_trades']}"
        )

    # ─────────────────────────────────────────────
    #  on_trade_closed — قلب دورة التعلم
    # ─────────────────────────────────────────────

    def on_trade_closed(self, pnl: float, capital: float, regime: str = 'ranging'):
        """
        يُستدعى من portfolio.engine بعد كل صفقة مغلقة.
        يُغذّي: Kelly + PPO + Ensemble + OL
        """
        # ── 1. Kelly: trade_history يُحدَّث في portfolio.engine ──
        kelly = PositionSizing.kelly_from_history(regime=regime)
        logger.info(
            f"📈 on_trade_closed: PnL={pnl:+.2f} | "
            f"Kelly={kelly:.4f} | "
            f"OptF={PositionSizing.optimal_f():.4f} | "
            f"History={len(trade_history)}"
        )

        # ── 2. PPO: تسجيل نتيجة الـ episode ──────────────
        if self._ppo_last_state is not None and self._ppo_last_action is not None:
            # Sharpe-like reward: يُعاقب التذبذب ويُكافئ الاتساق
            # بدل raw PnL/capital الذي يُفضّل الصفقات الكبيرة المحظوظة
            pnl_pct = pnl / max(capital, 1.0)
            # إضافة عقوبة على التذبذب من التاريخ
            hist_pnls = [t.get('pnl', 0) for t in list(trade_history)[-20:]]
            if len(hist_pnls) >= 5:
                hist_std = float(pd.Series(hist_pnls).std()) if len(hist_pnls) > 1 else abs(pnl) + 1e-8
                reward   = float(pnl_pct / (hist_std / max(capital, 1.0) + 1e-6))
                reward   = float(np.clip(reward, -10.0, 10.0))
            else:
                reward   = float(np.clip(pnl_pct * 100, -10.0, 10.0))
            ppo_selector.record_result(
                self._ppo_last_state,
                self._ppo_last_action,
                reward,
            )
            ppo_selector.end_episode(
                self._ppo_last_strategy or 'trend', reward
            )
            logger.debug(f"PPO updated: reward={reward:.4f} strategy={self._ppo_last_strategy}")

        # ── 3. Ensemble: online adaptation ───────────────
        try:
            label = 1 if pnl > 0 else -1
            # نُمرر آخر DataFrame محفوظ من آخر دورة
            last_df = getattr(self, '_last_df', None)
            if last_df is not None:
                ensemble_system.online_update(last_df, label, pnl)
        except Exception as e:
            logger.debug(f"Ensemble online update: {e}")

        # ── 4. حفظ دوري كل 20 صفقة ───────────────────────
        if len(trade_history) % 20 == 0 and len(trade_history) > 0:
            try:
                ppo_selector.save()
                ensemble_system.save()
                alpha_miner.save()
                logger.info("✓ Periodic save: PPO + Ensemble + AlphaMiner")
            except Exception as e:
                logger.debug(f"Periodic save: {e}")

        # ── 5. إعادة تدريب Ensemble في background thread ──
        if len(trade_history) > 0 and len(trade_history) % 50 == 0:
            import threading
            # Prevent race condition: only retrain if not already retraining
            if not getattr(self, '_is_retraining', False):
                self._is_retraining = True
                def _retrain():
                    logger.info("Background retrain started (50 trades)...")
                    try:
                        df_retrain = self._fetch_data(n_bars=3000)
                        if df_retrain is not None and len(df_retrain) > 500:
                            ensemble_system.train(df_retrain, horizon=3, n_splits=5)
                            ensemble_system.save()
                            logger.info("Background retrain complete")
                    except Exception as e:
                        logger.warning(f"Background retrain error: {e}")
                    finally:
                        self._is_retraining = False
                t = threading.Thread(target=_retrain, daemon=True, name="retrain")
                t.start()

    # ─────────────────────────────────────────────
    #  التصويت الثلاثي
    # ─────────────────────────────────────────────

    def _vote(self, signals: list, confidences: list, labels: list) -> tuple:
        votes = {}
        for sig, conf, lbl in zip(signals, confidences, labels):
            votes[lbl] = {'signal': sig, 'conf': conf, 'weight': max(conf, 0.1)}

        total_w      = sum(v['weight'] for v in votes.values())
        weighted_sum = sum(v['signal'] * v['weight'] for v in votes.values())
        avg_conf     = sum(v['conf'] * v['weight'] for v in votes.values()) / (total_w + 1e-8)

        sig_nonzero = [v['signal'] for v in votes.values() if v['signal'] != 0]
        if not sig_nonzero:
            return 0, avg_conf, votes

        pos_votes = sum(1 for s in sig_nonzero if s > 0)
        neg_votes = sum(1 for s in sig_nonzero if s < 0)

        if pos_votes >= 2 and weighted_sum > 0:
            final = 1
        elif neg_votes >= 2 and weighted_sum < 0:
            final = -1
        elif not REQUIRE_AGREEMENT and weighted_sum != 0:
            final = int(np.sign(weighted_sum))
        else:
            final = 0

        return final, float(np.clip(avg_conf, 0, 1)), votes

    # ─────────────────────────────────────────────
    #  Online Learning
    # ─────────────────────────────────────────────

    def _update_online_learning(self, df: pd.DataFrame, action: str):
        try:
            from features.factory import FeatureFactory
            cols = FeatureFactory.get_feature_columns(df)
            if not cols:
                return
            feat  = df[cols].iloc[-1].fillna(0).values
            label = 1 if action == 'opened' else 0
            ret   = float(df['close'].pct_change().iloc[-1])
            ol_manager.update(feat, label, ret)
        except Exception as e:
            logger.debug(f"OL update: {e}")

    # ─────────────────────────────────────────────
    #  Self-Evolving
    # ─────────────────────────────────────────────

    def _run_self_evolving(self, df, strategy_name, signal):
        try:
            prev = float(df['close'].iloc[-2])
            curr = float(df['close'].iloc[-1])
            ret  = (curr - prev) / prev if prev > 0 else 0.0
            bar_res = self._self_evolving.process_bar(
                df=df, strategy_name=strategy_name, signal=signal, actual_return=ret
            )
            if bar_res.get('should_reoptimize'):
                self._self_evolving.trigger_reoptimization(df, strategy_name)
        except Exception as e:
            logger.debug(f"Self-Evolving: {e}")

    # ─────────────────────────────────────────────
    #  Helpers
    # ─────────────────────────────────────────────

    def _check_mt5(self) -> bool:
        if not mt5_connector.connected:
            return self._connect_mt5()
        try:
            p = mt5_connector.get_current_price(self.symbol)
            return p and p > 0
        except Exception:
            return self._connect_mt5()

    def _fetch_data(self, n_bars: int = 500) -> Optional[pd.DataFrame]:
        try:
            df = mt5_connector.get_bars(self.symbol, self.timeframe, n_bars)
            if df is None or df.empty:
                df = data_manager.get_data(self.symbol, self.timeframe)
            if df is None or df.empty:
                return None
            return create_features(df)
        except Exception as e:
            logger.error(f"Fetch data: {e}")
            return None

    def _get_regime(self, df: pd.DataFrame) -> str:
        try:
            r = self.regime_clf.get_current_regime(df)
            return str(r).lower().replace('regime.', '')
        except Exception:
            return 'ranging'

    # ─────────────────────────────────────────────
    #  Start / Stop
    # ─────────────────────────────────────────────

    def start(self):
        if not self.initialize():
            logger.error("Init failed")
            return

        self.running = True
        send_telegram_message(
            f"🚀 Gold Bot v5.0 STARTED\n"
            f"Symbol:{self.symbol} | TF:{self.timeframe} | "
            f"Sizing:{SIZING_METHOD}\n"
            f"Vote: PPO + Ensemble + AlphaMiner"
        )

        while self.running:
            try:
                self.run_cycle()
                time.sleep(self.cycle_interval)
            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"Cycle error: {e}")
                time.sleep(30)

        self.stop()

    def stop(self):
        if getattr(self, '_stopping', False):
            return
        self._stopping = True
        self.running   = False

        # Close all open positions before shutting down
        open_symbols = list(portfolio_engine.positions.keys())
        if open_symbols:
            logger.info(f"Closing {len(open_symbols)} open position(s) before shutdown...")
            for symbol in open_symbols:
                try:
                    price = mt5_connector.get_current_price(symbol)
                    result = portfolio_engine.close_position(symbol, price)
                    pnl = result.get('pnl', 0)
                    logger.info(f"  Closed {symbol}: PnL={pnl:+.2f}")
                except Exception as e:
                    logger.error(f"  Failed to close {symbol}: {e}")

        try:
            ol_manager.shutdown()
        except Exception:
            pass
        if self._self_evolving:
            try:
                self._self_evolving.save_state()
            except Exception:
                pass
        try:
            ppo_selector.save()
            ensemble_system.save()
            alpha_miner.save()
        except Exception:
            pass
        try:
            mt5_connector.disconnect()
        except Exception:
            pass

        send_telegram_message("Gold Bot v5.0 STOPPED")
        logger.info("Bot stopped cleanly")

    def _on_signal(self, signum, frame):
        self.running = False

    def _on_exit(self):
        if getattr(self, 'running', False):
            self.stop()


def main():
    bot = GoldTradingBot()
    bot.start()


if __name__ == '__main__':
    main()
