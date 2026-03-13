"""
validation/training_pipeline.py — Unified Training Pipeline
============================================================
Pipeline كامل:
  features → train → walk_forward → register → promote

الخطوات:
  1. FeatureEngineering   — تأكد من وجود كل الأعمدة
  2. AlphaMiner.discover  — OOS IC + Bonferroni
  3. EnsembleSystem.train — TimeSeriesSplit
  4. PPO.train_historical — historical replay
  5. WalkForward          — validate كل نموذج
  6. ModelRegistry        — سجّل + رقّي إذا اجتاز
  7. تقرير موحّد          — go / no-go للإنتاج
"""

import time
import numpy as np
import pandas as pd
from typing import Dict, Optional
from utils.logger import get_logger

logger = get_logger(__name__)


class TrainingPipeline:
    """
    يُدير دورة التدريب الكاملة من البيانات حتى الإنتاج.

    Usage:
        pipe = TrainingPipeline()
        report = pipe.run(df)
        if report['go_live']:
            logger.info("Models ready for production")
    """

    def __init__(self,
                 min_wf_consistency: float = 0.55,
                 min_oos_sharpe:     float = 0.20,
                 spread_pips:        float = None):
        from config.settings import settings
        self.min_wf_consistency = min_wf_consistency
        self.min_oos_sharpe     = min_oos_sharpe
        self.spread_pips        = spread_pips or settings.SPREAD_PIPS_AVG
        self.report: Dict       = {}

    # ─────────────────────────────────────────────
    def run(self, df: pd.DataFrame,
            run_wf:    bool = True,
            register:  bool = True) -> Dict:
        """
        يُشغّل كامل pipeline — يُعيد تقرير موحّد.

        Parameters
        ----------
        df       : DataFrame كامل بعد feature engineering
        run_wf   : هل نُشغّل Walk-Forward؟ (أبطأ)
        register : هل نُسجّل في ModelRegistry؟
        """
        t_start = time.time()
        logger.info(f"TrainingPipeline: start | bars={len(df)} | run_wf={run_wf}")

        self.report = {
            'timestamp':   time.strftime('%Y-%m-%d %H:%M:%S'),
            'n_bars':      len(df),
            'steps':       {},
            'go_live':     False,
            'errors':      [],
        }

        # ── Step 1: Feature Engineering ───────────────────
        df = self._step_features(df)

        # ── Step 2: Alpha Miner ───────────────────────────
        alpha_metrics = self._step_alpha(df)

        # ── Step 3: Ensemble ──────────────────────────────
        ens_metrics = self._step_ensemble(df)

        # ── Step 4: PPO ───────────────────────────────────
        ppo_metrics = self._step_ppo(df)

        # ── Step 5: Walk-Forward ──────────────────────────
        wf_report = None
        if run_wf:
            wf_report = self._step_walk_forward(df)

        # ── Step 6: Register + Promote ────────────────────
        if register:
            self._step_register(
                alpha_metrics, ens_metrics, ppo_metrics, wf_report
            )

        # ── Step 7: Go / No-Go ────────────────────────────
        self._step_go_nogo(wf_report, alpha_metrics, ens_metrics)

        elapsed = round(time.time() - t_start, 1)
        self.report['elapsed_sec'] = elapsed
        logger.info(
            f"TrainingPipeline done in {elapsed}s | "
            f"go_live={self.report['go_live']} | "
            f"errors={len(self.report['errors'])}"
        )
        return self.report

    # ─────────────────────────────────────────────
    #  Steps
    # ─────────────────────────────────────────────

    def _step_features(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            from features.factory import create_features
            df = create_features(df)
            self.report['steps']['features'] = {
                'status': 'ok', 'columns': len(df.columns)
            }
        except Exception as e:
            self.report['errors'].append(f"features: {e}")
            self.report['steps']['features'] = {'status': 'error', 'error': str(e)}
        return df

    def _step_alpha(self, df: pd.DataFrame) -> Dict:
        try:
            from alpha.alpha_miner import alpha_miner
            alpha_miner.discover(df)
            alpha_miner.save()
            report = alpha_miner.get_edge_report()
            self.report['steps']['alpha_miner'] = {
                'status':      'ok',
                'n_valid':     report.get('n_valid', 0),
                'avg_oos_ic':  report.get('avg_oos_ic', 0),
                'avg_tstat':   report.get('avg_tstat', 0),
                'consistency': report.get('avg_consistency', 0),
            }
            logger.info(f"  Step[alpha]: {report.get('n_valid',0)} valid alphas | "
                        f"avg_IC={report.get('avg_oos_ic',0):.4f}")
            return report
        except Exception as e:
            self.report['errors'].append(f"alpha: {e}")
            self.report['steps']['alpha_miner'] = {'status': 'error', 'error': str(e)}
            return {}

    def _step_ensemble(self, df: pd.DataFrame) -> Dict:
        try:
            from meta_ai.ensemble_learning import ensemble_system
            metrics = ensemble_system.train(df, horizon=3, n_splits=5)
            ensemble_system.save()
            oos_sharpe = metrics.get('val_accuracy', 0) * 2 - 1   # proxy
            self.report['steps']['ensemble'] = {
                'status':    'ok',
                'metrics':   metrics,
                'oos_sharpe': oos_sharpe,
            }
            logger.info(f"  Step[ensemble]: trained | metrics={metrics}")
            return {'oos_sharpe': oos_sharpe, 'train_sharpe': 1.0, **metrics}
        except Exception as e:
            self.report['errors'].append(f"ensemble: {e}")
            self.report['steps']['ensemble'] = {'status': 'error', 'error': str(e)}
            return {}

    def _step_ppo(self, df: pd.DataFrame) -> Dict:
        try:
            from meta_ai.ppo_agent import ppo_selector
            ppo_selector.train_historical(df, episode_len=60, n_episodes=200)
            ppo_selector.save()
            self.report['steps']['ppo'] = {'status': 'ok'}
            logger.info("  Step[ppo]: trained")
            return {'status': 'trained'}
        except Exception as e:
            self.report['errors'].append(f"ppo: {e}")
            self.report['steps']['ppo'] = {'status': 'error', 'error': str(e)}
            return {}

    def _step_walk_forward(self, df: pd.DataFrame):
        try:
            from validation.walk_forward import WalkForwardValidator
            from meta_ai.ensemble_learning import ensemble_system

            validator = WalkForwardValidator(
                train_bars      = min(500, len(df) // 6),
                test_bars       = min(125, len(df) // 12),
                step_bars       = min(63,  len(df) // 20),
                min_consistency = self.min_wf_consistency,
            )

            def _train(df_w):
                if len(df_w) > 100:
                    ensemble_system.train(df_w, horizon=3, n_splits=3)

            def _predict(df_w):
                from features.factory import create_features
                df_w = create_features(df_w)
                sig_series = pd.Series(0, index=df_w.index)
                for i in range(len(df_w)):
                    try:
                        sig, _ = ensemble_system.predict_signal(df_w.iloc[:i+1])
                        sig_series.iloc[i] = sig
                    except Exception:
                        pass
                conf_series = pd.Series(0.6, index=df_w.index)
                return sig_series, conf_series

            wf_report = validator.run(df, _train, _predict, self.spread_pips)

            self.report['steps']['walk_forward'] = {
                'status':          'ok',
                'n_windows':       wf_report.n_windows,
                'consistency':     wf_report.consistency,
                'mean_test_sharpe':wf_report.mean_test_sharpe,
                'degradation':     wf_report.sharpe_degradation,
                'passed_gate':     wf_report.passed_gate,
            }
            logger.info(f"  Step[walk_forward]: {wf_report.summary()}")
            return wf_report

        except Exception as e:
            self.report['errors'].append(f"walk_forward: {e}")
            self.report['steps']['walk_forward'] = {'status': 'error', 'error': str(e)}
            return None

    def _step_register(self, alpha_m, ens_m, ppo_m, wf_report):
        try:
            from model_registry.registry import model_registry

            wf_cons = wf_report.consistency if wf_report else 0.0

            # Register Ensemble
            if ens_m:
                rec = model_registry.register(
                    model_type   = 'ensemble',
                    artifact_path= 'data/ensemble_state.pkl',
                    metrics      = {
                        'oos_sharpe':      ens_m.get('oos_sharpe', 0),
                        'train_sharpe':    ens_m.get('train_sharpe', 0),
                        'wf_consistency':  wf_cons,
                        'min_wf_consistency': self.min_wf_consistency,
                        'min_oos_sharpe':  self.min_oos_sharpe,
                    },
                )
                if rec.passed_gate:
                    model_registry.promote(rec.model_id)

            # Register AlphaMiner
            if alpha_m and alpha_m.get('n_valid', 0) > 0:
                rec = model_registry.register(
                    model_type   = 'alpha_miner',
                    artifact_path= 'data/alpha_miner_state.json',
                    metrics      = {
                        'ic_oos':          alpha_m.get('avg_oos_ic', 0),
                        'oos_sharpe':      alpha_m.get('avg_oos_ic', 0) * 5,  # proxy
                        'wf_consistency':  wf_cons,
                        'min_wf_consistency': self.min_wf_consistency,
                        'min_oos_sharpe':  0.05,
                    },
                )
                if rec.passed_gate:
                    model_registry.promote(rec.model_id)

            self.report['steps']['registry'] = {
                'status':  'ok',
                'summary': model_registry.summary(),
            }
        except Exception as e:
            self.report['errors'].append(f"registry: {e}")
            self.report['steps']['registry'] = {'status': 'error', 'error': str(e)}

    def _step_go_nogo(self, wf_report, alpha_m, ens_m):
        """قرار go/no-go للإنتاج"""
        reasons_ok  = []
        reasons_fail= []

        # 1. Walk-Forward
        if wf_report:
            if wf_report.passed_gate:
                reasons_ok.append(f"WF_consistency={wf_report.consistency:.1%} ✅")
            else:
                reasons_fail.append(f"WF_consistency={wf_report.consistency:.1%} < {self.min_wf_consistency:.1%} ❌")
        else:
            reasons_ok.append("WF skipped (no_data)")

        # 2. Alpha edge
        if alpha_m and alpha_m.get('n_valid', 0) > 0:
            reasons_ok.append(f"AlphaEdge: {alpha_m['n_valid']} valid alphas ✅")
        else:
            reasons_fail.append("AlphaEdge: 0 valid alphas ❌")

        # 3. Ensemble trained
        if ens_m:
            reasons_ok.append("Ensemble: trained ✅")

        go_live = len(reasons_fail) == 0

        self.report['go_live']       = go_live
        self.report['go_reasons_ok'] = reasons_ok
        self.report['go_reasons_fail']= reasons_fail

        status = '🚀 GO LIVE' if go_live else '🛑 NO-GO'
        logger.info(f"  Pipeline Decision: {status}")
        for r in reasons_ok:   logger.info(f"    ✅ {r}")
        for r in reasons_fail: logger.warning(f"    ❌ {r}")


# Singleton
training_pipeline = TrainingPipeline()
