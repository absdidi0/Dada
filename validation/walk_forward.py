"""
validation/walk_forward.py — Walk-Forward Training + Validation
================================================================
يُدرّب النماذج على نوافذ متتالية ويختبرها OOS.
مُتصل بـ ModelRegistry — لا يُرقّي نموذجاً فشل في WF.

الخوارزمية (Anchored Walk-Forward):
  ┌─────── Train ────────┬── Test ──┐
  ├──────────── Train ──────────────┬── Test ──┐
  ├─────────────────── Train ───────────────────┬── Test ──┐

كل نافذة: train على [0 → n], test على [n → n+step]
نقيّم: Sharpe, WinRate, IC (للـ alphas), return
القرار: إذا consistency (% نوافذ إيجابية) >= min_consistency → يجتاز
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Callable, Optional, Tuple
from dataclasses import dataclass
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class WFWindow:
    """نتيجة نافذة واحدة من Walk-Forward"""
    window_idx:    int
    train_start:   object
    train_end:     object
    test_start:    object
    test_end:      object
    train_sharpe:  float
    test_sharpe:   float
    test_return:   float
    test_win_rate: float
    n_test_trades: int
    passed:        bool
    metrics:       Dict


@dataclass
class WFReport:
    """تقرير كامل لـ Walk-Forward"""
    n_windows:       int
    n_passed:        int
    consistency:     float    # % نوافذ إيجابية
    mean_test_sharpe:float
    std_test_sharpe: float
    mean_test_return:float
    sharpe_degradation: float   # train_sharpe - test_sharpe
    windows:         List[WFWindow]
    passed_gate:     bool
    min_consistency: float

    def summary(self) -> str:
        status = '✅ PASSED' if self.passed_gate else '❌ FAILED'
        return (
            f"Walk-Forward {status} | "
            f"Windows={self.n_windows} | "
            f"Consistency={self.consistency:.1%} | "
            f"Mean_TestSharpe={self.mean_test_sharpe:.3f} | "
            f"Degradation={self.sharpe_degradation:.3f}"
        )


class WalkForwardValidator:
    """
    Walk-Forward حقيقي — يُدرّب ويختبر في نوافذ متتالية.

    يختلف عن النسخة القديمة:
    - يُدرّب النموذج فعلاً على كل نافذة (ليس فقط يُشغّل استراتيجية)
    - متصل بـ ModelRegistry
    - يُنتج WFReport مع قرار go/no-go
    """

    def __init__(self,
                 train_bars:      int   = 500,   # M5: 500 bars ≈ ~40 ساعة
                 test_bars:       int   = 125,   # M5: 125 bars ≈ ~10 ساعة
                 step_bars:       int   = 63,    # M5: 63 bars ≈ ~5 ساعة
                 min_consistency: float = 0.55,
                 min_test_sharpe: float = 0.0):
        self.train_bars      = train_bars
        self.test_bars       = test_bars
        self.step_bars       = step_bars
        self.min_consistency = min_consistency
        self.min_test_sharpe = min_test_sharpe

    def run(self,
            df:           pd.DataFrame,
            train_fn:     Callable[[pd.DataFrame], None],
            predict_fn:   Callable[[pd.DataFrame], Tuple[pd.Series, pd.Series]],
            spread_pips:  float = 12.0) -> WFReport:
        """
        يُشغّل Walk-Forward كامل.

        Parameters
        ----------
        df         : كامل البيانات
        train_fn   : دالة تُدرّب النموذج على DataFrame
                     مثال: lambda df: ensemble_system.train(df)
        predict_fn : دالة تُنتج (signal_series, confidence_series)
                     مثال: lambda df: ensemble_system.predict_series(df)
        spread_pips: spread للـ cost-adjusted returns
        """
        n       = len(df)
        windows: List[WFWindow] = []
        idx     = 0

        logger.info(
            f"WalkForward: {n} bars | "
            f"train={self.train_bars} | test={self.test_bars} | "
            f"step={self.step_bars}"
        )

        while idx + self.train_bars + self.test_bars <= n:
            train_df = df.iloc[idx : idx + self.train_bars]
            test_df  = df.iloc[idx + self.train_bars : idx + self.train_bars + self.test_bars]

            window_idx = len(windows)

            # ── تدريب على نافذة Train ───────────────
            try:
                train_fn(train_df)
            except Exception as e:
                logger.warning(f"WF window {window_idx}: train_fn error: {e}")
                idx += self.step_bars
                continue

            # ── تقييم IS ────────────────────────────
            try:
                train_sig, train_conf = predict_fn(train_df)
                train_rets = self._compute_returns(train_df, train_sig, spread_pips)
                train_sh   = self._sharpe(train_rets)
            except Exception:
                train_sh = 0.0

            # ── تقييم OOS ───────────────────────────
            try:
                test_sig, test_conf = predict_fn(test_df)
                test_rets  = self._compute_returns(test_df, test_sig, spread_pips)
                test_sh    = self._sharpe(test_rets)
                test_ret   = float(test_rets.sum())
                test_wr    = float((test_rets > 0).mean()) if len(test_rets) > 0 else 0.5
                n_trades   = int((test_sig.diff().abs() > 0).sum())
            except Exception as e:
                logger.warning(f"WF window {window_idx}: predict_fn error: {e}")
                test_sh, test_ret, test_wr, n_trades = 0.0, 0.0, 0.5, 0

            passed = (test_sh >= self.min_test_sharpe) and (test_ret > 0)

            windows.append(WFWindow(
                window_idx    = window_idx,
                train_start   = train_df.index[0],
                train_end     = train_df.index[-1],
                test_start    = test_df.index[0],
                test_end      = test_df.index[-1],
                train_sharpe  = round(train_sh,  3),
                test_sharpe   = round(test_sh,   3),
                test_return   = round(test_ret,  4),
                test_win_rate = round(test_wr,   4),
                n_test_trades = n_trades,
                passed        = passed,
                metrics       = {},
            ))

            idx += self.step_bars

        if not windows:
            return WFReport(
                n_windows=0, n_passed=0, consistency=0.0,
                mean_test_sharpe=0.0, std_test_sharpe=0.0,
                mean_test_return=0.0, sharpe_degradation=0.0,
                windows=[], passed_gate=False,
                min_consistency=self.min_consistency,
            )

        test_sharpes = [w.test_sharpe for w in windows]
        train_sharpes= [w.train_sharpe for w in windows]
        n_passed     = sum(1 for w in windows if w.passed)
        consistency  = n_passed / len(windows)
        mean_test_sh = float(np.mean(test_sharpes))
        std_test_sh  = float(np.std(test_sharpes))
        mean_test_ret= float(np.mean([w.test_return for w in windows]))
        degradation  = float(np.mean(train_sharpes)) - mean_test_sh
        passed_gate  = consistency >= self.min_consistency

        report = WFReport(
            n_windows        = len(windows),
            n_passed         = n_passed,
            consistency      = consistency,
            mean_test_sharpe = round(mean_test_sh, 3),
            std_test_sharpe  = round(std_test_sh,  3),
            mean_test_return = round(mean_test_ret, 4),
            sharpe_degradation = round(degradation, 3),
            windows          = windows,
            passed_gate      = passed_gate,
            min_consistency  = self.min_consistency,
        )

        logger.info(report.summary())
        return report

    def _compute_returns(self, df: pd.DataFrame,
                          signal: pd.Series,
                          spread_pips: float) -> pd.Series:
        """Returns بعد خصم تكلفة الـ spread"""
        spread_cost = spread_pips * 0.1 / float(df['close'].mean() + 1e-8)
        raw_rets    = df['close'].pct_change() * signal.shift(1)
        # خصم تكلفة عند كل تغيير إشارة
        trades      = signal.diff().abs() > 0
        cost_rets   = raw_rets - (trades * spread_cost)
        return cost_rets.dropna()

    def _sharpe(self, returns: pd.Series, periods: int = 252 * 24) -> float:
        if len(returns) < 5 or returns.std() < 1e-10:
            return 0.0
        return float(np.sqrt(periods) * returns.mean() / returns.std())


class WalkForwardAnalysis:
    """توافق مع الكود القديم — يُغلّف WalkForwardValidator"""

    def __init__(self, train_size: int = 500, test_size: int = 125, step: int = 63):
        self._validator = WalkForwardValidator(
            train_bars=train_size, test_bars=test_size, step_bars=step
        )

    def run(self, df: pd.DataFrame, strategy_func: callable) -> List[dict]:
        """Legacy API"""
        def _train(df_train): pass   # strategies are stateless

        def _predict(df_sub):
            sig = strategy_func(df_sub)
            return sig, pd.Series(0.6, index=df_sub.index)

        report = self._validator.run(df, _train, _predict)
        return [
            {
                'train_start':  w.train_start, 'train_end':  w.train_end,
                'test_start':   w.test_start,  'test_end':   w.test_end,
                'train_sharpe': w.train_sharpe,'test_sharpe':w.test_sharpe,
                'train_return': 0.0,           'test_return':w.test_return,
            }
            for w in report.windows
        ]

    def analyze_results(self, results: List[dict]) -> dict:
        if not results:
            return {}
        test_sharpes = [r['test_sharpe'] for r in results]
        return {
            'mean_train_sharpe': float(np.mean([r['train_sharpe'] for r in results])),
            'mean_test_sharpe':  float(np.mean(test_sharpes)),
            'sharpe_degradation':float(np.mean([r['train_sharpe'] for r in results])) - float(np.mean(test_sharpes)),
            'consistency':       float(np.mean([s > 0 for s in test_sharpes])),
            'stability':         float(np.std(test_sharpes)),
        }


# Singletons
walk_forward_validator = WalkForwardValidator()
walk_forward           = WalkForwardAnalysis()   # legacy compat
