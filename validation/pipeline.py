"""
ValidationPipeline — مُصلَح
✅ In-Sample vs Out-of-Sample (80/20)
✅ Overfitting detection (ratio < 0.5 = مشكلة)
✅ Walk-Forward حقيقي
✅ Monte Carlo simulation
✅ تقرير موحّد واضح
"""

import pandas as pd
import numpy as np
from typing import Dict
from config.constants import VALIDATION_THRESHOLDS
from utils.logger import get_logger

logger = get_logger(__name__)


class ValidationPipeline:
    def __init__(self, thresholds: Dict = None):
        self.thresholds = thresholds or VALIDATION_THRESHOLDS
        self.results    = {}

    # ─────────────────────────────────────────────
    #  فحوصات أساسية
    # ─────────────────────────────────────────────

    def check_sharpe(self, v):  return v >= self.thresholds.get('min_sharpe_ratio', 0.5)
    def check_win_rate(self, v): return v >= self.thresholds.get('min_win_rate', 0.45)
    def check_drawdown(self, v): return v <= self.thresholds.get('max_drawdown', 0.20)
    def check_trades(self, v):   return v >= self.thresholds.get('min_trades', 30)
    def check_profit_factor(self, v): return v >= self.thresholds.get('min_profit_factor', 1.1)

    # ─────────────────────────────────────────────
    #  تحقق من سلسلة عوائد
    # ─────────────────────────────────────────────

    def validate_strategy(self, returns: pd.Series,
                           n_trades: int = None) -> Dict:
        if len(returns) < 10:
            return {'passed': False, 'error': 'Insufficient data'}

        sharpe = (np.sqrt(252) * returns.mean() / returns.std()
                  if returns.std() > 0 else 0)
        win_rate = (returns > 0).mean()

        cum  = (1 + returns).cumprod()
        peak = cum.expanding().max()
        dd   = (cum - peak) / peak
        max_dd = float(abs(dd.min()))

        gp  = returns[returns > 0].sum()
        gl  = abs(returns[returns < 0].sum())
        pf  = gp / gl if gl > 0 else 0

        checks = {
            'sharpe':        self.check_sharpe(sharpe),
            'win_rate':      self.check_win_rate(win_rate),
            'drawdown':      self.check_drawdown(max_dd),
            'profit_factor': self.check_profit_factor(pf),
        }
        if n_trades:
            checks['trades'] = self.check_trades(n_trades)

        self.results = {
            'passed':        all(checks.values()),
            'sharpe':        round(sharpe,   3),
            'win_rate':      round(win_rate, 4),
            'max_drawdown':  round(max_dd,   4),
            'profit_factor': round(pf,       3),
            'checks':        checks,
        }
        logger.info(f"Validation: {'✅ PASSED' if self.results['passed'] else '❌ FAILED'} "
                    f"| Sharpe={sharpe:.2f} WR={win_rate:.1%} DD={max_dd:.1%} PF={pf:.2f}")
        return self.results

    # ─────────────────────────────────────────────
    #  تحقق كامل: IS/OOS + WF + MC + Overfitting
    # ─────────────────────────────────────────────

    def run_full_validation(self, df: pd.DataFrame, signal: pd.Series,
                             initial_capital: float = 10000) -> Dict:

        returns = df['close'].pct_change() * signal.shift(1)
        returns = returns.dropna()
        self.validate_strategy(returns)

        # ── In-Sample vs Out-of-Sample ─────────────────────
        split = int(len(returns) * 0.8)
        is_ret  = returns.iloc[:split]
        oos_ret = returns.iloc[split:]

        if len(oos_ret) > 10:
            is_sharpe  = (np.sqrt(252) * is_ret.mean()  / is_ret.std()
                          if is_ret.std()  > 0 else 0)
            oos_sharpe = (np.sqrt(252) * oos_ret.mean() / oos_ret.std()
                          if oos_ret.std() > 0 else 0)
            ratio      = oos_sharpe / is_sharpe if abs(is_sharpe) > 0.01 else 0
            detected   = ratio < 0.5 and is_sharpe > 0.3

            self.results['overfitting'] = {
                'in_sample_sharpe':   round(is_sharpe,  3),
                'out_sample_sharpe':  round(oos_sharpe, 3),
                'ratio':              round(ratio,       3),
                'detected':           detected,
                'warning':            '⚠️ OVERFITTING DETECTED' if detected else '✅ OK',
            }
            if detected:
                logger.warning(f"OVERFITTING: IS={is_sharpe:.2f}  OOS={oos_sharpe:.2f}  "
                                f"ratio={ratio:.2f}")

        # ── Walk-Forward ────────────────────────────────────
        try:
            from backtesting.engine import BacktestEngine
            wf_engine = BacktestEngine(initial_capital=initial_capital)

            def _sig_fn(df_wf):
                from strategies.templates import generate_signal
                return generate_signal(df_wf, 'trend')

            wf_results = wf_engine.run_walk_forward(df, _sig_fn)
            if wf_results:
                rets = [r.get('total_return', 0) for r in wf_results if r]
                self.results['walk_forward'] = {
                    'n_windows':    len(wf_results),
                    'mean_return':  round(float(np.mean(rets)), 4),
                    'std_return':   round(float(np.std(rets)),  4),
                    'min_return':   round(float(np.min(rets)),  4),
                    'consistency':  round(float(np.mean([r > 0 for r in rets])), 3),
                }
        except Exception as e:
            logger.warning(f"Walk-forward: {e}")

        # ── Monte Carlo ─────────────────────────────────────
        try:
            from validation.monte_carlo import monte_carlo
            mc = monte_carlo.run_simulation(
                returns, n_days=252, initial_capital=initial_capital
            )
            self.results['monte_carlo'] = mc
        except Exception as e:
            logger.warning(f"Monte Carlo: {e}")

        return self.results

    def get_results(self) -> Dict:
        return self.results


pipeline = ValidationPipeline()
