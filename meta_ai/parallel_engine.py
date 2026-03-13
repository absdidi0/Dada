"""
Parallelization Module — المعالجة المتوازية
يُشغّل الـ backtesting والـ alpha mining على جميع نوى المعالج في آنٍ واحد
"""

import os
import numpy as np
import pandas as pd
from typing import List, Dict, Callable, Optional, Any, Tuple
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp
from functools import partial
import time
import threading
from dataclasses import dataclass, field
from queue import Queue

from utils.logger import get_logger

logger = get_logger(__name__)

# عدد النوى المتاحة — نترك نواة واحدة للنظام
N_CPUS = max(1, mp.cpu_count() - 1)


# ─────────────────────────────────────────────────────────────
#  هياكل البيانات
# ─────────────────────────────────────────────────────────────

@dataclass
class BacktestTask:
    strategy_name: str
    params: Dict
    df_path: Optional[str] = None   # مسار الملف بدلاً من الـ DataFrame لتجنب مشكلة الـ pickle
    df: Optional[Any] = field(default=None, repr=False)


@dataclass
class BacktestResult:
    strategy_name: str
    params: Dict
    sharpe: float = 0.0
    win_rate: float = 0.0
    max_drawdown: float = 0.0
    total_return: float = 0.0
    n_trades: int = 0
    error: Optional[str] = None
    elapsed: float = 0.0


@dataclass
class AlphaTask:
    alpha_id: str
    expression: str
    df: Optional[Any] = field(default=None, repr=False)


@dataclass
class AlphaResult:
    alpha_id: str
    expression: str
    ic: float = 0.0
    sharpe: float = 0.0
    valid: bool = False
    error: Optional[str] = None


# ─────────────────────────────────────────────────────────────
#  دوال مساعدة قابلة للتوازي (Top-level لأن pickle يحتاجها)
# ─────────────────────────────────────────────────────────────

def _run_single_backtest(task_dict: Dict) -> Dict:
    """تشغيل backtest واحد — تُستدعى في process منفصل"""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    start = time.time()
    try:
        df = pd.DataFrame(task_dict['df_data'])
        strategy_name = task_dict['strategy_name']
        params = task_dict['params']

        from strategies.templates import generate_signal
        signal = generate_signal(df, strategy_name, params)

        returns = df['close'].pct_change() * signal.shift(1)
        returns = returns.dropna()

        if len(returns) < 10:
            return {'strategy_name': strategy_name, 'params': params,
                    'sharpe': 0, 'win_rate': 0, 'max_drawdown': 0,
                    'total_return': 0, 'n_trades': 0, 'error': 'insufficient_data',
                    'elapsed': time.time() - start}

        sharpe = float(np.sqrt(252) * returns.mean() / returns.std()) if returns.std() > 0 else 0
        win_rate = float((returns > 0).mean())
        total_return = float((1 + returns).prod() - 1)

        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_dd = float(abs(drawdown.min()))

        # عدّ الصفقات
        trades = signal.diff().fillna(0)
        n_trades = int((trades != 0).sum())

        return {'strategy_name': strategy_name, 'params': params,
                'sharpe': sharpe, 'win_rate': win_rate,
                'max_drawdown': max_dd, 'total_return': total_return,
                'n_trades': n_trades, 'error': None,
                'elapsed': time.time() - start}

    except Exception as e:
        return {'strategy_name': task_dict.get('strategy_name', 'unknown'),
                'params': task_dict.get('params', {}),
                'sharpe': 0, 'win_rate': 0, 'max_drawdown': 0,
                'total_return': 0, 'n_trades': 0, 'error': str(e),
                'elapsed': time.time() - start}


def _evaluate_alpha(task_dict: Dict) -> Dict:
    """تقييم alpha expression واحد — تُستدعى في thread"""
    try:
        df = pd.DataFrame(task_dict['df_data'])
        expression = task_dict['expression']
        alpha_id = task_dict['alpha_id']

        # تحويل اسماء الأعمدة إلى متغيرات
        local_vars = {'np': np, 'pd': pd}
        for col in df.columns:
            if df[col].dtype in [np.float64, np.int64, float, int]:
                local_vars[col] = df[col]

        signal = eval(expression, {"__builtins__": {}}, local_vars)

        if not isinstance(signal, pd.Series):
            signal = pd.Series(signal, index=df.index)

        signal = signal.fillna(0)

        # تحويل إلى إشارة ثلاثية
        signal_discrete = pd.Series(0, index=signal.index)
        signal_discrete[signal > signal.quantile(0.7)] = 1
        signal_discrete[signal < signal.quantile(0.3)] = -1

        returns = df['close'].pct_change() * signal_discrete.shift(1)
        returns = returns.dropna()

        if len(returns) < 20:
            return {'alpha_id': alpha_id, 'expression': expression,
                    'ic': 0, 'sharpe': 0, 'valid': False, 'error': 'insufficient_data'}

        # Information Coefficient
        future_returns = df['close'].pct_change().shift(-1)
        common = signal.index.intersection(future_returns.dropna().index)
        if len(common) > 10:
            ic = float(signal[common].corr(future_returns[common]))
        else:
            ic = 0.0

        sharpe = float(np.sqrt(252) * returns.mean() / returns.std()) if returns.std() > 0 else 0
        valid = abs(ic) > 0.02 and abs(sharpe) > 0.3

        return {'alpha_id': alpha_id, 'expression': expression,
                'ic': ic, 'sharpe': sharpe, 'valid': valid, 'error': None}

    except Exception as e:
        return {'alpha_id': task_dict.get('alpha_id', '?'),
                'expression': task_dict.get('expression', ''),
                'ic': 0, 'sharpe': 0, 'valid': False, 'error': str(e)}


# ─────────────────────────────────────────────────────────────
#  محرك المعالجة المتوازية
# ─────────────────────────────────────────────────────────────

class ParallelEngine:
    """
    المحرك الرئيسي للمعالجة المتوازية
    - يستخدم ProcessPoolExecutor للـ CPU-bound tasks (backtesting)
    - يستخدم ThreadPoolExecutor للـ I/O-bound tasks (alpha scanning)
    """

    def __init__(self, n_workers: int = None):
        self.n_workers = n_workers or N_CPUS
        logger.info(f"ParallelEngine ready: {self.n_workers} workers / {mp.cpu_count()} CPUs")

    # ── Parallel Backtesting ──────────────────────────────────

    def run_parallel_backtests(self, df: pd.DataFrame,
                                tasks: List[BacktestTask],
                                show_progress: bool = True) -> List[BacktestResult]:
        """
        تشغيل عشرات/مئات الـ backtests في وقت واحد
        مثال: اختبار 500 مجموعة معاملات لاستراتيجيات مختلفة
        """
        if not tasks:
            return []

        logger.info(f"Running {len(tasks)} backtests on {self.n_workers} workers...")
        start_total = time.time()

        # تحويل الـ DataFrame إلى dict (pickle-safe)
        df_data = df.to_dict('list')

        task_dicts = [
            {'strategy_name': t.strategy_name,
             'params': t.params,
             'df_data': df_data}
            for t in tasks
        ]

        results: List[BacktestResult] = []
        completed = 0

        # نستخدم ThreadPoolExecutor لتجنب مشاكل multiprocessing مع بعض المكتبات
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            futures = {executor.submit(_run_single_backtest, td): td
                       for td in task_dicts}

            for future in as_completed(futures):
                r = future.result()
                results.append(BacktestResult(
                    strategy_name=r['strategy_name'],
                    params=r['params'],
                    sharpe=r['sharpe'],
                    win_rate=r['win_rate'],
                    max_drawdown=r['max_drawdown'],
                    total_return=r['total_return'],
                    n_trades=r['n_trades'],
                    error=r['error'],
                    elapsed=r['elapsed'],
                ))
                completed += 1
                if show_progress and completed % 50 == 0:
                    logger.info(f"  Progress: {completed}/{len(tasks)}")

        elapsed = time.time() - start_total
        valid = [r for r in results if r.error is None]
        logger.info(f"Parallel backtests done: {len(valid)}/{len(tasks)} valid "
                    f"in {elapsed:.1f}s ({len(tasks)/elapsed:.0f} tests/sec)")

        # ترتيب حسب Sharpe
        results.sort(key=lambda x: x.sharpe, reverse=True)
        return results

    # ── Parallel Alpha Evaluation ─────────────────────────────

    def run_parallel_alpha_scan(self, df: pd.DataFrame,
                                 alphas: List[Tuple[str, str]],
                                 min_ic: float = 0.02) -> List[AlphaResult]:
        """
        تقييم آلاف الـ alpha expressions في وقت واحد
        alphas: list of (alpha_id, expression)
        """
        if not alphas:
            return []

        logger.info(f"Scanning {len(alphas)} alphas on {self.n_workers} threads...")
        start_total = time.time()

        df_data = df.to_dict('list')
        task_dicts = [
            {'alpha_id': aid, 'expression': expr, 'df_data': df_data}
            for aid, expr in alphas
        ]

        results: List[AlphaResult] = []
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            futures = [executor.submit(_evaluate_alpha, td) for td in task_dicts]
            for future in as_completed(futures):
                r = future.result()
                results.append(AlphaResult(
                    alpha_id=r['alpha_id'],
                    expression=r['expression'],
                    ic=r['ic'],
                    sharpe=r['sharpe'],
                    valid=r['valid'],
                    error=r['error'],
                ))

        elapsed = time.time() - start_total
        valid = [r for r in results if r.valid]
        logger.info(f"Alpha scan done: {len(valid)}/{len(alphas)} valid "
                    f"in {elapsed:.1f}s")

        results.sort(key=lambda x: abs(x.ic), reverse=True)
        return results

    # ── Parallel Feature Computation ─────────────────────────

    def compute_features_parallel(self, df: pd.DataFrame,
                                   feature_funcs: List[Callable]) -> pd.DataFrame:
        """حساب مجموعات المؤشرات بشكل متوازٍ ثم دمجها"""
        results = []
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            futures = {executor.submit(f, df.copy()): f for f in feature_funcs}
            for future in as_completed(futures):
                try:
                    result_df = future.result()
                    if isinstance(result_df, pd.DataFrame):
                        results.append(result_df)
                except Exception as e:
                    logger.warning(f"Feature computation error: {e}")

        if not results:
            return df

        # دمج الأعمدة الجديدة فقط
        new_cols = pd.concat(results, axis=1)
        new_cols = new_cols.loc[:, ~new_cols.columns.duplicated()]
        existing = set(df.columns)
        new_only = [c for c in new_cols.columns if c not in existing]
        return pd.concat([df, new_cols[new_only]], axis=1)

    # ── Walk-Forward Parallel ─────────────────────────────────

    def run_walkforward_parallel(self, df: pd.DataFrame,
                                  strategy_name: str,
                                  params_list: List[Dict],
                                  n_splits: int = 5) -> pd.DataFrame:
        """
        Walk-forward optimization متوازٍ:
        كل split يُختبر بجميع المعاملات في آنٍ واحد
        """
        split_size = len(df) // (n_splits + 1)
        all_results = []

        for split_idx in range(n_splits):
            train_end = (split_idx + 1) * split_size
            test_end = train_end + split_size
            if test_end > len(df):
                break

            test_df = df.iloc[train_end:test_end]
            tasks = [BacktestTask(strategy_name, p) for p in params_list]
            split_results = self.run_parallel_backtests(test_df, tasks,
                                                         show_progress=False)
            for r in split_results:
                r_dict = r.__dict__.copy()
                r_dict['split'] = split_idx
                all_results.append(r_dict)

        return pd.DataFrame(all_results) if all_results else pd.DataFrame()

    # ── Batch Parameter Sweep ─────────────────────────────────

    def parameter_sweep(self, df: pd.DataFrame,
                         strategy_name: str,
                         param_grid: Dict[str, List]) -> pd.DataFrame:
        """
        مسح شامل لجميع مجموعات المعاملات بشكل متوازٍ
        param_grid: {'fast_ma': [5,9,14], 'slow_ma': [21,50,100], ...}
        """
        import itertools

        keys = list(param_grid.keys())
        values = list(param_grid.values())
        combinations = [dict(zip(keys, combo))
                        for combo in itertools.product(*values)]

        logger.info(f"Parameter sweep: {len(combinations)} combinations "
                    f"for {strategy_name}")

        tasks = [BacktestTask(strategy_name, params) for params in combinations]
        results = self.run_parallel_backtests(df, tasks)

        rows = []
        for r in results:
            row = {'sharpe': r.sharpe, 'win_rate': r.win_rate,
                   'max_drawdown': r.max_drawdown, 'total_return': r.total_return,
                   'n_trades': r.n_trades}
            row.update(r.params)
            rows.append(row)

        result_df = pd.DataFrame(rows)
        if not result_df.empty:
            result_df = result_df.sort_values('sharpe', ascending=False)
        return result_df


# ── Singleton ──
parallel_engine = ParallelEngine()
