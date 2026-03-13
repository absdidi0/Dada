#!/usr/bin/env python3
"""
Nightly Alpha Factory — المصنع الليلي للـ Alphas
يُشغَّل كل ليلة تلقائياً (cron job أو scheduler)
اكتشاف استراتيجيات جديدة + دمج بيانات FRED الاقتصادية

تشغيل يدوي:
    python run_nightly_factory.py --symbol XAUUSD --timeframe H1

إضافة إلى crontab:
    0 2 * * * cd /path/to/bot && python run_nightly_factory.py >> logs/nightly.log 2>&1
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from utils.logger import setup_logger, get_logger
setup_logger()
logger = get_logger('nightly_factory')


def main():
    parser = argparse.ArgumentParser(description='Nightly Alpha Factory')
    parser.add_argument('--symbol', default='XAUUSD')
    parser.add_argument('--timeframe', default='H1')
    parser.add_argument('--n-alphas', type=int, default=500,
                        help='عدد الـ alphas المراد اكتشافها')
    parser.add_argument('--use-fred', action='store_true', default=True,
                        help='دمج بيانات FRED الاقتصادية')
    parser.add_argument('--retrain-ensemble', action='store_true', default=True,
                        help='إعادة تدريب نماذج الـ Ensemble')
    parser.add_argument('--output', default='data/nightly_results.json')
    args = parser.parse_args()

    logger.info(f"{'='*60}")
    logger.info(f"Nightly Alpha Factory — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Symbol: {args.symbol} | TF: {args.timeframe}")
    logger.info(f"{'='*60}")

    # ── 1. تحميل البيانات ────────────────────────────────────
    from data.manager import data_manager
    from features.factory import create_features

    logger.info("Loading price data...")
    df = data_manager.get_data(args.symbol, args.timeframe)
    if df is None or df.empty:
        logger.error("No data available. Exiting.")
        sys.exit(1)

    df = create_features(df)
    logger.info(f"Loaded {len(df)} bars with {len(df.columns)} features")

    # ── 2. تحميل بيانات FRED ─────────────────────────────────
    macro_df = None
    if args.use_fred:
        try:
            from data.fred_api import fred_fetcher
            from datetime import timedelta

            end = datetime.now().strftime('%Y-%m-%d')
            start = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')

            logger.info("Fetching FRED macro data...")
            macro_df = fred_fetcher.get_all_macro_data(start, end)

            if not macro_df.empty:
                logger.info(f"FRED data: {len(macro_df)} observations, "
                            f"columns: {list(macro_df.columns)}")
            else:
                logger.warning("FRED returned empty data (check API key)")
        except Exception as e:
            logger.warning(f"FRED fetch failed: {e}")

    # ── 3. تشغيل Nightly Alpha Factory ───────────────────────
    from meta_ai.self_evolving import self_evolving_system

    # تحميل الحالة المحفوظة
    self_evolving_system.load_state()

    logger.info(f"Running Nightly Alpha Factory ({args.n_alphas} target alphas)...")
    new_alphas = self_evolving_system.run_nightly_alpha_factory(df, macro_df)

    logger.info(f"Discovered {len(new_alphas)} new alphas")

    # ── 4. Parallel Parameter Sweep ──────────────────────────
    from meta_ai.parallel_engine import parallel_engine
    from meta_ai.parallel_engine import BacktestTask

    strategies = ['trend', 'reversion', 'breakout', 'momentum', 'scalping']
    param_grids = {
        'trend': {'fast_ma': [5, 9, 14], 'slow_ma': [21, 50, 100]},
        'reversion': {'rsi_period': [9, 14, 21], 'oversold': [25, 30, 35]},
        'breakout': {'lookback': [10, 20, 30], 'atr_multiplier': [1.5, 2.0, 2.5]},
        'momentum': {'rsi_period': [9, 14], 'macd_fast': [8, 12]},
        'scalping': {'ema_fast': [3, 5], 'ema_slow': [10, 13]},
    }

    logger.info("Running parallel parameter sweeps for all strategies...")
    all_sweep_results = {}

    for strategy_name, param_grid in param_grids.items():
        sweep_df = parallel_engine.parameter_sweep(df, strategy_name, param_grid)
        if not sweep_df.empty:
            best_row = sweep_df.iloc[0]
            all_sweep_results[strategy_name] = {
                'best_sharpe': round(float(best_row['sharpe']), 3),
                'best_params': {k: best_row[k] for k in param_grid.keys()
                                if k in best_row.index},
                'n_tested': len(sweep_df),
            }
            logger.info(f"  {strategy_name}: best_sharpe={best_row['sharpe']:.3f} "
                        f"params={all_sweep_results[strategy_name]['best_params']}")

    # ── 5. إعادة تدريب Ensemble ───────────────────────────────
    ensemble_results = {}
    if args.retrain_ensemble and len(df) > 500:
        try:
            from meta_ai.ensemble_learning import EnsembleSystem
            logger.info("Retraining ensemble models...")
            ensemble = EnsembleSystem()
            train_results = ensemble.train(df)
            fitted_count = sum(1 for v in train_results.values() if v.get('fitted'))
            logger.info(f"Ensemble: {fitted_count}/{len(train_results)} models fitted")
            ensemble_results = {
                'fitted_models': fitted_count,
                'total_models': len(train_results),
                'details': {k: v.get('test_accuracy', 0)
                            for k, v in train_results.items() if v.get('fitted')}
            }
        except Exception as e:
            logger.warning(f"Ensemble retrain failed: {e}")

    # ── 6. حفظ النتائج ───────────────────────────────────────
    import json
    import os

    os.makedirs(os.path.dirname(args.output) if '/' in args.output else '.', exist_ok=True)

    results = {
        'timestamp': datetime.now().isoformat(),
        'symbol': args.symbol,
        'timeframe': args.timeframe,
        'n_bars': len(df),
        'new_alphas': new_alphas[:20],    # أفضل 20
        'parameter_sweeps': all_sweep_results,
        'ensemble': ensemble_results,
        'fred_available': macro_df is not None and not macro_df.empty,
        'fred_columns': list(macro_df.columns) if macro_df is not None and not macro_df.empty else [],
    }

    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)

    # حفظ حالة النظام
    self_evolving_system.save_state()

    logger.info(f"{'='*60}")
    logger.info(f"Nightly Factory Complete!")
    logger.info(f"  New alphas: {len(new_alphas)}")
    logger.info(f"  Strategies optimized: {len(all_sweep_results)}")
    logger.info(f"  Results saved: {args.output}")
    logger.info(f"{'='*60}")

    return results


if __name__ == '__main__':
    main()
