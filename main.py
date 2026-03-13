#!/usr/bin/env python3
"""
main.py — نقطة الدخول الرئيسية
يستخدم GoldTradingBot للـ live، ويبقي backtest/validate/discover للتطوير
"""

import argparse
import sys
import io
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from config.settings import settings, validate_settings
from utils.logger import setup_logger, get_logger

setup_logger()
logger = get_logger(__name__)


# ── Live ─────────────────────────────────────────────────────

def run_live(symbol='XAUUSD', timeframe='M5', strategy='ultra'):
    """تشغيل حي — يمر عبر GoldTradingBot الكامل"""
    from gold_trading_bot import GoldTradingBot
    bot = GoldTradingBot()
    bot.symbol    = symbol
    bot.timeframe = timeframe
    bot.strategy  = strategy
    bot.start()


# ── Backtest ─────────────────────────────────────────────────

def run_backtest(symbol='XAUUSD', timeframe='M5', strategy='trend',
                 start=None, end=None, realistic=True):
    import pandas as pd
    from data.manager import data_manager
    from features.factory import create_features
    from strategies.templates import generate_signal
    from backtesting.analyzer import analyzer

    logger.info(f"Backtest: {symbol} {timeframe} strategy={strategy}")
    df = data_manager.get_data(symbol, timeframe, start, end)
    logger.info(f"Loaded {len(df)} bars")
    df = create_features(df)

    if realistic:
        from backtesting.realistic_engine import RealisticBacktestEngine
        engine = RealisticBacktestEngine(
            initial_capital    = settings.INITIAL_CAPITAL,
            spread_pips        = 0.3,
            commission_per_lot = 7.0,
        )
        sig    = generate_signal(df, strategy)
        report = engine.run(df, sig)
    else:
        from backtesting.engine import backtest_engine
        sig     = generate_signal(df, strategy)
        results = backtest_engine.run(df, sig, strategy_name=strategy)
        metrics = analyzer.calculate_metrics(pd.Series(results.get('returns', [])))
        results['metrics'] = metrics
        report  = results

    print(f"\n{'='*50}")
    print(f"Backtest: {symbol} | {timeframe} | {strategy}")
    if realistic:
        print(f"Total Trades:  {report.get('total_trades', 0)}")
        print(f"Win Rate:      {report.get('win_rate', 0):.1f}%")
        print(f"Total Return:  {report.get('total_return_pct', 0):.2f}%")
        print(f"Sharpe:        {report.get('sharpe_ratio', 0):.2f}")
        print(f"Max Drawdown:  {report.get('max_drawdown_pct', 0):.2f}%")
        print(f"Profit Factor: {report.get('profit_factor', 0):.2f}")
    else:
        print(analyzer.generate_report(report))
    return report


# ── Validate ─────────────────────────────────────────────────

def run_validation(symbol='XAUUSD', timeframe='M5'):
    from data.manager import data_manager
    from features.factory import create_features
    from strategies.templates import generate_signal
    from validation.pipeline import pipeline
    import json

    logger.info(f"Validation: {symbol} {timeframe}")
    df  = data_manager.get_data(symbol, timeframe)
    df  = create_features(df)
    sig = generate_signal(df, 'trend')
    res = pipeline.run_full_validation(df, sig, settings.INITIAL_CAPITAL)

    print(f"\n{'='*50}")
    print("VALIDATION RESULTS")
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ('monte_carlo',)}, indent=2))

    ov = res.get('overfitting', {})
    if ov.get('detected'):
        print(f"\n⚠️  OVERFITTING DETECTED — IS Sharpe={ov['in_sample_sharpe']:.2f}  "
              f"OOS={ov['out_sample_sharpe']:.2f}")
    else:
        print(f"\n✅ No overfitting — IS={ov.get('in_sample_sharpe', 0):.2f}  "
              f"OOS={ov.get('out_sample_sharpe', 0):.2f}")
    return res


# ── Discover ─────────────────────────────────────────────────

def run_discover(symbol='XAUUSD', timeframe='M5'):
    from data.manager import data_manager
    from features.factory import create_features
    from strategies.discovery import discovery

    df  = data_manager.get_data(symbol, timeframe)
    df  = create_features(df)
    res = discovery.discover_strategies(df, top_n=10)
    for s in res:
        logger.info(f"Discovered: {s}")
    return res


# ── Sweep ────────────────────────────────────────────────────

def run_sweep(symbol='XAUUSD', timeframe='M5', strategy='trend'):
    from data.manager import data_manager
    from features.factory import create_features
    from meta_ai.parallel_engine import parallel_engine

    df  = data_manager.get_data(symbol, timeframe)
    df  = create_features(df)
    grids = {
        'trend':     {'fast_ma': [5,9,14,20], 'slow_ma': [21,34,50,100]},
        'reversion': {'rsi_period': [9,14,21], 'oversold': [25,30,35]},
        'scalping':  {'ema_fast': [3,5,7],     'ema_slow': [10,13,20]},
    }
    grid    = grids.get(strategy, grids['trend'])
    results = parallel_engine.parameter_sweep(df, strategy, grid)
    if not results.empty:
        print(results.head(10).to_string(index=False))
    return results


# ── Nightly ──────────────────────────────────────────────────

def run_nightly(symbol='XAUUSD', timeframe='H1'):
    from data.manager import data_manager
    from features.factory import create_features
    from meta_ai.self_evolving import self_evolving_system
    import json

    df  = data_manager.get_data(symbol, timeframe)
    df  = create_features(df)

    macro_df = None
    try:
        from data.fred_api import fred_fetcher
        from datetime import datetime, timedelta
        end   = datetime.now().strftime('%Y-%m-%d')
        start = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')
        macro_df = fred_fetcher.get_all_macro_data(start, end)
    except Exception as e:
        logger.warning(f"FRED: {e}")

    self_evolving_system.load_state()
    alphas = self_evolving_system.run_nightly_alpha_factory(df, macro_df)
    self_evolving_system.save_state()

    report = self_evolving_system.get_full_report()
    print(json.dumps(report, indent=2))
    print(f"\nDiscovered {len(alphas)} alphas")
    return alphas


# ── Main ─────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description='Gold Trading Bot v3.0')
    p.add_argument('command',
                   choices=['live', 'backtest', 'validate', 'discover', 'sweep', 'nightly', 'train'])
    p.add_argument('--symbol',    default='XAUUSD')
    p.add_argument('--timeframe', default='M5')
    p.add_argument('--strategy',  default='ultra')
    p.add_argument('--start',     help='YYYY-MM-DD')
    p.add_argument('--end',       help='YYYY-MM-DD')
    p.add_argument('--simple',    action='store_true',
                   help='Use simple backtest engine (default: realistic)')

    args = p.parse_args()

    if args.command == 'live':
        run_live(args.symbol, args.timeframe, args.strategy)
    elif args.command == 'backtest':
        run_backtest(args.symbol, args.timeframe, args.strategy,
                     args.start, args.end, realistic=not args.simple)
    elif args.command == 'validate':
        run_validation(args.symbol, args.timeframe)
    elif args.command == 'discover':
        run_discover(args.symbol, args.timeframe)
    elif args.command == 'sweep':
        run_sweep(args.symbol, args.timeframe, args.strategy)
    elif args.command == 'train':
        # Pipeline كامل: features → alpha → ensemble → ppo → walk_forward → registry
        logger.info("🔄 Full Training Pipeline starting...")
        from data.manager import data_manager
        from features.factory import create_features
        from validation.training_pipeline import TrainingPipeline
        from config.settings import settings

        symbol = getattr(args, 'symbol', 'XAUUSD')
        tf     = settings.DEFAULT_TIMEFRAME

        df = data_manager.get_data(symbol, tf)
        if df is None or len(df) < 500:
            logger.error("Insufficient data for training pipeline")
        else:
            df = create_features(df)
            pipe = TrainingPipeline(min_wf_consistency=0.55, min_oos_sharpe=0.20)
            report = pipe.run(df, run_wf=True, register=True)
            go = report.get('go_live', False)
            print(f"\n{'='*50}")
            print(f"Training Pipeline: {'🚀 GO LIVE' if go else '🛑 NO-GO'}")
            print(f"Steps: {list(report.get('steps', {}).keys())}")
            print(f"Errors: {report.get('errors', [])}")
            if report.get('steps', {}).get('walk_forward'):
                wf = report['steps']['walk_forward']
                print(f"Walk-Forward: consistency={wf.get('consistency',0):.1%} | mean_sharpe={wf.get('mean_test_sharpe',0):.3f}")
            print(f"{'='*50}")

    elif args.command == 'nightly':
        run_nightly(args.symbol, args.timeframe)


if __name__ == '__main__':
    main()
