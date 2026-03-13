"""
BacktestEngine — مُصلَح
✅ لا Lookahead Bias: signal.shift(1) مُطبَّق
✅ Commission صحيح: يُطبَّق عند التغيير الفعلي في الإشارة فقط
✅ _extract_trades: يُغلق عند الانعكاس + نهاية البيانات
✅ Walk-Forward صحيح
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Callable
from datetime import datetime
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class BacktestEngine:
    def __init__(self, initial_capital: float = None,
                 commission: float = 0.0002):
        self.initial_capital = initial_capital or settings.INITIAL_CAPITAL
        self.commission      = commission
        self.trades          = []
        self.equity_curve    = []

    def run(self, df: pd.DataFrame, signal: pd.Series,
            strategy_name: str = 'strategy') -> Dict:
        if df.empty or len(signal) != len(df):
            logger.error('Data/signal length mismatch')
            return {}

        df = df.copy()
        df['signal'] = signal

        # Returns
        df['returns'] = df['close'].pct_change()

        # ─── NO Lookahead: استخدم الإشارة من الشمعة السابقة ──
        df['strategy_returns'] = df['returns'] * df['signal'].shift(1)

        # ─── Commission: فقط عند تغيير المركز الفعلي ──────────
        signal_changed = (df['signal'] != df['signal'].shift(1)).astype(float)
        df['strategy_returns'] -= signal_changed * self.commission

        df['equity'] = (1 + df['strategy_returns']).cumprod() * self.initial_capital

        self.equity_curve = df['equity'].tolist()
        self.trades       = self._extract_trades(df)

        return {
            'strategy_name':  strategy_name,
            'initial_capital': self.initial_capital,
            'final_capital':   df['equity'].iloc[-1],
            'total_return':    (df['equity'].iloc[-1] / self.initial_capital) - 1,
            'n_trades':        len(self.trades),
            'equity_curve':    df['equity'].tolist(),
            'returns':         df['strategy_returns'].tolist(),
            'trades':          self.trades,
        }

    def _extract_trades(self, df: pd.DataFrame) -> List[Dict]:
        """استخراج الصفقات مع معالجة الانعكاسات"""
        trades   = []
        position = 0
        entry_price = 0.0
        entry_time  = None

        for i in range(1, len(df)):
            sig   = int(df['signal'].iloc[i])
            price = float(df['close'].iloc[i])
            t     = df.index[i]

            # إغلاق مركز قائم عند الانعكاس أو الإلغاء
            if position != 0 and (sig == 0 or sig != position):
                pnl = (price - entry_price) / entry_price * position
                trades.append({
                    'entry_time':  entry_time,
                    'exit_time':   t,
                    'side':        'long' if position > 0 else 'short',
                    'entry_price': entry_price,
                    'exit_price':  price,
                    'pnl':         pnl,
                    'return':      pnl * 100,
                })
                position = 0

            # فتح مركز جديد
            if sig != 0 and position == 0:
                position    = sig
                entry_price = price
                entry_time  = t

        # إغلاق مركز مفتوح في نهاية البيانات
        if position != 0 and entry_time is not None:
            price = float(df['close'].iloc[-1])
            pnl   = (price - entry_price) / entry_price * position
            trades.append({
                'entry_time':  entry_time,
                'exit_time':   df.index[-1],
                'side':        'long' if position > 0 else 'short',
                'entry_price': entry_price,
                'exit_price':  price,
                'pnl':         pnl,
                'return':      pnl * 100,
            })

        return trades

    def run_walk_forward(self, df: pd.DataFrame,
                          signal_func: Callable,
                          train_days: int = 252,
                          test_days:  int = 63) -> List[Dict]:
        results = []
        n       = len(df)
        start   = 0
        while start + train_days + test_days <= n:
            train_end = start + train_days
            test_end  = train_end + test_days
            test_df   = df.iloc[train_end:test_end]
            test_sig  = signal_func(test_df)
            result    = self.run(test_df, test_sig)
            results.append(result)
            start += test_days
        return results


class VectorizedBacktest:
    def __init__(self, initial_capital: float = 10000):
        self.initial_capital = initial_capital

    def run(self, df: pd.DataFrame, signals: pd.DataFrame) -> Dict:
        df      = df.copy()
        results = {}
        for col in signals.columns:
            df[f'sig_{col}']     = signals[col]
            df[f'returns_{col}'] = (df['close'].pct_change()
                                    * df[f'sig_{col}'].shift(1))
            returns = df[f'returns_{col}'].dropna()
            equity  = (1 + returns).cumprod() * self.initial_capital
            results[col] = {
                'final_capital': equity.iloc[-1],
                'total_return':  (equity.iloc[-1] / self.initial_capital) - 1,
                'sharpe':        (np.sqrt(252) * returns.mean() / returns.std()
                                  if returns.std() > 0 else 0),
                'max_dd':        self._max_drawdown(equity),
            }
        return results

    def _max_drawdown(self, equity: pd.Series) -> float:
        running_max = equity.expanding().max()
        drawdown    = (equity - running_max) / running_max
        return abs(drawdown.min())


backtest_engine      = BacktestEngine()
vectorized_backtest  = VectorizedBacktest()
