"""
RealisticBacktestEngine — v2.0
==============================
✅ Spread حقيقي للبروكر (8-20 pip variable) — لا 0.3 pip وهمي
✅ Variable spread: يرتفع في Asian session وينخفض في London/NY
✅ Commission + Swap حقيقي
✅ SL/TP يأخذ تكلفة الـ spread بالحسبان
✅ فلتر جلسة التداول (London/NY فقط)
✅ تقرير شامل مع Sharpe, Sortino, Calmar, Net_RR
✅ XAUUSD: 1 lot = 100 oz | 1 pip = $0.1 per 0.01 lot
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timezone
from config.settings import settings
from execution.spread_filter import (
    estimate_current_spread, calculate_sl_tp_with_spread,
    is_valid_session, trade_cost_report,
)
from utils.logger import get_logger

logger = get_logger(__name__)


class RealisticBacktestEngine:
    def __init__(self,
                 initial_capital:    float = 10000,
                 spread_pips_avg:    float = None,   # None = يأخذ من settings
                 spread_pips_min:    float = None,
                 spread_pips_max:    float = None,
                 commission_per_lot: float = 7.0,
                 swap_long:          float = -3.5,
                 swap_short:         float = 1.5,
                 use_session_filter: bool  = True,
                 use_variable_spread:bool  = True):

        self.initial_capital     = initial_capital
        self.spread_pips_avg     = spread_pips_avg if spread_pips_avg is not None else settings.SPREAD_PIPS_AVG
        self.spread_pips_min     = spread_pips_min if spread_pips_min is not None else settings.SPREAD_PIPS_MIN
        self.spread_pips_max     = spread_pips_max if spread_pips_max is not None else settings.SPREAD_PIPS_MAX
        self.commission_per_lot  = commission_per_lot
        self.swap_long           = swap_long
        self.swap_short          = swap_short
        self.use_session_filter  = use_session_filter
        self.use_variable_spread = use_variable_spread

        self.trades:        List[Dict] = []
        self.equity_curve:  List[Dict] = []
        self.current_capital = initial_capital
        self.position: Optional[Dict] = None

        logger.info(
            f"BacktestEngine init: spread={self.spread_pips_min}-{self.spread_pips_max}pip "
            f"avg={self.spread_pips_avg}pip | session_filter={use_session_filter}"
        )

    # ─────────────────────────────────────────────
    #  Spread لكل شمعة
    # ─────────────────────────────────────────────

    def _get_spread(self, ts, atr: float, price: float) -> float:
        """يُقدّر spread الشمعة بناءً على الوقت والتقلب"""
        if not self.use_variable_spread:
            return self.spread_pips_avg
        try:
            if hasattr(ts, 'hour'):
                hour = ts.hour
            else:
                hour = pd.Timestamp(ts).hour
            dt = datetime.now(timezone.utc).replace(hour=hour)
            return estimate_current_spread(hour, atr, price)
        except Exception:
            return self.spread_pips_avg

    def _spread_price(self, spread_pip: float) -> float:
        """تحويل pip لـ price units (XAUUSD: 1 pip = 0.1)"""
        return spread_pip * 0.1

    # ─────────────────────────────────────────────
    #  سعر الدخول والخروج مع spread
    # ─────────────────────────────────────────────

    def _entry_price(self, mid: float, side: str, spread_pip: float) -> float:
        half = self._spread_price(spread_pip) / 2
        return mid + half if side == 'buy' else mid - half

    def _exit_price(self, mid: float, side: str, spread_pip: float) -> float:
        half = self._spread_price(spread_pip) / 2
        return mid - half if side == 'buy' else mid + half

    # ─────────────────────────────────────────────
    #  Commission + Swap
    # ─────────────────────────────────────────────

    def _commission(self, lots: float) -> float:
        return lots * self.commission_per_lot * 2   # دخول + خروج

    def _swap(self, lots: float, side: str, hours: float) -> float:
        rate   = self.swap_long if side == 'buy' else self.swap_short
        nights = max(0, hours / 24 - 1)
        return lots * rate * nights

    # ─────────────────────────────────────────────
    #  فتح مركز
    # ─────────────────────────────────────────────

    def open_position(self, side: str, mid_price: float, lots: float,
                      stop_loss: float = None, take_profit: float = None,
                      entry_time=None, spread_pip: float = None):
        sp  = spread_pip or self.spread_pips_avg
        ep  = self._entry_price(mid_price, side, sp)
        comm = self._commission(lots)
        self.current_capital -= comm
        self.position = {
            'side':        side,
            'entry_price': ep,
            'mid_entry':   mid_price,
            'lots':        lots,
            'stop_loss':   stop_loss,
            'take_profit': take_profit,
            'entry_time':  entry_time or datetime.now(),
            'commission':  comm,
            'trailing_sl': stop_loss,
            'spread_pip':  sp,
        }

    # ─────────────────────────────────────────────
    #  إغلاق مركز
    # ─────────────────────────────────────────────

    def close_position(self, mid_price: float,
                       exit_time=None,
                       exit_spread_pip: float = None) -> Optional[Dict]:
        if not self.position:
            return None

        pos  = self.position
        side = pos['side']
        sp   = exit_spread_pip or pos['spread_pip']
        ep   = self._exit_price(mid_price, side, sp)
        lots = pos['lots']

        # PnL الخام (XAUUSD: 1 lot = 100 oz)
        gross_pnl = ((ep - pos['entry_price']) * lots * 100
                     if side == 'buy'
                     else (pos['entry_price'] - ep) * lots * 100)

        # وقت الاحتفاظ
        t_exit  = exit_time or datetime.now()
        t_entry = pos['entry_time']
        hours   = ((t_exit - t_entry).total_seconds() / 3600
                   if isinstance(t_entry, datetime) and isinstance(t_exit, datetime)
                   else 1.0)

        swap    = self._swap(lots, side, hours)
        net_pnl = gross_pnl - swap
        self.current_capital += net_pnl

        # تكلفة الـ spread الكاملة (دخول + خروج)
        total_spread_cost = (pos['spread_pip'] + sp) * 0.1 * lots * 100

        trade = {
            'entry_time':        t_entry,
            'exit_time':         t_exit,
            'side':              side,
            'entry_price':       pos['entry_price'],
            'exit_price':        ep,
            'lots':              lots,
            'gross_pnl':         round(gross_pnl,          4),
            'commission':        round(pos['commission'],   4),
            'swap':              round(swap,                4),
            'spread_cost':       round(total_spread_cost,   4),
            'net_pnl':           round(net_pnl,             4),
            'hours_held':        round(hours,               2),
            'equity':            round(self.current_capital,2),
            'entry_spread_pip':  pos['spread_pip'],
            'exit_spread_pip':   sp,
        }
        self.trades.append(trade)
        self.position = None
        return trade

    # ─────────────────────────────────────────────
    #  الدورة الرئيسية
    # ─────────────────────────────────────────────

    def run(self, df: pd.DataFrame, signals: pd.Series,
            trailing_atr_mult: float = None,
            tp_atr_mult:       float = None) -> Dict:

        trailing_atr_mult = trailing_atr_mult or settings.SL_ATR_MULT
        tp_atr_mult       = tp_atr_mult       or settings.TP_ATR_MULT

        logger.info(
            f"Realistic backtest v2: {len(df)} bars | "
            f"spread={self.spread_pips_min}-{self.spread_pips_max}pip | "
            f"session_filter={self.use_session_filter}"
        )

        df = df.copy()
        df['signal'] = signals

        self.current_capital = self.initial_capital
        self.trades          = []
        self.equity_curve    = []
        self.position        = None

        atr_series = df.get('atr_14', pd.Series(df['close'] * 0.003, index=df.index))
        stats = {'filtered_session': 0, 'filtered_atr': 0, 'opened': 0}

        for i in range(1, len(df)):
            t     = df.index[i]
            mid   = float(df['close'].iloc[i])
            hi    = float(df['high'].iloc[i])
            lo    = float(df['low'].iloc[i])
            atr_v = float(atr_series.iloc[i]) if atr_series.iloc[i] > 0 else mid * 0.003

            # spread الشمعة الحالية
            sp = self._get_spread(t, atr_v, mid)

            # ── فحص SL/TP على المركز القائم ───────────────
            if self.position:
                pos  = self.position
                side = pos['side']
                sl   = pos.get('trailing_sl') or pos.get('stop_loss')
                tp   = pos.get('take_profit')
                exit_p = None

                if side == 'buy':
                    if sl and lo <= sl:     exit_p = sl
                    elif tp and hi >= tp:   exit_p = tp
                    elif sl:
                        new_sl = hi - atr_v * trailing_atr_mult
                        if new_sl > sl:     pos['trailing_sl'] = new_sl
                else:
                    if sl and hi >= sl:     exit_p = sl
                    elif tp and lo <= tp:   exit_p = tp
                    elif sl:
                        new_sl = lo + atr_v * trailing_atr_mult
                        if new_sl < sl:     pos['trailing_sl'] = new_sl

                if exit_p is not None:
                    self.close_position(exit_p, t, exit_spread_pip=sp)

            # ── فتح مركز جديد ─────────────────────────────
            sig = int(df['signal'].iloc[i])
            if sig != 0 and not self.position:

                # فلتر الجلسة
                if self.use_session_filter:
                    sess_ok, _ = is_valid_session(
                        pd.Timestamp(t).to_pydatetime().replace(tzinfo=timezone.utc)
                        if hasattr(t, 'hour') else None
                    )
                    if not sess_ok:
                        stats['filtered_session'] += 1
                        self.equity_curve.append({'time': t, 'equity': round(self.current_capital, 2), 'in_trade': False})
                        continue

                # فلتر ATR/Spread ratio
                atr_pip = atr_v / 0.1
                ratio   = atr_pip / (sp + 1e-8)
                if ratio < settings.ATR_SPREAD_RATIO:
                    stats['filtered_atr'] += 1
                    self.equity_curve.append({'time': t, 'equity': round(self.current_capital, 2), 'in_trade': False})
                    continue

                side = 'buy' if sig > 0 else 'sell'

                # SL/TP مع spread
                sl, tp, sl_pip, tp_pip = calculate_sl_tp_with_spread(
                    side=side, price=mid, atr=atr_v, spread_est=sp
                )

                # حجم المركز
                risk_usd     = self.current_capital * settings.RISK_PER_TRADE
                sl_dist      = abs(mid - sl)
                risk_per_lot = sl_dist * 100
                lots = round(max(0.01, min(risk_usd / (risk_per_lot + 1e-8), 100.0)), 2)

                self.open_position(side, mid, lots, sl, tp, t, spread_pip=sp)
                stats['opened'] += 1

            self.equity_curve.append({
                'time':     t,
                'equity':   round(self.current_capital, 2),
                'in_trade': self.position is not None,
                'spread':   sp,
            })

        # إغلاق أي مركز مفتوح في النهاية
        if self.position:
            self.close_position(float(df['close'].iloc[-1]), df.index[-1])

        logger.info(
            f"Filter stats: session_filtered={stats['filtered_session']} | "
            f"atr_filtered={stats['filtered_atr']} | opened={stats['opened']}"
        )
        return self.generate_report()

    # ─────────────────────────────────────────────
    #  تقرير شامل
    # ─────────────────────────────────────────────

    def generate_report(self) -> Dict:
        if not self.trades:
            return {'total_trades': 0, 'error': 'No trades'}

        df = pd.DataFrame(self.trades)
        wins   = df[df['net_pnl'] > 0]
        losses = df[df['net_pnl'] <= 0]

        total_pnl    = df['net_pnl'].sum()
        total_return = total_pnl / self.initial_capital * 100
        win_rate     = len(wins) / len(df) * 100

        avg_win  = float(wins['net_pnl'].mean())   if len(wins)   > 0 else 0
        avg_loss = float(losses['net_pnl'].mean()) if len(losses) > 0 else 0
        pf = (abs(wins['net_pnl'].sum() / losses['net_pnl'].sum())
              if len(losses) > 0 and losses['net_pnl'].sum() != 0 else 0)

        pnl_series = df['net_pnl'] / self.initial_capital
        sharpe = (float(np.sqrt(252) * pnl_series.mean() / pnl_series.std())
                  if len(pnl_series) > 1 and pnl_series.std() > 0 else 0)

        neg = pnl_series[pnl_series < 0]
        sortino = (float(np.sqrt(252) * pnl_series.mean() / neg.std())
                   if len(neg) > 1 and neg.std() > 0 else 0)

        eq_series = pd.Series([e['equity'] for e in self.equity_curve])
        peak   = eq_series.expanding().max()
        dd     = (eq_series - peak) / peak
        max_dd = float(abs(dd.min()) * 100) if len(eq_series) > 0 else 0

        calmar = (total_return / max_dd) if max_dd > 0 else 0

        # تكلفة الـ spread
        total_spread_cost = float(df['spread_cost'].sum()) if 'spread_cost' in df.columns else 0
        avg_spread_pip    = float(
            ((df['entry_spread_pip'] + df['exit_spread_pip']) / 2).mean()
        ) if 'entry_spread_pip' in df.columns else self.spread_pips_avg

        report = {
            'total_trades':      len(df),
            'winning_trades':    len(wins),
            'losing_trades':     len(losses),
            'win_rate':          round(win_rate,          2),
            'total_pnl':         round(total_pnl,         2),
            'total_return_pct':  round(total_return,      2),
            'avg_win':           round(avg_win,            2),
            'avg_loss':          round(avg_loss,           2),
            'profit_factor':     round(pf,                 3),
            'sharpe_ratio':      round(sharpe,             3),
            'sortino_ratio':     round(sortino,            3),
            'max_drawdown_pct':  round(max_dd,             2),
            'calmar_ratio':      round(calmar,             3),
            'final_capital':     round(self.current_capital, 2),
            'total_commission':  round(float(df['commission'].sum()),   2),
            'total_swap':        round(float(df['swap'].sum()),         2),
            'total_spread_cost': round(total_spread_cost,               2),
            'avg_spread_pip':    round(avg_spread_pip,                  1),
            'avg_hold_hours':    round(float(df['hours_held'].mean()),  2),
            'total_cost':        round(
                float(df['commission'].sum()) + float(df['swap'].sum()) + total_spread_cost, 2
            ),
        }

        logger.info(
            f"Backtest v2: {len(df)} trades | WR={win_rate:.1f}% | "
            f"Return={total_return:.2f}% | Sharpe={sharpe:.2f} | "
            f"DD={max_dd:.1f}% | AvgSpread={avg_spread_pip:.1f}pip | "
            f"TotalCost=${report['total_cost']:.0f}"
        )
        return report

    def get_trades_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.trades)

    def get_equity_curve(self) -> pd.DataFrame:
        return pd.DataFrame(self.equity_curve)


def run_realistic_backtest(df: pd.DataFrame, signals: pd.Series,
                            initial_capital:  float = 10000,
                            spread_pips_avg:  float = None,
                            use_session_filter: bool = True) -> Dict:
    """
    Convenience function — يُشغّل backtest بالـ spread الحقيقي من settings.
    spread_pips_avg=None → يأخذ SPREAD_PIPS_AVG من .env (افتراضي 12 pip)
    """
    engine = RealisticBacktestEngine(
        initial_capital    = initial_capital,
        spread_pips_avg    = spread_pips_avg,
        use_session_filter = use_session_filter,
        use_variable_spread= True,
    )
    return engine.run(df, signals)


# Singleton — spread من settings
backtest_engine_realistic = RealisticBacktestEngine()
