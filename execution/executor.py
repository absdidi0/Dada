"""
Executor — v4.0
===============
✅ يستخدم PositionSizing.compute_lots (Kelly/OptF/VolTarget) — لا حساب داخلي
✅ يُمرر regime + confidence من GoldTradingBot للـ sizing
✅ يُمرر size المحسوب لـ portfolio.open_position
✅ RiskManager singleton مشترك
✅ Circuit Breaker + daily reset + cooldown
"""

import numpy as np
import pandas as pd
import threading
from typing import Dict, List, Optional
from datetime import datetime, timedelta

from execution.mt5_connector import mt5_connector
from execution.order_manager import order_manager
from portfolio.risk_controller import risk_controller, TradeSpec
from execution.spread_filter import (
    check_execution_edge, calculate_sl_tp_with_spread,
    estimate_current_spread, trade_cost_report,
)
from portfolio.engine import portfolio_engine
from execution.order_manager import order_manager as _order_manager

# Dependency Injection: امنح portfolio_engine الـ order_manager المناسب
# يحدث مرة واحدة عند تحميل الـ module
try:
    portfolio_engine.order_manager = _order_manager
except Exception:
    pass
from portfolio.risk_manager import risk_manager
from portfolio.position_sizing import PositionSizing, trade_history
from portfolio.trading_utils import news_filter, dynamic_trailing
# generate_signal مُحقَن عبر override_signal من GoldTradingBot
# لا حاجة لاستيراد strategies هنا
from config.settings import settings
from utils.logger import get_logger
from utils.notifications import send_telegram_message

logger = get_logger(__name__)


class Executor:
    def __init__(self):
        self.mt5           = mt5_connector
        self.portfolio     = portfolio_engine
        self.risk_manager  = risk_manager           # Singleton مشترك

        self.last_signal_time: Optional[datetime] = None
        self.signal_cooldown  = 60

        # Circuit Breaker
        self._consecutive_errors     = 0
        self._max_errors             = 5
        self._circuit_breaker_active = False
        self._circuit_breaker_until: Optional[datetime] = None
        self._error_cooldown         = 300

        # Daily — load persisted count from DB to survive restarts
        self.max_daily_trades  = 20
        self.daily_trade_count = self._load_daily_trade_count()
        self._last_sync        = datetime.now()
        self._sync_interval    = 60

        self.trade_log: List[Dict] = []

    # ────────────────────────────────────────────
    #  الدورة الرئيسية
    # ────────────────────────────────────────────

    def run_execution_cycle(self,
                             df:              pd.DataFrame,
                             symbol:          str   = 'XAUUSD',
                             strategy_name:   str   = 'trend',
                             regime:          str   = 'ranging',
                             confidence:      float = 0.5,
                             sizing_method:   str   = 'kelly',
                             override_size:   float = None,
                             override_signal: int   = None) -> Dict:
        """
        دورة تنفيذ كاملة.

        Parameters
        ----------
        override_signal : إذا أُعطي يُستخدم مباشرة — هذا هو مسار التصويت الثلاثي
        regime / confidence : من GoldTradingBot للـ sizing
        sizing_method   : 'kelly' | 'optimal_f' | 'vol_target' | 'fixed'
        override_size   : إذا أُعطي، يتجاوز حساب الـ sizing (للاختبار)
        """
        try:
            # ── Circuit Breaker ──────────────────────────────
            cb = self._check_circuit_breaker()
            if not cb['ok']:
                return {'action': 'none', 'reason': cb['reason'], 'circuit_breaker': True}

            if df is None or len(df) < 50:
                return {'action': 'none', 'reason': 'insufficient_data'}

            self._maybe_sync_capital()

            current_price = self._safe_get_price(symbol, df)
            if not current_price or current_price <= 0:
                return {'action': 'none', 'reason': 'price_unavailable'}

            if not self._check_cooldown():
                return {'action': 'none', 'reason': 'cooldown'}

            if self.daily_trade_count >= self.max_daily_trades:
                return {'action': 'none', 'reason': 'daily_trade_limit'}

            # ── News Filter — avoid trading near high-impact events ──
            if news_filter.should_avoid_trading(datetime.now(), confidence):
                logger.info("NewsFilter: avoiding trade near high-impact event")
                return {'action': 'none', 'reason': 'news_filter'}

            # ── Risk ────────────────────────────────────────
            positions  = self.portfolio.positions
            risk_check = self.risk_manager.can_trade(current_positions=len(positions))
            if not risk_check['can_trade']:
                reason = self._risk_reason(risk_check)
                logger.warning(f"Risk block: {reason}")
                self._notify(f"⚠️ Risk block: {reason} [{symbol}]")
                return {'action': 'none', 'reason': reason, 'risk_details': risk_check}

            # ── الإشارة النهائية ─────────────────────────────
            # override_signal (التصويت الثلاثي) له الأولوية القصوى
            if override_signal is not None:
                latest_signal = int(override_signal)
            else:
                raw = self._safe_generate_signal(df, strategy_name)
                if raw is None:
                    return {'action': 'none', 'reason': 'signal_error'}
                latest_signal = int(raw.iloc[-1]) if len(raw) > 0 else 0

            if latest_signal == 0:
                return {'action': 'none', 'reason': 'no_signal'}

            # ── RiskController: edge + SL/TP + sizing في مكان واحد ──
            atr = self._get_atr(df, current_price)
            spec = risk_controller.evaluate(
                signal     = latest_signal,
                price      = current_price,
                atr        = atr,
                capital    = self.risk_manager.current_capital,
                regime     = regime,
                confidence = confidence,
                n_open     = len(positions),
                daily_pnl  = self.risk_manager.daily_pnl,
                current_dd = max(0, (self.risk_manager.peak_capital
                                     - self.risk_manager.current_capital)
                                    / (self.risk_manager.peak_capital + 1e-8)),
            )
            if not spec.allowed:
                logger.info(f"⛔ RiskController blocked: {spec.reason}")
                return {'action': 'none', 'reason': spec.reason}

            spread_est = spec.spread_est
            side       = spec.side
            sl         = spec.stop_loss
            tp         = spec.take_profit
            sl_pip     = spec.sl_pips
            tp_pip     = spec.tp_pips
            logger.info(
                f"RiskCtrl: {side} | SL={sl_pip:.0f}p | TP={tp_pip:.0f}p | "
                f"Spread≈{spread_est:.0f}p | NetRR={spec.net_rr} | Kelly={spec.kelly_f:.4f}"
            )

            # ── إغلاق مركز عكسي ─────────────────────────────
            if symbol in positions:
                close_res = self._maybe_close_position(symbol, positions[symbol], latest_signal, current_price)
                if close_res.get('closed'):
                    return {'action': 'closed', **close_res}

            # ── حجم المركز — من RiskController (override للاختبار) ──
            if override_size and override_size > 0:
                size = override_size
            else:
                size = spec.lots

            if size <= 0:
                return {'action': 'none', 'reason': 'invalid_size'}

            # ── تحديث regime في portfolio ────────────────────
            self.portfolio.set_regime(regime)

            # ── فتح المركز ───────────────────────────────────
            result = self.portfolio.open_position(
                symbol=symbol, side=side,
                entry_price=current_price,
                stop_loss=sl, take_profit=tp,
                size=size, atr=atr,
            )

            if result.get('success'):
                self._on_trade_opened(
                    symbol, side, current_price, sl, tp, size, strategy_name,
                    spread_est=spread_est,
                )

            return {
                'action':        'opened' if result.get('success') else 'failed',
                'side':          side,
                'price':         current_price,
                'stop_loss':     sl,
                'take_profit':   tp,
                'size':          size,
                'strategy':      strategy_name,
                'regime':        regime,
                'confidence':    confidence,
                'sizing_method': sizing_method,
                'kelly_f':       spec.kelly_f,
                'risk_metrics':  self.risk_manager.get_risk_metrics(),
                'result':        result,
            }

        except Exception as e:
            return self._handle_error(e, symbol, 'run_execution_cycle')

    # ────────────────────────────────────────────
    #  Helpers
    # ────────────────────────────────────────────

    def _get_atr(self, df: pd.DataFrame, price: float) -> float:
        try:
            v = float(df['atr_14'].iloc[-1])
            if not np.isnan(v) and v > 0:
                return v
        except Exception:
            pass
        return price * 0.005

    def _calculate_sl_tp(self, side: str, price: float, atr: float) -> tuple:
        sl_d = atr * 2.0
        tp_d = atr * 3.0
        if side == 'buy':
            return round(price - sl_d, 2), round(price + tp_d, 2)
        else:
            return round(price + sl_d, 2), round(price - tp_d, 2)

    def _calculate_position_size(self, price: float, sl: float, atr: float = None) -> float:
        """fallback للاختبارات القديمة"""
        return PositionSizing.fixed_risk(
            self.risk_manager.current_capital, price, sl, settings.RISK_PER_TRADE
        )

    def _maybe_close_position(self, symbol, position, new_signal, price) -> dict:
        side = position.get('side', '')
        if (new_signal > 0 and side == 'sell') or (new_signal < 0 and side == 'buy'):
            res = self.portfolio.close_position(symbol, price)
            self._notify(f"🔄 Reversed {symbol} PnL={res.get('pnl', 0):+.2f}")
            return {'closed': True, **res}
        return {'closed': False}

    def _maybe_sync_capital(self):
        now = datetime.now()
        if (now - self._last_sync).total_seconds() < self._sync_interval:
            return
        try:
            acc = self.mt5.get_account_info()
            if acc.get('balance'):
                self.risk_manager.sync_from_mt5(
                    float(acc['balance']), float(acc.get('equity', acc['balance']))
                )
        except Exception as e:
            logger.debug(f"capital sync: {e}")

        # Sync positions with MT5 — detect externally closed positions
        self._sync_positions()
        self._last_sync = now

    def _sync_positions(self):
        """Compare local positions with MT5 — detect external closes"""
        try:
            if self.mt5.demo_mode:
                return
            mt5_positions = self.mt5.get_open_positions()
            mt5_symbols = {p['symbol'] for p in mt5_positions}
            local_symbols = set(self.portfolio.positions.keys())

            # Positions closed externally (on MT5 but not in our tracker)
            orphaned = local_symbols - mt5_symbols
            for sym in orphaned:
                pos = self.portfolio.positions.get(sym)
                if pos is None:
                    continue
                logger.warning(f"Position {sym} closed externally on MT5!")
                # Estimate PnL from last known price
                try:
                    price = self.mt5.get_current_price(sym)
                    self.portfolio.close_position(sym, price)
                except Exception as e:
                    logger.error(f"Failed to reconcile {sym}: {e}")
                    # Force remove from local tracker
                    del self.portfolio.positions[sym]
        except Exception as e:
            logger.debug(f"Position sync error: {e}")

    def _load_daily_trade_count(self) -> int:
        """Load today's trade count from DB to survive restarts"""
        try:
            from utils.database import db
            today = datetime.now().strftime('%Y-%m-%d')
            saved_date = db.load_state('daily_trade_date', '')
            if saved_date == today:
                count = db.load_state('daily_trade_count', '0')
                return int(count)
        except Exception:
            pass
        return 0

    def _save_daily_trade_count(self):
        """Persist today's trade count to DB"""
        try:
            from utils.database import db
            today = datetime.now().strftime('%Y-%m-%d')
            db.save_state('daily_trade_date', today)
            db.save_state('daily_trade_count', str(self.daily_trade_count))
        except Exception:
            pass

    def _risk_reason(self, rc: dict) -> str:
        if not rc.get('daily_ok'):    return 'daily_loss_limit'
        if not rc.get('drawdown_ok'): return 'max_drawdown'
        if not rc.get('position_ok'): return 'max_positions'
        return 'risk_limit'

    # ── Circuit Breaker ──────────────────────────
    def _handle_error(self, error: Exception, symbol: str, ctx: str) -> Dict:
        self._consecutive_errors += 1
        logger.error(f"[{ctx}] Error #{self._consecutive_errors} {symbol}: {error}")
        if self._consecutive_errors >= self._max_errors:
            self._activate_circuit_breaker()
        return {'action': 'error', 'error': str(error),
                'consecutive_errors': self._consecutive_errors,
                'circuit_breaker': self._circuit_breaker_active}

    def _activate_circuit_breaker(self):
        self._circuit_breaker_active = True
        self._circuit_breaker_until  = datetime.now() + timedelta(seconds=self._error_cooldown)
        msg = f"🚨 Circuit Breaker ACTIVE — {self._consecutive_errors} errors — {self._error_cooldown//60}min"
        logger.critical(msg)
        self._notify(msg)

    def _check_circuit_breaker(self) -> dict:
        if not self._circuit_breaker_active:
            return {'ok': True}
        if datetime.now() >= self._circuit_breaker_until:
            self._circuit_breaker_active = False
            self._consecutive_errors     = 0
            self._notify("✅ Circuit Breaker reset")
            return {'ok': True}
        rem = int((self._circuit_breaker_until - datetime.now()).total_seconds())
        return {'ok': False, 'reason': f'circuit_breaker_{rem}s'}

    def _check_cooldown(self) -> bool:
        if not self.last_signal_time:
            return True
        return (datetime.now() - self.last_signal_time).total_seconds() >= self.signal_cooldown

    # ── Safe wrappers ────────────────────────────
    def _safe_get_price(self, symbol: str, df: pd.DataFrame) -> Optional[float]:
        try:
            p = self.mt5.get_current_price(symbol)
            if p and p > 0:
                return float(p)
        except Exception:
            pass
        try:
            return float(df['close'].iloc[-1])
        except Exception:
            return None

    def _safe_generate_signal(self, df: pd.DataFrame, strategy_name: str):
        """
        Lazy import: strategies لا تُستورد في مستوى الـ module
        بل عند الحاجة فقط — تكسر الـ circular dependency.
        المسار المفضّل: override_signal من SignalCombiner في GoldTradingBot.
        """
        try:
            from features.factory import validate_for_strategy
            from strategies.templates import generate_signal as _gen
            valid, _ = validate_for_strategy(df, strategy_name)
            if not valid:
                strategy_name = 'trend'
            return _gen(df, strategy_name)
        except Exception as e:
            logger.error(f"Signal error: {e}")
            return None

    # ── Events ───────────────────────────────────
    def _on_trade_opened(self, symbol, side, price, sl, tp, size, strategy,
                         spread_est: float = None):
        self.last_signal_time    = datetime.now()
        self.daily_trade_count  += 1
        self._save_daily_trade_count()
        self._consecutive_errors = 0
        spread_est = spread_est or settings.SPREAD_PIPS_AVG
        cost_info  = trade_cost_report(size, spread_est)
        self.trade_log.append({
            'timestamp':   datetime.now().isoformat(),
            'symbol':      symbol,   'side':     side,
            'price':       price,    'sl':       sl,
            'tp':          tp,       'size':     size,
            'strategy':    strategy, 'spread':   spread_est,
            'spread_cost': cost_info['spread_cost'],
        })
        try:
            from utils.database import db
            db.log_equity(self.risk_manager.current_capital)
        except Exception:
            pass
        sl_pip = round(abs(price - sl) / 0.1, 0)
        tp_pip = round(abs(price - tp) / 0.1, 0)
        net_rr = round((tp_pip - spread_est) / (sl_pip + spread_est + 1e-8), 2)
        self._notify(
            f"✅ {side.upper()} {symbol} @ {price:.2f}\n"
            f"SL:{sl:.2f}({sl_pip:.0f}p) | TP:{tp:.2f}({tp_pip:.0f}p)\n"
            f"Lots:{size:.2f} | Spread≈{spread_est:.0f}p | Cost≈${cost_info['spread_cost']:.2f}\n"
            f"Net_RR:{net_rr} | Kelly:{PositionSizing.kelly_from_history():.4f}"
        )

    def _notify(self, msg: str):
        try:
            if settings.TELEGRAM_ENABLED:
                send_telegram_message(msg)
        except Exception:
            pass

    # ── Daily reset + SL check ───────────────────
    def reset_daily_counters(self):
        self.daily_trade_count = 0
        self._save_daily_trade_count()
        self.risk_manager.reset_daily()
        logger.info("Daily counters reset")

    def check_and_close_stops(self, prices: Dict[str, float]) -> List[Dict]:
        try:
            # Update trailing stops for open positions before checking exits
            for sym, pos in list(self.portfolio.positions.items()):
                price = prices.get(sym)
                if price is None:
                    continue
                atr = pos.get('atr', price * 0.005)
                side = pos.get('side', 'buy')
                updated = dynamic_trailing.update_trailing(pos, price, atr, side)
                # Apply updated SL/TP back to position
                new_sl = updated.get('current_sl')
                new_tp = updated.get('current_tp')
                if new_sl and new_sl != pos.get('stop_loss'):
                    pos['stop_loss'] = new_sl
                    ticket = pos.get('ticket')
                    if ticket:
                        order_manager.modify_order(ticket, stop_loss=new_sl)
                if new_tp and new_tp != pos.get('take_profit'):
                    pos['take_profit'] = new_tp

            return self.portfolio.update_positions(prices)
        except Exception as e:
            logger.error(f"check_and_close_stops: {e}")
            return []

    # ── تقارير ───────────────────────────────────
    def get_status(self) -> Dict:
        acc = {}
        try:
            acc = self.mt5.get_account_info()
        except Exception:
            pass
        return {
            'account':            acc,
            'portfolio':          self.portfolio.get_portfolio_status(),
            'mt5_connected':      getattr(self.mt5, 'connected', False),
            'risk_metrics':       self.risk_manager.get_risk_metrics(),
            'circuit_breaker':    self._circuit_breaker_active,
            'consecutive_errors': self._consecutive_errors,
            'daily_trades':       self.daily_trade_count,
            'last_signal':        self.last_signal_time.isoformat() if self.last_signal_time else None,
            'kelly_f':            PositionSizing.kelly_from_history(),
            'trade_history_n':    len(trade_history),
        }

    def get_risk_summary(self) -> Dict:
        m = self.risk_manager.get_risk_metrics()
        return {
            'capital':         m['current_capital'],
            'peak_capital':    m['peak_capital'],
            'drawdown_pct':    round(m['drawdown'] * 100, 2),
            'daily_pnl':       m['daily_pnl'],
            'daily_trades':    self.daily_trade_count,
            'circuit_breaker': self._circuit_breaker_active,
            'can_trade':       self.risk_manager.can_trade()['can_trade'],
        }


executor = Executor()
