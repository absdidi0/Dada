"""
PortfolioEngine — v4.0
======================
✅ يستدعي GoldTradingBot.on_trade_closed() بعد كل إغلاق → Kelly يتعلم
✅ يُسجّل regime في كل صفقة
✅ size يُستقبل من الخارج (محسوب بـ Kelly)
✅ thread-safe
✅ يُحدِّث trade_history مباشرة
"""

import threading
from typing import Dict, List, Optional, Callable
from datetime import datetime
from portfolio.position_sizing import trade_history, PositionSizing, position_sizing
from portfolio.risk_manager import risk_manager
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class _NullOrderManager:
    """Null Object — يُحاكي الأوامر بدون MT5. للاختبار والـ backtest."""
    def send_order(self, symbol, side, volume, price=None,
                   stop_loss=None, take_profit=None, **kw):
        return {'success': True, 'order_id': 0, 'price': price or 0.0}
    def close_position(self, symbol, price=None, volume=None, side=None, **kw):
        return {'success': True}
    def get_current_price(self, symbol):
        return 2000.0
    def get_open_positions(self):
        return {}



class PortfolioEngine:
    def __init__(self, initial_capital: float = None, order_manager=None):
        self.initial_capital = initial_capital if initial_capital is not None else settings.INITIAL_CAPITAL
        self.positions: Dict = {}
        # Dependency Injection: order_manager مُمرَّر من الخارج (لا import من execution)
        # إذا لم يُمرَّر → NullOrderManager يُحاكي الأوامر بدون MT5
        self.order_manager   = order_manager or _NullOrderManager()
        self.risk_manager    = risk_manager
        self._lock           = threading.Lock()
        self.closed_trades: List[Dict] = []

        # Callback → GoldTradingBot.on_trade_closed (يُسجَّل عند البدء)
        self._on_close_callback: Optional[Callable] = None
        self._current_regime: str = 'ranging'

    def set_on_close_callback(self, fn: Callable):
        """يُسجَّل من GoldTradingBot لربط دورة التعلم"""
        self._on_close_callback = fn

    def set_regime(self, regime: str):
        self._current_regime = regime

    @property
    def current_capital(self) -> float:
        return self.risk_manager.current_capital

    # ────────────────────────────────────────────
    #  فتح مركز
    # ────────────────────────────────────────────

    def open_position(self, symbol: str, side: str, entry_price: float,
                      stop_loss: float = None, take_profit: float = None,
                      size: float = None, atr: float = None) -> Dict:
        with self._lock:
            can = self.risk_manager.can_trade(current_positions=len(self.positions))
            if not can['can_trade']:
                return {'success': False, 'reason': 'risk_limit', 'details': can}

            if size is None or size <= 0:
                # fallback: fixed risk إذا لم يُمرَّر size
                sl = stop_loss or entry_price * 0.98
                size = PositionSizing.fixed_risk(
                    self.current_capital, entry_price, sl, settings.RISK_PER_TRADE
                )

            size = max(round(float(size), 2), 0.01)

            order = self.order_manager.send_order(
                symbol=symbol, side=side, volume=size,
                price=entry_price, stop_loss=stop_loss, take_profit=take_profit,
            )

            if order.get('success'):
                self.positions[symbol] = {
                    'side':        side,
                    'entry_price': entry_price,
                    'size':        size,
                    'stop_loss':   stop_loss,
                    'take_profit': take_profit,
                    'entry_time':  datetime.now().isoformat(),
                    'ticket':      order.get('order_id'),
                    'regime':      self._current_regime,
                }
                logger.info(
                    f"✅ Opened {side} {symbol} @ {entry_price:.2f} "
                    f"lots={size:.2f} regime={self._current_regime}"
                )
            else:
                logger.error(f"❌ open_position failed: {order.get('error')}")

            return order

    # ────────────────────────────────────────────
    #  إغلاق مركز
    # ────────────────────────────────────────────

    def close_position(self, symbol: str, exit_price: float = None) -> Dict:
        with self._lock:
            if symbol not in self.positions:
                return {'success': False, 'reason': 'no_position'}

            position   = self.positions[symbol]
            exit_price = exit_price or self.order_manager.get_current_price(symbol)

            order = self.order_manager.close_position(
                symbol=symbol, price=exit_price,
                volume=position['size'], side=position['side'],
            )

            if not order.get('success'):
                logger.error(f"close_position failed {symbol}: {order.get('error')}")
                return {'success': False, 'reason': order.get('error', 'order_failed')}

            # PnL
            pnl = self._calc_pnl(position, exit_price)

            # ── 1. تحديث RiskManager (رأس المال) ────────────
            self.risk_manager.record_trade_pnl(pnl)

            # ── 2. تحديث TradeHistory (Kelly) ────────────────
            regime = position.get('regime', self._current_regime)
            trade_history.add(pnl, self.current_capital, regime)
            new_kelly = PositionSizing.kelly_from_history(regime=regime)
            logger.info(
                f"📊 Trade closed: {symbol} PnL={pnl:+.2f} | "
                f"Kelly={new_kelly:.4f} | History_n={len(trade_history)}"
            )

            # ── 3. سجل الصفقة ────────────────────────────────
            trade_record = {
                **position,
                'symbol':     symbol,
                'exit_price': exit_price,
                'exit_time':  datetime.now().isoformat(),
                'pnl':        round(pnl, 4),
            }
            self.closed_trades.append(trade_record)

            # ── 4. DB ─────────────────────────────────────────
            try:
                from utils.database import db
                db.log_trade({
                    'timestamp':   trade_record['exit_time'],
                    'symbol':      symbol,
                    'side':        position['side'],
                    'entry_price': position['entry_price'],
                    'exit_price':  exit_price,
                    'stop_loss':   position.get('stop_loss'),
                    'take_profit': position.get('take_profit'),
                    'size':        position['size'],
                    'pnl':         round(pnl, 4),
                    'pnl_pct':     round(pnl / (self.current_capital + 1e-8) * 100, 4),
                    'regime':      regime,
                    'exit_reason': 'signal',
                })
            except Exception as e:
                logger.debug(f"DB log_trade: {e}")

            del self.positions[symbol]

            # ── 5. Callback → GoldTradingBot.on_trade_closed ─
            if self._on_close_callback:
                try:
                    self._on_close_callback(pnl, self.current_capital, regime)
                except Exception as e:
                    logger.debug(f"on_close_callback: {e}")

            return {'success': True, 'pnl': pnl}

    def _calc_pnl(self, position: Dict, exit_price: float) -> float:
        """Calculate PnL including commission cost for accurate Kelly training"""
        entry = float(position['entry_price'])
        size  = float(position['size'])
        if position['side'] == 'buy':
            raw_pnl = (exit_price - entry) * size * 100   # XAUUSD 1 lot = 100 oz
        else:
            raw_pnl = (entry - exit_price) * size * 100
        # Deduct round-trip commission ($7/lot) for accurate PnL
        commission = size * 7.0
        return raw_pnl - commission

    # ────────────────────────────────────────────
    #  SL/TP monitoring
    # ────────────────────────────────────────────

    def update_positions(self, prices: Dict[str, float]) -> List[Dict]:
        # تحديد المراكز التي وصلت SL/TP — بدون lock أثناء الإغلاق
        to_close = []
        with self._lock:
            for symbol, pos in list(self.positions.items()):
                price = prices.get(symbol)
                if price is None:
                    continue
                sl, tp, side = pos.get('stop_loss'), pos.get('take_profit'), pos['side']
                hit = (
                    (side == 'buy'  and sl and price <= sl) or
                    (side == 'buy'  and tp and price >= tp) or
                    (side == 'sell' and sl and price >= sl) or
                    (side == 'sell' and tp and price <= tp)
                )
                if hit:
                    to_close.append((symbol, price))

        # الإغلاق خارج الـ lock — close_position تحجز lock بشكل مستقل
        closed = []
        for symbol, price in to_close:
            result = self.close_position(symbol, price)
            closed.append(result)
        return closed

    def get_portfolio_status(self) -> Dict:
        return {
            'capital':        self.current_capital,
            'positions':      len(self.positions),
            'open_positions': self.positions,
            'closed_trades':  len(self.closed_trades),
            'risk_metrics':   self.risk_manager.get_risk_metrics(),
        }

    def calculate_pnl(self, position: Dict, exit_price: float) -> float:
        return self._calc_pnl(position, exit_price)


portfolio_engine = PortfolioEngine()
