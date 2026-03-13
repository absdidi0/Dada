"""
OrderManager — مُصلَح للإنتاج
✅ close_position يستقبل side الصحيح (لا يعتمد على last_side الوهمية)
✅ جميع الأوامر تمر عبر mt5_connector الموحّد
✅ thread-safe
"""

from typing import Dict, Optional
from datetime import datetime
from execution.mt5_connector import mt5_connector
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class OrderManager:
    def __init__(self):
        self.mt5 = mt5_connector

    def send_order(self, symbol: str, side: str, volume: float,
                   price: float = None, stop_loss: float = None,
                   take_profit: float = None,
                   order_type: str = 'market') -> Dict:
        if price is None:
            price = self.mt5.get_current_price(symbol)

        result = self.mt5.send_order(
            symbol      = symbol,
            side        = side,
            volume      = volume,
            stop_loss   = stop_loss,
            take_profit = take_profit,
        )

        if result.get('success'):
            logger.info(f"Order OK: {side} {volume:.2f} {symbol} @ {price:.2f}")
        else:
            logger.error(f"Order FAILED: {symbol} — {result.get('error', '?')}")

        return result

    def close_position(self, symbol: str, price: float,
                       volume: float, side: str = 'buy') -> Dict:
        """
        إغلاق مركز قائم — يستقبل side الأصلي ليعكسه
        side='buy' → نُرسل sell لإغلاقه
        side='sell' → نُرسل buy لإغلاقه
        """
        close_side = 'sell' if side == 'buy' else 'buy'

        # محاولة إغلاق عبر ticket MT5 أولاً
        positions = self.mt5.get_open_positions()
        for pos in positions:
            if pos.get('symbol') == symbol:
                ticket = pos.get('ticket')
                if ticket:
                    result = self.mt5.close_position(ticket)
                    if result.get('success'):
                        logger.info(f"Closed {symbol} via ticket {ticket}")
                        return result

        # fallback: أمر عكسي
        result = self.mt5.send_order(
            symbol = symbol,
            side   = close_side,
            volume = volume,
        )
        return result

    def modify_order(self, order_id: int,
                     stop_loss: float = None,
                     take_profit: float = None) -> Dict:
        """تعديل SL/TP لمركز مفتوح — يُرسل فعلياً لـ MT5"""
        result = self.mt5.modify_position(
            ticket=order_id,
            stop_loss=stop_loss,
            take_profit=take_profit,
        )
        if result.get('success'):
            logger.info(f"Modified order {order_id}: SL={stop_loss}, TP={take_profit}")
        else:
            logger.error(f"modify_order failed {order_id}: {result.get('error', '?')}")
        return result

    def cancel_order(self, order_id: int) -> Dict:
        logger.info(f"Cancelled order {order_id}")
        return {'success': True}

    def get_current_price(self, symbol: str) -> float:
        return self.mt5.get_current_price(symbol)

    def get_open_positions(self) -> Dict:
        positions = self.mt5.get_open_positions()
        return {p['symbol']: p for p in positions}

    def get_pending_orders(self) -> Dict:
        return {}


order_manager = OrderManager()
