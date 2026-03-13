"""
exchange/mt5_broker.py — MT5 implementation of BrokerBase
==========================================================
يُغلّف mt5_connector القديم تحت الـ interface الموحّدة.
"""

import pandas as pd
from typing import Dict, List, Optional
from exchange.base import BrokerBase, OrderResult, PositionInfo
from execution.mt5_connector import mt5_connector
from utils.logger import get_logger

logger = get_logger(__name__)


class MT5Broker(BrokerBase):
    """MetaTrader 5 implementation"""

    def __init__(self):
        self._conn = mt5_connector

    @property
    def name(self) -> str:
        return 'mt5'

    # ── Connection ───────────────────────────────
    def connect(self) -> bool:
        return self._conn.connect()

    def disconnect(self) -> None:
        self._conn.disconnect()

    def is_connected(self) -> bool:
        return getattr(self._conn, 'connected', False)

    # ── Market Data ──────────────────────────────
    def get_price(self, symbol: str) -> float:
        return float(self._conn.get_current_price(symbol) or 0.0)

    def get_bars(self, symbol: str, timeframe: str, n_bars: int) -> pd.DataFrame:
        return self._conn.get_bars(symbol, timeframe, n_bars)

    def get_account_info(self) -> Dict:
        return self._conn.get_account_info()

    # ── Trading ──────────────────────────────────
    def send_order(self, symbol: str, side: str, volume: float,
                   stop_loss: float = None,
                   take_profit: float = None) -> OrderResult:
        raw = self._conn.send_order(
            symbol=symbol, side=side, volume=volume,
            stop_loss=stop_loss, take_profit=take_profit,
        )
        return OrderResult(
            success     = raw.get('success', False),
            ticket      = raw.get('ticket', 0),
            symbol      = symbol,
            side        = side,
            volume      = volume,
            price       = raw.get('price', 0.0),
            stop_loss   = stop_loss,
            take_profit = take_profit,
            error       = raw.get('error', ''),
            raw         = raw,
        )

    def close_position(self, ticket: int) -> OrderResult:
        raw = self._conn.close_position(ticket)
        return OrderResult(
            success = raw.get('success', False),
            ticket  = ticket,
            error   = raw.get('error', ''),
            raw     = raw,
        )

    def get_open_positions(self, symbol: str = None) -> List[PositionInfo]:
        raw_list = self._conn.get_open_positions()
        result   = []
        for p in raw_list:
            if symbol and p.get('symbol') != symbol:
                continue
            result.append(PositionInfo(
                ticket        = p.get('ticket', 0),
                symbol        = p.get('symbol', ''),
                side          = p.get('type', 'buy'),
                volume        = p.get('volume', 0.0),
                entry_price   = p.get('price_open', 0.0),
                current_price = p.get('price_current', 0.0),
                stop_loss     = p.get('sl'),
                take_profit   = p.get('tp'),
                unrealized_pnl= p.get('profit', 0.0),
                raw           = p,
            ))
        return result


class PaperBroker(BrokerBase):
    """
    Paper trading broker — للاختبار بدون اتصال حقيقي.
    يُحاكي الأوامر في الذاكرة.
    """

    def __init__(self, initial_balance: float = 10000.0):
        self._balance   = initial_balance
        self._equity    = initial_balance
        self._positions: Dict[int, Dict] = {}
        self._ticket    = 1000
        self._connected = True
        logger.info(f"PaperBroker initialized: balance=${initial_balance:,.0f}")

    @property
    def name(self) -> str:
        return 'paper'

    def connect(self) -> bool:
        self._connected = True
        return True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def get_price(self, symbol: str) -> float:
        return 2000.0   # placeholder

    def get_bars(self, symbol: str, timeframe: str, n_bars: int) -> pd.DataFrame:
        return pd.DataFrame()

    def get_account_info(self) -> Dict:
        return {'balance': self._balance, 'equity': self._equity,
                'margin': 0.0, 'free_margin': self._equity}

    def send_order(self, symbol: str, side: str, volume: float,
                   stop_loss: float = None,
                   take_profit: float = None) -> OrderResult:
        self._ticket += 1
        self._positions[self._ticket] = {
            'symbol': symbol, 'side': side, 'volume': volume,
            'entry_price': self.get_price(symbol),
            'stop_loss': stop_loss, 'take_profit': take_profit,
        }
        return OrderResult(success=True, ticket=self._ticket,
                           symbol=symbol, side=side, volume=volume,
                           price=self.get_price(symbol))

    def close_position(self, ticket: int) -> OrderResult:
        if ticket in self._positions:
            del self._positions[ticket]
            return OrderResult(success=True, ticket=ticket)
        return OrderResult(success=False, ticket=ticket, error='not_found')

    def get_open_positions(self, symbol: str = None) -> List[PositionInfo]:
        result = []
        for ticket, p in self._positions.items():
            if symbol and p['symbol'] != symbol:
                continue
            result.append(PositionInfo(
                ticket=ticket, symbol=p['symbol'], side=p['side'],
                volume=p['volume'], entry_price=p['entry_price'],
                current_price=p['entry_price'], stop_loss=p.get('stop_loss'),
                take_profit=p.get('take_profit'), unrealized_pnl=0.0,
            ))
        return result


class BrokerFactory:
    """ينشئ الـ broker الصح بناءً على الـ config"""

    @staticmethod
    def create(broker_type: str = None) -> BrokerBase:
        from config.settings import settings
        t = (broker_type or 'mt5' if settings.MT5_ENABLED else 'paper').lower()
        if t == 'mt5':
            return MT5Broker()
        elif t == 'paper':
            return PaperBroker()
        else:
            raise ValueError(f"Unknown broker type: {t}")

    @staticmethod
    def get_default() -> BrokerBase:
        from config.settings import settings
        return MT5Broker() if settings.MT5_ENABLED else PaperBroker()
