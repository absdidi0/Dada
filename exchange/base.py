"""
exchange/base.py — Abstract Broker Interface
============================================
فصل كامل بين منطق التداول والـ broker المحدد.
أي broker جديد (Alpaca, IBKR, Binance) يحتاج فقط
يُنفّذ هذه الـ interface بدون تغيير أي سطر في البوت.

الطبقات:
    BrokerBase      — ABC يجب تنفيذه لكل broker
    OrderResult     — dataclass موحّد لنتيجة الأوامر
    BrokerFactory   — يُنشئ الـ broker الصح بناءً على الـ config
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import pandas as pd


@dataclass
class OrderResult:
    """نتيجة موحّدة لأي أمر بغض النظر عن الـ broker"""
    success:    bool
    ticket:     int             = 0
    symbol:     str             = ''
    side:       str             = ''       # 'buy' | 'sell'
    volume:     float           = 0.0
    price:      float           = 0.0
    stop_loss:  Optional[float] = None
    take_profit:Optional[float] = None
    error:      str             = ''
    raw:        Dict            = field(default_factory=dict)


@dataclass
class PositionInfo:
    """معلومات مركز مفتوح"""
    ticket:     int
    symbol:     str
    side:       str
    volume:     float
    entry_price:float
    current_price: float
    stop_loss:  Optional[float]
    take_profit:Optional[float]
    unrealized_pnl: float
    raw:        Dict = field(default_factory=dict)


class BrokerBase(ABC):
    """
    Abstract interface يجب تنفيذه لكل broker.
    البوت يتحدث فقط مع هذه الـ interface.
    """

    # ── Connection ───────────────────────────────
    @abstractmethod
    def connect(self) -> bool:
        """اتصل بالـ broker — يُعيد True إذا نجح"""

    @abstractmethod
    def disconnect(self) -> None:
        """قطع الاتصال"""

    @abstractmethod
    def is_connected(self) -> bool:
        """هل الاتصال قائم؟"""

    # ── Market Data ──────────────────────────────
    @abstractmethod
    def get_price(self, symbol: str) -> float:
        """أحدث سعر للرمز"""

    @abstractmethod
    def get_bars(self, symbol: str, timeframe: str, n_bars: int) -> pd.DataFrame:
        """
        OHLCV bars — يُعيد DataFrame بأعمدة:
        open, high, low, close, volume (index: datetime)
        """

    @abstractmethod
    def get_account_info(self) -> Dict:
        """balance, equity, margin, free_margin"""

    # ── Trading ──────────────────────────────────
    @abstractmethod
    def send_order(self, symbol: str, side: str, volume: float,
                   stop_loss: float = None,
                   take_profit: float = None) -> OrderResult:
        """أرسل أمر سوق"""

    @abstractmethod
    def close_position(self, ticket: int) -> OrderResult:
        """أغلق مركز بالـ ticket"""

    @abstractmethod
    def get_open_positions(self, symbol: str = None) -> List[PositionInfo]:
        """قائمة المراكز المفتوحة"""

    # ── Info ─────────────────────────────────────
    @property
    @abstractmethod
    def name(self) -> str:
        """اسم الـ broker: 'mt5' | 'alpaca' | 'paper'"""

    @property
    def supports_fractional_lots(self) -> bool:
        return True

    @property
    def min_lot(self) -> float:
        return 0.01

    @property
    def max_lot(self) -> float:
        return 100.0
