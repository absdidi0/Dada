"""
AutoMT5Connection — مُصلَح
✅ import MetaTrader5 محمي بـ try/except — لا يكسر الاستيراد
✅ يُوجَّه الآن لـ mt5_connector الموحّد
"""

import pandas as pd
import numpy as np
import time
import os
from typing import Dict, List, Optional
from datetime import datetime
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

# استيراد MT5 محمي
try:
    import MetaTrader5 as _mt5_lib
    MT5_AVAILABLE = True
except ImportError:
    _mt5_lib     = None
    MT5_AVAILABLE = False
    logger.warning("MetaTrader5 package not installed — auto_mt5 running in demo mode")


class AutoMT5Connection:
    """
    Wrapper حول mt5_connector الموحّد.
    يُحافظ على التوافق مع الكود القديم الذي يستورد من execution.auto_mt5
    """

    def __init__(self):
        from execution.mt5_connector import mt5_connector as _conn
        self._conn = _conn
        self.data_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), 'data', 'ticks'
        )
        os.makedirs(self.data_dir, exist_ok=True)

    @property
    def connected(self) -> bool:
        return self._conn.connected

    @property
    def account_info(self) -> Dict:
        return self._conn.account_info

    def connect(self) -> bool:
        return self._conn.connect()

    def disconnect(self):
        self._conn.disconnect()

    def get_symbol_info(self, symbol: str) -> Optional[Dict]:
        return self._conn.get_symbol_info(symbol)

    def get_current_prices(self, symbols: List[str]) -> Dict:
        return self._conn.get_current_prices(symbols)

    def get_open_positions(self) -> List[Dict]:
        return self._conn.get_open_positions()

    def get_bars(self, symbol: str, timeframe: str,
                 n_bars: int = 1000) -> pd.DataFrame:
        return self._conn.get_bars(symbol, timeframe, n_bars)

    def send_market_order(self, symbol: str, side: str, volume: float,
                          sl: float = None, tp: float = None,
                          deviation: int = 20, comment: str = '') -> Dict:
        return self._conn.send_order(symbol, side, volume, sl, tp)

    def close_position(self, ticket: int, volume: float = None) -> Dict:
        return self._conn.close_position(ticket)

    def collect_ticks_background(self, symbol: str = 'XAUUSD',
                                  interval_seconds: int = 5):
        """جمع Tick data في الخلفية"""
        if not MT5_AVAILABLE:
            return
        import threading
        t = threading.Thread(
            target=self._tick_collector,
            args=(symbol, interval_seconds),
            daemon=True
        )
        t.start()
        logger.info(f"Tick collector started for {symbol}")

    def _tick_collector(self, symbol: str, interval: int):
        tick_file = os.path.join(self.data_dir, f"{symbol}_ticks.csv")
        while self.connected and _mt5_lib:
            try:
                ticks = _mt5_lib.copy_ticks_from(
                    symbol, datetime.now(), 100, _mt5_lib.COPY_TICKS_ALL
                )
                if ticks is not None and len(ticks) > 0:
                    df = pd.DataFrame(ticks)
                    df['time'] = pd.to_datetime(df['time'], unit='s')
                    mode = 'a' if os.path.exists(tick_file) else 'w'
                    df[['time', 'bid', 'ask', 'volume']].to_csv(
                        tick_file, mode=mode,
                        header=(mode == 'w'), index=False
                    )
            except Exception as e:
                logger.debug(f"Tick collector error: {e}")
            time.sleep(interval)


mt5_connector = AutoMT5Connection()


def auto_connect_and_trade() -> bool:
    from execution.mt5_connector import mt5_connector as real_conn
    logger.info("=" * 60)
    logger.info("Starting Gold AI Trading System - Auto Mode")
    logger.info("=" * 60)

    for attempt in range(3):
        if real_conn.connect():
            acc = real_conn.account_info
            logger.info(f"✓ Connected: Account {acc.get('login')} "
                        f"Balance=${acc.get('balance', 0):.2f}")
            return True
        logger.warning(f"Connect attempt {attempt+1} failed, retry in 10s")
        time.sleep(10)

    logger.error("Could not connect to MT5 after 3 attempts")
    return False


if __name__ == '__main__':
    auto_connect_and_trade()
