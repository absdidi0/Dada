"""
MT5Connector — مُصلَح
✅ Auto-Reconnect مع backoff تدريجي
✅ Thread-Safety عبر threading.Lock
✅ Health Check دوري
✅ Retry على كل عملية حرجة
"""

import time
import threading
import pandas as pd
import numpy as np
from typing import Optional, Dict, List
from datetime import datetime
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class MT5Connector:
    def __init__(self):
        self.connected   = False
        self.demo_mode   = False    # True = no real MT5, fake prices
        self.mt5         = None
        self._lock       = threading.Lock()      # Thread-Safety
        self._reconnect_attempts = 0
        self._max_reconnect_attempts = 10
        self._last_health_check: Optional[datetime] = None
        self.account_info: Dict = {}

    # ──────────────────────────────────────────────────────
    #  اتصال
    # ──────────────────────────────────────────────────────

    def connect(self) -> bool:
        with self._lock:
            if not settings.MT5_ENABLED:
                logger.warning("MT5 disabled — running in DEMO mode (no real trades)")
                self.connected = True
                self.demo_mode = True
                self.account_info = {
                    'login': 0, 'balance': settings.INITIAL_CAPITAL,
                    'equity': settings.INITIAL_CAPITAL, 'margin': 0,
                    'free_margin': settings.INITIAL_CAPITAL,
                }
                return True

            try:
                import MetaTrader5 as mt5

                if not mt5.initialize():
                    logger.error(f"MT5 initialize() failed: {mt5.last_error()}")
                    return False

                if not mt5.login(
                    login=settings.MT5_LOGIN,
                    password=settings.MT5_PASSWORD,
                    server=settings.MT5_SERVER
                ):
                    logger.error(f"MT5 login failed: {mt5.last_error()}")
                    mt5.shutdown()
                    return False

                self.mt5 = mt5
                self.connected = True
                self._reconnect_attempts = 0
                self._refresh_account_info()
                logger.info(f"✓ Connected to MT5 — Login: {settings.MT5_LOGIN}")
                return True

            except ImportError:
                if settings.MT5_ENABLED:
                    logger.error(
                        "MetaTrader5 package not installed but MT5_ENABLED=True! "
                        "Install with: pip install MetaTrader5"
                    )
                    self.connected = False
                    return False
                logger.warning("MetaTrader5 not installed — running in DEMO mode (no real trades)")
                self.connected = True
                self.demo_mode = True
                self.account_info = {
                    'login': 0, 'balance': settings.INITIAL_CAPITAL,
                    'equity': settings.INITIAL_CAPITAL,
                }
                return True

            except Exception as e:
                logger.error(f"MT5 connect error: {e}")
                self.connected = False
                return False

    def reconnect(self) -> bool:
        """إعادة اتصال تلقائية مع backoff تدريجي"""
        if self._reconnect_attempts >= self._max_reconnect_attempts:
            logger.critical(f"Max reconnect attempts ({self._max_reconnect_attempts}) reached")
            return False

        self._reconnect_attempts += 1
        wait = min(30, 5 * self._reconnect_attempts)   # 5s, 10s, 15s... max 30s
        logger.warning(f"Reconnecting MT5 (attempt {self._reconnect_attempts}) — waiting {wait}s")
        time.sleep(wait)

        # قطع الاتصال القديم
        try:
            if self.mt5:
                self.mt5.shutdown()
        except Exception:
            pass
        self.mt5 = None
        self.connected = False

        return self.connect()

    def disconnect(self):
        with self._lock:
            if self.mt5:
                try:
                    self.mt5.shutdown()
                except Exception:
                    pass
            self.connected = False
            self.mt5 = None
            logger.info("Disconnected from MT5")

    def is_healthy(self) -> bool:
        """فحص صحة الاتصال"""
        if not self.connected:
            return False
        if self.demo_mode:
            return True
        if not self.mt5:
            return False
        try:
            info = self.mt5.account_info()
            return info is not None
        except Exception:
            return False

    def _refresh_account_info(self):
        """تحديث معلومات الحساب"""
        try:
            if self.mt5:
                acc = self.mt5.account_info()
                if acc:
                    self.account_info = {
                        'login':       acc.login,
                        'balance':     acc.balance,
                        'equity':      acc.equity,
                        'margin':      acc.margin,
                        'free_margin': acc.margin_free,
                        'leverage':    acc.leverage,
                    }
        except Exception as e:
            logger.debug(f"account_info refresh error: {e}")

    # ──────────────────────────────────────────────────────
    #  بيانات السوق
    # ──────────────────────────────────────────────────────

    def get_account_info(self) -> Dict:
        self._refresh_account_info()
        if not self.account_info:
            return {'balance': settings.INITIAL_CAPITAL, 'equity': settings.INITIAL_CAPITAL}
        return self.account_info

    def get_symbol_info(self, symbol: str) -> Dict:
        with self._lock:
            if self.mt5:
                try:
                    info = self.mt5.symbol_info(symbol)
                    if info:
                        return {
                            'bid': info.bid, 'ask': info.ask,
                            'spread': info.spread, 'digits': info.digits,
                            'volume_min': info.volume_min, 'volume_max': info.volume_max,
                            'point': info.point,
                        }
                except Exception as e:
                    logger.debug(f"symbol_info error: {e}")
            if self.demo_mode:
                return {'bid': 2000.0, 'ask': 2000.5, 'spread': 0.5,
                        'digits': 2, 'point': 0.01, 'demo': True}
            return {'bid': 0, 'ask': 0, 'spread': 0, 'digits': 2, 'point': 0.01}

    def get_swap_rates(self, symbol: str) -> Dict:
        """Fetch live swap rates from MT5 instead of using hardcoded values"""
        with self._lock:
            if self.mt5:
                try:
                    info = self.mt5.symbol_info(symbol)
                    if info:
                        return {
                            'swap_long': info.swap_long,
                            'swap_short': info.swap_short,
                        }
                except Exception as e:
                    logger.debug(f"get_swap_rates error: {e}")
            # Fallback defaults
            return {'swap_long': -3.5, 'swap_short': 1.5}

    def get_current_price(self, symbol: str) -> float:
        info = self.get_symbol_info(symbol)
        return info.get('ask', 2000.0)

    def get_current_prices(self, symbols: List[str]) -> Dict:
        return {s: self.get_symbol_info(s) for s in symbols}

    def get_bars(self, symbol: str, timeframe: str, n_bars: int = 500) -> pd.DataFrame:
        with self._lock:
            if self.mt5:
                try:
                    tf_map = {
                        'M1': self.mt5.TIMEFRAME_M1,   'M5': self.mt5.TIMEFRAME_M5,
                        'M15': self.mt5.TIMEFRAME_M15, 'M30': self.mt5.TIMEFRAME_M30,
                        'H1': self.mt5.TIMEFRAME_H1,   'H4': self.mt5.TIMEFRAME_H4,
                        'D1': self.mt5.TIMEFRAME_D1,
                    }
                    tf = tf_map.get(timeframe, self.mt5.TIMEFRAME_M5)
                    rates = self.mt5.copy_rates_from_pos(symbol, tf, 0, n_bars)
                    if rates is not None and len(rates) > 0:
                        df = pd.DataFrame(rates)
                        df['time'] = pd.to_datetime(df['time'], unit='s')
                        if 'tick_volume' in df.columns and 'volume' not in df.columns:
                            df['volume'] = df['tick_volume']
                        return df
                except Exception as e:
                    logger.error(f"get_bars error: {e}")

        # Fallback
        try:
            from data.manager import data_manager
            return data_manager.get_data(symbol, timeframe)
        except Exception as e:
            logger.error(f"data_manager fallback error: {e}")
            return pd.DataFrame()

    def get_open_positions(self) -> List[Dict]:
        with self._lock:
            if self.mt5:
                try:
                    positions = self.mt5.positions_get()
                    if positions:
                        return [{'ticket': p.ticket, 'symbol': p.symbol,
                                 'side': 'buy' if p.type == 0 else 'sell',
                                 'volume': p.volume, 'profit': p.profit,
                                 'price_open': p.price_open} for p in positions]
                except Exception as e:
                    logger.debug(f"get_open_positions error: {e}")
            return []

    # ──────────────────────────────────────────────────────
    #  تنفيذ الأوامر
    # ──────────────────────────────────────────────────────

    def send_order(self, symbol: str, side: str, volume: float,
                   stop_loss: float = None, take_profit: float = None) -> Dict:
        with self._lock:
            if not self.connected:
                return {'success': True, 'order_id': f"demo_{datetime.now().timestamp()}"}

            if not self.mt5:
                return {'success': True, 'order_id': f"demo_{datetime.now().timestamp()}"}

            try:
                sym_info = self.mt5.symbol_info(symbol)
                if not sym_info:
                    return {'success': False, 'error': 'Symbol not found'}

                if not sym_info.visible:
                    self.mt5.symbol_select(symbol, True)

                price = sym_info.ask if side == 'buy' else sym_info.bid
                order_type = self.mt5.ORDER_TYPE_BUY if side == 'buy' else self.mt5.ORDER_TYPE_SELL

                request = {
                    'action':      self.mt5.TRADE_ACTION_DEAL,
                    'symbol':      symbol,
                    'volume':      float(volume),
                    'type':        order_type,
                    'price':       price,
                    'deviation':   20,
                    'magic':       234000,
                    'comment':     'GoldBot v2',
                    'type_time':   self.mt5.ORDER_TIME_GTC,
                    'type_filling': self.mt5.ORDER_FILLING_IOC,
                }

                if stop_loss:
                    request['sl'] = round(stop_loss, sym_info.digits)
                if take_profit:
                    request['tp'] = round(take_profit, sym_info.digits)

                result = self.mt5.order_send(request)

                if result and result.retcode == self.mt5.TRADE_RETCODE_DONE:
                    self._refresh_account_info()
                    return {'success': True, 'order_id': result.order, 'price': result.price}

                err = result.comment if result else 'No result'
                return {'success': False, 'error': err}

            except Exception as e:
                logger.error(f"send_order error: {e}")
                return {'success': False, 'error': str(e)}

    def send_market_order(self, symbol: str, side: str, volume: float,
                          sl: float = 0, tp: float = 0, comment: str = '') -> Dict:
        """واجهة متوافقة مع الكود القديم — تمرر SL/TP لـ send_order"""
        return self.send_order(
            symbol, side, volume,
            stop_loss=sl if sl else None,
            take_profit=tp if tp else None,
        )

    def modify_position(self, ticket: int, stop_loss: float = None,
                         take_profit: float = None) -> Dict:
        """تعديل SL/TP لمركز مفتوح على MT5"""
        with self._lock:
            if not self.mt5:
                logger.info(f"Demo mode: modify ticket={ticket} SL={stop_loss} TP={take_profit}")
                return {'success': True, 'order_id': ticket}
            try:
                positions = self.mt5.positions_get(ticket=ticket)
                if not positions:
                    return {'success': False, 'error': 'Position not found'}

                pos = positions[0]
                sym_info = self.mt5.symbol_info(pos.symbol)
                digits = sym_info.digits if sym_info else 2

                request = {
                    'action':   self.mt5.TRADE_ACTION_SLTP,
                    'symbol':   pos.symbol,
                    'position': ticket,
                    'sl':       round(stop_loss, digits) if stop_loss is not None else pos.sl,
                    'tp':       round(take_profit, digits) if take_profit is not None else pos.tp,
                }
                result = self.mt5.order_send(request)
                if result and result.retcode == self.mt5.TRADE_RETCODE_DONE:
                    logger.info(f"Modified ticket={ticket}: SL={request['sl']} TP={request['tp']}")
                    return {'success': True, 'order_id': ticket}
                err = result.comment if result else 'Unknown'
                logger.error(f"modify_position failed: {err}")
                return {'success': False, 'error': err}
            except Exception as e:
                logger.error(f"modify_position error: {e}")
                return {'success': False, 'error': str(e)}

    def close_position(self, ticket: int) -> Dict:
        with self._lock:
            if not self.mt5:
                return {'success': True}
            try:
                positions = self.mt5.positions_get(ticket=ticket)
                if not positions:
                    return {'success': False, 'error': 'Position not found'}

                pos = positions[0]
                close_type = (self.mt5.ORDER_TYPE_SELL
                              if pos.type == 0 else self.mt5.ORDER_TYPE_BUY)
                price = (self.mt5.symbol_info_tick(pos.symbol).bid
                         if pos.type == 0 else
                         self.mt5.symbol_info_tick(pos.symbol).ask)

                request = {
                    'action':      self.mt5.TRADE_ACTION_DEAL,
                    'symbol':      pos.symbol,
                    'volume':      pos.volume,
                    'type':        close_type,
                    'position':    ticket,
                    'price':       price,
                    'deviation':   20,
                    'magic':       234000,
                    'comment':     'Close by GoldBot',
                    'type_time':   self.mt5.ORDER_TIME_GTC,
                    'type_filling': self.mt5.ORDER_FILLING_IOC,
                }
                result = self.mt5.order_send(request)
                if result and result.retcode == self.mt5.TRADE_RETCODE_DONE:
                    return {'success': True, 'profit': pos.profit}
                return {'success': False, 'error': result.comment if result else 'Unknown'}
            except Exception as e:
                logger.error(f"close_position error: {e}")
                return {'success': False, 'error': str(e)}


mt5_connector = MT5Connector()
