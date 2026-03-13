"""
utils/trade_math.py — دوال رياضية مشتركة للتداول
==================================================
مستقلة تماماً — لا تستورد من execution أو portfolio.
تُستخدم من:
  - portfolio/risk_controller.py
  - execution/spread_filter.py  (يُهاجر هنا)
  - backtesting/realistic_engine.py

XAUUSD conventions:
  1 pip  = $0.10 price move
  1 lot  = 100 oz
  pip_value = $10 per lot per pip
"""

from typing import Tuple
from utils.logger import get_logger

logger = get_logger(__name__)


def pip_to_price(pips: float) -> float:
    """تحويل pip → price units (XAUUSD: 1pip = 0.1)"""
    return pips * 0.1


def price_to_pip(price_move: float) -> float:
    """تحويل price units → pip"""
    return price_move / 0.1


def spread_cost_pct(spread_pips: float, price: float) -> float:
    """تكلفة الـ spread كنسبة من السعر"""
    return (spread_pips * 0.1) / (price + 1e-8)


def estimate_spread(hour_utc: int, atr: float, price: float,
                    spread_min: float = 8.0,
                    spread_max: float = 20.0) -> float:
    """
    يُقدّر spread الحالي بناءً على الوقت والتقلب.
    مستقل عن config لتجنب circular imports.
    """
    import numpy as np
    if   12 <= hour_utc < 17:  session_factor = 0.0
    elif  7 <= hour_utc < 10:  session_factor = 0.25
    elif 10 <= hour_utc < 12:  session_factor = 0.40
    elif 17 <= hour_utc < 20:  session_factor = 0.55
    else:                       session_factor = 1.0

    atr_pct    = (atr / price) if price > 0 else 0.003
    vol_factor = float(np.clip((atr_pct - 0.002) / 0.004, 0.0, 1.0))
    combined   = 0.65 * session_factor + 0.35 * vol_factor
    return round(spread_min + (spread_max - spread_min) * combined, 1)


def calc_sl_tp(side: str, price: float, atr: float,
               spread_pips: float,
               sl_atr_mult: float = 2.5,
               tp_atr_mult: float = 4.0,
               sl_spread_mult: float = 2.5,
               tp_spread_mult: float = 4.0) -> Tuple[float, float, float, float]:
    """
    يحسب SL و TP مع مراعاة تكلفة الـ spread.
    يضمن Net RR ≥ 1.5 بعد التكاليف.

    Returns: (sl, tp, sl_pips, tp_pips)
    """
    spread_price = pip_to_price(spread_pips)

    sl_dist = max(atr * sl_atr_mult, spread_price * sl_spread_mult)
    tp_dist = max(atr * tp_atr_mult, spread_price * tp_spread_mult)

    # تأكد RR صافٍ ≥ 1.5
    net_tp = tp_dist - spread_price
    net_sl = sl_dist + spread_price
    if net_sl > 0 and net_tp / net_sl < 1.5:
        tp_dist = 1.5 * net_sl + spread_price

    if side == 'buy':
        sl = round(price - sl_dist, 2)
        tp = round(price + tp_dist, 2)
    else:
        sl = round(price + sl_dist, 2)
        tp = round(price - tp_dist, 2)

    return sl, tp, round(price_to_pip(sl_dist), 1), round(price_to_pip(tp_dist), 1)


def is_valid_session(hour_utc: int,
                     sessions: list = None) -> Tuple[bool, str]:
    """
    True إذا كنا في جلسة تداول مناسبة.
    sessions: list of (start_hour, end_hour) UTC
    """
    if sessions is None:
        sessions = [(7, 10), (12, 17)]   # London + London/NY

    for start, end in sessions:
        if start <= hour_utc < end:
            return True, "london_open" if hour_utc < 10 else "london_ny_overlap"

    if 10 <= hour_utc < 12:
        return False, f"between_sessions(h={hour_utc})"
    if 17 <= hour_utc < 21:
        return False, f"ny_close_drift(h={hour_utc})"
    return False, f"asian_session(h={hour_utc})"
