"""
execution/spread_filter.py — Execution Edge Filter
====================================================
الفلاتر المتعلقة بالتنفيذ (session + ATR/spread ratio + candle body).
الدوال الرياضية (spread calc, SL/TP) انتقلت لـ utils/trade_math
لتجنب circular imports.

هذا الملف يبقى هنا للـ backward compatibility ولأنه
يحتوي check_execution_edge الذي يخص execution layer.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Tuple, Dict, Optional
from utils.trade_math import (
    estimate_spread      as estimate_current_spread,
    calc_sl_tp           as _calc_sl_tp,
    is_valid_session     as _is_valid_session,
    pip_to_price, price_to_pip,
)
from utils.logger import get_logger

logger = get_logger(__name__)


def estimate_current_spread(hour_utc: int, atr: float, price: float) -> float:
    """Wrapper — delegates to utils.trade_math"""
    from config.settings import settings
    return estimate_spread(hour_utc, atr, price,
                           settings.SPREAD_PIPS_MIN, settings.SPREAD_PIPS_MAX)


# Fix: re-import estimate_spread after it was overridden by the wrapper above
from utils.trade_math import estimate_spread


def is_valid_session(dt: Optional[datetime] = None) -> Tuple[bool, str]:
    from config.settings import settings
    if not settings.SESSION_FILTER_ENABLED:
        return True, "session_filter_disabled"
    now = dt or datetime.now(timezone.utc)
    return _is_valid_session(now.hour, settings.TRADING_SESSIONS)


def check_execution_edge(
    df:         pd.DataFrame,
    confidence: float,
    price:      float,
    dt:         Optional[datetime] = None,
) -> Dict:
    """
    يفحص إذا كان السوق يعطي edge كافياً لتجاوز تكلفة الـ spread.
    """
    from config.settings import settings
    result = {
        'allow':       False, 'reason': '',
        'spread_est':  settings.SPREAD_PIPS_AVG,
        'atr_pip':     0.0,   'atr_ratio':   0.0,
        'session':     '',    'min_conf_req': settings.MIN_CONF_LOW_SPREAD,
    }
    now = dt or datetime.now(timezone.utc)

    # 1. Session filter
    session_ok, session_label = is_valid_session(now)
    result['session'] = session_label
    if not session_ok:
        result['reason'] = f"bad_session:{session_label}"
        return result

    # 2. ATR
    try:
        atr_price = float(df['atr_14'].iloc[-1])
    except Exception:
        atr_price = price * 0.003
    atr_pip = atr_price / 0.1
    result['atr_pip'] = round(atr_pip, 1)

    # 3. Spread estimate
    spread_est = estimate_current_spread(now.hour, atr_price, price)
    result['spread_est'] = spread_est

    # 4. ATR/Spread ratio
    ratio = atr_pip / (spread_est + 1e-8)
    result['atr_ratio'] = round(ratio, 2)
    if ratio < settings.ATR_SPREAD_RATIO:
        result['reason'] = (
            f"low_atr_ratio:{ratio:.1f}<{settings.ATR_SPREAD_RATIO} "
            f"(ATR={atr_pip:.0f}pip/Spread={spread_est:.0f}pip)"
        )
        return result

    # 5. Confidence gate
    min_conf = (settings.MIN_CONF_HIGH_SPREAD
                if spread_est > 15.0
                else settings.MIN_CONF_LOW_SPREAD)
    result['min_conf_req'] = min_conf
    if confidence < min_conf:
        result['reason'] = (
            f"low_confidence:{confidence:.2f}<{min_conf:.2f}"
        )
        return result

    # 6. Candle body filter
    try:
        candle_body = abs(float(df['close'].iloc[-1]) - float(df['open'].iloc[-1]))
        if candle_body < atr_price * 0.25:
            result['reason'] = f"weak_candle_body"
            return result
    except Exception:
        pass

    result['allow']  = True
    result['reason'] = f"edge_ok(ATR/Spread={ratio:.1f}x,conf={confidence:.2f})"
    return result


def calculate_sl_tp_with_spread(
    side: str, price: float, atr: float, spread_est: float
) -> Tuple[float, float, float, float]:
    """Delegates to utils.trade_math.calc_sl_tp"""
    from config.settings import settings
    return _calc_sl_tp(
        side=side, price=price, atr=atr, spread_pips=spread_est,
        sl_atr_mult=settings.SL_ATR_MULT, tp_atr_mult=settings.TP_ATR_MULT,
        sl_spread_mult=settings.SL_SPREAD_MULT, tp_spread_mult=settings.TP_SPREAD_MULT,
    )


def trade_cost_report(lots: float, spread_pip: float) -> Dict:
    pip_value_per_lot = 10.0
    spread_cost = spread_pip * pip_value_per_lot * lots
    return {
        'lots': lots, 'spread_pip': spread_pip,
        'spread_cost': round(spread_cost, 2),
        'pip_value':   round(pip_value_per_lot * lots, 2),
        'breakeven_pip': round(spread_pip, 1),
    }
