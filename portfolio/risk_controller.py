"""
portfolio/risk_controller.py — Unified Risk Controller
=======================================================
يجمع في مكان واحد:
  - max_risk per trade (% من الرأس المال)
  - position sizing (Kelly / Fixed / VolTarget)
  - stop loss logic (ATR-based, cost-adjusted)
  - portfolio-level limits (daily loss, drawdown, max positions)

يقدّم واجهة واحدة للـ executor بدلاً من 3 ملفات مختلفة.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
import numpy as np
from config.settings import settings
from portfolio.position_sizing import PositionSizing, trade_history
from portfolio.risk_manager import risk_manager
from utils.trade_math import calc_sl_tp, estimate_spread, is_valid_session
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TradeSpec:
    """
    مواصفات صفقة كاملة — الـ output من RiskController.
    كل ما يحتاجه الـ executor لفتح الصفقة.
    """
    allowed:     bool
    reason:      str      = ''

    # إذا allowed=True:
    side:        str      = ''       # 'buy' | 'sell'
    lots:        float    = 0.0
    stop_loss:   float    = 0.0
    take_profit: float    = 0.0
    sl_pips:     float    = 0.0
    tp_pips:     float    = 0.0
    spread_est:  float    = 0.0
    net_rr:      float    = 0.0     # Risk:Reward بعد التكاليف

    # Sizing info
    sizing_method: str    = ''
    kelly_f:       float  = 0.0
    risk_usd:      float  = 0.0

    # Risk check
    risk_metrics:  Dict   = field(default_factory=dict)


class RiskController:
    """
    نقطة دخول واحدة لكل قرارات الـ risk.

    Usage:
        spec = risk_ctrl.evaluate(
            signal=1, price=2005.0, atr=5.0,
            capital=10000.0, regime='trending',
            confidence=0.65,
        )
        if spec.allowed:
            # executor calls broker — risk_controller only computes specs
    """

    def __init__(self,
                 sizing_method:   str   = None,
                 risk_per_trade:  float = None,
                 max_daily_loss:  float = None,
                 max_drawdown:    float = None,
                 max_positions:   int   = 3):
        self.sizing_method  = sizing_method if sizing_method is not None else 'kelly'
        self.risk_per_trade = risk_per_trade if risk_per_trade is not None else settings.RISK_PER_TRADE
        self.max_daily_loss = max_daily_loss if max_daily_loss is not None else settings.MAX_DAILY_LOSS
        self.max_drawdown   = max_drawdown if max_drawdown is not None else settings.MAX_DRAWDOWN
        self.max_positions  = max_positions

    # ─────────────────────────────────────────────
    def evaluate(self,
                 signal:       int,
                 price:        float,
                 atr:          float,
                 capital:      float,
                 regime:       str   = 'ranging',
                 confidence:   float = 0.5,
                 n_open:       int   = 0,
                 spread_est:   float = None,
                 daily_pnl:    float = 0.0,
                 current_dd:   float = 0.0) -> TradeSpec:
        """
        يُقيّم كل شروط الـ risk ويُعيد TradeSpec.

        Parameters
        ----------
        signal    : -1/0/1
        price     : السعر الحالي
        atr       : ATR بالـ price units
        capital   : رأس المال الحالي
        spread_est: spread المُقدَّر بالـ pip (None = يُحسب تلقائياً)
        daily_pnl : PnL اليوم (سالب = خسارة)
        current_dd: drawdown الحالي (0.0 = لا drawdown)
        """
        side = 'buy' if signal > 0 else ('sell' if signal < 0 else '')

        # ── 0. لا إشارة ────────────────────────────────
        if signal == 0:
            return TradeSpec(allowed=False, reason='no_signal')

        # ── 1. Portfolio limits ─────────────────────────
        if n_open >= self.max_positions:
            return TradeSpec(allowed=False, reason=f'max_positions:{n_open}')

        if daily_pnl < 0 and abs(daily_pnl) / (capital + 1e-8) >= self.max_daily_loss:
            return TradeSpec(allowed=False, reason='daily_loss_limit')

        if current_dd >= self.max_drawdown:
            return TradeSpec(allowed=False, reason='max_drawdown')

        # ── 2. Spread estimate ──────────────────────────
        from datetime import datetime, timezone
        hour = datetime.now(timezone.utc).hour
        if spread_est is None:
            spread_est = estimate_spread(hour, atr, price)

        # ── 3. SL / TP — cost adjusted ─────────────────
        sl, tp, sl_pips, tp_pips = calc_sl_tp(
            side=side, price=price, atr=atr, spread_pips=spread_est
        )
        net_rr = (tp_pips - spread_est) / (sl_pips + spread_est + 1e-8)

        # ── 4. Minimum RR check ─────────────────────────
        if net_rr < 1.3:
            return TradeSpec(
                allowed=False,
                reason=f'insufficient_rr:{net_rr:.2f}<1.3'
            )

        # ── 5. Position Sizing ──────────────────────────
        kelly_f = PositionSizing.kelly_from_history(regime=regime)
        lots    = PositionSizing.compute_lots(
            capital        = capital,
            price          = price,
            stop_loss      = sl,
            atr            = atr,
            regime         = regime,
            confidence     = confidence,
            method         = self.sizing_method,
            risk_per_trade = self.risk_per_trade,
        )

        if lots <= 0:
            return TradeSpec(allowed=False, reason='invalid_lots')

        # ── 6. Max risk per trade check ─────────────────
        sl_dist  = abs(price - sl)
        risk_usd = sl_dist * lots * 100   # XAUUSD: 1 lot = 100 oz
        risk_pct = risk_usd / (capital + 1e-8)
        if risk_pct > self.risk_per_trade * 3:   # max 3× target risk
            # تصغير الـ lots
            lots = PositionSizing.fixed_risk(capital, price, sl, self.risk_per_trade)

        risk_usd = abs(price - sl) * lots * 100

        return TradeSpec(
            allowed       = True,
            reason        = 'ok',
            side          = side,
            lots          = lots,
            stop_loss     = sl,
            take_profit   = tp,
            sl_pips       = sl_pips,
            tp_pips       = tp_pips,
            spread_est    = spread_est,
            net_rr        = round(net_rr, 2),
            sizing_method = self.sizing_method,
            kelly_f       = kelly_f,
            risk_usd      = round(risk_usd, 2),
            risk_metrics  = {
                'daily_pnl':  daily_pnl,
                'drawdown':   current_dd,
                'n_open':     n_open,
                'kelly_f':    kelly_f,
            },
        )

    def get_limits_summary(self) -> Dict:
        return {
            'sizing_method':  self.sizing_method,
            'risk_per_trade': self.risk_per_trade,
            'max_daily_loss': self.max_daily_loss,
            'max_drawdown':   self.max_drawdown,
            'max_positions':  self.max_positions,
        }


# Singleton
risk_controller = RiskController()
