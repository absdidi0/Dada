"""
RiskManager — مُصلَح للإنتاج
✅ capital tracker واحد مركزي (Singleton)
✅ record_trade_pnl() منفصل عن فحص الحدود
✅ can_trade() لا يُراكم PnL
✅ thread-safe
✅ sync_from_mt5() لمزامنة رصيد الحساب الحقيقي
"""

import threading
from typing import Dict
from datetime import datetime
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class RiskManager:
    def __init__(self,
                 max_daily_loss: float = None,
                 max_drawdown: float = None,
                 max_positions: int = 3):

        self.max_daily_loss   = max_daily_loss if max_daily_loss is not None else settings.MAX_DAILY_LOSS
        self.max_drawdown     = max_drawdown if max_drawdown is not None else settings.MAX_DRAWDOWN
        self.max_positions    = max_positions

        self.current_capital  = float(settings.INITIAL_CAPITAL)
        self.peak_capital     = float(settings.INITIAL_CAPITAL)

        self.daily_pnl        = 0.0
        self.daily_start      = datetime.now().date()

        self._lock            = threading.Lock()

    # ─────────────────────────────────────────────
    #  تسجيل نتائج الصفقات — استدعِ هذا مرة واحدة بعد إغلاق كل صفقة
    # ─────────────────────────────────────────────

    def record_trade_pnl(self, pnl: float):
        """سجّل PnL صفقة مغلقة — استدعِه مرة واحدة فقط"""
        with self._lock:
            self._reset_daily_if_needed()
            self.daily_pnl    += pnl
            self.current_capital += pnl
            if self.current_capital > self.peak_capital:
                self.peak_capital = self.current_capital
            logger.debug(f"Trade PnL recorded: {pnl:+.2f} | "
                         f"Capital: {self.current_capital:.2f} | "
                         f"Daily PnL: {self.daily_pnl:+.2f}")

    def sync_from_mt5(self, balance: float, equity: float):
        """مزامنة رأس المال الفعلي من MT5 — استدعِه دورياً"""
        with self._lock:
            self.current_capital = float(equity)
            if self.current_capital > self.peak_capital:
                self.peak_capital = self.current_capital

    # ─────────────────────────────────────────────
    #  فحوصات الحدود — لا تُعدّل state
    # ─────────────────────────────────────────────

    def can_trade(self, current_pnl: float = 0,
                  current_positions: int = 0) -> Dict:
        with self._lock:
            self._reset_daily_if_needed()
            # فحص daily_loss مع PnL الوارد (hypothetical — لا يُراكم)
            projected_daily = self.daily_pnl + current_pnl
            if self.current_capital > 0:
                projected_loss_pct = -projected_daily / self.current_capital
            else:
                projected_loss_pct = 0
            daily_ok    = projected_loss_pct < self.max_daily_loss
            drawdown_ok = self._check_drawdown()
            position_ok = current_positions < self.max_positions
            if not daily_ok:
                logger.warning(f"Daily loss limit: {projected_loss_pct:.2%} >= {self.max_daily_loss:.2%}")
        return {
            'can_trade':   daily_ok and drawdown_ok and position_ok,
            'daily_ok':    daily_ok,
            'drawdown_ok': drawdown_ok,
            'position_ok': position_ok,
        }

    def _check_daily_loss(self) -> bool:
        if self.current_capital <= 0:
            return False
        loss_pct = -self.daily_pnl / self.current_capital
        if loss_pct >= self.max_daily_loss:
            logger.warning(f"Daily loss limit: {loss_pct:.2%} >= {self.max_daily_loss:.2%}")
            return False
        return True

    def _check_drawdown(self) -> bool:
        if self.peak_capital <= 0:
            return True
        # تحديث peak عند الارتفاع
        if self.current_capital > self.peak_capital:
            self.peak_capital = self.current_capital
        dd = (self.peak_capital - self.current_capital) / self.peak_capital
        if dd >= self.max_drawdown:
            logger.warning(f"Max drawdown: {dd:.2%} >= {self.max_drawdown:.2%}")
            return False
        return True

    def _reset_daily_if_needed(self):
        today = datetime.now().date()
        if today != self.daily_start:
            self.daily_pnl   = 0.0
            self.daily_start = today
            logger.info("RiskManager: daily PnL reset")

    # ─────────────────────────────────────────────
    #  دوال متوافقة مع الكود القديم
    # ─────────────────────────────────────────────

    def update_capital(self, pnl: float):
        """توافق مع الكود القديم — يُحدّث رأس المال فقط بدون peak"""
        with self._lock:
            self._reset_daily_if_needed()
            self.current_capital += pnl

    def reset_daily(self):
        with self._lock:
            self.daily_pnl   = 0.0
            self.daily_start = datetime.now().date()

    def get_risk_metrics(self) -> Dict:
        with self._lock:
            dd = ((self.peak_capital - self.current_capital) / self.peak_capital
                  if self.peak_capital > 0 else 0.0)
            return {
                'current_capital': round(self.current_capital, 2),
                'peak_capital':    round(self.peak_capital,    2),
                'drawdown':        round(dd,                   4),
                'daily_pnl':       round(self.daily_pnl,       2),
            }

    # توافق مع بعض الكود القديم الذي يستخدم check_daily_loss_limit
    def check_daily_loss_limit(self, pnl: float = 0) -> bool:
        with self._lock:
            self._reset_daily_if_needed()
            return self._check_daily_loss()

    def check_drawdown(self) -> bool:
        with self._lock:
            return self._check_drawdown()

    def check_position_limit(self, current_positions: int) -> bool:
        return current_positions < self.max_positions


# ── Singleton مركزي — استخدم هذا دائماً ──────────────────
risk_manager = RiskManager()
