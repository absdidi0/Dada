"""
PositionSizing — الكود الوحيد لحساب حجم المركز
================================================
✅ Kelly Criterion من صفقات حقيقية (TradeHistory singleton)
✅ Half-Kelly + Optimal-F (Ralph Vince)
✅ Vol-Targeting (AHL style)
✅ Regime Multiplier
✅ جميع الطرق تُنتج lots XAUUSD (0.01–100)
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, List
from collections import deque
from dataclasses import dataclass, field
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TradeRecord:
    pnl_pct: float
    won:     bool
    regime:  str = 'all'


class TradeHistory:
    """
    سجل الصفقات الفعلية — يُغذّي Kelly بأرقام حقيقية.
    يُحدَّث من portfolio.engine بعد كل صفقة مغلقة.
    """

    def __init__(self, capacity: int = 500):
        self._records: deque = deque(maxlen=capacity)

    def add(self, pnl: float, capital: float, regime: str = 'all'):
        pnl_pct = pnl / capital if capital > 0 else 0.0
        self._records.append(TradeRecord(pnl_pct=pnl_pct, won=pnl > 0, regime=regime))
        logger.debug(f"TradeHistory: added pnl_pct={pnl_pct:.4f} | n={len(self._records)}")

    def stats(self, regime: str = None, min_n: int = 20) -> Optional[Dict]:
        records = list(self._records)
        if regime and regime != 'all':
            reg_records = [r for r in records if r.regime == regime]
            records = reg_records if len(reg_records) >= min_n else records
        if len(records) < min_n:
            return None

        wins   = [r.pnl_pct for r in records if r.won]
        losses = [abs(r.pnl_pct) for r in records if not r.won]

        win_rate = len(wins) / len(records)
        avg_win  = float(np.mean(wins))   if wins   else 0.001
        avg_loss = float(np.mean(losses)) if losses else 0.001

        return {
            'n':          len(records),
            'win_rate':   win_rate,
            'avg_win':    avg_win,
            'avg_loss':   avg_loss,
            'win_loss_r': avg_win / max(avg_loss, 1e-8),
        }

    def get_pnl_series(self) -> np.ndarray:
        return np.array([r.pnl_pct for r in self._records])

    def __len__(self):
        return len(self._records)


# Singleton مشترك عبر النظام كله
trade_history = TradeHistory(capacity=500)


class PositionSizing:

    # ────────────────────────────────────────────
    #  Kelly الحقيقي من بيانات فعلية
    # ────────────────────────────────────────────

    @staticmethod
    def kelly_criterion(win_rate: float, avg_win: float, avg_loss: float) -> float:
        """Kelly = W - (1-W)/R  — يُعيد نسبة رأس المال (0 → 0.25)"""
        if avg_loss <= 0 or win_rate <= 0:
            return 0.0
        R = avg_win / avg_loss
        k = win_rate - (1 - win_rate) / R
        return float(np.clip(k, 0.0, 0.25))

    @staticmethod
    def half_kelly(win_rate: float, avg_win: float, avg_loss: float) -> float:
        return PositionSizing.kelly_criterion(win_rate, avg_win, avg_loss) * 0.5

    @staticmethod
    def kelly_from_history(history: TradeHistory = None, regime: str = None) -> float:
        """
        يحسب Half-Kelly من سجل الصفقات الفعلية.
        يُعيد 0.01 إذا لم تكن هناك بيانات كافية (≥20 صفقة).
        """
        h = history or trade_history
        stats = h.stats(regime)
        if stats is None:
            return 0.01   # افتراضي محافظ
        k = PositionSizing.half_kelly(stats['win_rate'], stats['avg_win'], stats['avg_loss'])
        logger.debug(
            f"Kelly from history: WR={stats['win_rate']:.1%} "
            f"R={stats['win_loss_r']:.2f} → HalfKelly={k:.4f} (n={stats['n']})"
        )
        return max(k, 0.005)

    # ────────────────────────────────────────────
    #  Optimal-F (Ralph Vince)
    # ────────────────────────────────────────────

    @staticmethod
    def optimal_f(history: TradeHistory = None, max_f: float = 0.20) -> float:
        """
        يُعظّم geometric growth rate من التوزيع الفعلي.
        يتطلب ≥30 صفقة، وإلا يرجع لـ Kelly.
        """
        h = history or trade_history
        records = list(h._records)
        if len(records) < 30:
            return PositionSizing.kelly_from_history(h)

        pnls = np.array([r.pnl_pct for r in records])
        worst = abs(pnls.min())
        if worst < 1e-8:
            return 0.01

        best_f, best_ghpr = 0.01, 0.0
        for f in np.linspace(0.01, max_f, 50):
            hpr = 1.0 + f * (pnls / worst)
            hpr = np.clip(hpr, 1e-10, None)
            ghpr = float(np.exp(np.mean(np.log(hpr))))
            if ghpr > best_ghpr:
                best_ghpr = ghpr
                best_f    = f

        result = float(np.clip(best_f * 0.5, 0.005, max_f))
        logger.debug(f"Optimal-F={result:.4f} (GHPR={best_ghpr:.5f})")
        return result

    # ────────────────────────────────────────────
    #  Vol-Targeting (AHL Style)
    # ────────────────────────────────────────────

    @staticmethod
    def volatility_targeting(capital: float, price: float, atr: float,
                              target_vol: float = 0.01,
                              max_risk_pct: float = 0.02) -> float:
        """
        يُحدد الحجم بحيث daily_vol ≈ target_vol.
        """
        if atr <= 0 or price <= 0:
            return 0.01
        daily_vol  = atr / price
        vol_scalar = float(np.clip(target_vol / (daily_vol + 1e-8), 0.25, 4.0))
        risk_cap   = capital * max_risk_pct * vol_scalar
        lots = risk_cap / (atr * 100)   # XAUUSD: 1 lot = 100 oz
        return float(np.clip(lots, 0.01, 100.0))

    # ────────────────────────────────────────────
    #  Fixed Risk (Baseline)
    # ────────────────────────────────────────────

    @staticmethod
    def fixed_risk(capital: float, price: float, stop_loss: float,
                   risk_pct: float = 0.01) -> float:
        """
        الخسارة عند SL = risk_pct من رأس المال.
        XAUUSD: 1 lot = 100 oz → risk = sl_dist * lots * 100
        """
        risk_usd = capital * risk_pct
        sl_dist  = abs(price - stop_loss)
        if sl_dist < 0.01:
            return 0.01
        lots = risk_usd / (sl_dist * 100)
        return float(np.clip(lots, 0.01, 100.0))

    # ────────────────────────────────────────────
    #  Regime Multiplier
    # ────────────────────────────────────────────

    @staticmethod
    def regime_multiplier(regime: str, confidence: float = 1.0) -> float:
        regime_map = {
            'trending_up':   1.0,
            'trending_down': 1.0,
            'trending':      1.0,
            'ranging':       0.60,
            'volatile':      0.35,
            'calm':          0.75,
            'breakout':      0.85,
        }
        base = regime_map.get(str(regime).lower().strip(), 0.65)
        # إضافي: تقليص إذا كانت confidence منخفضة
        conf_mult = 0.5 + 0.5 * min(confidence, 1.0)
        return float(np.clip(base * conf_mult, 0.15, 1.0))

    # ────────────────────────────────────────────
    #  الواجهة الموحّدة الرئيسية
    # ────────────────────────────────────────────

    @staticmethod
    def compute_lots(capital:        float,
                     price:          float,
                     stop_loss:      float,
                     atr:            float  = None,
                     regime:         str    = 'ranging',
                     confidence:     float  = 0.5,
                     method:         str    = 'kelly',
                     risk_per_trade: float  = 0.01) -> float:
        """
        الدالة الرئيسية الوحيدة لحساب حجم المركز.

        method:
            'kelly'     → Half-Kelly من سجل الصفقات الفعلية
            'optimal_f' → Optimal-F (Ralph Vince)
            'vol_target'→ Vol-Targeting (AHL style)
            'fixed'     → Fixed risk (fallback)

        يُطبّق Regime Multiplier على كل الطرق.
        يُنتج lots بين 0.01 و 100.0.
        """
        try:
            kelly_f = PositionSizing.kelly_from_history(regime=regime)

            if method in ('kelly', 'half_kelly') and kelly_f >= 0.005:
                sl_dist = abs(price - stop_loss)
                if sl_dist < 0.01:
                    lots = PositionSizing.fixed_risk(capital, price, stop_loss, risk_per_trade)
                else:
                    risk_cap = capital * kelly_f
                    lots = risk_cap / (sl_dist * 100)

            elif method == 'optimal_f':
                f = PositionSizing.optimal_f()
                sl_dist = abs(price - stop_loss)
                if sl_dist < 0.01:
                    lots = PositionSizing.fixed_risk(capital, price, stop_loss, risk_per_trade)
                else:
                    risk_cap = capital * f
                    lots = risk_cap / (sl_dist * 100)

            elif method == 'vol_target' and atr:
                lots = PositionSizing.volatility_targeting(
                    capital, price, atr, max_risk_pct=risk_per_trade * 2
                )

            else:
                lots = PositionSizing.fixed_risk(capital, price, stop_loss, risk_per_trade)

            # Regime Multiplier
            mult = PositionSizing.regime_multiplier(regime, confidence)
            lots *= mult

            lots = float(np.clip(round(lots, 2), 0.01, 100.0))
            logger.debug(
                f"compute_lots={lots:.2f} [method={method} kelly_f={kelly_f:.4f} "
                f"regime={regime} mult={mult:.2f} conf={confidence:.2f}]"
            )
            return lots

        except Exception as e:
            logger.warning(f"compute_lots error: {e} → fallback 0.01")
            return 0.01

    # ── توافق مع الكود القديم ───────────────────
    @staticmethod
    def calculate_position_size(capital: float, entry: float,
                                 stop_loss: float, atr: float = None,
                                 method: str = 'fixed',
                                 risk_per_trade: float = 0.01,
                                 **kwargs) -> float:
        return PositionSizing.compute_lots(
            capital=capital, price=entry, stop_loss=stop_loss,
            atr=atr, method=method, risk_per_trade=risk_per_trade,
        )

    @staticmethod
    def fixed_size(capital: float, risk_per_trade: float,
                   entry_price: float, stop_loss: float) -> float:
        rps = abs(entry_price - stop_loss)
        return (capital * risk_per_trade) / rps if rps > 0 else 0.0

    @staticmethod
    def atr_based_size(capital: float, risk_per_trade: float,
                        entry_price: float, atr: float,
                        atr_multiplier: float = 2.0) -> float:
        stop_distance = atr * atr_multiplier
        return (capital * risk_per_trade) / stop_distance if stop_distance > 0 else 0.0

    @staticmethod
    def fractional_kelly(win_rate: float, avg_win: float,
                          avg_loss: float, fraction: float = 0.5) -> float:
        return PositionSizing.kelly_criterion(win_rate, avg_win, avg_loss) * fraction

    @staticmethod
    def volatility_adjusted(capital: float, risk_per_trade: float,
                             target_volatility: float,
                             current_volatility: float) -> float:
        vol_scalar = np.clip(target_volatility / (current_volatility + 1e-8), 0.25, 4.0)
        return (capital * risk_per_trade) * vol_scalar / capital


position_sizing = PositionSizing()
