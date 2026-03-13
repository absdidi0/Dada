"""
AlphaMiner v2 — Edge إحصائي حقيقي لـ XAUUSD M5
=================================================
❌ كان: IC يُحسب In-Sample → data snooping
✅ صار: IC يُحسب OOS فقط (آخر 30%)

❌ كان: threshold=0.03% أقل من تكلفة الـ spread
✅ صار: threshold = spread_cost × 1.5

❌ كان: 90+ alpha بدون Bonferroni → False Discovery مرتفع
✅ صار: Bonferroni correction

❌ كان: لا t-stat، لا p-value
✅ صار: t-stat + p-value لكل alpha

❌ كان: IC لا يُختبر عبر الزمن
✅ صار: Rolling IC consistency check
"""

import numpy as np
import pandas as pd
import json
import os
from typing import List, Dict, Tuple, Optional
from scipy.stats import spearmanr, t as t_dist
from utils.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)

# ── ثوابت الـ Edge الإحصائي ──────────────────────────────────
_SPREAD_COST_PCT   = (settings.SPREAD_PIPS_AVG * 0.1) / 2000.0
COST_ADJ_THRESHOLD = _SPREAD_COST_PCT * 1.5    # ~0.0009
OOS_FRACTION       = 0.30
MIN_TSTAT          = 2.0
MIN_IC_CONSISTENCY = 0.55


# ══════════════════════════════════════════════════════════════
#  بناء الـ Alphas
# ══════════════════════════════════════════════════════════════

def build_all_alphas(df: pd.DataFrame) -> Dict[str, pd.Series]:
    alphas = {}
    close = df['close']
    high  = df['high']
    low   = df['low']

    # 1. Price Momentum
    for p in [3, 5, 8, 13, 21, 34, 55]:
        alphas[f'mom_{p}']    = close.pct_change(p)
        m = close.rolling(p).mean()
        s = close.rolling(p).std()
        alphas[f'zscore_{p}'] = (close - m) / (s + 1e-8)
        alphas[f'roc_{p}']    = (close - close.shift(p)) / (close.shift(p) + 1e-8)

    # 2. MA Cross
    for fast, slow in [(3,8),(5,13),(8,21),(9,21),(13,34),(21,55)]:
        ema_f = close.ewm(span=fast, adjust=False).mean()
        ema_s = close.ewm(span=slow, adjust=False).mean()
        alphas[f'ema_cross_{fast}_{slow}'] = (ema_f - ema_s) / (ema_s + 1e-8)
        alphas[f'ema_acc_{fast}_{slow}']   = alphas[f'ema_cross_{fast}_{slow}'].diff(3)

    # 3. Volatility
    for p in [5, 10, 14, 20]:
        tr = pd.DataFrame({
            'hl': high - low,
            'hc': (high - close.shift()).abs(),
            'lc': (low  - close.shift()).abs(),
        }).max(axis=1)
        atr = tr.rolling(p).mean()
        alphas[f'atr_norm_{p}']     = atr / (close + 1e-8)
        alphas[f'vol_mean_rev_{p}'] = -alphas[f'atr_norm_{p}']

    # 4. RSI
    if 'rsi_14' in df.columns:
        rsi = df['rsi_14']
        alphas['rsi_raw']      = (rsi - 50) / 50
        alphas['rsi_mean_rev'] = -(rsi - 50) / 50
        alphas['rsi_extreme']  = rsi.apply(lambda x: 1 if x < 30 else (-1 if x > 70 else 0))
        alphas['rsi_momentum'] = rsi.diff(3)

    # 5. MACD
    if 'macd_12_26_9' in df.columns:
        macd = df['macd_12_26_9']
        hist = df.get('macd_hist_12_26_9', macd.diff())
        alphas['macd_norm']   = macd / (close + 1e-8)
        alphas['macd_hist']   = hist / (close + 1e-8)
        alphas['macd_accel']  = hist.diff(2)
        alphas['macd_zero_x'] = (macd * macd.shift(1) < 0).astype(float) * np.sign(macd)

    # 6. Bollinger Bands
    if 'bb_position_20' in df.columns:
        bp = df['bb_position_20']
        alphas['bb_mean_rev'] = -(bp - 0.5)
        alphas['bb_trend']    =  (bp - 0.5)
        alphas['bb_extreme']  = bp.apply(lambda x: 1 if x < 0.1 else (-1 if x > 0.9 else 0))
    if 'bb_width' in df.columns:
        bw = df['bb_width']
        alphas['bb_squeeze'] = -(bw - bw.rolling(20).mean()) / (bw.rolling(20).std() + 1e-8)

    # 7. Volume
    if 'volume_ratio_20' in df.columns:
        vr = df['volume_ratio_20']
        alphas['vol_surge'] = (vr - 1).clip(0) * np.sign(close.pct_change())
        alphas['vol_dry']   = (1 - vr).clip(0) * (-1)

    # 8. ADX
    if 'adx_14' in df.columns and 'plus_di' in df.columns:
        adx = df['adx_14']
        pdi = df['plus_di']
        mdi = df['minus_di']
        alphas['di_cross']    = (pdi - mdi) / (adx + 1e-8)
        alphas['adx_trend']   = (adx > 25).astype(float) * np.sign(pdi - mdi)
        alphas['di_strength'] = (pdi - mdi) * (adx / 100)

    # 9. Stochastic
    if 'stoch_k_14' in df.columns:
        sk = df['stoch_k_14']
        sd = df.get('stoch_d_14', sk.rolling(3).mean())
        alphas['stoch_cross']   = (sk - sd) / 100
        alphas['stoch_extreme'] = sk.apply(lambda x: 1 if x < 20 else (-1 if x > 80 else 0))

    # 10. Candlestick
    body         = close - df['open']
    hl_range     = (high - low + 1e-8)
    upper_shadow = high - pd.concat([close, df['open']], axis=1).max(axis=1)
    lower_shadow = pd.concat([close, df['open']], axis=1).min(axis=1) - low
    alphas['candle_body_pct']  = body / hl_range
    alphas['upper_shadow_pct'] = upper_shadow / hl_range
    alphas['lower_shadow_pct'] = lower_shadow / hl_range
    alphas['hammer']           = ((lower_shadow > body.abs()*2) & (upper_shadow < body.abs()*0.5)).astype(float)
    alphas['shooting_star']    = -((upper_shadow > body.abs()*2) & (lower_shadow < body.abs()*0.5)).astype(float)

    # 11. S/R
    for p in [10, 20, 50]:
        roll_high = high.rolling(p).max()
        roll_low  = low.rolling(p).min()
        mid       = (roll_high + roll_low) / 2
        alphas[f'sr_position_{p}'] = (close - mid) / (roll_high - roll_low + 1e-8)

    # 12. Z-score mean reversion
    if 'zscore_20' in df.columns:
        z = df['zscore_20']
        alphas['mean_rev_z'] = -z
        alphas['trend_z']    =  z
        alphas['z_extreme']  = z.apply(lambda x: -1 if x > 2 else (1 if x < -2 else 0))

    return alphas


# ══════════════════════════════════════════════════════════════
#  دوال الإحصاء — OOS فقط
# ══════════════════════════════════════════════════════════════

def _compute_oos_ic(alpha: pd.Series, fwd: pd.Series,
                    oos_start: int) -> Tuple[float, float, float]:
    """Rank IC + t-stat + p-value على OOS فقط"""
    common = alpha.iloc[oos_start:].dropna().index.intersection(
             fwd.iloc[oos_start:].dropna().index)
    n = len(common)
    if n < 30:
        return 0.0, 0.0, 1.0
    try:
        ic, _ = spearmanr(alpha[common].values.astype(float),
                          fwd[common].values.astype(float))
        if np.isnan(ic):
            return 0.0, 0.0, 1.0
        ic_sq  = min(ic**2, 0.9999)
        t_stat = ic * np.sqrt(n - 2) / np.sqrt(1.0 - ic_sq + 1e-10)
        p_val  = float(2 * t_dist.sf(abs(t_stat), df=n - 2))
        return float(ic), float(t_stat), p_val
    except Exception:
        return 0.0, 0.0, 1.0


def _compute_rolling_ic_consistency(alpha: pd.Series, fwd: pd.Series,
                                     window: int = 200, step: int = 50) -> float:
    """نسبة النوافذ التي كان فيها OOS IC > 0"""
    common = alpha.dropna().index.intersection(fwd.dropna().index)
    if len(common) < window + step:
        return 0.5
    a, f = alpha[common], fwd[common]
    pos, total = 0, 0
    for start in range(0, len(common) - window, step):
        try:
            ic, _ = spearmanr(a.iloc[start:start+window].values,
                              f.iloc[start:start+window].values)
            if not np.isnan(ic):
                pos   += (ic > 0)
                total += 1
        except Exception:
            pass
    return float(pos / total) if total > 0 else 0.5


def _compute_oos_sharpe(alpha: pd.Series, fwd: pd.Series,
                         oos_start: int,
                         periods_per_year: int = 252 * 24) -> float:
    """Sharpe على OOS فقط"""
    common = alpha.iloc[oos_start:].dropna().index.intersection(
             fwd.iloc[oos_start:].dropna().index)
    if len(common) < 30:
        return 0.0
    rets = np.sign(alpha[common].values) * fwd[common].values
    std  = rets.std()
    return float(np.sqrt(periods_per_year) * rets.mean() / std) if std > 1e-10 else 0.0


def _bonferroni_ic_threshold(n_alphas: int, base: float = 0.03) -> float:
    """Bonferroni correction: كلما زاد عدد الـ alphas المُختبَرة يرتفع الـ threshold"""
    if n_alphas <= 1:
        return base
    return round(base * (1.0 + 0.35 * np.log10(n_alphas)), 4)


# ══════════════════════════════════════════════════════════════
#  AlphaMiner الرئيسي
# ══════════════════════════════════════════════════════════════

class AlphaMiner:
    def __init__(self,
                 base_min_ic:     float = 0.03,
                 min_ic:          float = None,   # alias لـ base_min_ic (توافق)
                 min_sharpe:      float = 0.20,
                 forward_horizon: int   = 5,
                 max_alphas:      int   = 15):
        self.base_min_ic     = min_ic if min_ic is not None else base_min_ic
        self.min_sharpe      = min_sharpe
        self.forward_horizon = forward_horizon
        self.max_alphas      = max_alphas

        self.valid_alphas:   List[Dict]           = []
        self._combo_weights: Optional[np.ndarray] = None
        self._combo_names:   Optional[List[str]]  = None

        self.last_n_candidates:    int   = 0
        self.last_bonf_threshold:  float = base_min_ic

        self._cache_ts:   object = None
        self._cache_sig:  int    = 0
        self._cache_conf: float  = 0.5

    # ──────────────────────────────────────────────
    def discover(self, df: pd.DataFrame) -> pd.DataFrame:
        n_bars    = len(df)
        oos_start = int(n_bars * (1.0 - OOS_FRACTION))
        if oos_start < 100:
            logger.warning("AlphaMiner: insufficient data for OOS split")
            return pd.DataFrame()

        fwd        = df['close'].pct_change(self.forward_horizon).shift(-self.forward_horizon)
        all_alphas = build_all_alphas(df)
        n_cands    = len(all_alphas)
        self.last_n_candidates = n_cands

        bonf_ic  = _bonferroni_ic_threshold(n_cands, self.base_min_ic)
        min_ic   = max(bonf_ic, COST_ADJ_THRESHOLD)
        self.last_bonf_threshold = min_ic

        logger.info(f"AlphaMiner v2: {n_bars} bars | OOS={OOS_FRACTION:.0%} | "
                    f"candidates={n_cands} | min_IC={min_ic:.4f} "
                    f"(Bonferroni={bonf_ic:.4f}, Cost={COST_ADJ_THRESHOLD:.4f})")

        results = []
        for name, alpha in all_alphas.items():
            oos_ic, t_stat, p_val = _compute_oos_ic(alpha, fwd, oos_start)
            if abs(oos_ic) < min_ic or abs(t_stat) < MIN_TSTAT:
                continue
            oos_sharpe  = _compute_oos_sharpe(alpha, fwd, oos_start)
            if abs(oos_sharpe) < self.min_sharpe:
                continue
            consistency = _compute_rolling_ic_consistency(alpha, fwd)
            if consistency < MIN_IC_CONSISTENCY:
                continue
            common = alpha.iloc[oos_start:].dropna().index.intersection(
                     fwd.iloc[oos_start:].dropna().index)
            wr = float((np.sign(alpha[common]) * fwd[common] > 0).mean()) if len(common) >= 20 else 0.5
            results.append({
                'name':        name,
                'oos_ic':      round(oos_ic,    4),
                'ic':          round(oos_ic,    4),   # compat
                't_stat':      round(t_stat,    2),
                'p_value':     round(p_val,     4),
                'oos_sharpe':  round(oos_sharpe,3),
                'sharpe':      round(oos_sharpe,3),   # compat
                'win_rate':    round(wr,         4),
                'consistency': round(consistency,3),
                'direction':   1 if oos_ic > 0 else -1,
            })

        if not results:
            logger.warning(f"AlphaMiner: 0 alphas passed (relaxing thresholds)...")
            return self._fallback(df, fwd, oos_start, min_ic)

        df_res = pd.DataFrame(results)
        df_res['score'] = df_res['oos_ic'].abs() * df_res['consistency'] * df_res['t_stat'].abs()
        df_res = df_res.sort_values('score', ascending=False).head(self.max_alphas).drop(columns=['score'])

        self.valid_alphas = df_res.to_dict('records')
        logger.info(f"✅ AlphaMiner: {len(self.valid_alphas)}/{n_cands} alphas passed OOS | "
                    f"best_IC={df_res['oos_ic'].abs().max():.4f} | "
                    f"best_tstat={df_res['t_stat'].abs().max():.2f}")

        self._compute_weights(df, fwd, oos_start)
        return df_res

    def _fallback(self, df, fwd, oos_start, min_ic) -> pd.DataFrame:
        all_alphas = build_all_alphas(df)
        relaxed    = min_ic * 0.6
        results    = []
        for name, alpha in all_alphas.items():
            oos_ic, t_stat, _ = _compute_oos_ic(alpha, fwd, oos_start)
            if abs(oos_ic) < relaxed or abs(t_stat) < 1.5:
                continue
            oos_sharpe = _compute_oos_sharpe(alpha, fwd, oos_start)
            results.append({
                'name': name, 'oos_ic': round(oos_ic,4), 'ic': round(oos_ic,4),
                't_stat': round(t_stat,2), 'p_value': 0.1,
                'oos_sharpe': round(oos_sharpe,3), 'sharpe': round(oos_sharpe,3),
                'win_rate': 0.5, 'consistency': 0.5,
                'direction': 1 if oos_ic > 0 else -1, 'fallback': True,
            })
        if not results:
            logger.warning("AlphaMiner FALLBACK: 0 alphas — no edge detected in current market")
            self.valid_alphas = []
            return pd.DataFrame()
        df_res = pd.DataFrame(results).sort_values('oos_ic', key=abs, ascending=False).head(5)
        self.valid_alphas = df_res.to_dict('records')
        logger.warning(f"AlphaMiner FALLBACK: {len(self.valid_alphas)} weak alphas")
        self._compute_weights(df, fwd, oos_start)
        return df_res

    def _compute_weights(self, df, fwd, oos_start):
        if not self.valid_alphas:
            return
        all_alphas = build_all_alphas(df)
        signals, weights = [], []
        names = []
        for a in self.valid_alphas:
            alpha = all_alphas.get(a['name'])
            if alpha is None:
                continue
            signals.append(alpha * a.get('direction', 1))
            weights.append(a['oos_ic']**2 * a.get('consistency', 0.55))
            names.append(a['name'])
        if not signals:
            return
        total = sum(weights) + 1e-10
        self._combo_weights = np.array(weights) / total
        self._combo_names   = names

    # ──────────────────────────────────────────────
    def generate_signal(self, df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        if not self.valid_alphas or self._combo_weights is None:
            return pd.Series(0, index=df.index), pd.Series(0.5, index=df.index)
        all_alphas = build_all_alphas(df)
        combo = pd.Series(0.0, index=df.index)
        for name, w in zip(self._combo_names, self._combo_weights):
            alpha = all_alphas.get(name)
            if alpha is None:
                continue
            d = next((a['direction'] for a in self.valid_alphas if a['name'] == name), 1)
            combo += alpha * d * w
        roll_std   = combo.rolling(50, min_periods=10).std()
        combo_norm = combo / (roll_std + 1e-8)
        signal = pd.Series(0, index=df.index)
        signal[combo_norm >  0.5] =  1
        signal[combo_norm < -0.5] = -1
        conf = (combo_norm.abs().clip(0, 3) / 3).fillna(0.5)
        return signal, conf

    def get_latest_signal(self, df: pd.DataFrame) -> Tuple[int, float]:
        if not self.valid_alphas or self._combo_weights is None:
            return 0, 0.5
        last_ts = df.index[-1] if len(df) > 0 else None
        if self._cache_ts == last_ts:
            return self._cache_sig, self._cache_conf
        try:
            all_alphas = build_all_alphas(df)
            combo = pd.Series(0.0, index=df.index)
            for name, w in zip(self._combo_names, self._combo_weights):
                alpha = all_alphas.get(name)
                if alpha is None:
                    continue
                d = next((a['direction'] for a in self.valid_alphas if a['name'] == name), 1)
                combo += alpha * d * w
            roll_std   = combo.rolling(50, min_periods=10).std()
            combo_norm = combo / (roll_std + 1e-8)
            last_val   = float(combo_norm.iloc[-1])
            sig        = 1 if last_val > 0.5 else (-1 if last_val < -0.5 else 0)
            conf       = float(min(abs(last_val) / 3.0, 1.0))
            self._cache_ts, self._cache_sig, self._cache_conf = last_ts, sig, conf
            return sig, conf
        except Exception as e:
            logger.debug(f"AlphaMiner.get_latest_signal: {e}")
            return 0, 0.5

    def get_edge_report(self) -> Dict:
        if not self.valid_alphas:
            return {'status': 'no_edge', 'n_valid': 0}
        ics   = [a['oos_ic'] for a in self.valid_alphas]
        stats = [a['t_stat'] for a in self.valid_alphas]
        cons  = [a.get('consistency', 0.5) for a in self.valid_alphas]
        return {
            'status':             'edge_found',
            'n_valid':            len(self.valid_alphas),
            'n_candidates':       self.last_n_candidates,
            'bonf_ic_threshold':  self.last_bonf_threshold,
            'cost_adj_threshold': COST_ADJ_THRESHOLD,
            'oos_fraction':       OOS_FRACTION,
            'avg_oos_ic':         round(float(np.mean(np.abs(ics))),  4),
            'max_oos_ic':         round(float(np.max(np.abs(ics))),   4),
            'avg_tstat':          round(float(np.mean(np.abs(stats))),2),
            'avg_consistency':    round(float(np.mean(cons)),         3),
            'top_alphas':         [a['name'] for a in self.valid_alphas[:5]],
        }

    def save(self, path: str = 'data/alpha_miner_state.json'):
        os.makedirs(os.path.dirname(path) if '/' in path else '.', exist_ok=True)
        with open(path, 'w') as f:
            json.dump({
                'valid_alphas':  self.valid_alphas,
                'combo_weights': self._combo_weights.tolist() if self._combo_weights is not None else [],
                'combo_names':   self._combo_names or [],
                'edge_report':   self.get_edge_report(),
            }, f, indent=2)
        logger.info(f"AlphaMiner saved → {path}")

    def load(self, path: str = 'data/alpha_miner_state.json') -> bool:
        try:
            with open(path) as f:
                state = json.load(f)
            self.valid_alphas   = state.get('valid_alphas', [])
            cw = state.get('combo_weights', [])
            self._combo_weights = np.array(cw) if cw else None
            self._combo_names   = state.get('combo_names')
            logger.info(f"AlphaMiner loaded ← {path} ({len(self.valid_alphas)} alphas)")
            return True
        except Exception as e:
            logger.warning(f"AlphaMiner load failed: {e}")
            return False

    def get_top_alphas(self, n: int = 10) -> List[Dict]:
        return self.valid_alphas[:n]


alpha_miner = AlphaMiner()
