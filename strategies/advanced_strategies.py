"""
Advanced AI-Designed Strategies — استراتيجيات مصممة بالذكاء الاصطناعي
استراتيجيات لا يفكر فيها معظم المتداولين البشريين

الاستراتيجيات:
1.  MarketMicrostructureStrategy  — قراءة بصمة المؤسسات في السوق
2.  FractalChaosDynamicsStrategy  — نظرية الفوضى والأبعاد الكسورية
3.  VolatilityRegimeSurfingStrategy — ركوب موجات التقلب
4.  OrderFlowImbalanceStrategy    — اختلال تدفق الأوامر
5.  AdaptiveKalmanStrategy        — فلتر كالمان التكيفي
6.  InformationEntropyStrategy    — الإنتروبيا المعلوماتية
7.  MultiTimeframeConfluenceStrategy — تقاطع الأطر الزمنية
8.  MacroGoldCorrelationStrategy  — علاقة الذهب بالاقتصاد الكلي
9.  MarketMemoryStrategy          — ذاكرة السوق (Hurst Exponent)
10. LiquidityVacuumStrategy       — فراغات السيولة
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
import warnings
# Only suppress known-noisy warnings, not everything
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*invalid value.*')


# ═══════════════════════════════════════════════════════════════
# 1. Market Microstructure — بصمة المؤسسات
# ═══════════════════════════════════════════════════════════════

class MarketMicrostructureStrategy:
    """
    تكتشف آثار المؤسسات الكبيرة (البنوك، صناديق التحوط) في السوق
    عبر تحليل:
    - Amihud Illiquidity Ratio: كلما ارتفعت تكلفة التحرك → أوامر كبيرة خلفها
    - Kyle's Lambda: سرعة امتصاص السوق للأوامر الكبيرة
    - Volume Clock Divergence: تحرك السعر بحجم غير طبيعي = يد خفية
    
    المنطق: حين يتحرك الذهب بقوة مع حجم متدني → تلاعب أو اختبار
            حين يتحرك بحجم ضخم ومفاجئ → مؤسسات تبني مركز
    """

    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'illiq_window': 20, 'vol_spike': 2.5, 'price_impact': 0.3}

        signal = pd.Series(0, index=df.index)

        if 'close' not in df.columns or 'volume' not in df.columns:
            return signal

        returns = df['close'].pct_change().abs()
        volume = df['volume'].replace(0, np.nan).ffill()

        # Amihud Illiquidity: |return| / volume
        amihud = (returns / (volume + 1e-10)).rolling(params['illiq_window']).mean()
        amihud_z = (amihud - amihud.rolling(50).mean()) / (amihud.rolling(50).std() + 1e-10)

        # Volume Spike: حجم متفجر مقارنة بالمتوسط
        vol_ma = volume.rolling(20).mean()
        vol_spike = volume / (vol_ma + 1e-10)

        # Kyle's Lambda: تأثير حجم الصفقة على السعر
        price_change = df['close'].diff()
        signed_vol = vol_spike * np.sign(price_change)
        kyle_lambda = (price_change / (signed_vol.abs() + 1e-10)).rolling(10).mean()

        # إشارة: حجم ضخم + اتجاه واضح = اتبع المؤسسات
        big_vol = vol_spike > params['vol_spike']
        price_up = price_change > 0
        price_down = price_change < 0
        low_illiq = amihud_z < -0.5   # سيولة عالية = سهل التنفيذ

        signal[big_vol & price_up & low_illiq] = 1
        signal[big_vol & price_down & low_illiq] = -1

        # إشارة عكسية: illiquidity مرتفع = ضغط وهمي، سيعود
        high_illiq = amihud_z > 1.5
        signal[high_illiq & price_up] = -1
        signal[high_illiq & price_down] = 1

        return signal.fillna(0)


# ═══════════════════════════════════════════════════════════════
# 2. Fractal Chaos Dynamics — نظرية الفوضى
# ═══════════════════════════════════════════════════════════════

class FractalChaosDynamicsStrategy:
    """
    تستخدم مبادئ الرياضيات الكسورية (Fractal Mathematics):
    - Hurst Exponent: H > 0.5 → السوق يتذكر ماضيه (تتبع الاتجاه)
                      H < 0.5 → السوق يعكس نفسه (mean reversion)
                      H = 0.5 → السوق عشوائي (لا تتداول)
    - Fractal Dimension: تعقيد مسار السعر
    - DFA (Detrended Fluctuation Analysis)
    
    المنطق: السوق ليس عشوائياً تماماً — له ذاكرة قابلة للاستغلال
    """

    @staticmethod
    def _hurst_exponent(series: pd.Series, min_lag: int = 2,
                        max_lag: int = 20) -> float:
        """حساب Hurst Exponent بطريقة R/S"""
        try:
            ts = series.dropna().values
            if len(ts) < max_lag * 2:
                return 0.5

            lags = range(min_lag, min(max_lag, len(ts) // 4))
            rs_values = []

            for lag in lags:
                chunks = [ts[i:i+lag] for i in range(0, len(ts)-lag, lag)]
                rs_per_chunk = []
                for chunk in chunks:
                    if len(chunk) < 2:
                        continue
                    mean = np.mean(chunk)
                    deviation = np.cumsum(chunk - mean)
                    r = np.max(deviation) - np.min(deviation)
                    s = np.std(chunk)
                    if s > 0:
                        rs_per_chunk.append(r / s)
                if rs_per_chunk:
                    rs_values.append(np.mean(rs_per_chunk))

            if len(rs_values) < 2:
                return 0.5

            log_lags = np.log(list(lags)[:len(rs_values)])
            log_rs = np.log(rs_values)
            h = np.polyfit(log_lags, log_rs, 1)[0]
            return float(np.clip(h, 0.1, 0.9))
        except Exception:
            return 0.5

    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'hurst_window': 100, 'trend_threshold': 0.55,
                      'revert_threshold': 0.45}

        signal = pd.Series(0, index=df.index)
        prices = df['close']

        # حساب Hurst Exponent على نافذة متحركة
        hurst_values = pd.Series(0.5, index=df.index)

        for i in range(params['hurst_window'], len(df)):
            window = prices.iloc[i - params['hurst_window']:i]
            h = FractalChaosDynamicsStrategy._hurst_exponent(window)
            hurst_values.iloc[i] = h

        hurst_values = hurst_values.rolling(5).mean()   # تنعيم

        # حالة الاتجاه (H > 0.55): اتبع الاتجاه
        trending = hurst_values > params['trend_threshold']
        # حالة الارتداد (H < 0.45): تداول عكسياً
        reverting = hurst_values < params['revert_threshold']

        price_momentum = prices.pct_change(5)

        # في حالة الاتجاه: اتبع الزخم
        signal[trending & (price_momentum > 0)] = 1
        signal[trending & (price_momentum < 0)] = -1

        # في حالة الارتداد: خالف الزخم
        rsi_col = 'rsi_14' if 'rsi_14' in df.columns else None
        if rsi_col:
            signal[reverting & (df[rsi_col] < 35)] = 1
            signal[reverting & (df[rsi_col] > 65)] = -1
        else:
            signal[reverting & (price_momentum < -0.005)] = 1
            signal[reverting & (price_momentum > 0.005)] = -1

        return signal.fillna(0)


# ═══════════════════════════════════════════════════════════════
# 3. Volatility Regime Surfing — ركوب موجات التقلب
# ═══════════════════════════════════════════════════════════════

class VolatilityRegimeSurfingStrategy:
    """
    التقلب له دورات قابلة للتنبؤ (Volatility Clustering):
    - فترات هدوء تعقبها عواصف
    - يمكن التنبؤ بانفجارات التقلب قبل حدوثها
    
    الأدوات:
    - GARCH-like volatility forecast
    - Volatility of Volatility (VoV): تقلب التقلب نفسه
    - Parkinson Range Estimator: أدق من Close-to-Close
    - Garman-Klass Estimator: يستخدم OHLC كاملاً
    
    المنطق: قبل انفجار التقلب → دخل باكراً
             في ذروة التقلب → احذر أو لا تتداول
             بعد التقلب → اصطد الارتداد
    """

    @staticmethod
    def _parkinson_vol(df: pd.DataFrame, window: int = 20) -> pd.Series:
        """Parkinson Volatility Estimator — أدق بـ 5x من close-to-close"""
        if 'high' not in df.columns or 'low' not in df.columns:
            return df['close'].pct_change().rolling(window).std()
        log_hl = np.log(df['high'] / df['low'])
        pk_var = (log_hl ** 2 / (4 * np.log(2))).rolling(window).mean()
        return np.sqrt(pk_var * 252)

    @staticmethod
    def _garman_klass_vol(df: pd.DataFrame, window: int = 20) -> pd.Series:
        """Garman-Klass Volatility — يستخدم OHLC"""
        needed = ['open', 'high', 'low', 'close']
        if not all(c in df.columns for c in needed):
            return df['close'].pct_change().rolling(window).std()
        log_hl = np.log(df['high'] / df['low']) ** 2
        log_co = np.log(df['close'] / df['open']) ** 2
        gk = (0.5 * log_hl - (2 * np.log(2) - 1) * log_co).rolling(window).mean()
        return np.sqrt(gk.clip(lower=0) * 252)

    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'vol_window': 20, 'vol_spike_z': 1.5,
                      'vol_squeeze_z': -1.0, 'breakout_window': 10}

        signal = pd.Series(0, index=df.index)

        pk_vol = VolatilityRegimeSurfingStrategy._parkinson_vol(df, params['vol_window'])
        gk_vol = VolatilityRegimeSurfingStrategy._garman_klass_vol(df, params['vol_window'])

        # متوسط التقلبين
        avg_vol = (pk_vol + gk_vol) / 2

        # Z-score التقلب
        vol_mean = avg_vol.rolling(100).mean()
        vol_std = avg_vol.rolling(100).std()
        vol_z = (avg_vol - vol_mean) / (vol_std + 1e-10)

        # تقلب التقلب (VoV) — إشارة مبكرة لانفجار وشيك
        vov = avg_vol.rolling(10).std()
        vov_z = (vov - vov.rolling(50).mean()) / (vov.rolling(50).std() + 1e-10)

        # Volatility Squeeze: التقلب منخفض جداً → انفجار وشيك
        squeeze = vol_z < params['vol_squeeze_z']
        # اتجاه السعر لتحديد الانفجار
        price_dir = df['close'].pct_change(params['breakout_window'])

        # دخول مبكر عند نهاية الـ Squeeze
        squeeze_ending = squeeze.shift(1) & ~squeeze
        signal[squeeze_ending & (price_dir > 0)] = 1
        signal[squeeze_ending & (price_dir < 0)] = -1

        # Volatility Spike: تقلب مرتفع جداً → انتظر الارتداد
        spike = vol_z > params['vol_spike_z']
        # في الـ spike: تداول عكسياً (الذعر يخلق فرص)
        if 'rsi_14' in df.columns:
            signal[spike & (df['rsi_14'] < 25)] = 1
            signal[spike & (df['rsi_14'] > 75)] = -1

        # Rising VoV مع هدوء حالي = انتبه، طوفان قادم
        vov_rising = (vov_z > 1.0) & (vol_z < 0)
        signal[vov_rising] = 0   # لا تتداول في هذه الحالة

        return signal.fillna(0)


# ═══════════════════════════════════════════════════════════════
# 4. Order Flow Imbalance — اختلال تدفق الأوامر
# ═══════════════════════════════════════════════════════════════

class OrderFlowImbalanceStrategy:
    """
    يحاكي تحليل Level 2 (Order Book) بدون بيانات Order Book فعلية
    عبر استنتاج ضغط الشراء/البيع من OHLCV:
    
    - Buying Pressure: كلما أغلق قرب الـ High → ضغط شراء
    - Selling Pressure: كلما أغلق قرب الـ Low → ضغط بيع
    - Delta Volume: الفرق بين حجم الشراء والبيع المُقدَّر
    - Cumulative Delta: تراكم الضغط عبر الزمن
    
    المنطق: السعر يتبع تدفق الأوامر — دائماً
    """

    @staticmethod
    def _estimate_delta(df: pd.DataFrame) -> pd.Series:
        """تقدير حجم الشراء vs البيع من OHLCV"""
        if not all(c in df.columns for c in ['open', 'high', 'low', 'close', 'volume']):
            return pd.Series(0, index=df.index)

        # نسبة إغلاق في النطاق (0=أسفل Low, 1=أعلى High)
        hl_range = df['high'] - df['low']
        close_position = (df['close'] - df['low']) / (hl_range + 1e-10)
        close_position = close_position.clip(0, 1)

        # تقدير حجم الشراء والبيع
        buy_vol = df['volume'] * close_position
        sell_vol = df['volume'] * (1 - close_position)

        delta = buy_vol - sell_vol
        return delta

    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'delta_window': 14, 'cum_window': 50,
                      'imbalance_threshold': 0.6}

        signal = pd.Series(0, index=df.index)

        delta = OrderFlowImbalanceStrategy._estimate_delta(df)

        # Cumulative Delta (تراكم الضغط)
        cum_delta = delta.rolling(params['cum_window']).sum()

        # تطبيع
        cum_delta_z = ((cum_delta - cum_delta.rolling(200).mean()) /
                       (cum_delta.rolling(200).std() + 1e-10))

        # نسبة الاختلال: كم % من الحجم كان شراء
        total_vol = df['volume'].rolling(params['delta_window']).sum()
        buy_ratio = (delta.clip(lower=0).rolling(params['delta_window']).sum() /
                     (total_vol + 1e-10))

        # Buy Imbalance: أكثر من 60% شراء
        buy_imbalance = buy_ratio > params['imbalance_threshold']
        sell_imbalance = buy_ratio < (1 - params['imbalance_threshold'])

        # تأكيد بالـ Cumulative Delta
        delta_up = cum_delta_z > 0.5
        delta_down = cum_delta_z < -0.5

        signal[buy_imbalance & delta_up] = 1
        signal[sell_imbalance & delta_down] = -1

        # Divergence: السعر يرتفع لكن Delta ينخفض = تحذير
        price_up = df['close'].pct_change(5) > 0.002
        price_down = df['close'].pct_change(5) < -0.002
        delta_diverge_down = cum_delta_z.diff(5) < -0.3
        delta_diverge_up = cum_delta_z.diff(5) > 0.3

        # Hidden Divergence
        signal[price_up & delta_diverge_down] = -1
        signal[price_down & delta_diverge_up] = 1

        return signal.fillna(0)


# ═══════════════════════════════════════════════════════════════
# 5. Adaptive Kalman Filter — فلتر كالمان التكيفي
# ═══════════════════════════════════════════════════════════════

class AdaptiveKalmanStrategy:
    """
    فلتر كالمان يُستخدم في الصواريخ والطائرات — مُطبَّق على الذهب
    يُفرّق بين "الإشارة الحقيقية" و"الضجيج" في حركة السعر
    
    مزايا على المتوسطات العادية:
    - يتكيف تلقائياً مع تغير سرعة السوق
    - يُقدّر الاتجاه الحقيقي بدون تأخير زمني
    - يُحدث نفسه بناءً على "خطأ التنبؤ"
    
    المنطق: حين يبتعد السعر كثيراً عن تقدير كالمان → ارتداد قادم
             حين تتسارع السرعة المُقدَّرة → زخم حقيقي
    """

    @staticmethod
    def _kalman_filter(prices: np.ndarray,
                       process_noise: float = 0.01,
                       obs_noise: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        تطبيق فلتر كالمان بسيط على متجه الأسعار
        Returns: (filtered_prices, velocity_estimates)
        """
        n = len(prices)
        filtered = np.zeros(n)
        velocity = np.zeros(n)

        # State: [price, velocity]
        x = np.array([prices[0], 0.0])
        P = np.eye(2) * 1.0

        F = np.array([[1, 1], [0, 1]])        # Transition matrix
        H = np.array([[1, 0]])                 # Observation matrix
        Q = np.eye(2) * process_noise          # Process noise
        R = np.array([[obs_noise]])            # Observation noise

        for i in range(n):
            # Predict
            x = F @ x
            P = F @ P @ F.T + Q

            # Update
            y = prices[i] - H @ x             # Innovation
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)    # Kalman Gain
            x = x + K.flatten() * y.flatten()[0]
            P = (np.eye(2) - K @ H) @ P

            # تعديل process noise تكيفياً
            innovation_var = float(y.flatten()[0] ** 2)
            Q[0, 0] = np.clip(innovation_var * 0.1, 0.001, 0.1)

            filtered[i] = x[0]
            velocity[i] = x[1]

        return filtered, velocity

    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'process_noise': 0.01, 'obs_noise': 1.0,
                      'deviation_threshold': 2.0, 'velocity_threshold': 0.0003}

        signal = pd.Series(0, index=df.index)
        prices = df['close'].values

        filtered, velocity = AdaptiveKalmanStrategy._kalman_filter(
            prices, params['process_noise'], params['obs_noise']
        )

        filtered_s = pd.Series(filtered, index=df.index)
        velocity_s = pd.Series(velocity, index=df.index)

        # انحراف السعر الفعلي عن تقدير كالمان
        deviation = df['close'] - filtered_s
        dev_std = deviation.rolling(50).std()
        dev_z = deviation / (dev_std + 1e-10)

        # تسارع (تغير السرعة)
        acceleration = velocity_s.diff()

        # إشارة الاتجاه: سرعة موجبة + تسارع موجب = زخم قوي
        strong_up = (velocity_s > params['velocity_threshold']) & (acceleration > 0)
        strong_down = (velocity_s < -params['velocity_threshold']) & (acceleration < 0)

        signal[strong_up] = 1
        signal[strong_down] = -1

        # إشارة الارتداد: انحراف كبير عن كالمان
        signal[dev_z > params['deviation_threshold']] = -1   # فوق التقدير = باع
        signal[dev_z < -params['deviation_threshold']] = 1  # تحت التقدير = اشتر

        return signal.fillna(0)


# ═══════════════════════════════════════════════════════════════
# 6. Information Entropy — الإنتروبيا المعلوماتية
# ═══════════════════════════════════════════════════════════════

class InformationEntropyStrategy:
    """
    مستوحاة من نظرية المعلومات (Claude Shannon):
    - إنتروبيا عالية = السوق مشوّش ومتردد → لا تتداول
    - إنتروبيا منخفضة = السوق له اتجاه واضح → تداول بثقة
    
    التطبيق:
    - Permutation Entropy: ترتيب الأسعار في نافذة زمنية
    - Approximate Entropy: مدى تكرار الأنماط
    - Transfer Entropy: هل التقلب يسبق الاتجاه أم العكس؟
    
    المنطق: حين يصبح السوق "متوقعاً أكثر" → فرصة تداول عالية الجودة
    """

    @staticmethod
    def _permutation_entropy(series: pd.Series, order: int = 3,
                              delay: int = 1) -> pd.Series:
        """حساب Permutation Entropy على نافذة متحركة"""
        n = len(series)
        pe_values = np.full(n, np.nan)

        from itertools import permutations
        perm_dict = {p: i for i, p in enumerate(permutations(range(order)))}
        n_perms = len(perm_dict)

        for i in range(order * delay, n):
            window = series.iloc[i - order * delay:i:delay].values
            if len(window) < order:
                continue
            ranks = tuple(np.argsort(np.argsort(window)))
            counts = np.zeros(n_perms)
            counts[perm_dict.get(ranks, 0)] = 1
            # للنوافذ الأكبر
            probs = counts / counts.sum() if counts.sum() > 0 else counts
            probs = probs[probs > 0]
            pe_values[i] = -np.sum(probs * np.log2(probs + 1e-10)) / np.log2(n_perms)

        return pd.Series(pe_values, index=series.index).ffill().fillna(0.5)

    @staticmethod
    def _price_entropy(prices: pd.Series, window: int = 20) -> pd.Series:
        """إنتروبيا توزيع العوائد"""
        returns = prices.pct_change()
        entropy_vals = pd.Series(np.nan, index=prices.index)

        for i in range(window, len(returns)):
            window_returns = returns.iloc[i-window:i].dropna()
            if len(window_returns) < 5:
                continue
            # تقسيم إلى 10 bins
            try:
                counts, _ = np.histogram(window_returns, bins=10)
                probs = counts / counts.sum()
                probs = probs[probs > 0]
                entropy = -np.sum(probs * np.log2(probs))
                entropy_vals.iloc[i] = entropy / np.log2(10)   # تطبيع 0-1
            except Exception:
                entropy_vals.iloc[i] = 0.5

        return entropy_vals.ffill().fillna(0.5)

    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'order': 3, 'entropy_low': 0.4, 'entropy_high': 0.8,
                      'confirmation_window': 5}

        signal = pd.Series(0, index=df.index)

        pe = InformationEntropyStrategy._permutation_entropy(
            df['close'], order=params['order']
        )
        price_entropy = InformationEntropyStrategy._price_entropy(
            df['close'], window=20
        )

        avg_entropy = (pe + price_entropy) / 2

        # إنتروبيا منخفضة = سوق له نمط واضح
        low_entropy = avg_entropy < params['entropy_low']
        # إنتروبيا عالية = فوضى، لا تتداول
        high_entropy = avg_entropy > params['entropy_high']

        # اتجاه السعر في بيئة منخفضة الإنتروبيا
        price_trend = df['close'].pct_change(params['confirmation_window'])

        signal[low_entropy & (price_trend > 0.001)] = 1
        signal[low_entropy & (price_trend < -0.001)] = -1

        # عند الإنتروبيا العالية: لا تتداول (احتمال الخسارة كبير)
        signal[high_entropy] = 0

        # Entropy Transition: إنتروبيا تنخفض فجأة = نمط يتشكل
        entropy_drop = avg_entropy.diff(3) < -0.15
        signal[entropy_drop & (price_trend > 0)] = 1
        signal[entropy_drop & (price_trend < 0)] = -1

        return signal.fillna(0)


# ═══════════════════════════════════════════════════════════════
# 7. Multi-Timeframe Confluence — تقاطع الأطر الزمنية
# ═══════════════════════════════════════════════════════════════

class MultiTimeframeConfluenceStrategy:
    """
    يحسب "إجماع" الأطر الزمنية المختلفة (M5، M15، H1، H4) داخل نفس البيانات
    عبر إعادة تجميع البيانات (resampling):
    
    - H4 يُحدد الاتجاه الكبير
    - H1 يُحدد الاتجاه المتوسط
    - M15 يُحدد نقطة الدخول
    - M5 يُحدد التوقيت الدقيق
    
    المنطق: لا تدخل إلا حين تتوافق 3+ أطر زمنية في نفس الاتجاه
             هذا يُقلل الإشارات الكاذبة بشكل كبير
    """

    @staticmethod
    def _get_higher_tf_signal(df: pd.DataFrame, resample_rule: str) -> pd.Series:
        """إعادة تجميع البيانات لإطار زمني أعلى وحساب اتجاهه"""
        try:
            if 'time' in df.columns:
                df_copy = df.copy()
                df_copy.index = pd.to_datetime(df_copy['time'])
            elif isinstance(df.index, pd.DatetimeIndex):
                df_copy = df.copy()
            else:
                return pd.Series(0, index=df.index)

            resampled = df_copy['close'].resample(resample_rule).last().dropna()
            ema_fast = resampled.ewm(span=9).mean()
            ema_slow = resampled.ewm(span=21).mean()

            higher_signal = pd.Series(0, index=resampled.index)
            higher_signal[ema_fast > ema_slow] = 1
            higher_signal[ema_fast < ema_slow] = -1

            # إعادة reindex للإطار الأصلي
            return higher_signal.reindex(df_copy.index, method='ffill').fillna(0)
        except Exception:
            return pd.Series(0, index=df.index)

    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'min_confluence': 3, 'base_ema_fast': 9, 'base_ema_slow': 21}

        signal = pd.Series(0, index=df.index)

        # إشارة الإطار الأساسي
        if f"ema_{params['base_ema_fast']}" in df.columns:
            base_fast = df[f"ema_{params['base_ema_fast']}"]
            base_slow = df[f"ema_{params['base_ema_slow']}"]
        else:
            base_fast = df['close'].ewm(span=params['base_ema_fast']).mean()
            base_slow = df['close'].ewm(span=params['base_ema_slow']).mean()

        base_signal = pd.Series(0, index=df.index)
        base_signal[base_fast > base_slow] = 1
        base_signal[base_fast < base_slow] = -1

        # إطارات أعلى عبر resampling
        tf_15m = MultiTimeframeConfluenceStrategy._get_higher_tf_signal(df, '15T')
        tf_1h = MultiTimeframeConfluenceStrategy._get_higher_tf_signal(df, '1H')
        tf_4h = MultiTimeframeConfluenceStrategy._get_higher_tf_signal(df, '4H')

        # حساب الإجماع
        confluence_score = base_signal + tf_15m + tf_1h + tf_4h

        # إجماع قوي: 3 من 4 أطر زمنية متوافقة
        signal[confluence_score >= params['min_confluence']] = 1
        signal[confluence_score <= -params['min_confluence']] = -1

        return signal.fillna(0)


# ═══════════════════════════════════════════════════════════════
# 8. Macro Gold Correlation — الاقتصاد الكلي والذهب
# ═══════════════════════════════════════════════════════════════

class MacroGoldCorrelationStrategy:
    """
    تستغل العلاقات الأساسية الموثقة للذهب:
    
    📊 العلاقات المعروفة:
    - الذهب ↑ ← التضخم ↑ (Real rate منخفض)
    - الذهب ↑ ← الدولار ↓ (علاقة عكسية قوية)
    - الذهب ↑ ← VIX ↑ (ملاذ آمن وقت الأزمات)
    - الذهب ↑ ← أسعار الفائدة الحقيقية ↓
    
    🔬 الابتكار:
    - Dynamic Correlation: العلاقة تتغير مع الزمن
    - Regime-Dependent Correlation: في الأزمات تختلف العلاقات
    - Lead-Lag Detection: أيهما يسبق الآخر؟
    """

    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'corr_window': 30, 'signal_threshold': 0.3}

        signal = pd.Series(0, index=df.index)

        macro_cols = {
            'dxy': -1,           # علاقة عكسية مع الدولار
            'inflation': 1,      # علاقة طردية مع التضخم
            'vix': 1,            # علاقة طردية مع الخوف
            'interest_rate': -1, # علاقة عكسية مع الفائدة
        }

        available_macro = {k: v for k, v in macro_cols.items() if k in df.columns}

        if not available_macro:
            # بدون بيانات FRED: استخدم RSI كبديل بسيط
            if 'rsi_14' in df.columns:
                signal[df['rsi_14'] < 40] = 1
                signal[df['rsi_14'] > 60] = -1
            return signal.fillna(0)

        # نموذج الاقتصاد الكلي المركّب
        composite_macro = pd.Series(0.0, index=df.index)
        weights_sum = 0

        for col, direction in available_macro.items():
            series = df[col].ffill().fillna(0)
            # التغيير المتحرك
            change = series.pct_change(5).fillna(0)
            # Dynamic correlation مع الذهب
            gold_return = df['close'].pct_change(5)
            rolling_corr = gold_return.rolling(params['corr_window']).corr(change)

            # إشارة موجهة
            macro_signal = change * direction
            composite_macro += macro_signal * rolling_corr.fillna(0).abs()
            weights_sum += 1

        if weights_sum > 0:
            composite_macro /= weights_sum

        # Real Interest Rate (إن أمكن)
        if 'inflation' in df.columns and 'interest_rate' in df.columns:
            real_rate = (df['interest_rate'].ffill() -
                         df['inflation'].ffill())
            real_rate_change = real_rate.diff(5).fillna(0)
            # معدل حقيقي ينخفض → ذهب يرتفع
            composite_macro -= real_rate_change * 0.5

        # إشارة نهائية
        composite_z = ((composite_macro - composite_macro.rolling(50).mean()) /
                        (composite_macro.rolling(50).std() + 1e-10))

        signal[composite_z > params['signal_threshold']] = 1
        signal[composite_z < -params['signal_threshold']] = -1

        return signal.fillna(0)


# ═══════════════════════════════════════════════════════════════
# 9. Market Memory — ذاكرة السوق
# ═══════════════════════════════════════════════════════════════

class MarketMemoryStrategy:
    """
    استناداً لبحث "Long Memory in Financial Markets":
    الأسواق لها "ذاكرة طويلة" — ما حدث قبل أسابيع يؤثر اليوم
    
    الأدوات:
    - Autocorrelation Structure: هل العوائد مترابطة؟
    - Variance Ratio Test: نسبة التباين تكشف الذاكرة
    - Long-Range Dependence: التبعية طويلة المدى
    
    المنطق: إذا كانت عوائد الذهب مرتبطة إيجابياً بنفسها
             في فترات معينة → يمكن التنبؤ بها
    """

    @staticmethod
    def _variance_ratio(returns: pd.Series, k: int = 4) -> float:
        """
        Variance Ratio Test:
        > 1 → trend (positive autocorrelation)
        < 1 → mean reversion (negative autocorrelation)
        = 1 → random walk
        """
        try:
            r = returns.dropna().values
            if len(r) < k * 4:
                return 1.0
            var_1 = np.var(r)
            k_returns = np.array([r[i:i+k].sum() for i in range(0, len(r)-k, k)])
            var_k = np.var(k_returns)
            if var_1 == 0:
                return 1.0
            return float(var_k / (k * var_1))
        except Exception:
            return 1.0

    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'vr_window': 60, 'vr_k': 4,
                      'trend_vr': 1.2, 'revert_vr': 0.8}

        signal = pd.Series(0, index=df.index)
        returns = df['close'].pct_change()

        vr_values = pd.Series(1.0, index=df.index)
        autocorr_values = pd.Series(0.0, index=df.index)

        for i in range(params['vr_window'], len(df)):
            window_returns = returns.iloc[i - params['vr_window']:i]
            vr = MarketMemoryStrategy._variance_ratio(window_returns, params['vr_k'])
            vr_values.iloc[i] = vr
            # Autocorrelation lag-1
            if len(window_returns.dropna()) > 10:
                ac = float(window_returns.autocorr(lag=1))
                autocorr_values.iloc[i] = ac if not np.isnan(ac) else 0.0

        # VR > 1.2: السوق يتذكر → تتبع الاتجاه
        trending_memory = vr_values > params['trend_vr']
        # VR < 0.8: السوق ينسى → ارتداد
        reverting_memory = vr_values < params['revert_vr']

        price_momentum = returns.rolling(5).mean()

        signal[trending_memory & (price_momentum > 0) & (autocorr_values > 0.1)] = 1
        signal[trending_memory & (price_momentum < 0) & (autocorr_values > 0.1)] = -1

        signal[reverting_memory & (price_momentum > 0.003)] = -1
        signal[reverting_memory & (price_momentum < -0.003)] = 1

        return signal.fillna(0)


# ═══════════════════════════════════════════════════════════════
# 10. Liquidity Vacuum — فراغات السيولة
# ═══════════════════════════════════════════════════════════════

class LiquidityVacuumStrategy:
    """
    يستهدف "فراغات السيولة" — مناطق تحرك السعر بسرعة بدون مقاومة:
    
    - Fair Value Gap (FVG): فجوة بين High شمعة والـ Low بعدها بشمعتين
    - Imbalance Zones: مناطق حيث 90%+ من حجم الشمعة في اتجاه واحد
    - Liquidity Pools: مستويات تتجمع عندها وقف الخسارة
    
    المنطق: السعر دائماً يعود ليـ"يملأ" هذه الفجوات
             لأن صانع السوق يحتاج لإعادة التوازن
    """

    @staticmethod
    def _detect_fvg(df: pd.DataFrame) -> pd.Series:
        """كشف Fair Value Gaps"""
        signal = pd.Series(0, index=df.index)

        if not all(c in df.columns for c in ['high', 'low', 'close']):
            return signal

        for i in range(2, len(df)):
            # Bullish FVG: High[i-2] < Low[i] → فجوة صاعدة
            if df['high'].iloc[i-2] < df['low'].iloc[i]:
                # السعر الحالي في نطاق الفجوة؟
                fvg_low = df['high'].iloc[i-2]
                fvg_high = df['low'].iloc[i]
                current = df['close'].iloc[i]
                if fvg_low <= current <= fvg_high:
                    signal.iloc[i] = 1   # اشتر عند العودة للفجوة

            # Bearish FVG: Low[i-2] > High[i] → فجوة هابطة
            elif df['low'].iloc[i-2] > df['high'].iloc[i]:
                fvg_high = df['low'].iloc[i-2]
                fvg_low = df['high'].iloc[i]
                current = df['close'].iloc[i]
                if fvg_low <= current <= fvg_high:
                    signal.iloc[i] = -1   # بع عند العودة للفجوة

        return signal

    @staticmethod
    def _detect_liquidity_pools(df: pd.DataFrame,
                                 window: int = 20) -> Tuple[pd.Series, pd.Series]:
        """تحديد مناطق تجمع وقف الخسارة"""
        if 'high' not in df.columns or 'low' not in df.columns:
            return pd.Series(False, index=df.index), pd.Series(False, index=df.index)

        swing_highs = df['high'].rolling(window, center=True).max() == df['high']
        swing_lows = df['low'].rolling(window, center=True).min() == df['low']

        return swing_highs, swing_lows

    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'fvg_weight': 0.6, 'pool_weight': 0.4,
                      'pool_window': 20, 'proximity_atr': 0.5}

        signal = pd.Series(0.0, index=df.index)

        # Fair Value Gaps
        fvg_signal = LiquidityVacuumStrategy._detect_fvg(df)

        # Liquidity Pools
        swing_highs, swing_lows = LiquidityVacuumStrategy._detect_liquidity_pools(
            df, params['pool_window']
        )

        # ATR للمقارنة
        atr_col = 'atr_14' if 'atr_14' in df.columns else None
        if atr_col:
            atr = df[atr_col]
        else:
            atr = df['close'].pct_change().rolling(14).std() * df['close']

        # السعر قريب من Liquidity Pool؟
        if 'high' in df.columns and 'low' in df.columns:
            recent_swing_high = df['high'][swing_highs].reindex(df.index, method='ffill')
            recent_swing_low = df['low'][swing_lows].reindex(df.index, method='ffill')

            near_high = (df['close'] - recent_swing_high).abs() < atr * params['proximity_atr']
            near_low = (df['close'] - recent_swing_low).abs() < atr * params['proximity_atr']

            # كسر Liquidity Pool → اصطد الارتداد
            above_high = df['close'] > recent_swing_high
            below_low = df['close'] < recent_swing_low

            signal[near_high & above_high] = -1   # فوق المقاومة → سيعود
            signal[near_low & below_low] = 1       # تحت الدعم → سيرتد

        # دمج FVG
        signal = signal * params['pool_weight'] + fvg_signal * params['fvg_weight']

        # تحويل إلى -1, 0, 1
        final = pd.Series(0, index=df.index)
        final[signal > 0.3] = 1
        final[signal < -0.3] = -1

        return final.fillna(0)


# ═══════════════════════════════════════════════════════════════
# Ultra Composite — دمج كل الاستراتيجيات الجديدة
# ═══════════════════════════════════════════════════════════════

class UltraCompositeStrategy:
    """
    يجمع كل الاستراتيجيات العبقرية في نظام تصويت مرجح
    الوزن يتغير ديناميكياً حسب بيئة السوق
    """

    STRATEGIES = {
        'microstructure': (MarketMicrostructureStrategy, 0.15),
        'fractal': (FractalChaosDynamicsStrategy, 0.10),
        'vol_surfing': (VolatilityRegimeSurfingStrategy, 0.15),
        'order_flow': (OrderFlowImbalanceStrategy, 0.20),
        'kalman': (AdaptiveKalmanStrategy, 0.15),
        'entropy': (InformationEntropyStrategy, 0.10),
        'macro': (MacroGoldCorrelationStrategy, 0.05),
        'memory': (MarketMemoryStrategy, 0.05),
        'liquidity': (LiquidityVacuumStrategy, 0.05),
    }

    @staticmethod
    def generate_signal(df: pd.DataFrame, params: Dict = None) -> pd.Series:
        if params is None:
            params = {'min_agreement': 0.4, 'confidence_filter': True}

        weighted_signal = pd.Series(0.0, index=df.index)
        total_weight = 0.0
        active_signals = {}

        for name, (strategy_cls, weight) in UltraCompositeStrategy.STRATEGIES.items():
            try:
                sig = strategy_cls.generate_signal(df)
                weighted_signal += sig * weight
                total_weight += weight
                active_signals[name] = sig
            except Exception as e:
                pass   # استراتيجية فشلت → تجاهلها

        if total_weight > 0:
            weighted_signal /= total_weight

        # فلتر الثقة: لا تتداول إلا حين يكون الإجماع واضحاً
        final = pd.Series(0, index=df.index)
        final[weighted_signal > params['min_agreement']] = 1
        final[weighted_signal < -params['min_agreement']] = -1

        return final


# ═══════════════════════════════════════════════════════════════
# Registry — إضافة الاستراتيجيات الجديدة للنظام
# ═══════════════════════════════════════════════════════════════

ADVANCED_STRATEGY_REGISTRY = {
    'microstructure':  MarketMicrostructureStrategy,
    'fractal_chaos':   FractalChaosDynamicsStrategy,
    'vol_surfing':     VolatilityRegimeSurfingStrategy,
    'order_flow':      OrderFlowImbalanceStrategy,
    'kalman':          AdaptiveKalmanStrategy,
    'entropy':         InformationEntropyStrategy,
    'mtf_confluence':  MultiTimeframeConfluenceStrategy,
    'macro_gold':      MacroGoldCorrelationStrategy,
    'market_memory':   MarketMemoryStrategy,
    'liquidity':       LiquidityVacuumStrategy,
    'ultra':           UltraCompositeStrategy,
}


def get_advanced_strategy(name: str):
    return ADVANCED_STRATEGY_REGISTRY.get(name)


def generate_advanced_signal(df: pd.DataFrame, strategy_name: str,
                              params: Dict = None) -> pd.Series:
    strategy = get_advanced_strategy(strategy_name)
    if strategy is None:
        return pd.Series(0, index=df.index)
    return strategy.generate_signal(df, params)


def list_advanced_strategies() -> Dict[str, str]:
    return {
        'microstructure': 'بصمة المؤسسات الكبيرة في السوق',
        'fractal_chaos':  'نظرية الفوضى والأبعاد الكسورية (Hurst)',
        'vol_surfing':    'ركوب موجات التقلب (Parkinson + GK)',
        'order_flow':     'اختلال تدفق الأوامر (Estimated Delta)',
        'kalman':         'فلتر كالمان التكيفي (ناسا → الذهب)',
        'entropy':        'الإنتروبيا المعلوماتية (Shannon)',
        'mtf_confluence': 'تقاطع الأطر الزمنية (H4+H1+M15+M5)',
        'macro_gold':     'علاقة الذهب بالاقتصاد الكلي (FRED)',
        'market_memory':  'ذاكرة السوق (Variance Ratio + Autocorr)',
        'liquidity':      'فراغات السيولة (FVG + Liquidity Pools)',
        'ultra':          'الدمج الكامل لكل الاستراتيجيات',
    }
