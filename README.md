# 🥇 Gold AI Trading Bot v3.0

بوت تداول ذهب احترافي مبني بالذكاء الاصطناعي — جاهز للتداول الحقيقي عبر MetaTrader 5.

---

## 🚀 التشغيل السريع

### 1. تثبيت المكتبات
```bash
pip install -r requirements.txt
```

### 2. إعداد الـ .env
```bash
cp .env.example .env
# عدّل MT5_LOGIN / MT5_PASSWORD / MT5_SERVER / TELEGRAM_BOT_TOKEN
```

### 3. اختبار كل شيء
```bash
python tests/test_all.py
```

### 4. Backtest أولاً (مطلوب قبل Live)
```bash
python main.py backtest --strategy ultra --timeframe M5
```

### 5. Validation
```bash
python main.py validate
```

### 6. Live (بعد التحقق من النتائج)
```bash
python main.py live --strategy ultra
# أو مباشرة:
python gold_trading_bot.py
```

### 7. Dashboard
```bash
streamlit run monitoring/dashboard.py
```

---

## 🏗️ هيكل النظام

```
bot/
├── gold_trading_bot.py      # نقطة الدخول الرئيسية للـ Live
├── main.py                  # CLI: backtest / live / validate / sweep
├── config/
│   ├── settings.py          # كل الإعدادات + validate_settings()
│   └── constants.py         # ثوابت النظام
├── execution/
│   ├── executor.py          # دورة التنفيذ + Risk + CircuitBreaker
│   ├── mt5_connector.py     # اتصال MT5 مع Reconnect
│   └── order_manager.py     # إرسال/إغلاق الأوامر
├── portfolio/
│   ├── risk_manager.py      # RiskManager singleton مركزي ✅
│   ├── engine.py            # PortfolioEngine (يستخدم risk_manager مشترك)
│   └── position_sizing.py   # حساب حجم المركز
├── strategies/
│   ├── templates.py         # 5 استراتيجيات أساسية
│   └── advanced_strategies.py # 10 استراتيجيات AI متقدمة
├── features/
│   └── factory.py           # مؤشرات تقنية + إحصائية
├── meta_ai/
│   ├── online_learning.py   # تعلم مستمر (SGD, PA, GaussianNB)
│   ├── self_evolving.py     # نظام التطور الذاتي
│   ├── ensemble_learning.py # Ensemble Models
│   └── regime_classifier.py # HMM Regime Detection
├── backtesting/
│   ├── engine.py            # Backtest بدون Lookahead Bias ✅
│   └── realistic_engine.py  # Backtest واقعي (spread+commission+swap)
├── validation/
│   └── pipeline.py          # IS/OOS + Walk-Forward + Monte Carlo ✅
├── monitoring/
│   └── dashboard.py         # Streamlit Dashboard مع Auto-Refresh ✅
├── utils/
│   ├── database.py          # SQLite: trades, equity, signals ✅
│   ├── logger.py            # Logging
│   └── notifications.py     # Telegram alerts
└── tests/
    └── test_all.py          # 46 unit tests ✅
```

---

## ⚠️ تحذيرات قبل التداول الحقيقي

1. **ابدأ بـ Demo Account** — 30 يوم على الأقل
2. **RISK_PER_TRADE=0.005** (0.5%) في البداية
3. **MAX_DAILY_LOSS=0.03** (3%) حد يومي محافظ
4. **شغّل Backtest Realistic** أولاً وتحقق من Sharpe > 1.0
5. **تأكد من نتائج Validation** — لا Overfitting

---

## 📊 ما يراقبه البوت تلقائياً

| الحماية | القيمة الافتراضية |
|---------|------------------|
| Daily Loss Limit | 5% |
| Max Drawdown | 15% |
| Circuit Breaker | 5 أخطاء متتالية → 5 دقائق وقف |
| Max Daily Trades | 20 صفقة |
| Signal Cooldown | 60 ثانية بين الإشارات |
| MT5 Reconnect | تلقائي مع backoff تدريجي |

---

## 🔧 الإصلاحات في v3.0

- ✅ RiskManager singleton مشترك — لا تكرار في تتبع رأس المال
- ✅ Position Size يُمرَّر صراحةً لـ portfolio
- ✅ close_position يُحسب PnL فقط بعد تأكيد نجاح الأمر
- ✅ Backtesting بدون Lookahead Bias
- ✅ Commission صحيح عند تغيير المركز فقط
- ✅ XAUUSD Lot Size صحيح (0.01-100 lots)
- ✅ hours_held يستخدم total_seconds()
- ✅ Database schema كامل مع protection من SQL injection
- ✅ Overfitting detection في Validation
- ✅ Dashboard مع auto-refresh و circuit breaker status
- ✅ process_bar بـ signature الصحيح
- ✅ validate_settings() عند البدء
- ✅ 46/46 unit tests
