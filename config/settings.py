import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent.parent

load_dotenv(BASE_DIR / ".env")

class Settings:
    PROJECT_NAME = "Gold Trading Bot"
    VERSION = "1.0.0"
    DEBUG = os.getenv("DEBUG", "True").lower() == "true"
    
    DATA_DIR = BASE_DIR / "data"
    CACHE_DIR = DATA_DIR / "cache"
    DB_PATH = DATA_DIR / "trading.db"
    
    SYMBOLS = ["XAUUSD", "GOLD", "XAUUSDm"]
    DEFAULT_TIMEFRAME = "M5"
    TIMEFRAMES = ["M1", "M5", "M15", "M30", "H1", "H4", "D1"]
    
    MT5_ENABLED = os.getenv("MT5_ENABLED", "False").lower() == "true"
    MT5_LOGIN = int(os.getenv("MT5_LOGIN", "0"))
    MT5_PASSWORD = os.getenv("MT5_PASSWORD", "")
    MT5_SERVER = os.getenv("MT5_SERVER", "")
    
    TELEGRAM_ENABLED = os.getenv("TELEGRAM_ENABLED", "False").lower() == "true"
    TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
    TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
    
    RISK_PER_TRADE = float(os.getenv("RISK_PER_TRADE", "0.01"))   # 1% — آمن لـ XAUUSD
    MAX_DAILY_LOSS = float(os.getenv("MAX_DAILY_LOSS", "0.03"))   # 3% يومياً
    MAX_DRAWDOWN   = float(os.getenv("MAX_DRAWDOWN",   "0.12"))   # 12% drawdown max

    INITIAL_CAPITAL = float(os.getenv("INITIAL_CAPITAL", "10000"))
    LEVERAGE = int(os.getenv("LEVERAGE", "100"))

    # ── Spread الحقيقي للبروكر ────────────────────────────────
    # XAUUSD: 1 pip = $0.1 per 0.01 lot = $1 per 0.1 lot
    SPREAD_PIPS_MIN  = float(os.getenv("SPREAD_PIPS_MIN",  "8.0"))   # أدنى spread
    SPREAD_PIPS_MAX  = float(os.getenv("SPREAD_PIPS_MAX",  "20.0"))  # أعلى spread (volatile)
    SPREAD_PIPS_AVG  = float(os.getenv("SPREAD_PIPS_AVG",  "12.0"))  # متوسط للـ backtest

    # ── فلاتر Execution Edge لـ M5 مع spread عالي ────────────
    # ATR_SPREAD_RATIO: ATR يجب أن يكون X أضعاف السبريد للدخول
    # مثال: spread=12pip → ATR يجب فوق 12×3.5=42 pip
    ATR_SPREAD_RATIO    = float(os.getenv("ATR_SPREAD_RATIO",    "3.5"))
    # TP minimum = spread × TP_SPREAD_MULT → نضمن RR حقيقي بعد التكاليف
    TP_SPREAD_MULT      = float(os.getenv("TP_SPREAD_MULT",      "4.0"))
    # SL minimum = spread × SL_SPREAD_MULT → SL لا يكون أصغر من التكلفة
    SL_SPREAD_MULT      = float(os.getenv("SL_SPREAD_MULT",      "2.5"))
    # Confidence minimum عند spread عالي (>15 pip) — نرفع العتبة
    MIN_CONF_HIGH_SPREAD = float(os.getenv("MIN_CONF_HIGH_SPREAD", "0.62"))
    MIN_CONF_LOW_SPREAD  = float(os.getenv("MIN_CONF_LOW_SPREAD",  "0.52"))

    # ── جلسات التداول المسموحة (UTC) ─────────────────────────
    # London + NY overlap: 12:00-17:00 UTC → أفضل سيولة وأقل spread
    # London open: 07:00-10:00 UTC → حركة قوية
    # نتجنب: Asian session (21:00-06:00 UTC) → spread يرتفع لـ 20 pip
    TRADING_SESSIONS = [
        (7,  10),   # London open
        (12, 17),   # London/NY overlap — الأفضل
    ]
    # True = فقط في الجلسات المحددة | False = طوال اليوم
    SESSION_FILTER_ENABLED = os.getenv("SESSION_FILTER_ENABLED", "True").lower() == "true"

    # ── ATR multipliers لـ SL/TP ─────────────────────────────
    SL_ATR_MULT = float(os.getenv("SL_ATR_MULT", "2.5"))   # SL = ATR × 2.5
    TP_ATR_MULT = float(os.getenv("TP_ATR_MULT", "4.0"))   # TP = ATR × 4.0  → RR=1.6
    # على M5 مع 12 pip avg spread:
    #   ATR=50pip → SL=125pip, TP=200pip → بعد spread الصافي RR > 1.5
    
    BACKTEST_START_DATE = "2020-01-01"
    BACKTEST_END_DATE = "2024-12-31"
    
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE = BASE_DIR / "logs" / "trading.log"

settings = Settings()


def validate_settings():
    """
    يتحقق من المفاتيح المطلوبة عند البدء
    يُرسل تحذيرات واضحة بدل فشل مربك لاحقاً
    """
    import logging
    log = logging.getLogger('config.settings')
    warnings_list = []

    if settings.MT5_ENABLED:
        if settings.MT5_LOGIN == 0:
            warnings_list.append("MT5_LOGIN is 0 — set your account number in .env")
        if not settings.MT5_PASSWORD:
            warnings_list.append("MT5_PASSWORD is empty — set it in .env")
        if not settings.MT5_SERVER:
            warnings_list.append("MT5_SERVER is empty — set broker server in .env")

    if settings.TELEGRAM_ENABLED:
        if not settings.TELEGRAM_BOT_TOKEN:
            warnings_list.append("TELEGRAM_BOT_TOKEN is empty — set it in .env")
        if not settings.TELEGRAM_CHAT_ID:
            warnings_list.append("TELEGRAM_CHAT_ID is empty — set it in .env")

    if settings.RISK_PER_TRADE > 0.05:
        warnings_list.append(f"RISK_PER_TRADE={settings.RISK_PER_TRADE:.0%} is HIGH — recommended max 2%")
    if settings.MAX_DRAWDOWN > 0.25:
        warnings_list.append(f"MAX_DRAWDOWN={settings.MAX_DRAWDOWN:.0%} is very HIGH")

    for w in warnings_list:
        log.warning(f"⚠️  Config Warning: {w}")

    if warnings_list:
        log.warning(f"Found {len(warnings_list)} config issue(s). Bot will continue but may fail later.")

    return len(warnings_list) == 0
