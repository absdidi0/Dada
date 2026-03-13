import requests
from typing import Optional
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class TelegramAlerts:
    def __init__(self, bot_token: str = None, chat_id: str = None):
        self.bot_token = bot_token or settings.TELEGRAM_BOT_TOKEN
        self.chat_id = chat_id or settings.TELEGRAM_CHAT_ID
        self.enabled = settings.TELEGRAM_ENABLED and bool(self.bot_token) and bool(self.chat_id)
    
    def send_message(self, message: str) -> bool:
        if not self.enabled:
            return False
        
        try:
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            
            data = {
                'chat_id': self.chat_id,
                'text': message,
                'parse_mode': 'HTML'
            }
            
            response = requests.post(url, data=data, timeout=10)
            
            if response.status_code == 200:
                logger.info(f"Telegram message sent: {message[:50]}...")
                return True
            else:
                logger.error(f"Telegram error: {response.text}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to send Telegram message: {e}")
            return False
    
    def send_trade_alert(self, side: str, symbol: str, price: float, 
                        volume: float = None, pnl: float = None):
        if volume:
            message = f"🟢 <b>Opened {side.upper()}</b>\n{symbol}\nPrice: ${price:.2f}\nVolume: {volume:.2f}"
        elif pnl:
            message = f"🔴 <b>Closed {symbol}</b>\nP&L: ${pnl:.2f}"
        else:
            message = f"📊 <b>Trade Signal</b>\n{symbol}\nSignal: {side}\nPrice: ${price:.2f}"
        
        return self.send_message(message)
    
    def send_risk_alert(self, alert_type: str, value: float):
        messages = {
            'daily_loss': f"⚠️ <b>Daily Loss Limit</b>\nLoss: {value:.2%}",
            'drawdown': f"⚠️ <b>Max Drawdown</b>\nDrawdown: {value:.2%}",
            'margin_call': f"🔴 <b>Margin Call Warning</b>\nMargin: {value:.2%}",
        }
        
        message = messages.get(alert_type, f"⚠️ <b>Alert</b>\n{alert_type}: {value}")
        
        return self.send_message(message)
    
    def send_system_alert(self, event: str, details: str = ""):
        message = f"🔔 <b>System {event}</b>\n{details}"
        
        return self.send_message(message)


def send_telegram_message(message: str) -> bool:
    alerts = TelegramAlerts()
    return alerts.send_message(message)


def send_trade_alert(side: str, symbol: str, price: float, 
                    volume: float = None, pnl: float = None) -> bool:
    alerts = TelegramAlerts()
    return alerts.send_trade_alert(side, symbol, price, volume, pnl)


def send_risk_alert(alert_type: str, value: float) -> bool:
    alerts = TelegramAlerts()
    return alerts.send_risk_alert(alert_type, value)


alerts = TelegramAlerts()
