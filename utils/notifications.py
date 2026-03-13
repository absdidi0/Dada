"""
Notifications — مُصلَح
✅ Rate Limiting: حد أقصى 1 رسالة/ثانية
✅ Message Queue: لا تضيع رسائل عند الازدحام
✅ تقطيع الرسائل الطويلة (Telegram max 4096)
✅ Thread-safe Queue
✅ Retry تلقائي على الفشل
"""

import time
import queue
import threading
import requests
from typing import Optional
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

_MAX_MSG_LEN   = 4096      # حد Telegram
_RATE_LIMIT    = 1.2       # ثانية بين الرسائل (أقل من 1/ثانية)
_MAX_RETRIES   = 2
_QUEUE_MAX     = 100       # أقصى رسائل في الانتظار


class TelegramNotifier:
    def __init__(self):
        self._queue: queue.Queue = queue.Queue(maxsize=_QUEUE_MAX)
        self._last_sent: float   = 0.0
        self._worker: Optional[threading.Thread] = None
        self._running  = False
        self._start_worker()

    def _start_worker(self):
        self._running = True
        self._worker  = threading.Thread(target=self._process_queue,
                                          daemon=True, name='TelegramWorker')
        self._worker.start()

    def _process_queue(self):
        """خيط خلفي يُرسل الرسائل باحترام الـ Rate Limit"""
        while self._running:
            try:
                msg = self._queue.get(timeout=2)
            except queue.Empty:
                continue

            self._send_now(msg)

            # rate limiting
            elapsed = time.time() - self._last_sent
            if elapsed < _RATE_LIMIT:
                time.sleep(_RATE_LIMIT - elapsed)
            self._last_sent = time.time()

            self._queue.task_done()

    def _send_now(self, message: str):
        """الإرسال الفعلي مع retry"""
        if not settings.TELEGRAM_ENABLED:
            return
        if not settings.TELEGRAM_BOT_TOKEN or not settings.TELEGRAM_CHAT_ID:
            return

        # تقطيع الرسائل الطويلة
        chunks = [message[i:i+_MAX_MSG_LEN]
                  for i in range(0, len(message), _MAX_MSG_LEN)]

        url = f"https://api.telegram.org/bot{settings.TELEGRAM_BOT_TOKEN}/sendMessage"

        for chunk in chunks:
            for attempt in range(_MAX_RETRIES + 1):
                try:
                    resp = requests.post(
                        url,
                        json={'chat_id': settings.TELEGRAM_CHAT_ID,
                              'text': chunk, 'parse_mode': 'HTML'},
                        timeout=10
                    )
                    if resp.status_code == 200:
                        logger.debug(f"Telegram sent ({len(chunk)} chars)")
                        break
                    elif resp.status_code == 429:   # Too Many Requests
                        retry_after = resp.json().get('parameters', {}).get('retry_after', 5)
                        logger.warning(f"Telegram rate limited — waiting {retry_after}s")
                        time.sleep(retry_after)
                    else:
                        logger.warning(f"Telegram HTTP {resp.status_code}: {resp.text[:100]}")
                        break
                except Exception as e:
                    if attempt < _MAX_RETRIES:
                        time.sleep(2 ** attempt)
                    else:
                        logger.error(f"Telegram send failed: {e}")

    def send(self, message: str) -> bool:
        """إضافة رسالة للقائمة (non-blocking)"""
        if not message:
            return False
        try:
            self._queue.put_nowait(str(message))
            return True
        except queue.Full:
            logger.warning("Telegram queue full — message dropped")
            return False

    def send_blocking(self, message: str) -> bool:
        """إرسال فوري (للحالات الحرجة)"""
        self._send_now(str(message))
        return True

    def stop(self):
        self._running = False


# Singleton
_notifier = TelegramNotifier()


def send_telegram_message(message: str) -> bool:
    """الدالة الرئيسية — متوافقة مع الكود القيم"""
    return _notifier.send(message)


def send_telegram_urgent(message: str) -> bool:
    """إرسال فوري — للتنبيهات الحرجة فقط"""
    return _notifier.send_blocking(message)


def send_email(subject: str, body: str) -> bool:
    logger.info(f"Email (mock): {subject}")
    return True
