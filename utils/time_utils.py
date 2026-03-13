import pytz
from datetime import datetime, time, timedelta
from typing import Optional, List


MARKET_SESSIONS = {
    'sydney': {'open': time(22, 0), 'close': time(7, 0), 'tz': 'UTC'},
    'tokyo': {'open': time(0, 0), 'close': time(9, 0), 'tz': 'UTC'},
    'london': {'open': time(8, 0), 'close': time(17, 0), 'tz': 'UTC'},
    'new_york': {'open': time(13, 0), 'close': time(22, 0), 'tz': 'UTC'},
}


class TimeUtils:
    @staticmethod
    def get_utc_now() -> datetime:
        return datetime.now(pytz.UTC)
    
    @staticmethod
    def convert_timezone(dt: datetime, from_tz: str, to_tz: str) -> datetime:
        if dt.tzinfo is None:
            dt = pytz.timezone(from_tz).localize(dt)
        
        return dt.astimezone(pytz.timezone(to_tz))
    
    @staticmethod
    def is_market_open(session: str, dt: Optional[datetime] = None) -> bool:
        if dt is None:
            dt = TimeUtils.get_utc_now()
        
        if session not in MARKET_SESSIONS:
            return False
        
        session_info = MARKET_SESSIONS[session]
        
        current_time = dt.time()
        
        open_time = session_info['open']
        close_time = session_info['close']
        
        if open_time < close_time:
            return open_time <= current_time <= close_time
        else:
            return current_time >= open_time or current_time <= close_time
    
    @staticmethod
    def get_active_sessions(dt: Optional[datetime] = None) -> List[str]:
        if dt is None:
            dt = TimeUtils.get_utc_now()
        
        active = []
        
        for session in MARKET_SESSIONS:
            if TimeUtils.is_market_open(session, dt):
                active.append(session)
        
        return active
    
    @staticmethod
    def is_gold_trading_hours(dt: Optional[datetime] = None) -> bool:
        active = TimeUtils.get_active_sessions(dt)
        
        return 'london' in active or 'new_york' in active
    
    @staticmethod
    def get_bar_timestamp(timeframe: str, dt: Optional[datetime] = None) -> datetime:
        if dt is None:
            dt = TimeUtils.get_utc_now()
        
        timeframe_minutes = {
            'M1': 1, 'M5': 5, 'M15': 15, 'M30': 30,
            'H1': 60, 'H4': 240, 'D1': 1440
        }
        
        minutes = timeframe_minutes.get(timeframe, 5)
        
        remainder = dt.minute % minutes
        
        aligned = dt.replace(minute=dt.minute - remainder, second=0, microsecond=0)
        
        return aligned
    
    @staticmethod
    def timeframe_to_minutes(timeframe: str) -> int:
        return {
            'M1': 1, 'M5': 5, 'M15': 15, 'M30': 30,
            'H1': 60, 'H4': 240, 'D1': 1440, 'W1': 10080
        }.get(timeframe, 5)
    
    @staticmethod
    def format_datetime(dt: datetime, format: str = '%Y-%m-%d %H:%M:%S') -> str:
        return dt.strftime(format)
    
    @staticmethod
    def parse_datetime(dt_str: str, format: str = '%Y-%m-%d %H:%M:%S') -> datetime:
        return datetime.strptime(dt_str, format)


time_utils = TimeUtils()
