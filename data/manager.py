import pandas as pd
from typing import Optional
from data.downloader import downloader
from data.storage import storage
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class DataManager:
    def __init__(self):
        self.downloader = downloader
        self.storage = storage
    
    def get_data(self, symbol: str, timeframe: str = "M5",
                start: str = None, end: str = None,
                use_cache: bool = True, use_yahoo: bool = False) -> pd.DataFrame:
        if use_cache:
            df = self.storage.get_price_data(symbol, timeframe, start, end)
            if not df.empty:
                logger.info(f"Loaded {len(df)} bars from cache for {symbol} {timeframe}")
                return df
        
        df = self.downloader.get_data(symbol, start, end, timeframe, use_yahoo)
        
        if df is not None and not df.empty:
            if use_cache:
                self.storage.save_price_data(df, symbol, timeframe)
            return df
        
        logger.warning(f"No data available for {symbol} {timeframe}")
        return pd.DataFrame()
    
    def resample(self, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        if df.empty:
            return df
        
        timeframe_map = {
            "M1": "1T", "M5": "5T", "M15": "15T", 
            "M30": "30T", "H1": "1H", "H4": "4H", "D1": "1D"
        }
        
        freq = timeframe_map.get(timeframe, "5T")
        
        resampled = df.resample(freq).agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum"
        }).dropna()
        
        return resampled
    
    def get_multiple_timeframes(self, symbol: str, 
                               timeframes: list = None) -> dict:
        if timeframes is None:
            timeframes = ["M5", "M15", "H1"]
        
        data = {}
        for tf in timeframes:
            data[tf] = self.get_data(symbol, tf)
        
        return data


data_manager = DataManager()
