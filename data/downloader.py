import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, List
import yfinance as yf
import requests
import io
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class DataDownloader:
    def __init__(self):
        self.symbols = settings.SYMBOLS
        self.dukascopy_base = "https://data.dukascopy.org/data.feed"
    
    def download_from_dukascopy(self, symbol: str, start: str, end: str, 
                                timeframe: str = "5m") -> Optional[pd.DataFrame]:
        try:
            symbol_map = {
                "XAUUSD": "XAU/USD",
                "GOLD": "XAU/USD",
                "EURUSD": "EUR/USD",
                "GBPUSD": "GBP/USD",
                "USDJPY": "USD/JPY"
            }
            
            dukascopy_symbol = symbol_map.get(symbol, symbol)
            
            tf_map = {
                "M1": 1, "M5": 5, "M15": 15, "M30": 30,
                "H1": 60, "H4": 240, "D1": 1440
            }
            minutes = tf_map.get(timeframe, 5)
            
            start_dt = datetime.strptime(start, "%Y-%m-%d")
            end_dt = datetime.strptime(end, "%Y-%m-%d")
            
            all_data = []
            
            current = start_dt
            while current < end_dt:
                week_end = min(current + timedelta(days=7), end_dt)
                
                year = current.year
                month = current.month - 1
                day = current.day
                hour = 0
                minute = 0
                
                instrument = dukascopy_symbol.replace("/", "")
                path = f"{year}/{month:02d}/{day:02d}/{hour:02d}{minute:02d}_{instrument}_0_{minutes}.bi5"
                
                url = f"{self.dukascopy_base}/{path}"
                
                try:
                    response = requests.get(url, timeout=10)
                    if response.status_code == 200:
                        data = self._parse_bi5(response.content, minutes)
                        if data is not None and not data.empty:
                            all_data.append(data)
                except Exception:
                    pass
                
                current = week_end
            
            if all_data:
                df = pd.concat(all_data, ignore_index=True)
                df = df[(df['time'] >= start_dt) & (df['time'] <= end_dt)]
                df = df.sort_values('time').reset_index(drop=True)
                logger.info(f"Dukascopy: Downloaded {len(df)} bars for {symbol}")
                return df
            
            logger.warning(f"No data from Dukascopy for {symbol}")
            return None
            
        except Exception as e:
            logger.error(f"Dukascopy error for {symbol}: {e}")
            return None
    
    def _parse_bi5(self, data: bytes, minutes: int) -> Optional[pd.DataFrame]:
        try:
            import struct
            
            if len(data) < 44:
                return None
            
            records = []
            offset = 44
            
            while offset + 20 <= len(data):
                try:
                    timestamp, open_price, low, high, close, volume = struct.unpack(
                        '>qddddq', data[offset:offset+40]
                    )
                    
                    dt = datetime.fromtimestamp(timestamp / 1000)
                    
                    records.append({
                        'time': dt,
                        'open': open_price,
                        'high': high,
                        'low': low,
                        'close': close,
                        'volume': volume
                    })
                    
                    offset += 44
                except Exception:
                    break
            
            if records:
                return pd.DataFrame(records)
            
            return None
            
        except Exception as e:
            logger.error(f"BI5 parse error: {e}")
            return None
    
    def download_from_yahoo(self, symbol: str, start: str, end: str, timeframe: str = "5m") -> Optional[pd.DataFrame]:
        try:
            interval_map = {
                "M1": "1m", "M5": "5m", "M15": "15m", 
                "M30": "30m", "H1": "1h", "M4": "4h", "D1": "1d"
            }
            interval = interval_map.get(timeframe, "5m")
            
            yahoo_symbols = {
                "XAUUSD": "XAUUSD=X",
                "GOLD": "GC=F",
                "EURUSD": "EURUSD=X",
                "GBPUSD": "GBPUSD=X",
                "USDJPY": "JPY=X"
            }
            yf_symbol = yahoo_symbols.get(symbol, symbol)
            
            ticker = yf.Ticker(yf_symbol)
            df = ticker.history(start=start, end=end, interval=interval)
            
            if df.empty:
                logger.warning(f"No data received for {symbol}")
                return None
            
            df = df.rename(columns={
                "Open": "open", "High": "high", "Low": "low", 
                "Close": "close", "Volume": "volume"
            })
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df.index.name = "time"
            
            return df
            
        except Exception as e:
            logger.error(f"Error downloading {symbol}: {e}")
            return None
    
    def generate_sample_data(self, symbol: str, days: int = 365, 
                           timeframe: str = "M5") -> pd.DataFrame:
        intervals = {
            "M1": 1, "M5": 5, "M15": 15, "M30": 30,
            "H1": 60, "H4": 240, "D1": 1440
        }
        minutes = intervals.get(timeframe, 5)
        
        n_bars = (days * 24 * 60) // minutes
        
        start_time = datetime.now() - timedelta(days=days)
        timestamps = [start_time + timedelta(minutes=i*minutes) for i in range(n_bars)]
        
        base_price = 2000.0 if "XAU" in symbol or "GOLD" in symbol else 1800.0
        
        np.random.seed(42)
        returns = np.random.normal(0.0001, 0.002, n_bars)
        prices = base_price * np.exp(np.cumsum(returns))
        
        volatility = 0.001
        high = prices * (1 + np.abs(np.random.normal(0, volatility, n_bars)))
        low = prices * (1 - np.abs(np.random.normal(0, volatility, n_bars)))
        open_prices = prices + np.random.normal(0, volatility/2, n_bars) * prices
        close_prices = prices
        
        df = pd.DataFrame({
            "time": timestamps,
            "open": open_prices,
            "high": high,
            "low": low,
            "close": close_prices,
            "volume": np.random.randint(1000, 10000, n_bars)
        })
        
        return df
    
    def get_data(self, symbol: str, start: str = None, end: str = None,
                timeframe: str = "M5", use_dukascopy: bool = True) -> pd.DataFrame:
        if start is None:
            start = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        if end is None:
            end = datetime.now().strftime("%Y-%m-%d")
        
        if use_dukascopy:
            df = self.download_from_dukascopy(symbol, start, end, timeframe)
            if df is not None and not df.empty:
                logger.info(f"Downloaded {len(df)} bars from Dukascopy for {symbol}")
                return df
        
        df = self.download_from_yahoo(symbol, start, end, timeframe)
        if df is not None and not df.empty:
            logger.info(f"Downloaded {len(df)} bars from Yahoo for {symbol}")
            return df
        
        logger.warning("Falling back to sample data")
        return self.generate_sample_data(symbol, days=365, timeframe=timeframe)


downloader = DataDownloader()
