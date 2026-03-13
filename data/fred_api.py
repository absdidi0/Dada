import pandas as pd
import numpy as np
import requests
from typing import Optional, List, Dict
from datetime import datetime, timedelta
from config.settings import settings
from utils.logger import get_logger
import time

logger = get_logger(__name__)


class FREDDataFetcher:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or settings.FRED_API_KEY
        self.base_url = "https://api.stlouisfed.org/fred"
        self.cache = {}
    
    def get_series(self, series_id: str, start: str = None, 
                   end: str = None) -> Optional[pd.DataFrame]:
        cache_key = f"{series_id}_{start}_{end}"
        
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        if not self.api_key:
            logger.warning("FRED API key not configured")
            return None
        
        url = f"{self.base_url}/series/observations"
        
        params = {
            'series_id': series_id,
            'api_key': self.api_key,
            'file_type': 'json'
        }
        
        if start:
            params['observation_start'] = start
        if end:
            params['observation_end'] = end
        
        try:
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code != 200:
                logger.error(f"FRED API error: {response.status_code}")
                return None
            
            data = response.json()
            
            if 'observations' not in data:
                logger.warning(f"No data for series {series_id}")
                return None
            
            observations = data['observations']
            
            df = pd.DataFrame(observations)
            df['date'] = pd.to_datetime(df['date'])
            df['value'] = pd.to_numeric(df['value'], errors='coerce')
            df = df.set_index('date')
            df = df[['value']]
            df.columns = [series_id]
            
            self.cache[cache_key] = df
            
            logger.info(f"Downloaded {len(df)} observations for {series_id}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error fetching {series_id}: {e}")
            return None
    
    def get_dxy(self, start: str = None, end: str = None) -> Optional[pd.DataFrame]:
        return self.get_series('DTWEXB', start, end)
    
    def get_gold_price(self, start: str = None, end: str = None) -> Optional[pd.DataFrame]:
        return self.get_series('GOLDAMGBD228NLBM', start, end)
    
    def get_interest_rate(self, start: str = None, end: str = None) -> Optional[pd.DataFrame]:
        return self.get_series('FEDFUNDS', start, end)
    
    def get_inflation(self, start: str = None, end: str = None) -> Optional[pd.DataFrame]:
        return self.get_series('T10YIE', start, end)
    
    def get_unemployment(self, start: str = None, end: str = None) -> Optional[pd.DataFrame]:
        return self.get_series('UNRATE', start, end)
    
    def get_vix(self, start: str = None, end: str = None) -> Optional[pd.DataFrame]:
        return self.get_series('VIXCLS', start, end)
    
    def get_all_macro_data(self, start: str = None, end: str = None) -> pd.DataFrame:
        series = {
            'DTWEXB': 'dxy',
            'GOLDAMGBD228NLBM': 'gold_price',
            'FEDFUNDS': 'interest_rate',
            'T10YIE': 'inflation',
            'UNRATE': 'unemployment',
            'VIXCLS': 'vix'
        }
        
        dfs = []
        
        for series_id, name in series.items():
            df = self.get_series(series_id, start, end)
            if df is not None:
                df.columns = [name]
                dfs.append(df)
        
        if dfs:
            combined = pd.concat(dfs, axis=1)
            combined = combined.ffill().bfill()
            
            return combined
        
        return pd.DataFrame()
    
    def add_to_price_data(self, price_df: pd.DataFrame, 
                         macro_df: pd.DataFrame) -> pd.DataFrame:
        if macro_df.empty:
            return price_df
        
        if 'time' in price_df.columns:
            price_df['date'] = pd.to_datetime(price_df['time']).dt.date
        elif price_df.index.dtype == 'datetime64[ns]':
            price_df['date'] = price_df.index.date
        else:
            return price_df
        
        macro_df = macro_df.copy()
        macro_df['date'] = macro_df.index.date
        
        merged = price_df.merge(macro_df, on='date', how='left')
        merged = merged.ffill().bfill()
        
        merged = merged.drop('date', axis=1)
        
        return merged


class AlphaVantageFetcher:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or settings.ALPHA_VANTAGE_KEY
        self.base_url = "https://www.alphavantage.co/query"
        self.cache = {}
    
    def get_gold_price(self, interval: str = "5min") -> Optional[pd.DataFrame]:
        cache_key = f"gold_{interval}"
        
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        if not self.api_key:
            logger.warning("AlphaVantage API key not configured")
            return None
        
        url = self.base_url
        
        params = {
            'function': 'GOLD',
            'symbol': 'XAU',
            'interval': interval,
            'apikey': self.api_key
        }
        
        try:
            response = requests.get(url, params=params, timeout=10)
            data = response.json()
            
            if 'data' not in data:
                logger.warning("No data from AlphaVantage")
                return None
            
            df = pd.DataFrame(data['data'])
            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date')
            
            self.cache[cache_key] = df
            
            return df
            
        except Exception as e:
            logger.error(f"AlphaVantage error: {e}")
            return None
    
    def get_forex(self, from_symbol: str, to_symbol: str) -> Optional[pd.DataFrame]:
        cache_key = f"forex_{from_symbol}_{to_symbol}"
        
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        if not self.api_key:
            return None
        
        url = self.base_url
        
        params = {
            'function': 'CURRENCY_EXCHANGE_RATE',
            'from_currency': from_symbol,
            'to_currency': to_symbol,
            'apikey': self.api_key
        }
        
        try:
            response = requests.get(url, params=params, timeout=10)
            data = response.json()
            
            if 'Realtime Currency Exchange Rate' not in data:
                return None
            
            rate = float(data['Realtime Currency Exchange Rate']['5. Exchange Rate'])
            
            df = pd.DataFrame({'rate': [rate]}, index=[datetime.now()])
            
            self.cache[cache_key] = df
            
            return df
            
        except Exception as e:
            logger.error(f"Forex error: {e}")
            return None


class MarketDataAggregator:
    def __init__(self, fred_key: str = None, alpha_key: str = None):
        self.fred = FREDDataFetcher(fred_key)
        self.alpha = AlphaVantageFetcher(alpha_key)
    
    def get_comprehensive_data(self, price_df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Aggregating market data...")
        
        end = datetime.now().strftime('%Y-%m-%d')
        start = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
        
        macro_df = self.fred.get_all_macro_data(start, end)
        
        if not macro_df.empty:
            price_df = self.fred.add_to_price_data(price_df, macro_df)
            logger.info(f"Added {len(macro_df.columns)} macro features")
        
        return price_df


fred_fetcher = FREDDataFetcher()
alpha_fetcher = AlphaVantageFetcher()
data_aggregator = MarketDataAggregator()
