#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from data.storage import storage
from utils.logger import setup_logger, get_logger

setup_logger()
logger = get_logger(__name__)


def download_gold_data():
    symbol = "GC=F"
    end_date = datetime.now() - timedelta(days=1)
    start_date = end_date - timedelta(days=730)
    
    print(f"Downloading GOLD daily data from {start_date.date()} to {end_date.date()}")
    
    df = yf.download(symbol, start=start_date, end=end_date, interval="1d", progress=False)
    
    if df is None or df.empty:
        print("No data downloaded!")
        return False
    
    print(f"Got {len(df)} rows, columns: {df.columns.tolist()}")
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    df = df.reset_index()
    
    if 'Datetime' in df.columns:
        df['time'] = pd.to_datetime(df['Datetime'])
    elif 'Date' in df.columns:
        df['time'] = pd.to_datetime(df['Date'])
    else:
        df['time'] = pd.to_datetime(df.index)
    
    df = df.rename(columns={
        'Open': 'open', 'High': 'high', 
        'Low': 'low', 'Close': 'close',
        'Volume': 'volume'
    })
    
    df = df[['time', 'open', 'high', 'low', 'close', 'volume']]
    df = df.dropna()
    
    storage.save_price_data(df, "XAUUSD", "D1")
    print(f"Saved {len(df)} daily bars for XAUUSD")
    
    print("Gold data download complete!")
    return True


if __name__ == "__main__":
    download_gold_data()
