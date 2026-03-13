#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from data.downloader import downloader
from data.storage import storage
from utils.logger import setup_logger, get_logger

setup_logger()
logger = get_logger(__name__)


def test_dukascopy():
    print("Testing Dukascopy data download...")
    print("=" * 50)
    
    symbols = ["XAUUSD", "EURUSD"]
    timeframes = ["M5", "H1"]
    
    for symbol in symbols:
        for tf in timeframes:
            print(f"\nDownloading {symbol} {tf}...")
            
            df = downloader.download_from_dukascopy(
                symbol, 
                "2024-01-01", 
                "2024-03-01", 
                tf
            )
            
            if df is not None and not df.empty:
                print(f"  ✓ Got {len(df)} bars")
                print(f"  First: {df['time'].iloc[0]}")
                print(f"  Last:  {df['time'].iloc[-1]}")
                print(f"  Price range: {df['close'].min():.2f} - {df['close'].max():.2f}")
                
                storage.save_price_data(df, symbol, tf)
            else:
                print(f"  ✗ No data available")


if __name__ == "__main__":
    test_dukascopy()
