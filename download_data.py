#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from datetime import datetime, timedelta
from data.downloader import downloader
from data.storage import storage
from utils.logger import setup_logger, get_logger

setup_logger()
logger = get_logger(__name__)


def download_historical_data():
    symbols = ["XAUUSD", "GC=F", "XAUUSD=X"]
    timeframes = ["M5", "M15", "H1", "D1"]
    
    start = "2020-01-01"
    end = datetime.now().strftime("%Y-%m-%d")
    
    for symbol in symbols:
        for tf in timeframes:
            logger.info(f"Downloading {symbol} {tf}...")
            
            df = downloader.download_from_yahoo(symbol, start, end, tf)
            
            if df is not None and not df.empty:
                storage.save_price_data(df, symbol, tf)
                logger.info(f"Saved {len(df)} bars for {symbol} {tf}")
            else:
                logger.warning(f"No data for {symbol} {tf}")
    
    logger.info("Download complete!")


if __name__ == "__main__":
    download_historical_data()
