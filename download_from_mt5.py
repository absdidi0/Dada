#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
from data.storage import storage
from utils.logger import setup_logger, get_logger

setup_logger()
logger = get_logger(__name__)


def download_from_mt5():
    if not mt5.initialize():
        logger.error(f"MT5 init failed: {mt5.last_error()}")
        return False
    
    symbols = ["XAUUSD"]
    timeframes = {
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1
    }
    
    for symbol in symbols:
        for tf_name, mt5_tf in timeframes.items():
            logger.info(f"Downloading {symbol} {tf_name}...")
            
            rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 0, 10000)
            
            if rates is not None and len(rates) > 0:
                df = pd.DataFrame(rates)
                df['time'] = pd.to_datetime(df['time'], unit='s')
                df = df.rename(columns={
                    'open': 'open', 'high': 'high', 
                    'low': 'low', 'close': 'close',
                    'tick_volume': 'volume'
                })
                df = df[['time', 'open', 'high', 'low', 'close', 'volume']]
                
                storage.save_price_data(df, symbol, tf_name)
                logger.info(f"  Saved {len(df)} bars")
            else:
                logger.warning(f"  No data for {symbol} {tf_name}")
    
    mt5.shutdown()
    logger.info("Download complete!")
    return True


if __name__ == "__main__":
    download_from_mt5()
