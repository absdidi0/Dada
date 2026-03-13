#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from data.manager import data_manager
from alpha.alpha_miner import alpha_miner
from utils.logger import setup_logger, get_logger
import pandas as pd

setup_logger()
logger = get_logger(__name__)


def run_alpha_mining():
    logger.info("=" * 60)
    logger.info("Starting Alpha Mining - Targeting 10,000+ Strategies")
    logger.info("=" * 60)
    
    symbol = "XAUUSD"
    timeframe = "M5"
    
    logger.info(f"Loading data for {symbol} {timeframe}...")
    df = data_manager.get_data(symbol, timeframe)
    
    logger.info(f"Data loaded: {len(df)} bars")
    logger.info(f"Date range: {df['time'].min()} to {df['time'].max()}")
    
    logger.info("Starting Alpha Mining...")
    
    alphas_df = alpha_miner.mine_alphas(df)
    
    logger.info("=" * 60)
    logger.info("TOP 50 ALPHAS BY IC")
    logger.info("=" * 60)
    
    top_50 = alphas_df.head(50)
    for i, row in top_50.iterrows():
        logger.info(f"#{row['rank']:3d} | IC: {row['ic']:+.4f} | Sharpe: {row['sharpe']:+.3f} | {row['name']}")
    
    alpha_miner.save_alphas("alphas_discovered.json")
    
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total Alphas Discovered: {len(alphas_df)}")
    logger.info(f"Positive IC: {(alphas_df['ic'] > 0).sum()}")
    logger.info(f"Negative IC: {(alphas_df['ic'] < 0).sum()}")
    logger.info(f"Sharpe > 1.0: {(alphas_df['sharpe'] > 1.0).sum()}")
    logger.info(f"Sharpe > 2.0: {(alphas_df['sharpe'] > 2.0).sum()}")
    
    return alphas_df


if __name__ == "__main__":
    results = run_alpha_mining()
    print(f"\nSaved to alphas_discovered.json")
