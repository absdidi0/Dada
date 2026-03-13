import sqlite3
import pandas as pd
import os
from pathlib import Path
from typing import Optional
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class DataStorage:
    def __init__(self, db_path: str = None):
        self.db_path = db_path or settings.DB_PATH
        self._init_database()
    
    def _init_database(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS price_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                time TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                UNIQUE(symbol, timeframe, time)
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                time TEXT NOT NULL,
                signal TEXT,
                strength REAL,
                confidence REAL,
                strategy TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_price REAL,
                exit_price REAL,
                volume REAL,
                entry_time TEXT,
                exit_time TEXT,
                pnl REAL,
                status TEXT DEFAULT 'open'
            )
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_price_data 
            ON price_data(symbol, timeframe, time)
        """)
        
        conn.commit()
        conn.close()
    
    def save_price_data(self, df: pd.DataFrame, symbol: str, timeframe: str):
        conn = sqlite3.connect(self.db_path)
        df = df.copy()
        
        new_cols = []
        for c in df.columns:
            if isinstance(c, tuple):
                new_cols.append(str(c[0]).lower())
            else:
                new_cols.append(str(c).lower())
        df.columns = new_cols
        
        df["symbol"] = symbol
        df["timeframe"] = timeframe
        
        cols = ["symbol", "timeframe", "time", "open", "high", "low", "close", "volume"]
        available_cols = [c for c in cols if c in df.columns]
        df = df[available_cols]
        
        df.to_sql("price_data", conn, if_exists="replace", index=False)
        conn.close()
        logger.info(f"Saved {len(df)} bars for {symbol} {timeframe}")
    
    def get_price_data(self, symbol: str, timeframe: str, 
                      start: str = None, end: str = None) -> pd.DataFrame:
        conn = sqlite3.connect(self.db_path)
        
        query = "SELECT time, open, high, low, close, volume FROM price_data WHERE symbol = ? AND timeframe = ?"
        params = [symbol, timeframe]
        
        if start:
            query += " AND time >= ?"
            params.append(start)
        if end:
            query += " AND time <= ?"
            params.append(end)
        
        query += " ORDER BY time ASC"
        
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        
        return df
    
    def save_signal(self, symbol: str, timeframe: str, time: str, 
                   signal: str, strength: float, confidence: float, strategy: str):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO signals (symbol, timeframe, time, signal, strength, confidence, strategy)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (symbol, timeframe, time, signal, strength, confidence, strategy))
        
        conn.commit()
        conn.close()
    
    def save_trade(self, symbol: str, side: str, entry_price: float, 
                  volume: float, entry_time: str) -> int:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO trades (symbol, side, entry_price, volume, entry_time)
            VALUES (?, ?, ?, ?, ?)
        """, (symbol, side, entry_price, volume, entry_time))
        
        trade_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return trade_id
    
    def close_trade(self, trade_id: int, exit_price: float, exit_time: str, pnl: float):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE trades 
            SET exit_price = ?, exit_time = ?, pnl = ?, status = 'closed'
            WHERE id = ?
        """, (exit_price, exit_time, pnl, trade_id))
        
        conn.commit()
        conn.close()


storage = DataStorage()
