"""
Database — مُصلَح للإنتاج
✅ Schema كامل: trades, performance_metrics, equity_curve, signals
✅ initialize_schema() تُستدعى مرة واحدة عند البدء
✅ SQL injection protection: أسماء الجداول من allowlist فقط
✅ log_trade() / log_equity() / log_signal() جاهزة
✅ get_trades_df() / get_win_rate() / get_equity_df()
✅ thread-safe عبر check_same_thread=False
"""

import sqlite3
import pandas as pd
import threading
from typing import Optional, List, Dict
from contextlib import contextmanager
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class Database:
    _ALLOWED_TABLES = {
        'trades', 'performance_metrics', 'equity_curve',
        'signals', 'optimization_results', 'bot_state'
    }

    def __init__(self, db_path: str = None):
        self.db_path = str(db_path or settings.DB_PATH)
        self._lock   = threading.Lock()

    @contextmanager
    def get_connection(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _validate_table(self, table: str):
        if table not in self._ALLOWED_TABLES:
            raise ValueError(f"Invalid table: {table!r}")

    def execute(self, query: str, params: tuple = None):
        with self._lock:
            with self.get_connection() as conn:
                cur = conn.cursor()
                cur.execute(query, params or ())
                return cur

    def fetch_one(self, query: str, params: tuple = None) -> Optional[tuple]:
        with self._lock:
            with self.get_connection() as conn:
                cur = conn.cursor()
                cur.execute(query, params or ())
                return cur.fetchone()

    def fetch_all(self, query: str, params: tuple = None) -> List[tuple]:
        with self._lock:
            with self.get_connection() as conn:
                cur = conn.cursor()
                cur.execute(query, params or ())
                return cur.fetchall()

    def to_dataframe(self, query: str, params: tuple = None) -> pd.DataFrame:
        with self._lock:
            with self.get_connection() as conn:
                return pd.read_sql_query(query, conn, params=params)

    def create_table(self, table_name: str, columns: Dict[str, str]):
        self._validate_table(table_name)
        cols = ', '.join(f'{k} {v}' for k, v in columns.items())
        self.execute(f'CREATE TABLE IF NOT EXISTS {table_name} ({cols})')
        logger.debug(f"Table {table_name} ready")

    def insert(self, table: str, data: Dict):
        self._validate_table(table)
        cols         = ', '.join(data.keys())
        placeholders = ', '.join(['?'] * len(data))
        self.execute(
            f'INSERT INTO {table} ({cols}) VALUES ({placeholders})',
            tuple(data.values())
        )

    def table_exists(self, table: str) -> bool:
        r = self.fetch_one(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table,)
        )
        return r is not None

    def get_tables(self) -> List[str]:
        rows = self.fetch_all(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
        return [r[0] for r in rows]

    # ─────────────────────────────────────────────
    #  Schema init — استدعِه مرة واحدة عند البدء
    # ─────────────────────────────────────────────

    def initialize_schema(self):
        import os
        os.makedirs(str(settings.DATA_DIR), exist_ok=True)

        self.create_table('trades', {
            'id':           'INTEGER PRIMARY KEY AUTOINCREMENT',
            'timestamp':    'TEXT NOT NULL',
            'symbol':       'TEXT NOT NULL',
            'side':         'TEXT NOT NULL',
            'entry_price':  'REAL',
            'exit_price':   'REAL',
            'stop_loss':    'REAL',
            'take_profit':  'REAL',
            'size':         'REAL',
            'pnl':          'REAL',
            'pnl_pct':      'REAL',
            'strategy':     'TEXT',
            'regime':       'TEXT',
            'duration_min': 'REAL',
            'exit_reason':  'TEXT',
        })

        self.create_table('performance_metrics', {
            'id':           'INTEGER PRIMARY KEY AUTOINCREMENT',
            'date':         'TEXT NOT NULL',
            'strategy':     'TEXT',
            'sharpe':       'REAL',
            'win_rate':     'REAL',
            'total_trades': 'INTEGER',
            'total_pnl':    'REAL',
            'drawdown':     'REAL',
            'capital':      'REAL',
        })

        self.create_table('equity_curve', {
            'id':        'INTEGER PRIMARY KEY AUTOINCREMENT',
            'timestamp': 'TEXT NOT NULL',
            'equity':    'REAL NOT NULL',
            'drawdown':  'REAL DEFAULT 0',
        })

        self.create_table('signals', {
            'id':            'INTEGER PRIMARY KEY AUTOINCREMENT',
            'timestamp':     'TEXT NOT NULL',
            'symbol':        'TEXT',
            'strategy':      'TEXT',
            'signal':        'INTEGER',
            'confidence':    'REAL',
            'regime':        'TEXT',
            'ol_signal':     'INTEGER',
            'ol_confidence': 'REAL',
        })

        self.create_table('optimization_results', {
            'id':         'INTEGER PRIMARY KEY AUTOINCREMENT',
            'timestamp':  'TEXT NOT NULL',
            'strategy':   'TEXT',
            'params':     'TEXT',
            'sharpe':     'REAL',
            'win_rate':   'REAL',
        })

        self.create_table('bot_state', {
            'key':   'TEXT PRIMARY KEY',
            'value': 'TEXT NOT NULL',
            'updated_at': 'TEXT NOT NULL',
        })

        logger.info("Database schema initialized")

    # ─────────────────────────────────────────────
    #  Helpers للاستخدام اليومي
    # ─────────────────────────────────────────────

    def log_trade(self, trade: dict):
        try:
            from datetime import datetime
            if 'timestamp' not in trade:
                trade['timestamp'] = datetime.now().isoformat()
            self.insert('trades', trade)
        except Exception as e:
            logger.error(f"log_trade: {e}")

    def log_equity(self, equity: float, drawdown: float = 0.0):
        try:
            from datetime import datetime
            self.insert('equity_curve', {
                'timestamp': datetime.now().isoformat(),
                'equity':    round(equity,   2),
                'drawdown':  round(drawdown, 4),
            })
        except Exception as e:
            logger.error(f"log_equity: {e}")

    def log_signal(self, symbol: str, strategy: str, signal: int,
                   confidence: float = 0.0, regime: str = '',
                   ol_signal: int = 0, ol_confidence: float = 0.0):
        try:
            from datetime import datetime
            self.insert('signals', {
                'timestamp':     datetime.now().isoformat(),
                'symbol':        symbol,
                'strategy':      strategy,
                'signal':        signal,
                'confidence':    round(confidence,    4),
                'regime':        regime,
                'ol_signal':     ol_signal,
                'ol_confidence': round(ol_confidence, 4),
            })
        except Exception as e:
            logger.debug(f"log_signal: {e}")

    def get_trades_df(self, limit: int = 1000) -> pd.DataFrame:
        try:
            return self.to_dataframe(
                f'SELECT * FROM trades ORDER BY timestamp DESC LIMIT {limit}'
            )
        except Exception:
            return pd.DataFrame()

    def get_equity_df(self, limit: int = 5000) -> pd.DataFrame:
        try:
            return self.to_dataframe(
                f'SELECT * FROM equity_curve ORDER BY timestamp DESC LIMIT {limit}'
            )
        except Exception:
            return pd.DataFrame()

    def get_win_rate(self, days: int = 30) -> float:
        try:
            from datetime import datetime, timedelta
            cutoff = (datetime.now() - timedelta(days=days)).isoformat()
            row = self.fetch_one(
                'SELECT AVG(CASE WHEN pnl > 0 THEN 1.0 ELSE 0.0 END) '
                'FROM trades WHERE timestamp > ?',
                (cutoff,)
            )
            return float(row[0]) if row and row[0] is not None else 0.0
        except Exception:
            return 0.0

    def get_daily_pnl(self, days: int = 30) -> pd.DataFrame:
        try:
            from datetime import datetime, timedelta
            cutoff = (datetime.now() - timedelta(days=days)).isoformat()
            return self.to_dataframe(
                'SELECT DATE(timestamp) as date, SUM(pnl) as daily_pnl, COUNT(*) as n_trades '
                'FROM trades WHERE timestamp > ? GROUP BY DATE(timestamp) ORDER BY date',
                (cutoff,)
            )
        except Exception:
            return pd.DataFrame()

    # ── Bot state persistence ─────────────────────
    def save_state(self, key: str, value: str):
        """Save a key-value pair to bot_state (upsert)"""
        try:
            from datetime import datetime
            with self._lock:
                with self.get_connection() as conn:
                    conn.execute(
                        'INSERT OR REPLACE INTO bot_state (key, value, updated_at) '
                        'VALUES (?, ?, ?)',
                        (key, str(value), datetime.now().isoformat())
                    )
        except Exception as e:
            logger.debug(f"save_state({key}): {e}")

    def load_state(self, key: str, default: str = None) -> str:
        """Load a value from bot_state"""
        try:
            row = self.fetch_one(
                'SELECT value FROM bot_state WHERE key = ?', (key,)
            )
            return row[0] if row else default
        except Exception:
            return default

    # توافق مع كود قديم
    def update(self, table, data, where): pass
    def delete(self, table, where):       pass
    def drop_table(self, table):          pass


db = Database()
