"""
Prediction History Database Module

Provides persistent storage for stock prediction history using SQLite.
SQLite is built into Python - no external dependencies needed.
Perfect for local DGX Spark deployment.
"""

import os
import json
import sqlite3
from datetime import datetime
from contextlib import contextmanager


class PredictionHistoryDB:
    """Manages prediction history with SQLite persistence"""
    
    def __init__(self):
        self.db_path = "prediction_history.db"
        self._initialized = False
        self._use_db = True
        
        try:
            self._init_db()
        except Exception as e:
            print(f"⚠️ Database initialization failed: {e}")
            self._use_db = False
    
    @contextmanager
    def _get_connection(self):
        """Context manager for database connections"""
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            yield conn
        finally:
            if conn:
                conn.close()
    
    def _init_db(self):
        """Initialize the prediction_history table"""
        if self._initialized:
            return
            
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS prediction_history (
            id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            symbol TEXT NOT NULL,
            company_name TEXT,
            settings TEXT NOT NULL,
            results TEXT NOT NULL,
            metrics TEXT,
            future_forecast TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE INDEX IF NOT EXISTS idx_prediction_history_symbol 
            ON prediction_history(symbol);
        CREATE INDEX IF NOT EXISTS idx_prediction_history_timestamp 
            ON prediction_history(timestamp DESC);
        """
        
        with self._get_connection() as conn:
            conn.executescript(create_table_sql)
            conn.commit()
        
        self._initialized = True
    
    def save_prediction(self, entry: dict) -> bool:
        """Save a prediction entry to the database"""
        if not self._use_db:
            return False
            
        try:
            insert_sql = """
            INSERT OR IGNORE INTO prediction_history 
                (id, timestamp, symbol, company_name, settings, results, metrics, future_forecast)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """
            
            with self._get_connection() as conn:
                conn.execute(insert_sql, (
                    entry['id'],
                    entry['timestamp'],
                    entry['symbol'],
                    entry['company_name'],
                    json.dumps(entry['settings']),
                    json.dumps(entry['results']),
                    json.dumps(entry['metrics']) if entry.get('metrics') else None,
                    json.dumps(entry['future_forecast']) if entry.get('future_forecast') else None
                ))
                conn.commit()
            return True
        except Exception as e:
            print(f"⚠️ Failed to save prediction to database: {e}")
            return False
    
    def load_all_predictions(self) -> list:
        """Load all predictions from the database"""
        if not self._use_db:
            return []
            
        try:
            select_sql = """
            SELECT id, timestamp, symbol, company_name, settings, results, metrics, future_forecast
            FROM prediction_history
            ORDER BY timestamp DESC
            """
            
            with self._get_connection() as conn:
                cursor = conn.execute(select_sql)
                rows = cursor.fetchall()
            
            results = []
            for row in rows:
                entry = {
                    'id': row['id'],
                    'timestamp': row['timestamp'],
                    'symbol': row['symbol'],
                    'company_name': row['company_name'],
                    'settings': json.loads(row['settings']) if row['settings'] else {},
                    'results': json.loads(row['results']) if row['results'] else {},
                    'metrics': json.loads(row['metrics']) if row['metrics'] else {},
                    'future_forecast': json.loads(row['future_forecast']) if row['future_forecast'] else None
                }
                results.append(entry)
            
            return results
        except Exception as e:
            print(f"⚠️ Failed to load predictions from database: {e}")
            return []
    
    def load_predictions_by_symbol(self, symbol: str) -> list:
        """Load predictions for a specific symbol"""
        if not self._use_db:
            return []
            
        try:
            select_sql = """
            SELECT id, timestamp, symbol, company_name, settings, results, metrics, future_forecast
            FROM prediction_history
            WHERE symbol = ?
            ORDER BY timestamp DESC
            """
            
            with self._get_connection() as conn:
                cursor = conn.execute(select_sql, (symbol,))
                rows = cursor.fetchall()
            
            results = []
            for row in rows:
                entry = {
                    'id': row['id'],
                    'timestamp': row['timestamp'],
                    'symbol': row['symbol'],
                    'company_name': row['company_name'],
                    'settings': json.loads(row['settings']) if row['settings'] else {},
                    'results': json.loads(row['results']) if row['results'] else {},
                    'metrics': json.loads(row['metrics']) if row['metrics'] else {},
                    'future_forecast': json.loads(row['future_forecast']) if row['future_forecast'] else None
                }
                results.append(entry)
            
            return results
        except Exception as e:
            print(f"⚠️ Failed to load predictions from database: {e}")
            return []
    
    def delete_prediction(self, prediction_id: str) -> bool:
        """Delete a prediction by ID"""
        if not self._use_db:
            return False
            
        try:
            with self._get_connection() as conn:
                conn.execute("DELETE FROM prediction_history WHERE id = ?", (prediction_id,))
                conn.commit()
            return True
        except Exception as e:
            print(f"⚠️ Failed to delete prediction: {e}")
            return False
    
    def clear_all_predictions(self) -> bool:
        """Clear all prediction history"""
        if not self._use_db:
            return False
            
        try:
            with self._get_connection() as conn:
                conn.execute("DELETE FROM prediction_history")
                conn.commit()
            return True
        except Exception as e:
            print(f"⚠️ Failed to clear predictions: {e}")
            return False
    
    def get_unique_symbols(self) -> list:
        """Get list of unique symbols in history"""
        if not self._use_db:
            return []
            
        try:
            select_sql = """
            SELECT DISTINCT symbol, company_name 
            FROM prediction_history 
            ORDER BY symbol
            """
            
            with self._get_connection() as conn:
                cursor = conn.execute(select_sql)
                rows = cursor.fetchall()
            
            return [(row['symbol'], row['company_name']) for row in rows]
        except Exception as e:
            print(f"⚠️ Failed to get symbols: {e}")
            return []
    
    def get_prediction_count(self) -> int:
        """Get total count of predictions"""
        if not self._use_db:
            return 0
            
        try:
            with self._get_connection() as conn:
                cursor = conn.execute("SELECT COUNT(*) as count FROM prediction_history")
                row = cursor.fetchone()
            return row['count'] if row else 0
        except Exception as e:
            print(f"⚠️ Failed to count predictions: {e}")
            return 0
    
    @property
    def is_available(self) -> bool:
        """Check if database is available"""
        return self._use_db


_prediction_db = None

def get_prediction_db() -> PredictionHistoryDB:
    """Get singleton instance of prediction history database"""
    global _prediction_db
    if _prediction_db is None:
        _prediction_db = PredictionHistoryDB()
    return _prediction_db
