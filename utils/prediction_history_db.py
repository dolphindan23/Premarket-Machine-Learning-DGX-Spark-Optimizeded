"""
Prediction History Database Module

Provides persistent storage for stock prediction history using PostgreSQL.
Falls back gracefully to in-memory storage if database is unavailable.
"""

import os
import json
from datetime import datetime
from contextlib import contextmanager


class PredictionHistoryDB:
    """Manages prediction history with PostgreSQL persistence"""
    
    def __init__(self):
        self.database_url = os.getenv('DATABASE_URL')
        self._initialized = False
        self._use_db = False
        
        if self.database_url:
            try:
                self._init_db()
                self._use_db = True
            except Exception as e:
                print(f"⚠️ Database initialization failed, using in-memory storage: {e}")
                self._use_db = False
    
    @contextmanager
    def _get_connection(self):
        """Context manager for database connections"""
        import psycopg2
        conn = None
        try:
            conn = psycopg2.connect(self.database_url)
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
            id VARCHAR(8) PRIMARY KEY,
            timestamp TIMESTAMP NOT NULL,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(255),
            settings JSONB NOT NULL,
            results JSONB NOT NULL,
            metrics JSONB,
            future_forecast JSONB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE INDEX IF NOT EXISTS idx_prediction_history_symbol 
            ON prediction_history(symbol);
        CREATE INDEX IF NOT EXISTS idx_prediction_history_timestamp 
            ON prediction_history(timestamp DESC);
        """
        
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(create_table_sql)
            conn.commit()
        
        self._initialized = True
    
    def save_prediction(self, entry: dict) -> bool:
        """Save a prediction entry to the database"""
        if not self._use_db:
            return False
            
        try:
            insert_sql = """
            INSERT INTO prediction_history 
                (id, timestamp, symbol, company_name, settings, results, metrics, future_forecast)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO NOTHING
            """
            
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(insert_sql, (
                        entry['id'],
                        datetime.fromisoformat(entry['timestamp']),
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
            from psycopg2.extras import RealDictCursor
            select_sql = """
            SELECT id, timestamp, symbol, company_name, settings, results, metrics, future_forecast
            FROM prediction_history
            ORDER BY timestamp DESC
            """
            
            with self._get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(select_sql)
                    rows = cur.fetchall()
            
            results = []
            for row in rows:
                entry = {
                    'id': row['id'],
                    'timestamp': row['timestamp'].isoformat() if row['timestamp'] else None,
                    'symbol': row['symbol'],
                    'company_name': row['company_name'],
                    'settings': row['settings'] if isinstance(row['settings'], dict) else json.loads(row['settings']),
                    'results': row['results'] if isinstance(row['results'], dict) else json.loads(row['results']),
                    'metrics': row['metrics'] if isinstance(row['metrics'], dict) else (json.loads(row['metrics']) if row['metrics'] else {}),
                    'future_forecast': row['future_forecast'] if isinstance(row['future_forecast'], dict) else (json.loads(row['future_forecast']) if row['future_forecast'] else None)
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
            from psycopg2.extras import RealDictCursor
            select_sql = """
            SELECT id, timestamp, symbol, company_name, settings, results, metrics, future_forecast
            FROM prediction_history
            WHERE symbol = %s
            ORDER BY timestamp DESC
            """
            
            with self._get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(select_sql, (symbol,))
                    rows = cur.fetchall()
            
            results = []
            for row in rows:
                entry = {
                    'id': row['id'],
                    'timestamp': row['timestamp'].isoformat() if row['timestamp'] else None,
                    'symbol': row['symbol'],
                    'company_name': row['company_name'],
                    'settings': row['settings'] if isinstance(row['settings'], dict) else json.loads(row['settings']),
                    'results': row['results'] if isinstance(row['results'], dict) else json.loads(row['results']),
                    'metrics': row['metrics'] if isinstance(row['metrics'], dict) else (json.loads(row['metrics']) if row['metrics'] else {}),
                    'future_forecast': row['future_forecast'] if isinstance(row['future_forecast'], dict) else (json.loads(row['future_forecast']) if row['future_forecast'] else None)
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
            delete_sql = "DELETE FROM prediction_history WHERE id = %s"
            
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(delete_sql, (prediction_id,))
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
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM prediction_history")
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
            from psycopg2.extras import RealDictCursor
            select_sql = """
            SELECT DISTINCT symbol, company_name 
            FROM prediction_history 
            ORDER BY symbol
            """
            
            with self._get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(select_sql)
                    rows = cur.fetchall()
            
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
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM prediction_history")
                    count = cur.fetchone()[0]
            return count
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
