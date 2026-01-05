"""
Model Registry Module
Manages trained ML model metadata, versioning, and selection.
Stores model artifacts and performance metrics in SQLite.
"""

import sqlite3
import json
import os
import uuid
import pickle
import numpy as np
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from contextlib import contextmanager


DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'model_registry.db')
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'saved_models')


def get_db_path():
    return os.path.abspath(DB_PATH)


def get_models_dir():
    path = os.path.abspath(MODELS_DIR)
    os.makedirs(path, exist_ok=True)
    return path


@contextmanager
def get_connection():
    conn = sqlite3.connect(get_db_path(), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    try:
        yield conn
    finally:
        conn.close()


def init_model_registry():
    """Initialize the model registry database tables."""
    with get_connection() as conn:
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS models (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                symbol TEXT NOT NULL,
                model_type TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                is_active INTEGER DEFAULT 0,
                
                -- Training configuration
                config_json TEXT,
                lookback INTEGER,
                epochs INTEGER,
                batch_size INTEGER,
                
                -- Performance metrics
                val_loss REAL,
                val_mae REAL,
                train_loss REAL,
                train_mae REAL,
                mse REAL,
                
                -- Training metadata
                training_samples INTEGER,
                validation_samples INTEGER,
                total_epochs_run INTEGER,
                training_time_seconds REAL,
                gpu_used INTEGER DEFAULT 0,
                
                -- File paths
                model_path TEXT,
                scaler_path TEXT,
                history_path TEXT,
                
                -- Source information
                source TEXT,
                batch_job_id TEXT,
                
                -- Status
                status TEXT DEFAULT 'trained'
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS model_comparisons (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                symbol TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                model_ids_json TEXT,
                winner_model_id TEXT,
                comparison_metrics_json TEXT,
                notes TEXT
            )
        """)
        
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_models_symbol ON models(symbol)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_models_active ON models(is_active)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_models_type ON models(model_type)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_models_created ON models(created_at)")
        
        conn.commit()


class ModelRegistry:
    """Repository for managing trained models."""
    
    @staticmethod
    def save_model(
        symbol: str,
        model_type: str,
        model: Any,
        scaler: Any,
        config: Dict,
        metrics: Dict,
        history: Dict = None,
        training_time: float = None,
        gpu_used: bool = False,
        source: str = 'interactive',
        batch_job_id: str = None,
        name: str = None
    ) -> str:
        """
        Save a trained model to the registry.
        
        Args:
            symbol: Stock ticker symbol
            model_type: Type of model (lstm, gru, bilstm, xgboost)
            model: The trained model object
            scaler: The fitted scaler (MinMaxScaler)
            config: Training configuration dict
            metrics: Performance metrics dict (val_loss, val_mae, etc.)
            history: Training history dict (optional)
            training_time: Time taken to train in seconds
            gpu_used: Whether GPU was used for training
            source: Source of training ('interactive', 'batch')
            batch_job_id: ID of batch job if from batch processing
            name: Optional custom name for the model
            
        Returns:
            model_id: Unique identifier for the saved model
        """
        init_model_registry()
        
        model_id = str(uuid.uuid4())[:8]
        models_dir = get_models_dir()
        
        scaler_path = os.path.join(models_dir, f"{model_id}_scaler.pkl")
        history_path = os.path.join(models_dir, f"{model_id}_history.json") if history else None
        
        if model_type == 'xgboost':
            model_path = os.path.join(models_dir, f"{model_id}_model.json")
            if hasattr(model, 'get_booster'):
                model.get_booster().save_model(model_path)
            else:
                model.save_model(model_path)
        elif model_type == 'random_forest':
            model_path = os.path.join(models_dir, f"{model_id}_model.pkl")
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
        elif model_type == 'ensemble':
            model_path = os.path.join(models_dir, f"{model_id}_model.pkl")
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
        else:
            model_path = os.path.join(models_dir, f"{model_id}_model.keras")
            model.save(model_path)
        
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        
        if history:
            serializable_history = {}
            for key, value in history.items():
                if isinstance(value, (list, tuple)):
                    serializable_history[key] = [float(v) if isinstance(v, (np.floating, float)) else v for v in value]
                else:
                    serializable_history[key] = value
            with open(history_path, 'w') as f:
                json.dump(serializable_history, f)
        
        if not name:
            name = f"{symbol}_{model_type}_{datetime.now().strftime('%Y%m%d_%H%M')}"
        
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO models (
                    id, name, symbol, model_type, config_json,
                    lookback, epochs, batch_size,
                    val_loss, val_mae, train_loss, train_mae, mse,
                    training_samples, validation_samples, total_epochs_run,
                    training_time_seconds, gpu_used,
                    model_path, scaler_path, history_path,
                    source, batch_job_id, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                model_id,
                name,
                symbol.upper(),
                model_type,
                json.dumps(config),
                config.get('lookback', 60),
                config.get('epochs', 50),
                config.get('batch_size', 32),
                metrics.get('val_loss'),
                metrics.get('val_mae'),
                metrics.get('train_loss'),
                metrics.get('train_mae'),
                metrics.get('mse'),
                metrics.get('training_samples'),
                metrics.get('validation_samples'),
                metrics.get('total_epochs_run'),
                training_time,
                1 if gpu_used else 0,
                model_path,
                scaler_path,
                history_path,
                source,
                batch_job_id,
                'trained'
            ))
            conn.commit()
        
        return model_id
    
    @staticmethod
    def load_model(model_id: str) -> Tuple[Any, Any, Dict]:
        """
        Load a model from the registry.
        
        Args:
            model_id: The model's unique identifier
            
        Returns:
            Tuple of (model, scaler, model_info_dict)
        """
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM models WHERE id = ?", (model_id,))
            row = cursor.fetchone()
        
        if not row:
            raise ValueError(f"Model {model_id} not found in registry")
        
        model_info = dict(row)
        model_path = model_info['model_path']
        scaler_path = model_info['scaler_path']
        model_type = model_info['model_type']
        
        if model_type == 'xgboost':
            import xgboost as xgb
            model = xgb.XGBRegressor()
            model.load_model(model_path)
        elif model_type in ['random_forest', 'ensemble']:
            with open(model_path, 'rb') as f:
                model = pickle.load(f)  # nosec B301 - trusted internal model files
        else:
            try:
                from tensorflow import keras
                model = keras.models.load_model(model_path)
            except ImportError:
                raise ImportError("TensorFlow not available. Use remote compute for LSTM/GRU models.")
        
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)  # nosec B301 - trusted internal scaler files
        
        return model, scaler, model_info
    
    @staticmethod
    def get_models_for_symbol(symbol: str, limit: int = 10) -> List[Dict]:
        """Get all models trained for a specific symbol."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM models 
                WHERE symbol = ? 
                ORDER BY created_at DESC 
                LIMIT ?
            """, (symbol.upper(), limit))
            rows = cursor.fetchall()
        
        return [dict(row) for row in rows]
    
    @staticmethod
    def get_active_model(symbol: str) -> Optional[Dict]:
        """Get the currently active model for a symbol."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM models 
                WHERE symbol = ? AND is_active = 1
                LIMIT 1
            """, (symbol.upper(),))
            row = cursor.fetchone()
        
        return dict(row) if row else None
    
    @staticmethod
    def set_active_model(model_id: str) -> bool:
        """Set a model as the active model for its symbol."""
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("SELECT symbol FROM models WHERE id = ?", (model_id,))
            row = cursor.fetchone()
            if not row:
                return False
            
            symbol = row['symbol']
            
            cursor.execute("""
                UPDATE models SET is_active = 0 WHERE symbol = ?
            """, (symbol,))
            
            cursor.execute("""
                UPDATE models SET is_active = 1 WHERE id = ?
            """, (model_id,))
            
            conn.commit()
        
        return True
    
    @staticmethod
    def get_all_models(limit: int = 50, order_by: str = 'created_at') -> List[Dict]:
        """Get all models in the registry."""
        with get_connection() as conn:
            cursor = conn.cursor()
            if order_by == 'val_loss':
                cursor.execute("SELECT * FROM models ORDER BY val_loss DESC LIMIT ?", (limit,))
            elif order_by == 'val_mae':
                cursor.execute("SELECT * FROM models ORDER BY val_mae DESC LIMIT ?", (limit,))
            elif order_by == 'symbol':
                cursor.execute("SELECT * FROM models ORDER BY symbol DESC LIMIT ?", (limit,))
            else:
                cursor.execute("SELECT * FROM models ORDER BY created_at DESC LIMIT ?", (limit,))
            rows = cursor.fetchall()
        
        return [dict(row) for row in rows]
    
    @staticmethod
    def get_best_model(symbol: str, metric: str = 'val_loss') -> Optional[Dict]:
        """Get the best performing model for a symbol based on a metric."""
        with get_connection() as conn:
            cursor = conn.cursor()
            if metric == 'val_mae':
                cursor.execute(
                    "SELECT * FROM models WHERE symbol = ? AND val_mae IS NOT NULL ORDER BY val_mae ASC LIMIT 1",
                    (symbol.upper(),)
                )
            elif metric == 'mse':
                cursor.execute(
                    "SELECT * FROM models WHERE symbol = ? AND mse IS NOT NULL ORDER BY mse ASC LIMIT 1",
                    (symbol.upper(),)
                )
            else:
                cursor.execute(
                    "SELECT * FROM models WHERE symbol = ? AND val_loss IS NOT NULL ORDER BY val_loss ASC LIMIT 1",
                    (symbol.upper(),)
                )
            row = cursor.fetchone()
        
        return dict(row) if row else None
    
    @staticmethod
    def delete_model(model_id: str) -> bool:
        """Delete a model and its artifacts."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT model_path, scaler_path, history_path FROM models WHERE id = ?", (model_id,))
            row = cursor.fetchone()
            
            if not row:
                return False
            
            for path_key in ['model_path', 'scaler_path', 'history_path']:
                path = row[path_key]
                if path and os.path.exists(path):
                    if os.path.isdir(path):
                        import shutil
                        shutil.rmtree(path)
                    else:
                        os.remove(path)
            
            cursor.execute("DELETE FROM models WHERE id = ?", (model_id,))
            conn.commit()
        
        return True
    
    @staticmethod
    def get_model_count(symbol: str = None) -> int:
        """Get count of models in registry."""
        with get_connection() as conn:
            cursor = conn.cursor()
            if symbol:
                cursor.execute("SELECT COUNT(*) FROM models WHERE symbol = ?", (symbol.upper(),))
            else:
                cursor.execute("SELECT COUNT(*) FROM models")
            return cursor.fetchone()[0]
    
    @staticmethod
    def compare_models(model_ids: List[str]) -> List[Dict]:
        """Get comparison data for multiple models."""
        with get_connection() as conn:
            cursor = conn.cursor()
            placeholders = ','.join(['?'] * len(model_ids))
            query = (
                "SELECT id, name, model_type, symbol, created_at, "
                "val_loss, val_mae, mse, "
                "lookback, epochs, batch_size, "
                "training_time_seconds, gpu_used, is_active "
                "FROM models "
                "WHERE id IN (" + placeholders + ") "
                "ORDER BY val_loss ASC"
            )
            cursor.execute(query, model_ids)
            rows = cursor.fetchall()
        
        return [dict(row) for row in rows]
    
    @staticmethod
    def save_comparison(
        name: str,
        symbol: str,
        model_ids: List[str],
        winner_id: str = None,
        metrics: Dict = None,
        notes: str = None
    ) -> str:
        """Save a model comparison record."""
        comparison_id = str(uuid.uuid4())[:8]
        
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO model_comparisons (
                    id, name, symbol, model_ids_json, winner_model_id,
                    comparison_metrics_json, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                comparison_id,
                name,
                symbol.upper(),
                json.dumps(model_ids),
                winner_id,
                json.dumps(metrics or {}),
                notes
            ))
            conn.commit()
        
        return comparison_id


init_model_registry()
