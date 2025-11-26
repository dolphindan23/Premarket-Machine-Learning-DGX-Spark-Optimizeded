"""
Analysis Tracker Module

Provides comprehensive tracking of ML training sessions, predictions, and 
their accuracy against actual market data. Uses PostgreSQL for persistence.
"""

import os
import json
import hashlib
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor, Json
    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False
    print("⚠ psycopg2 not available - analysis tracking will be disabled")


class AnalysisTracker:
    """
    Tracks ML training sessions and predictions with full parameter history.
    Enables comparison of predictions against actual market data.
    """
    
    def __init__(self):
        self.db_url = os.environ.get('DATABASE_URL')
        self.connected = False
        
        if not PSYCOPG2_AVAILABLE:
            print("⚠ Analysis Tracker: Database driver not available")
            return
            
        if not self.db_url:
            print("⚠ Analysis Tracker: DATABASE_URL not set")
            return
        
        try:
            self._init_database()
            self.connected = True
            print("✓ Analysis Tracker: Connected to PostgreSQL")
        except Exception as e:
            print(f"⚠ Analysis Tracker: Database connection failed - {e}")
    
    def _get_connection(self):
        """Get a new database connection."""
        if not self.db_url:
            return None
        return psycopg2.connect(self.db_url)
    
    def _init_database(self):
        """Initialize database schema for analysis tracking."""
        conn = self._get_connection()
        if not conn:
            return
            
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS training_sessions (
                        id SERIAL PRIMARY KEY,
                        session_id VARCHAR(64) UNIQUE NOT NULL,
                        ticker VARCHAR(20),
                        company_name VARCHAR(255),
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        
                        -- Model Configuration
                        model_type VARCHAR(50),
                        layer1_units INTEGER,
                        layer2_units INTEGER,
                        dropout_rate REAL,
                        epochs INTEGER,
                        batch_size INTEGER,
                        lookback_period INTEGER,
                        
                        -- Training Data Info
                        data_start_date DATE,
                        data_end_date DATE,
                        total_samples INTEGER,
                        training_samples INTEGER,
                        validation_samples INTEGER,
                        
                        -- Training Results
                        final_loss REAL,
                        final_val_loss REAL,
                        best_epoch INTEGER,
                        training_time_seconds REAL,
                        gpu_used BOOLEAN DEFAULT FALSE,
                        mixed_precision BOOLEAN DEFAULT FALSE,
                        
                        -- Model file reference
                        model_file_path VARCHAR(500),
                        
                        -- Additional metadata as JSON
                        metadata JSONB DEFAULT '{}'
                    );
                    
                    CREATE TABLE IF NOT EXISTS predictions (
                        id SERIAL PRIMARY KEY,
                        prediction_id VARCHAR(64) UNIQUE NOT NULL,
                        training_session_id VARCHAR(64) REFERENCES training_sessions(session_id) ON DELETE SET NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        
                        -- Prediction Parameters
                        ticker VARCHAR(20),
                        company_name VARCHAR(255),
                        prediction_horizon INTEGER,
                        mc_samples INTEGER,
                        lookback_used INTEGER,
                        
                        -- Input Data Info
                        last_known_date DATE,
                        last_known_price REAL,
                        
                        -- Predictions (stored as JSON array)
                        predicted_dates JSONB,
                        predicted_prices JSONB,
                        predicted_uncertainties JSONB,
                        confidence_intervals JSONB,
                        
                        -- Trading signals
                        signals JSONB,
                        
                        -- Verification status
                        verified BOOLEAN DEFAULT FALSE,
                        verified_at TIMESTAMP,
                        
                        -- Additional metadata
                        metadata JSONB DEFAULT '{}'
                    );
                    
                    CREATE TABLE IF NOT EXISTS actual_outcomes (
                        id SERIAL PRIMARY KEY,
                        prediction_id VARCHAR(64) REFERENCES predictions(prediction_id) ON DELETE CASCADE,
                        outcome_date DATE NOT NULL,
                        predicted_price REAL,
                        actual_price REAL,
                        error REAL,
                        error_percent REAL,
                        direction_correct BOOLEAN,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        
                        UNIQUE(prediction_id, outcome_date)
                    );
                    
                    CREATE TABLE IF NOT EXISTS accuracy_summary (
                        id SERIAL PRIMARY KEY,
                        prediction_id VARCHAR(64) REFERENCES predictions(prediction_id) ON DELETE CASCADE UNIQUE,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        
                        -- Accuracy Metrics
                        mae REAL,
                        rmse REAL,
                        mape REAL,
                        directional_accuracy REAL,
                        days_verified INTEGER,
                        total_days INTEGER,
                        
                        -- Best/Worst performance
                        best_day_error REAL,
                        worst_day_error REAL
                    );
                    
                    -- Indexes for faster queries
                    CREATE INDEX IF NOT EXISTS idx_training_ticker ON training_sessions(ticker);
                    CREATE INDEX IF NOT EXISTS idx_training_created ON training_sessions(created_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_predictions_ticker ON predictions(ticker);
                    CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_outcomes_date ON actual_outcomes(outcome_date);
                """)
                conn.commit()
        finally:
            conn.close()
    
    def _generate_id(self, prefix: str = "") -> str:
        """Generate a unique ID for records."""
        timestamp = datetime.now().isoformat()
        random_part = hashlib.md5(f"{timestamp}{os.urandom(8).hex()}".encode()).hexdigest()[:12]
        return f"{prefix}{random_part}" if prefix else random_part
    
    def save_training_session(
        self,
        ticker: str,
        company_name: str,
        model_config: Dict[str, Any],
        training_results: Dict[str, Any],
        data_info: Dict[str, Any],
        model_file_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Save a completed training session with all parameters and results.
        
        Returns:
            session_id if successful, None otherwise
        """
        if not self.connected:
            return None
        
        session_id = self._generate_id("train_")
        
        conn = self._get_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor() as cur:
                history = training_results.get('history', {})
                losses = history.get('loss', [])
                val_losses = history.get('val_loss', [])
                
                best_epoch = 1
                if val_losses:
                    best_epoch = val_losses.index(min(val_losses)) + 1
                
                cur.execute("""
                    INSERT INTO training_sessions (
                        session_id, ticker, company_name,
                        model_type, layer1_units, layer2_units, dropout_rate,
                        epochs, batch_size, lookback_period,
                        data_start_date, data_end_date, total_samples,
                        training_samples, validation_samples,
                        final_loss, final_val_loss, best_epoch,
                        training_time_seconds, gpu_used, mixed_precision,
                        model_file_path, metadata
                    ) VALUES (
                        %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s,
                        %s, %s, %s,
                        %s, %s,
                        %s, %s, %s,
                        %s, %s, %s,
                        %s, %s
                    )
                """, (
                    session_id,
                    ticker,
                    company_name,
                    model_config.get('model_type', 'lstm'),
                    model_config.get('lstm_units_1', model_config.get('layer1_units', 128)),
                    model_config.get('lstm_units_2', model_config.get('layer2_units', 64)),
                    model_config.get('dropout', model_config.get('dropout_rate', 0.2)),
                    model_config.get('epochs', 50),
                    model_config.get('batch_size', 32),
                    model_config.get('lookback', 60),
                    data_info.get('start_date'),
                    data_info.get('end_date'),
                    data_info.get('total_samples', 0),
                    data_info.get('training_samples', 0),
                    data_info.get('validation_samples', 0),
                    losses[-1] if losses else None,
                    val_losses[-1] if val_losses else None,
                    best_epoch,
                    training_results.get('training_time', 0),
                    training_results.get('gpu_used', False),
                    training_results.get('mixed_precision', False),
                    model_file_path,
                    Json({
                        'full_history': history,
                        'test_score': training_results.get('test_score'),
                        'early_stopped': len(losses) < model_config.get('epochs', 50)
                    })
                ))
                conn.commit()
                return session_id
        except Exception as e:
            print(f"Error saving training session: {e}")
            conn.rollback()
            return None
        finally:
            conn.close()
    
    def save_prediction(
        self,
        ticker: str,
        company_name: str,
        training_session_id: Optional[str],
        prediction_params: Dict[str, Any],
        predictions: Dict[str, Any],
        input_data_info: Dict[str, Any]
    ) -> Optional[str]:
        """
        Save a prediction run with all parameters and outputs.
        
        Returns:
            prediction_id if successful, None otherwise
        """
        if not self.connected:
            return None
        
        prediction_id = self._generate_id("pred_")
        
        conn = self._get_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO predictions (
                        prediction_id, training_session_id,
                        ticker, company_name,
                        prediction_horizon, mc_samples, lookback_used,
                        last_known_date, last_known_price,
                        predicted_dates, predicted_prices,
                        predicted_uncertainties, confidence_intervals,
                        signals, metadata
                    ) VALUES (
                        %s, %s,
                        %s, %s,
                        %s, %s, %s,
                        %s, %s,
                        %s, %s,
                        %s, %s,
                        %s, %s
                    )
                """, (
                    prediction_id,
                    training_session_id,
                    ticker,
                    company_name,
                    prediction_params.get('days_ahead', 1),
                    prediction_params.get('mc_samples', 30),
                    prediction_params.get('lookback', 60),
                    input_data_info.get('last_date'),
                    input_data_info.get('last_price'),
                    Json(predictions.get('dates', [])),
                    Json(predictions.get('prices', [])),
                    Json(predictions.get('uncertainties', [])),
                    Json(predictions.get('confidence_intervals', {})),
                    Json(predictions.get('signals', [])),
                    Json({
                        'data_source': input_data_info.get('source', 'unknown'),
                        'data_points_used': input_data_info.get('data_points', 0)
                    })
                ))
                conn.commit()
                return prediction_id
        except Exception as e:
            print(f"Error saving prediction: {e}")
            conn.rollback()
            return None
        finally:
            conn.close()
    
    def verify_prediction(
        self,
        prediction_id: str,
        actual_data: pd.DataFrame
    ) -> Optional[Dict[str, Any]]:
        """
        Compare a saved prediction against actual market data.
        Updates the actual_outcomes and accuracy_summary tables.
        
        Args:
            prediction_id: The prediction to verify
            actual_data: DataFrame with 'date' and 'close' columns
            
        Returns:
            Dict with accuracy metrics if successful
        """
        if not self.connected:
            return None
        
        conn = self._get_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT predicted_dates, predicted_prices, last_known_price
                    FROM predictions WHERE prediction_id = %s
                """, (prediction_id,))
                
                pred_row = cur.fetchone()
                if not pred_row:
                    return None
                
                predicted_dates = pred_row['predicted_dates']
                predicted_prices = pred_row['predicted_prices']
                last_price = pred_row['last_known_price']
                
                if isinstance(predicted_dates, str):
                    predicted_dates = json.loads(predicted_dates)
                if isinstance(predicted_prices, str):
                    predicted_prices = json.loads(predicted_prices)
                
                if 'date' in actual_data.columns:
                    actual_data['date'] = pd.to_datetime(actual_data['date'])
                    actual_data = actual_data.set_index('date')
                
                outcomes = []
                for pred_date_str, pred_price in zip(predicted_dates, predicted_prices):
                    pred_date = pd.to_datetime(pred_date_str)
                    
                    if pred_date in actual_data.index:
                        actual_price = float(actual_data.loc[pred_date, 'close'])
                        error = pred_price - actual_price
                        error_pct = (error / actual_price) * 100 if actual_price != 0 else 0
                        
                        pred_direction = pred_price > last_price
                        actual_direction = actual_price > last_price
                        direction_correct = pred_direction == actual_direction
                        
                        outcomes.append({
                            'date': pred_date.date(),
                            'predicted': pred_price,
                            'actual': actual_price,
                            'error': error,
                            'error_pct': error_pct,
                            'direction_correct': direction_correct
                        })
                        
                        cur.execute("""
                            INSERT INTO actual_outcomes (
                                prediction_id, outcome_date,
                                predicted_price, actual_price,
                                error, error_percent, direction_correct
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT (prediction_id, outcome_date) 
                            DO UPDATE SET
                                actual_price = EXCLUDED.actual_price,
                                error = EXCLUDED.error,
                                error_percent = EXCLUDED.error_percent,
                                direction_correct = EXCLUDED.direction_correct
                        """, (
                            prediction_id,
                            pred_date.date(),
                            pred_price,
                            actual_price,
                            error,
                            error_pct,
                            direction_correct
                        ))
                        
                        last_price = actual_price
                
                if outcomes:
                    errors = [abs(o['error']) for o in outcomes]
                    error_pcts = [abs(o['error_pct']) for o in outcomes]
                    directions = [o['direction_correct'] for o in outcomes]
                    
                    mae = np.mean(errors)
                    rmse = np.sqrt(np.mean([e**2 for e in errors]))
                    mape = np.mean(error_pcts)
                    directional_accuracy = sum(directions) / len(directions) * 100
                    
                    cur.execute("""
                        INSERT INTO accuracy_summary (
                            prediction_id, mae, rmse, mape,
                            directional_accuracy, days_verified, total_days,
                            best_day_error, worst_day_error
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (prediction_id) DO UPDATE SET
                            mae = EXCLUDED.mae,
                            rmse = EXCLUDED.rmse,
                            mape = EXCLUDED.mape,
                            directional_accuracy = EXCLUDED.directional_accuracy,
                            days_verified = EXCLUDED.days_verified,
                            total_days = EXCLUDED.total_days,
                            best_day_error = EXCLUDED.best_day_error,
                            worst_day_error = EXCLUDED.worst_day_error,
                            updated_at = CURRENT_TIMESTAMP
                    """, (
                        prediction_id,
                        mae, rmse, mape,
                        directional_accuracy,
                        len(outcomes),
                        len(predicted_dates),
                        min(error_pcts),
                        max(error_pcts)
                    ))
                    
                    cur.execute("""
                        UPDATE predictions 
                        SET verified = TRUE, verified_at = CURRENT_TIMESTAMP
                        WHERE prediction_id = %s
                    """, (prediction_id,))
                    
                    conn.commit()
                    
                    return {
                        'prediction_id': prediction_id,
                        'days_verified': len(outcomes),
                        'total_days': len(predicted_dates),
                        'mae': mae,
                        'rmse': rmse,
                        'mape': mape,
                        'directional_accuracy': directional_accuracy,
                        'outcomes': outcomes
                    }
                
                return None
                
        except Exception as e:
            print(f"Error verifying prediction: {e}")
            conn.rollback()
            return None
        finally:
            conn.close()
    
    def get_training_sessions(
        self,
        ticker: Optional[str] = None,
        limit: int = 50,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """Get list of training sessions with optional filtering."""
        if not self.connected:
            return []
        
        conn = self._get_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                if ticker:
                    cur.execute("""
                        SELECT * FROM training_sessions 
                        WHERE ticker = %s
                        ORDER BY created_at DESC
                        LIMIT %s OFFSET %s
                    """, (ticker.upper(), limit, offset))
                else:
                    cur.execute("""
                        SELECT * FROM training_sessions 
                        ORDER BY created_at DESC
                        LIMIT %s OFFSET %s
                    """, (limit, offset))
                
                return [dict(row) for row in cur.fetchall()]
        except Exception as e:
            print(f"Error fetching training sessions: {e}")
            return []
        finally:
            conn.close()
    
    def get_predictions(
        self,
        ticker: Optional[str] = None,
        verified_only: bool = False,
        limit: int = 50,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """Get list of predictions with optional filtering."""
        if not self.connected:
            return []
        
        conn = self._get_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                query = """
                    SELECT p.*, a.mae, a.rmse, a.mape, a.directional_accuracy,
                           a.days_verified, a.total_days
                    FROM predictions p
                    LEFT JOIN accuracy_summary a ON p.prediction_id = a.prediction_id
                    WHERE 1=1
                """
                params = []
                
                if ticker:
                    query += " AND p.ticker = %s"
                    params.append(ticker.upper())
                
                if verified_only:
                    query += " AND p.verified = TRUE"
                
                query += " ORDER BY p.created_at DESC LIMIT %s OFFSET %s"
                params.extend([limit, offset])
                
                cur.execute(query, params)
                return [dict(row) for row in cur.fetchall()]
        except Exception as e:
            print(f"Error fetching predictions: {e}")
            return []
        finally:
            conn.close()
    
    def get_prediction_details(self, prediction_id: str) -> Optional[Dict[str, Any]]:
        """Get full details of a specific prediction including outcomes."""
        if not self.connected:
            return None
        
        conn = self._get_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT p.*, a.mae, a.rmse, a.mape, a.directional_accuracy,
                           a.days_verified, a.total_days,
                           t.model_type, t.layer1_units, t.layer2_units,
                           t.epochs, t.batch_size, t.final_loss, t.final_val_loss
                    FROM predictions p
                    LEFT JOIN accuracy_summary a ON p.prediction_id = a.prediction_id
                    LEFT JOIN training_sessions t ON p.training_session_id = t.session_id
                    WHERE p.prediction_id = %s
                """, (prediction_id,))
                
                pred = cur.fetchone()
                if not pred:
                    return None
                
                result = dict(pred)
                
                cur.execute("""
                    SELECT * FROM actual_outcomes
                    WHERE prediction_id = %s
                    ORDER BY outcome_date
                """, (prediction_id,))
                
                result['outcomes'] = [dict(row) for row in cur.fetchall()]
                return result
                
        except Exception as e:
            print(f"Error fetching prediction details: {e}")
            return None
        finally:
            conn.close()
    
    def get_unverified_predictions(self, ticker: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get predictions that haven't been verified yet and are past their prediction dates."""
        if not self.connected:
            return []
        
        conn = self._get_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                query = """
                    SELECT * FROM predictions
                    WHERE verified = FALSE
                    AND created_at < NOW() - INTERVAL '1 day'
                """
                params = []
                
                if ticker:
                    query += " AND ticker = %s"
                    params.append(ticker.upper())
                
                query += " ORDER BY created_at DESC"
                
                cur.execute(query, params)
                return [dict(row) for row in cur.fetchall()]
        except Exception as e:
            print(f"Error fetching unverified predictions: {e}")
            return []
        finally:
            conn.close()
    
    def get_ticker_performance_summary(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Get overall prediction performance summary for a ticker."""
        if not self.connected:
            return None
        
        conn = self._get_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT 
                        COUNT(*) as total_predictions,
                        COUNT(CASE WHEN verified THEN 1 END) as verified_predictions,
                        AVG(a.mae) as avg_mae,
                        AVG(a.rmse) as avg_rmse,
                        AVG(a.mape) as avg_mape,
                        AVG(a.directional_accuracy) as avg_directional_accuracy,
                        MIN(p.created_at) as first_prediction,
                        MAX(p.created_at) as last_prediction
                    FROM predictions p
                    LEFT JOIN accuracy_summary a ON p.prediction_id = a.prediction_id
                    WHERE p.ticker = %s
                """, (ticker.upper(),))
                
                result = cur.fetchone()
                if result:
                    return dict(result)
                return None
                
        except Exception as e:
            print(f"Error fetching ticker summary: {e}")
            return None
        finally:
            conn.close()
    
    def get_all_tickers(self) -> List[str]:
        """Get list of all tickers with saved analyses."""
        if not self.connected:
            return []
        
        conn = self._get_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT DISTINCT ticker FROM (
                        SELECT ticker FROM training_sessions
                        UNION
                        SELECT ticker FROM predictions
                    ) combined
                    WHERE ticker IS NOT NULL
                    ORDER BY ticker
                """)
                return [row[0] for row in cur.fetchall()]
        except Exception as e:
            print(f"Error fetching tickers: {e}")
            return []
        finally:
            conn.close()
    
    def delete_training_session(self, session_id: str) -> bool:
        """Delete a training session."""
        if not self.connected:
            return False
        
        conn = self._get_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM training_sessions WHERE session_id = %s", (session_id,))
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error deleting training session: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    def delete_prediction(self, prediction_id: str) -> bool:
        """Delete a prediction and its outcomes."""
        if not self.connected:
            return False
        
        conn = self._get_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM predictions WHERE prediction_id = %s", (prediction_id,))
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error deleting prediction: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    def export_to_dataframe(self, data_type: str = 'predictions') -> pd.DataFrame:
        """Export data to a pandas DataFrame for download."""
        if not self.connected:
            return pd.DataFrame()
        
        conn = self._get_connection()
        if not conn:
            return pd.DataFrame()
        
        try:
            if data_type == 'predictions':
                query = """
                    SELECT p.prediction_id, p.created_at, p.ticker, p.company_name,
                           p.prediction_horizon, p.mc_samples, p.last_known_date,
                           p.last_known_price, p.verified,
                           a.mae, a.rmse, a.mape, a.directional_accuracy
                    FROM predictions p
                    LEFT JOIN accuracy_summary a ON p.prediction_id = a.prediction_id
                    ORDER BY p.created_at DESC
                """
            else:
                query = """
                    SELECT session_id, created_at, ticker, company_name,
                           model_type, layer1_units, layer2_units, dropout_rate,
                           epochs, batch_size, lookback_period,
                           data_start_date, data_end_date, total_samples,
                           final_loss, final_val_loss, best_epoch,
                           training_time_seconds, gpu_used
                    FROM training_sessions
                    ORDER BY created_at DESC
                """
            
            return pd.read_sql(query, conn)
        except Exception as e:
            print(f"Error exporting data: {e}")
            return pd.DataFrame()
        finally:
            conn.close()


_tracker_instance = None
_tracker_init_attempted = False

def get_tracker() -> Optional[AnalysisTracker]:
    """Get singleton instance of AnalysisTracker. Returns None if DB unavailable."""
    global _tracker_instance, _tracker_init_attempted
    
    if _tracker_init_attempted:
        return _tracker_instance
    
    _tracker_init_attempted = True
    
    if not PSYCOPG2_AVAILABLE:
        print("⚠ AnalysisTracker: psycopg2 not available, tracking disabled")
        return None
    
    db_url = os.environ.get('DATABASE_URL')
    if not db_url:
        print("⚠ AnalysisTracker: DATABASE_URL not set, tracking disabled")
        return None
    
    try:
        _tracker_instance = AnalysisTracker()
        if not _tracker_instance.connected:
            print("⚠ AnalysisTracker: Database connection failed, tracking disabled")
            _tracker_instance = None
    except Exception as e:
        print(f"⚠ AnalysisTracker: Initialization failed - {e}")
        _tracker_instance = None
    
    return _tracker_instance
