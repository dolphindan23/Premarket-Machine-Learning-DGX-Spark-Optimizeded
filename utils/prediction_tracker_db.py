"""
Prediction Tracker Database Module

Provides persistent storage for tracking predictions over time, comparing them against
actual prices, and measuring model performance. This is a comprehensive system for:
- Logging every prediction run with full parameter fingerprinting
- Storing predicted price curves for chart overlays
- Automatically settling predictions against actuals at defined horizons
- Computing accuracy metrics (MAE, MAPE, directional accuracy)

Uses SQLite for local-only deployment on DGX Spark.
"""

import sqlite3
import json
import hashlib
import os
import logging
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Tuple
from contextlib import contextmanager
import uuid

logger = logging.getLogger(__name__)

DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'prediction_tracking.db')


def get_db_path():
    return os.path.abspath(DB_PATH)


@contextmanager
def get_connection():
    conn = sqlite3.connect(get_db_path(), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
    finally:
        conn.close()


def canonical_json(obj: Any) -> str:
    """Create a canonical JSON string with stable key ordering for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), default=str)


def compute_hash(obj: Any) -> str:
    """Compute SHA-256 hash of a canonicalized object."""
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()[:16]


def init_database():
    """Initialize the prediction tracking database with all tables and indexes."""
    with get_connection() as conn:
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prediction_runs (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                as_of_ts TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL DEFAULT '1d',
                
                model_type TEXT NOT NULL,
                model_version TEXT,
                engine TEXT,
                
                params_json TEXT NOT NULL,
                params_hash TEXT NOT NULL,
                
                dataset_ref_json TEXT,
                dataset_hash TEXT,
                
                y0 REAL,
                current_price REAL,
                
                forecast_days INTEGER DEFAULT 5,
                lookback INTEGER,
                
                compute_backend TEXT,
                training_duration_ms INTEGER,
                
                notes TEXT,
                tags_json TEXT,
                
                batch_job_id TEXT,
                bundle_id TEXT,
                source TEXT DEFAULT 'batch'
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prediction_points (
                run_id TEXT NOT NULL,
                t TEXT NOT NULL,
                day_offset INTEGER NOT NULL,
                y_hat REAL NOT NULL,
                p10 REAL,
                p50 REAL,
                p90 REAL,
                PRIMARY KEY (run_id, t),
                FOREIGN KEY(run_id) REFERENCES prediction_runs(id) ON DELETE CASCADE
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prediction_settlements (
                run_id TEXT NOT NULL,
                horizon TEXT NOT NULL,
                target_ts TEXT NOT NULL,
                
                y_hat REAL NOT NULL,
                y_actual REAL,
                y0 REAL NOT NULL,
                
                abs_err REAL,
                pct_err REAL,
                direction_ok INTEGER,
                
                settled_at TEXT,
                price_source TEXT,
                
                PRIMARY KEY (run_id, horizon),
                FOREIGN KEY(run_id) REFERENCES prediction_runs(id) ON DELETE CASCADE
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prediction_tags (
                run_id TEXT NOT NULL,
                tag TEXT NOT NULL,
                PRIMARY KEY (run_id, tag),
                FOREIGN KEY(run_id) REFERENCES prediction_runs(id) ON DELETE CASCADE
            )
        """)
        
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_runs_symbol_time ON prediction_runs(symbol, as_of_ts DESC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_runs_model_time ON prediction_runs(model_type, created_at DESC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_runs_params_hash ON prediction_runs(params_hash)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_runs_created ON prediction_runs(created_at DESC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_runs_batch ON prediction_runs(batch_job_id)")
        
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_points_run_time ON prediction_points(run_id, t)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_points_day ON prediction_points(run_id, day_offset)")
        
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_settlement_due ON prediction_settlements(target_ts) WHERE y_actual IS NULL")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_settlement_run ON prediction_settlements(run_id)")
        
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tags_tag ON prediction_tags(tag)")
        
        for col_def in [
            ("batch_job_id", "TEXT"),
            ("bundle_id", "TEXT"),
            ("training_duration_ms", "INTEGER"),
            ("forecast_days", "INTEGER DEFAULT 5"),
            ("lookback", "INTEGER"),
            ("current_price", "REAL"),
            ("tags_json", "TEXT"),
            ("source", "TEXT DEFAULT 'batch'")
        ]:
            try:
                cursor.execute(f"ALTER TABLE prediction_runs ADD COLUMN {col_def[0]} {col_def[1]}")
            except sqlite3.OperationalError:
                pass
        
        cursor.execute("UPDATE prediction_runs SET source = 'batch' WHERE source IS NULL")
        
        conn.commit()


class PredictionTrackerRepository:
    """Repository for managing prediction tracking."""
    
    @staticmethod
    def create_run(
        symbol: str,
        model_type: str,
        params: Dict[str, Any],
        as_of_ts: str = None,
        y0: float = None,
        current_price: float = None,
        model_version: str = None,
        engine: str = None,
        dataset_ref: Dict[str, Any] = None,
        forecast_days: int = 5,
        lookback: int = None,
        compute_backend: str = None,
        training_duration_ms: int = None,
        notes: str = None,
        tags: List[str] = None,
        batch_job_id: str = None,
        bundle_id: str = None,
        timeframe: str = "1d",
        source: str = "batch"
    ) -> str:
        """
        Create a new prediction run. Returns run_id.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            model_type: Model type (lstm, gru, xgboost, random_forest, ensemble)
            params: Full training parameters dict
            as_of_ts: ISO timestamp when prediction was generated (default: now)
            y0: Baseline price at prediction time (for direction checks)
            current_price: Current price at prediction time
            model_version: Model version or git sha
            engine: Engine used (pytorch, tensorflow, xgboost)
            dataset_ref: Dict describing data source (kaggle slug, date range, etc.)
            forecast_days: Number of days being forecasted
            lookback: Lookback period used
            compute_backend: Compute backend (dgx_spark, gpu_server, etc.)
            training_duration_ms: Training time in milliseconds
            notes: Optional notes
            tags: List of tags for filtering
            batch_job_id: Related batch job ID
            bundle_id: Related export bundle ID
            timeframe: Timeframe (1d, 1h, etc.)
            
        Returns:
            run_id (str)
        """
        run_id = str(uuid.uuid4())[:12]
        now = datetime.utcnow().isoformat() + 'Z'
        as_of_ts = as_of_ts or now
        
        params_json = canonical_json(params)
        params_hash = compute_hash(params)
        
        dataset_ref_json = canonical_json(dataset_ref) if dataset_ref else None
        dataset_hash = compute_hash(dataset_ref) if dataset_ref else None
        
        tags_json = json.dumps(tags) if tags else None
        
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO prediction_runs 
                (id, created_at, as_of_ts, symbol, timeframe, model_type, model_version,
                 engine, params_json, params_hash, dataset_ref_json, dataset_hash,
                 y0, current_price, forecast_days, lookback, compute_backend,
                 training_duration_ms, notes, tags_json, batch_job_id, bundle_id, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run_id, now, as_of_ts, symbol.upper(), timeframe, model_type, model_version,
                engine, params_json, params_hash, dataset_ref_json, dataset_hash,
                y0, current_price, forecast_days, lookback, compute_backend,
                training_duration_ms, notes, tags_json, batch_job_id, bundle_id, source
            ))
            
            if tags:
                for tag in tags:
                    cursor.execute(
                        "INSERT OR IGNORE INTO prediction_tags (run_id, tag) VALUES (?, ?)",
                        (run_id, tag)
                    )
            
            conn.commit()
        
        logger.info(f"Created prediction run {run_id} for {symbol} ({model_type})")
        return run_id
    
    @staticmethod
    def insert_points(
        run_id: str,
        points: List[Dict[str, Any]]
    ) -> int:
        """
        Insert predicted curve points for a run.
        
        Args:
            run_id: The prediction run ID
            points: List of dicts with keys: t (ISO timestamp), day_offset, y_hat, 
                    and optionally p10, p50, p90
                    
        Returns:
            Number of points inserted
        """
        if not points:
            return 0
            
        with get_connection() as conn:
            cursor = conn.cursor()
            for pt in points:
                cursor.execute("""
                    INSERT OR REPLACE INTO prediction_points 
                    (run_id, t, day_offset, y_hat, p10, p50, p90)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    run_id,
                    pt['t'],
                    pt.get('day_offset', 0),
                    pt['y_hat'],
                    pt.get('p10'),
                    pt.get('p50'),
                    pt.get('p90')
                ))
            conn.commit()
            return len(points)
    
    @staticmethod
    def create_settlements(
        run_id: str,
        horizons: List[Dict[str, Any]],
        y0: float
    ) -> int:
        """
        Create settlement rows for a run at specified horizons.
        
        Args:
            run_id: The prediction run ID
            horizons: List of dicts with keys: horizon (e.g., '1D'), target_ts (ISO), y_hat
            y0: Baseline price at prediction time
            
        Returns:
            Number of settlements created
        """
        if not horizons:
            return 0
            
        with get_connection() as conn:
            cursor = conn.cursor()
            for h in horizons:
                cursor.execute("""
                    INSERT OR REPLACE INTO prediction_settlements 
                    (run_id, horizon, target_ts, y_hat, y0)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    run_id,
                    h['horizon'],
                    h['target_ts'],
                    h['y_hat'],
                    y0
                ))
            conn.commit()
            return len(horizons)
    
    @staticmethod
    def get_run(run_id: str) -> Optional[Dict]:
        """Get a prediction run by ID with parsed JSON fields."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM prediction_runs WHERE id = ?", (run_id,))
            row = cursor.fetchone()
            if row:
                result = dict(row)
                if result.get('params_json'):
                    result['params'] = json.loads(result['params_json'])
                if result.get('dataset_ref_json'):
                    result['dataset_ref'] = json.loads(result['dataset_ref_json'])
                if result.get('tags_json'):
                    result['tags'] = json.loads(result['tags_json'])
                return result
        return None
    
    @staticmethod
    def get_run_detail(run_id: str) -> Optional[Dict]:
        """Get a run with its points and settlements."""
        run = PredictionTrackerRepository.get_run(run_id)
        if not run:
            return None
        
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT * FROM prediction_points 
                WHERE run_id = ? ORDER BY day_offset ASC
            """, (run_id,))
            run['points'] = [dict(r) for r in cursor.fetchall()]
            
            cursor.execute("""
                SELECT * FROM prediction_settlements 
                WHERE run_id = ? ORDER BY horizon ASC
            """, (run_id,))
            run['settlements'] = [dict(r) for r in cursor.fetchall()]
        
        return run
    
    @staticmethod
    def list_runs(
        symbol: str = None,
        model_type: str = None,
        limit: int = 50,
        offset: int = 0,
        only_settled: bool = False,
        from_date: str = None,
        to_date: str = None,
        params_hash: str = None,
        batch_job_id: str = None,
        tags: List[str] = None
    ) -> List[Dict]:
        """
        List prediction runs with filters and summary metrics.
        
        Returns runs with settled_count, total_horizons, and avg_pct_err computed.
        """
        conditions = []
        params = []
        
        if symbol:
            conditions.append("r.symbol = ?")
            params.append(symbol.upper())
        if model_type:
            conditions.append("r.model_type = ?")
            params.append(model_type)
        if from_date:
            conditions.append("r.as_of_ts >= ?")
            params.append(from_date)
        if to_date:
            conditions.append("r.as_of_ts <= ?")
            params.append(to_date)
        if params_hash:
            conditions.append("r.params_hash = ?")
            params.append(params_hash)
        if batch_job_id:
            conditions.append("r.batch_job_id = ?")
            params.append(batch_job_id)
        if tags:
            placeholders = ",".join("?" * len(tags))
            conditions.append(f"r.id IN (SELECT run_id FROM prediction_tags WHERE tag IN ({placeholders}))")
            params.extend(tags)
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        
        if only_settled:
            where_clause += " AND EXISTS (SELECT 1 FROM prediction_settlements s WHERE s.run_id = r.id AND s.y_actual IS NOT NULL)"
        
        query = f"""
            SELECT 
                r.*,
                (SELECT COUNT(*) FROM prediction_settlements s WHERE s.run_id = r.id) as total_horizons,
                (SELECT COUNT(*) FROM prediction_settlements s WHERE s.run_id = r.id AND s.y_actual IS NOT NULL) as settled_count,
                (SELECT AVG(s.pct_err) FROM prediction_settlements s WHERE s.run_id = r.id AND s.pct_err IS NOT NULL) as avg_pct_err,
                (SELECT AVG(s.direction_ok) FROM prediction_settlements s WHERE s.run_id = r.id AND s.direction_ok IS NOT NULL) as direction_accuracy
            FROM prediction_runs r
            WHERE {where_clause}
            ORDER BY r.created_at DESC
            LIMIT ? OFFSET ?
        """
        
        params.extend([limit, offset])
        
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            results = []
            for row in rows:
                result = dict(row)
                if result.get('params_json'):
                    result['params'] = json.loads(result['params_json'])
                if result.get('tags_json'):
                    result['tags'] = json.loads(result['tags_json'])
                results.append(result)
            
            return results
    
    @staticmethod
    def get_overlay_data(
        symbol: str,
        from_date: str = None,
        to_date: str = None,
        max_runs: int = 10,
        model_type: str = None
    ) -> Dict[str, Any]:
        """
        Get data for chart overlay: runs with their predicted curves.
        
        Returns:
            Dict with 'runs' containing run metadata + points
        """
        conditions = ["r.symbol = ?"]
        params = [symbol.upper()]
        
        if from_date:
            conditions.append("r.as_of_ts >= ?")
            params.append(from_date)
        if to_date:
            conditions.append("r.as_of_ts <= ?")
            params.append(to_date)
        if model_type:
            conditions.append("r.model_type = ?")
            params.append(model_type)
        
        where_clause = " AND ".join(conditions)
        
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute(f"""
                SELECT r.id, r.as_of_ts, r.model_type, r.model_version, r.params_hash,
                       r.y0, r.forecast_days, r.created_at
                FROM prediction_runs r
                WHERE {where_clause}
                ORDER BY r.created_at DESC
                LIMIT ?
            """, params + [max_runs])
            
            runs = [dict(r) for r in cursor.fetchall()]
            
            for run in runs:
                cursor.execute("""
                    SELECT t, day_offset, y_hat, p10, p50, p90
                    FROM prediction_points
                    WHERE run_id = ?
                    ORDER BY day_offset ASC
                """, (run['id'],))
                run['points'] = [dict(p) for p in cursor.fetchall()]
                
                cursor.execute("""
                    SELECT horizon, target_ts, y_hat, y_actual, direction_ok, pct_err
                    FROM prediction_settlements
                    WHERE run_id = ?
                """, (run['id'],))
                run['settlements'] = [dict(s) for s in cursor.fetchall()]
            
            return {'runs': runs, 'symbol': symbol}
    
    @staticmethod
    def get_unsettled_predictions(limit: int = 500) -> List[Dict]:
        """
        Get settlements that are due for settling (target_ts <= now AND y_actual IS NULL).
        
        Returns list with run_id, horizon, target_ts, y_hat, y0, and symbol.
        """
        now = datetime.utcnow().isoformat() + 'Z'
        
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT s.run_id, s.horizon, s.target_ts, s.y_hat, s.y0,
                       r.symbol, r.model_type
                FROM prediction_settlements s
                JOIN prediction_runs r ON s.run_id = r.id
                WHERE s.y_actual IS NULL AND s.target_ts <= ?
                ORDER BY s.target_ts ASC
                LIMIT ?
            """, (now, limit))
            return [dict(row) for row in cursor.fetchall()]
    
    @staticmethod
    def settle_prediction(
        run_id: str,
        horizon: str,
        y_actual: float,
        price_source: str = None
    ) -> bool:
        """
        Settle a prediction by recording the actual price and computing metrics.
        
        Args:
            run_id: The prediction run ID
            horizon: The horizon (e.g., '1D', '5D')
            y_actual: The actual price at target_ts
            price_source: Source of the price (e.g., 'alpha_vantage', 'kaggle')
            
        Returns:
            True if settled successfully
        """
        now = datetime.utcnow().isoformat() + 'Z'
        
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT y_hat, y0 FROM prediction_settlements
                WHERE run_id = ? AND horizon = ?
            """, (run_id, horizon))
            row = cursor.fetchone()
            
            if not row:
                return False
            
            y_hat = row['y_hat']
            y0 = row['y0']
            
            abs_err = abs(y_actual - y_hat) if y_actual else None
            pct_err = (abs_err / y_actual * 100) if y_actual and abs_err else None
            
            if y0 and y_actual and y_hat:
                predicted_direction = 1 if y_hat > y0 else (-1 if y_hat < y0 else 0)
                actual_direction = 1 if y_actual > y0 else (-1 if y_actual < y0 else 0)
                direction_ok = 1 if predicted_direction == actual_direction else 0
            else:
                direction_ok = None
            
            cursor.execute("""
                UPDATE prediction_settlements
                SET y_actual = ?, abs_err = ?, pct_err = ?, direction_ok = ?,
                    settled_at = ?, price_source = ?
                WHERE run_id = ? AND horizon = ?
            """, (y_actual, abs_err, pct_err, direction_ok, now, price_source, run_id, horizon))
            
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def get_model_performance(
        symbol: str = None,
        model_type: str = None,
        horizon: str = None,
        limit: int = 100
    ) -> Dict[str, Any]:
        """
        Get aggregated performance metrics for a model/symbol combination.
        
        Returns metrics like directional accuracy, median APE, worst miss, drift.
        """
        conditions = ["s.y_actual IS NOT NULL"]
        params = []
        
        if symbol:
            conditions.append("r.symbol = ?")
            params.append(symbol.upper())
        if model_type:
            conditions.append("r.model_type = ?")
            params.append(model_type)
        if horizon:
            conditions.append("s.horizon = ?")
            params.append(horizon)
        
        where_clause = " AND ".join(conditions)
        
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute(f"""
                SELECT 
                    COUNT(*) as total_settled,
                    AVG(s.direction_ok) as direction_accuracy,
                    AVG(s.pct_err) as avg_pct_err,
                    MAX(s.pct_err) as max_pct_err,
                    AVG(s.y_hat - s.y_actual) as avg_drift,
                    r.model_type,
                    r.symbol
                FROM prediction_settlements s
                JOIN prediction_runs r ON s.run_id = r.id
                WHERE {where_clause}
                GROUP BY r.model_type, r.symbol
                ORDER BY total_settled DESC
                LIMIT ?
            """, params + [limit])
            
            results = [dict(row) for row in cursor.fetchall()]
            
            return {
                'performance_by_model': results,
                'filters': {
                    'symbol': symbol,
                    'model_type': model_type,
                    'horizon': horizon
                }
            }
    
    @staticmethod
    def get_unique_symbols() -> List[str]:
        """Get list of unique symbols that have prediction runs."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT DISTINCT symbol FROM prediction_runs ORDER BY symbol
            """)
            return [row['symbol'] for row in cursor.fetchall()]
    
    @staticmethod
    def get_unique_model_types() -> List[str]:
        """Get list of unique model types used."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT DISTINCT model_type FROM prediction_runs ORDER BY model_type
            """)
            return [row['model_type'] for row in cursor.fetchall()]
    
    @staticmethod
    def get_run_count() -> int:
        """Get total count of prediction runs."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) as count FROM prediction_runs")
            row = cursor.fetchone()
            return row['count'] if row else 0
    
    @staticmethod
    def get_stats() -> Dict[str, Any]:
        """Get statistics about the prediction tracking database."""
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("SELECT COUNT(*) as count FROM prediction_runs")
            total_runs = cursor.fetchone()['count']
            
            cursor.execute("SELECT COUNT(*) as count FROM prediction_settlements")
            total_settlements = cursor.fetchone()['count']
            
            cursor.execute("SELECT COUNT(*) as count FROM prediction_settlements WHERE y_actual IS NOT NULL")
            settled_count = cursor.fetchone()['count']
            
            cursor.execute("SELECT COUNT(*) as count FROM prediction_settlements WHERE y_actual IS NULL AND target_ts <= datetime('now')")
            pending_count = cursor.fetchone()['count']
            
            cursor.execute("SELECT COUNT(DISTINCT symbol) as count FROM prediction_runs")
            unique_symbols = cursor.fetchone()['count']
            
            cursor.execute("SELECT COUNT(DISTINCT model_type) as count FROM prediction_runs")
            unique_models = cursor.fetchone()['count']
            
            cursor.execute("""
                SELECT AVG(direction_ok) as accuracy 
                FROM prediction_settlements 
                WHERE direction_ok IS NOT NULL
            """)
            row = cursor.fetchone()
            overall_direction_accuracy = row['accuracy'] if row else None
            
            return {
                'total_runs': total_runs,
                'total_settlements': total_settlements,
                'settled_count': settled_count,
                'pending_settlement': pending_count,
                'unique_symbols': unique_symbols,
                'unique_models': unique_models,
                'overall_direction_accuracy': overall_direction_accuracy
            }
    
    @staticmethod
    def delete_run(run_id: str) -> bool:
        """Delete a prediction run and all associated data."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM prediction_runs WHERE id = ?", (run_id,))
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def cleanup_old_runs(days: int = 90) -> int:
        """Delete runs older than X days."""
        cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat() + 'Z'
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                DELETE FROM prediction_runs WHERE created_at < ?
            """, (cutoff,))
            conn.commit()
            return cursor.rowcount
    
    @staticmethod
    def get_recent_runs(
        limit: int = 50,
        symbol: str = None,
        model_type: str = None,
        source: str = None
    ) -> List[Dict]:
        """
        Get recent prediction runs with predictions and settlements for UI display.
        
        Returns runs in format expected by the Prediction Tracker UI:
        {
            'run_id': str,
            'symbol': str,
            'model_type': str,
            'created_at': str,
            'y0': float,
            'predictions': List[float],
            'prediction_dates': List[str],
            'settlements': List[Dict],
            'config': Dict,
            'direction': str,
            'source': str
        }
        """
        conditions = []
        params = []
        
        if symbol:
            conditions.append("r.symbol = ?")
            params.append(symbol.upper())
        if model_type:
            conditions.append("r.model_type = ?")
            params.append(model_type)
        if source:
            conditions.append("r.source = ?")
            params.append(source)
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute(f"""
                SELECT 
                    r.id as run_id,
                    r.symbol,
                    r.model_type,
                    r.created_at,
                    r.y0,
                    r.current_price,
                    r.forecast_days,
                    r.params_json,
                    r.source
                FROM prediction_runs r
                WHERE {where_clause}
                ORDER BY r.created_at DESC
                LIMIT ?
            """, params + [limit])
            
            runs = []
            for row in cursor.fetchall():
                run = dict(row)
                run_id = run['run_id']
                
                cursor.execute("""
                    SELECT t, day_offset, y_hat, p10, p50, p90
                    FROM prediction_points
                    WHERE run_id = ?
                    ORDER BY day_offset ASC
                """, (run_id,))
                points = cursor.fetchall()
                
                predictions = []
                prediction_dates = []
                p10_values = []
                p90_values = []
                for p in points:
                    predictions.append(p['y_hat'])
                    prediction_dates.append(p['t'])
                    p10_values.append(p['p10'] if p['p10'] is not None else None)
                    p90_values.append(p['p90'] if p['p90'] is not None else None)
                
                run['predictions'] = predictions
                run['prediction_dates'] = prediction_dates
                
                has_quantiles = any(v is not None for v in p10_values)
                if has_quantiles:
                    run['p10'] = p10_values
                    run['p90'] = p90_values
                
                cursor.execute("""
                    SELECT 
                        horizon,
                        target_ts as target_date,
                        y_hat as predicted_price,
                        y_actual as actual_price,
                        abs_err,
                        pct_err,
                        direction_ok,
                        CASE WHEN y_actual IS NOT NULL THEN 'settled' ELSE 'pending' END as status
                    FROM prediction_settlements
                    WHERE run_id = ?
                    ORDER BY horizon ASC
                """, (run_id,))
                run['settlements'] = [dict(s) for s in cursor.fetchall()]
                
                if run.get('params_json'):
                    try:
                        run['config'] = json.loads(run['params_json'])
                    except:
                        run['config'] = {}
                else:
                    run['config'] = {}
                
                y0 = run.get('y0', 0)
                if predictions and y0 and y0 > 0:
                    run['direction'] = 'bullish' if predictions[-1] > y0 else 'bearish'
                else:
                    run['direction'] = 'neutral'
                
                runs.append(run)
            
            return runs


def log_prediction_run(
    symbol: str,
    model_type: str,
    config: Dict[str, Any],
    predictions: List[float] = None,
    prediction_dates: List[str] = None,
    y0: float = None,
    current_price: float = None,
    metrics: Dict[str, Any] = None,
    quantiles: Dict[str, List[float]] = None,
    horizons: List[str] = None,
    dataset_ref: Dict[str, Any] = None,
    compute_backend: str = None,
    training_duration_ms: int = None,
    batch_job_id: str = None,
    bundle_id: str = None,
    notes: str = None,
    tags: List[str] = None,
    source: str = "batch"
) -> str:
    """
    High-level convenience function to log a complete prediction run.
    
    Creates the run, inserts prediction points, and creates settlement schedules.
    
    Args:
        symbol: Stock symbol
        model_type: Model type (lstm, gru, xgboost, etc.)
        config: Training configuration dict
        predictions: List of predicted prices for each forecast day
        prediction_dates: List of ISO date strings for each prediction
        y0: Baseline price at prediction time
        current_price: Current price (may be same as y0)
        metrics: Training metrics (mse, mae, rmse, etc.)
        quantiles: Optional dict with 'p10', 'p50', 'p90' lists
        horizons: List of horizon strings to create settlements for (e.g., ['1D', '5D', '20D'])
        dataset_ref: Dataset reference info
        compute_backend: Compute backend used
        training_duration_ms: Training duration
        batch_job_id: Related batch job
        bundle_id: Related bundle
        notes: Optional notes
        tags: Optional tags
        
    Returns:
        run_id (str)
    """
    forecast_days = config.get('forecast_days', 5)
    lookback = config.get('lookback', 60)
    
    engine = None
    if model_type in ['lstm', 'gru', 'bidirectional_lstm', 'conv1d_lstm']:
        engine = 'tensorflow'
    elif model_type == 'xgboost':
        engine = 'xgboost'
    elif model_type in ['random_forest', 'ensemble']:
        engine = 'sklearn'
    elif model_type == 'transformer':
        engine = 'pytorch'
    
    full_params = {
        **config,
        'metrics': metrics or {}
    }
    
    run_id = PredictionTrackerRepository.create_run(
        symbol=symbol,
        model_type=model_type,
        params=full_params,
        y0=y0,
        current_price=current_price or y0,
        engine=engine,
        dataset_ref=dataset_ref,
        forecast_days=forecast_days,
        lookback=lookback,
        compute_backend=compute_backend,
        training_duration_ms=training_duration_ms,
        batch_job_id=batch_job_id,
        bundle_id=bundle_id,
        notes=notes,
        tags=tags,
        source=source
    )
    
    if predictions and prediction_dates:
        points = []
        for i, (pred, date) in enumerate(zip(predictions, prediction_dates)):
            point = {
                't': date,
                'day_offset': i + 1,
                'y_hat': pred
            }
            if quantiles:
                if quantiles.get('p10') and i < len(quantiles['p10']):
                    point['p10'] = quantiles['p10'][i]
                if quantiles.get('p50') and i < len(quantiles['p50']):
                    point['p50'] = quantiles['p50'][i]
                if quantiles.get('p90') and i < len(quantiles['p90']):
                    point['p90'] = quantiles['p90'][i]
            points.append(point)
        
        PredictionTrackerRepository.insert_points(run_id, points)
    
    if horizons and predictions and prediction_dates and y0:
        settlement_data = []
        
        horizon_map = {}
        for h in horizons:
            if h.endswith('D'):
                try:
                    day = int(h[:-1])
                    horizon_map[day] = h
                except ValueError:
                    pass
        
        for i, (pred, date) in enumerate(zip(predictions, prediction_dates)):
            day = i + 1
            if day in horizon_map:
                settlement_data.append({
                    'horizon': horizon_map[day],
                    'target_ts': date,
                    'y_hat': pred
                })
        
        if settlement_data:
            PredictionTrackerRepository.create_settlements(run_id, settlement_data, y0)
    
    return run_id


init_database()


_tracker_repo = None

def get_tracker_repo() -> PredictionTrackerRepository:
    """Get singleton repository instance."""
    global _tracker_repo
    if _tracker_repo is None:
        _tracker_repo = PredictionTrackerRepository()
    return _tracker_repo
