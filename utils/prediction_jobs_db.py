"""
Prediction Jobs Database Module
Handles SQLite-based persistence for background ML training jobs from the Predictions tab.
Supports pause/cancel flags for Keras callback integration.
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import Optional, List, Dict, Any
from contextlib import contextmanager
import uuid


DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'prediction_jobs.db')


def get_db_path():
    return os.path.abspath(DB_PATH)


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


def init_database():
    with get_connection() as conn:
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prediction_jobs (
                id TEXT PRIMARY KEY,
                owner TEXT,
                symbol TEXT NOT NULL,
                model_type TEXT NOT NULL,
                status TEXT DEFAULT 'queued',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                started_at TIMESTAMP,
                completed_at TIMESTAMP,
                
                -- Training configuration
                config_json TEXT,
                
                -- Progress tracking
                current_epoch INTEGER DEFAULT 0,
                total_epochs INTEGER DEFAULT 0,
                current_loss REAL,
                current_val_loss REAL,
                best_val_loss REAL,
                progress_pct REAL DEFAULT 0,
                stage TEXT DEFAULT 'queued',
                heartbeat_at TIMESTAMP,
                
                -- Control flags (checked by Keras callback)
                cancel_flag INTEGER DEFAULT 0,
                pause_flag INTEGER DEFAULT 0,
                paused_at TIMESTAMP,
                
                -- Results
                error_message TEXT,
                result_json TEXT,
                model_path TEXT,
                
                -- Compute backend
                backend TEXT
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prediction_job_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                level TEXT DEFAULT 'info',
                message TEXT,
                FOREIGN KEY (job_id) REFERENCES prediction_jobs(id) ON DELETE CASCADE
            )
        """)
        
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_prediction_jobs_status ON prediction_jobs(status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_prediction_jobs_owner ON prediction_jobs(owner)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_prediction_jobs_created ON prediction_jobs(created_at)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_prediction_job_logs_job ON prediction_job_logs(job_id)")
        
        cursor.execute("PRAGMA table_info(prediction_jobs)")
        columns = {row[1] for row in cursor.fetchall()}
        
        if 'stage' not in columns:
            cursor.execute("ALTER TABLE prediction_jobs ADD COLUMN stage TEXT DEFAULT 'queued'")
        if 'heartbeat_at' not in columns:
            cursor.execute("ALTER TABLE prediction_jobs ADD COLUMN heartbeat_at TIMESTAMP")
        
        conn.commit()


class PredictionJobRepository:
    """Repository for managing prediction training jobs."""
    
    @staticmethod
    def create_job(
        symbol: str,
        model_type: str,
        config: Dict[str, Any],
        owner: str = None,
        backend: str = None
    ) -> str:
        """Create a new prediction training job. Returns job_id."""
        job_id = str(uuid.uuid4())[:8]
        total_epochs = config.get('epochs', 50)
        
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO prediction_jobs 
                (id, owner, symbol, model_type, config_json, total_epochs, backend, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'queued')
            """, (job_id, owner, symbol.upper(), model_type, json.dumps(config), total_epochs, backend))
            conn.commit()
        
        PredictionJobRepository.add_log(job_id, "info", f"Job created: {model_type} for {symbol}")
        return job_id
    
    @staticmethod
    def get_job(job_id: str) -> Optional[Dict]:
        """Get a job by ID."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM prediction_jobs WHERE id = ?", (job_id,))
            row = cursor.fetchone()
            if row:
                return dict(row)
        return None
    
    @staticmethod
    def get_jobs_by_owner(owner: str, limit: int = 20) -> List[Dict]:
        """Get recent jobs for a user."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM prediction_jobs 
                WHERE owner = ?
                ORDER BY created_at DESC
                LIMIT ?
            """, (owner, limit))
            return [dict(row) for row in cursor.fetchall()]
    
    @staticmethod
    def get_active_jobs(owner: str = None) -> List[Dict]:
        """Get all active (queued, running, paused) jobs."""
        with get_connection() as conn:
            cursor = conn.cursor()
            if owner:
                cursor.execute("""
                    SELECT * FROM prediction_jobs 
                    WHERE status IN ('queued', 'running', 'paused') AND owner = ?
                    ORDER BY created_at ASC
                """, (owner,))
            else:
                cursor.execute("""
                    SELECT * FROM prediction_jobs 
                    WHERE status IN ('queued', 'running', 'paused')
                    ORDER BY created_at ASC
                """)
            return [dict(row) for row in cursor.fetchall()]
    
    @staticmethod
    def get_next_queued_job() -> Optional[Dict]:
        """Get the next job ready to be processed (not paused or cancelled)."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM prediction_jobs 
                WHERE status = 'queued' AND cancel_flag = 0
                ORDER BY created_at ASC
                LIMIT 1
            """)
            row = cursor.fetchone()
            if row:
                return dict(row)
        return None
    
    @staticmethod
    def start_job(job_id: str) -> bool:
        """Mark a job as running."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE prediction_jobs 
                SET status = 'running', started_at = CURRENT_TIMESTAMP
                WHERE id = ? AND status = 'queued'
            """, (job_id,))
            conn.commit()
            success = cursor.rowcount > 0
        
        if success:
            PredictionJobRepository.add_log(job_id, "info", "Training started")
        return success
    
    @staticmethod
    def update_progress(
        job_id: str,
        current_epoch: int,
        total_epochs: int,
        loss: float = None,
        val_loss: float = None
    ) -> bool:
        """Update job progress (called by Keras callback)."""
        progress_pct = (current_epoch / total_epochs * 100) if total_epochs > 0 else 0
        
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("SELECT best_val_loss FROM prediction_jobs WHERE id = ?", (job_id,))
            row = cursor.fetchone()
            best_val_loss = row['best_val_loss'] if row and row['best_val_loss'] else None
            
            if val_loss is not None and (best_val_loss is None or val_loss < best_val_loss):
                best_val_loss = val_loss
            
            cursor.execute("""
                UPDATE prediction_jobs 
                SET current_epoch = ?, total_epochs = ?, current_loss = ?, 
                    current_val_loss = ?, best_val_loss = ?, progress_pct = ?,
                    heartbeat_at = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (current_epoch, total_epochs, loss, val_loss, best_val_loss, progress_pct, job_id))
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def update_stage(job_id: str, stage: str, progress_pct: float = None) -> bool:
        """Update the pipeline stage and heartbeat timestamp.
        
        Stages: queued, fetching_data, preparing_data, training, saving_model, completed, failed
        """
        with get_connection() as conn:
            cursor = conn.cursor()
            if progress_pct is not None:
                cursor.execute("""
                    UPDATE prediction_jobs 
                    SET stage = ?, progress_pct = ?, heartbeat_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                """, (stage, progress_pct, job_id))
            else:
                cursor.execute("""
                    UPDATE prediction_jobs 
                    SET stage = ?, heartbeat_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                """, (stage, job_id))
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def check_flags(job_id: str) -> Dict[str, bool]:
        """Check cancel and pause flags (called by Keras callback at epoch end)."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT cancel_flag, pause_flag FROM prediction_jobs WHERE id = ?
            """, (job_id,))
            row = cursor.fetchone()
            if row:
                return {
                    'cancel': bool(row['cancel_flag']),
                    'pause': bool(row['pause_flag'])
                }
        return {'cancel': False, 'pause': False}
    
    @staticmethod
    def set_cancel_flag(job_id: str) -> bool:
        """Set the cancel flag for a job."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE prediction_jobs 
                SET cancel_flag = 1
                WHERE id = ? AND status IN ('queued', 'running', 'paused')
            """, (job_id,))
            conn.commit()
            success = cursor.rowcount > 0
        
        if success:
            PredictionJobRepository.add_log(job_id, "warning", "Cancel requested")
        return success
    
    @staticmethod
    def set_pause_flag(job_id: str) -> bool:
        """Set the pause flag for a job."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE prediction_jobs 
                SET pause_flag = 1
                WHERE id = ? AND status = 'running'
            """, (job_id,))
            conn.commit()
            success = cursor.rowcount > 0
        
        if success:
            PredictionJobRepository.add_log(job_id, "info", "Pause requested")
        return success
    
    @staticmethod
    def clear_pause_flag(job_id: str) -> bool:
        """Clear the pause flag to resume a job."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE prediction_jobs 
                SET pause_flag = 0, paused_at = NULL, status = 'running'
                WHERE id = ? AND status = 'paused'
            """, (job_id,))
            conn.commit()
            success = cursor.rowcount > 0
        
        if success:
            PredictionJobRepository.add_log(job_id, "info", "Training resumed")
        return success
    
    @staticmethod
    def mark_paused(job_id: str) -> bool:
        """Mark a job as paused (called by worker when pause flag detected)."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE prediction_jobs 
                SET status = 'paused', paused_at = CURRENT_TIMESTAMP
                WHERE id = ? AND status = 'running'
            """, (job_id,))
            conn.commit()
            success = cursor.rowcount > 0
        
        if success:
            PredictionJobRepository.add_log(job_id, "info", "Training paused")
        return success
    
    @staticmethod
    def complete_job(job_id: str, result: Dict, model_path: str = None) -> bool:
        """Mark a job as completed with results."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE prediction_jobs 
                SET status = 'completed', completed_at = CURRENT_TIMESTAMP,
                    result_json = ?, model_path = ?, progress_pct = 100
                WHERE id = ?
            """, (json.dumps(result), model_path, job_id))
            conn.commit()
            success = cursor.rowcount > 0
        
        if success:
            PredictionJobRepository.add_log(job_id, "info", "Training completed successfully")
        return success
    
    @staticmethod
    def fail_job(job_id: str, error_message: str) -> bool:
        """Mark a job as failed."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE prediction_jobs 
                SET status = 'failed', completed_at = CURRENT_TIMESTAMP, error_message = ?
                WHERE id = ?
            """, (error_message, job_id))
            conn.commit()
            success = cursor.rowcount > 0
        
        if success:
            PredictionJobRepository.add_log(job_id, "error", f"Training failed: {error_message}")
        return success
    
    @staticmethod
    def cancel_job(job_id: str) -> bool:
        """Cancel a job (immediate status update)."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE prediction_jobs 
                SET status = 'cancelled', completed_at = CURRENT_TIMESTAMP, cancel_flag = 1
                WHERE id = ? AND status IN ('queued', 'running', 'paused')
            """, (job_id,))
            conn.commit()
            success = cursor.rowcount > 0
        
        if success:
            PredictionJobRepository.add_log(job_id, "warning", "Job cancelled")
        return success
    
    @staticmethod
    def add_log(job_id: str, level: str, message: str) -> None:
        """Add a log entry for a job."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO prediction_job_logs (job_id, level, message)
                VALUES (?, ?, ?)
            """, (job_id, level, message))
            conn.commit()
    
    @staticmethod
    def get_logs(job_id: str, limit: int = 100) -> List[Dict]:
        """Get recent logs for a job."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM prediction_job_logs 
                WHERE job_id = ?
                ORDER BY timestamp DESC
                LIMIT ?
            """, (job_id, limit))
            return [dict(row) for row in cursor.fetchall()]
    
    @staticmethod
    def delete_job(job_id: str) -> bool:
        """Delete a job and its logs."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM prediction_job_logs WHERE job_id = ?", (job_id,))
            cursor.execute("DELETE FROM prediction_jobs WHERE id = ?", (job_id,))
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def get_queue_stats() -> Dict:
        """Get statistics about the job queue."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN status = 'queued' THEN 1 ELSE 0 END) as queued,
                    SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) as running,
                    SUM(CASE WHEN status = 'paused' THEN 1 ELSE 0 END) as paused,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as completed,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed,
                    SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) as cancelled
                FROM prediction_jobs
            """)
            return dict(cursor.fetchone())
    
    @staticmethod
    def cleanup_old_jobs(days: int = 30) -> int:
        """Delete completed/failed/cancelled jobs older than X days."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                DELETE FROM prediction_jobs 
                WHERE status IN ('completed', 'failed', 'cancelled')
                AND completed_at < datetime('now', ?)
            """, (f'-{days} days',))
            conn.commit()
            return cursor.rowcount


init_database()
