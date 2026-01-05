"""
Batch Jobs Database Module
Handles SQLite-based persistence for batch ML/AI analysis jobs.
"""

import sqlite3
import json
import os
import socket
import logging
from datetime import datetime, timedelta
from typing import Optional, List, Dict
from contextlib import contextmanager
import uuid

logger = logging.getLogger(__name__)

LEASE_TIMEOUT_SECONDS = 600
MAX_ATTEMPTS = 3

def get_worker_id() -> str:
    """Generate a unique worker ID for this process."""
    return f"{socket.gethostname()}-{os.getpid()}"


DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'batch_jobs.db')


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
            CREATE TABLE IF NOT EXISTS batch_jobs (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                owner TEXT,
                status TEXT DEFAULT 'draft',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                queued_at TIMESTAMP,
                scheduled_at TIMESTAMP,
                started_at TIMESTAMP,
                completed_at TIMESTAMP,
                total_items INTEGER DEFAULT 0,
                completed_items INTEGER DEFAULT 0,
                failed_items INTEGER DEFAULT 0,
                error_message TEXT,
                config_json TEXT
            )
        """)
        
        try:
            cursor.execute("ALTER TABLE batch_jobs ADD COLUMN scheduled_at TIMESTAMP")
        except sqlite3.OperationalError:
            pass
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS batch_job_items (
                id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                task_type TEXT NOT NULL,
                status TEXT DEFAULT 'pending',
                priority INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                started_at TIMESTAMP,
                completed_at TIMESTAMP,
                attempts INTEGER DEFAULT 0,
                error_message TEXT,
                config_json TEXT,
                worker_id TEXT,
                lease_expires_at TIMESTAMP,
                last_heartbeat_at TIMESTAMP,
                last_stage TEXT,
                FOREIGN KEY (batch_id) REFERENCES batch_jobs(id) ON DELETE CASCADE
            )
        """)
        
        for col_def in [
            ("worker_id", "TEXT"),
            ("lease_expires_at", "TIMESTAMP"),
            ("last_heartbeat_at", "TIMESTAMP"),
            ("last_stage", "TEXT"),
            ("backend", "TEXT DEFAULT 'torch'"),
            ("last_traceback", "TEXT")
        ]:
            try:
                cursor.execute(f"ALTER TABLE batch_job_items ADD COLUMN {col_def[0]} {col_def[1]}")
            except sqlite3.OperationalError:
                pass
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS batch_results (
                id TEXT PRIMARY KEY,
                job_item_id TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                task_type TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                report_json TEXT,
                summary TEXT,
                artifacts_path TEXT,
                FOREIGN KEY (job_item_id) REFERENCES batch_job_items(id) ON DELETE CASCADE,
                FOREIGN KEY (batch_id) REFERENCES batch_jobs(id) ON DELETE CASCADE
            )
        """)
        
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_batch_jobs_status ON batch_jobs(status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_batch_jobs_created ON batch_jobs(created_at)")
        cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_batch_jobs_name_unique ON batch_jobs(name)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_job_items_batch ON batch_job_items(batch_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_job_items_status ON batch_job_items(status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_job_items_status_backend ON batch_job_items(status, backend)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_results_batch ON batch_results(batch_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_results_symbol ON batch_results(symbol)")
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS bundle_history (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                tickers_json TEXT NOT NULL,
                source TEXT NOT NULL,
                file_path TEXT,
                config_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_bundle_history_source ON bundle_history(source)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_bundle_history_created ON bundle_history(created_at)")
        
        conn.commit()


class BatchJobRepository:
    
    @staticmethod
    def batch_exists_by_name(name: str) -> bool:
        """Check if a batch with the given name already exists (any status)."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM batch_jobs WHERE name = ? LIMIT 1", (name,))
            return cursor.fetchone() is not None
    
    @staticmethod
    def create_batch(name: str, owner: str = None, config: Dict = None, scheduled_at: datetime = None) -> str:
        batch_id = str(uuid.uuid4())[:8]
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO batch_jobs (id, name, owner, status, config_json, scheduled_at)
                VALUES (?, ?, ?, 'draft', ?, ?)
            """, (batch_id, name, owner, json.dumps(config or {}), scheduled_at))
            conn.commit()
        return batch_id
    
    @staticmethod
    def create_batch_if_not_exists(name: str, owner: str = None, config: Dict = None, scheduled_at: datetime = None) -> Optional[str]:
        """Atomically create a batch only if name doesn't exist. Returns batch_id or None if exists."""
        batch_id = str(uuid.uuid4())[:8]
        with get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute("""
                    INSERT INTO batch_jobs (id, name, owner, status, config_json, scheduled_at)
                    VALUES (?, ?, ?, 'draft', ?, ?)
                """, (batch_id, name, owner, json.dumps(config or {}), scheduled_at))
                conn.commit()
                return batch_id
            except sqlite3.IntegrityError:
                return None
    
    @staticmethod
    def add_job_item(batch_id: str, symbol: str, task_type: str, config: Dict = None, priority: int = 0, backend: str = None) -> str:
        from utils.model_backend import backend_for_model
        
        item_id = str(uuid.uuid4())[:8]
        if backend is None:
            model_type = (config or {}).get('model_type')
            if model_type:
                backend = backend_for_model(model_type)
            else:
                backend = backend_for_model(task_type)
        
        if backend is None:
            effective_model = (config or {}).get('model_type') or task_type
            logger.error(
                "BACKEND_NULL_REJECTED symbol=%s task_type=%s model_type=%s - cannot determine backend",
                symbol, task_type, (config or {}).get('model_type')
            )
            raise ValueError(f"Cannot determine backend for model_type={effective_model}, task_type={task_type}")
        
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO batch_job_items (id, batch_id, symbol, task_type, config_json, priority, backend)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (item_id, batch_id, symbol.upper(), task_type, json.dumps(config or {}), priority, backend))
            
            cursor.execute("""
                UPDATE batch_jobs SET total_items = (
                    SELECT COUNT(DISTINCT id) FROM batch_job_items WHERE batch_id = ?
                ) WHERE id = ?
            """, (batch_id, batch_id))
            
            conn.commit()
        return item_id
    
    @staticmethod
    def queue_batch(batch_id: str) -> bool:
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("SELECT scheduled_at FROM batch_jobs WHERE id = ?", (batch_id,))
            row = cursor.fetchone()
            scheduled_at = row['scheduled_at'] if row else None
            
            if scheduled_at:
                cursor.execute("""
                    UPDATE batch_jobs 
                    SET status = 'scheduled', queued_at = CURRENT_TIMESTAMP
                    WHERE id = ? AND status = 'draft'
                """, (batch_id,))
                # Leave job items as 'pending' until batch is activated
            else:
                cursor.execute("""
                    UPDATE batch_jobs 
                    SET status = 'queued', queued_at = CURRENT_TIMESTAMP
                    WHERE id = ? AND status = 'draft'
                """, (batch_id,))
                
                cursor.execute("""
                    UPDATE batch_job_items 
                    SET status = 'queued'
                    WHERE batch_id = ? AND status = 'pending'
                """, (batch_id,))
            
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def get_scheduled_batches_ready() -> List[Dict]:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM batch_jobs 
                WHERE status = 'scheduled' 
                AND scheduled_at <= CURRENT_TIMESTAMP
                ORDER BY scheduled_at ASC
            """)
            return [dict(row) for row in cursor.fetchall()]
    
    @staticmethod
    def activate_scheduled_batch(batch_id: str) -> bool:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE batch_jobs 
                SET status = 'queued'
                WHERE id = ? AND status = 'scheduled'
            """, (batch_id,))
            
            if cursor.rowcount > 0:
                cursor.execute("""
                    UPDATE batch_job_items 
                    SET status = 'queued'
                    WHERE batch_id = ? AND status = 'pending'
                """, (batch_id,))
            
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def get_batch(batch_id: str) -> Optional[Dict]:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM batch_jobs WHERE id = ?", (batch_id,))
            row = cursor.fetchone()
            if row:
                return dict(row)
        return None
    
    @staticmethod
    def get_batch_items(batch_id: str) -> List[Dict]:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM batch_job_items 
                WHERE batch_id = ? 
                ORDER BY priority DESC, created_at ASC
            """, (batch_id,))
            return [dict(row) for row in cursor.fetchall()]
    
    @staticmethod
    def get_all_batches(owner: str = None, status: str = None, limit: int = 50) -> List[Dict]:
        with get_connection() as conn:
            cursor = conn.cursor()
            query = "SELECT * FROM batch_jobs WHERE 1=1"
            params = []
            
            if owner:
                query += " AND owner = ?"
                params.append(owner)
            if status:
                query += " AND status = ?"
                params.append(status)
            
            query += " ORDER BY created_at DESC LIMIT ?"
            params.append(limit)
            
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]
    
    @staticmethod
    def delete_batch(batch_id: str) -> bool:
        """Delete a batch and all its related items and results."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM batch_results WHERE batch_id = ?", (batch_id,))
            cursor.execute("DELETE FROM batch_job_items WHERE batch_id = ?", (batch_id,))
            cursor.execute("DELETE FROM batch_jobs WHERE id = ?", (batch_id,))
            deleted = cursor.rowcount > 0
            conn.commit()
            return deleted
    
    @staticmethod
    def delete_batch_item(item_id: str) -> bool:
        """Delete a single batch job item and its associated results."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT batch_id, status FROM batch_job_items WHERE id = ?", (item_id,))
            row = cursor.fetchone()
            if not row:
                return False
            batch_id = row['batch_id']
            item_status = row['status']
            cursor.execute("DELETE FROM batch_results WHERE job_item_id = ?", (item_id,))
            cursor.execute("DELETE FROM batch_job_items WHERE id = ?", (item_id,))
            cursor.execute("""
                UPDATE batch_jobs SET 
                    total_items = (SELECT COUNT(DISTINCT id) FROM batch_job_items WHERE batch_id = ?),
                    completed_items = (SELECT COUNT(DISTINCT id) FROM batch_job_items WHERE batch_id = ? AND status = 'completed'),
                    failed_items = (SELECT COUNT(DISTINCT id) FROM batch_job_items WHERE batch_id = ? AND status = 'failed')
                WHERE id = ?
            """, (batch_id, batch_id, batch_id, batch_id))
            conn.commit()
            return True
    
    @staticmethod
    def get_next_queued_item(backend: str = None) -> Optional[Dict]:
        """
        Get next queued job item, optionally filtered by backend.
        
        Args:
            backend: If provided, only return items matching this backend ('tf' or 'torch').
                     If None, returns any queued item (legacy behavior).
        """
        with get_connection() as conn:
            cursor = conn.cursor()
            now = datetime.utcnow().isoformat()
            
            if backend:
                cursor.execute("""
                    SELECT ji.*, bj.name as batch_name, bj.config_json as batch_config
                    FROM batch_job_items ji
                    JOIN batch_jobs bj ON ji.batch_id = bj.id
                    WHERE bj.status NOT IN ('paused', 'cancelled', 'completed_early')
                    AND ji.backend = ?
                    AND (
                        ji.status = 'queued' 
                        OR (ji.status = 'running' AND ji.lease_expires_at < ?)
                    )
                    ORDER BY ji.priority DESC, ji.created_at ASC
                    LIMIT 1
                """, (backend, now,))
            else:
                cursor.execute("""
                    SELECT ji.*, bj.name as batch_name, bj.config_json as batch_config
                    FROM batch_job_items ji
                    JOIN batch_jobs bj ON ji.batch_id = bj.id
                    WHERE bj.status NOT IN ('paused', 'cancelled', 'completed_early')
                    AND (
                        ji.status = 'queued' 
                        OR (ji.status = 'running' AND ji.lease_expires_at < ?)
                    )
                    ORDER BY ji.priority DESC, ji.created_at ASC
                    LIMIT 1
                """, (now,))
            row = cursor.fetchone()
            if row:
                result = dict(row)
                if result.get('status') == 'running':
                    if result.get('attempts', 0) >= MAX_ATTEMPTS:
                        cursor.execute("""
                            UPDATE batch_job_items 
                            SET status = 'failed', error_message = 'Lease expired too many times',
                                completed_at = CURRENT_TIMESTAMP, worker_id = NULL, lease_expires_at = NULL
                            WHERE id = ?
                        """, (result['id'],))
                        conn.commit()
                        return BatchJobRepository.get_next_queued_item(backend=backend)
                    else:
                        cursor.execute("""
                            UPDATE batch_job_items 
                            SET status = 'queued', worker_id = NULL, lease_expires_at = NULL
                            WHERE id = ?
                        """, (result['id'],))
                        conn.commit()
                        result['status'] = 'queued'
                return result
        return None
    
    @staticmethod
    def is_batch_still_active(batch_id: str) -> bool:
        """Check if batch is still running and accepting results."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT status FROM batch_jobs WHERE id = ?
            """, (batch_id,))
            row = cursor.fetchone()
            if row:
                return row['status'] in ('queued', 'running')
            return False
    
    @staticmethod
    def is_item_still_active(item_id: str) -> bool:
        """Check if job item is still running and should proceed with completion."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT ji.status as item_status, bj.status as batch_status
                FROM batch_job_items ji
                JOIN batch_jobs bj ON ji.batch_id = bj.id
                WHERE ji.id = ?
            """, (item_id,))
            row = cursor.fetchone()
            if row:
                return row['item_status'] == 'running' and row['batch_status'] in ('queued', 'running')
            return False
    
    @staticmethod
    def claim_job_item(item_id: str, worker_id: str = None) -> bool:
        """
        Phase 1 of job start: Claim the job with a lease.
        Does NOT increment attempts - that happens in confirm_job_start after validation.
        
        This allows backend validation to occur before counting as an attempt.
        """
        if worker_id is None:
            worker_id = get_worker_id()
        
        lease_expires = (datetime.utcnow() + timedelta(seconds=LEASE_TIMEOUT_SECONDS)).isoformat()
        now = datetime.utcnow().isoformat()
        
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE batch_job_items 
                SET status = 'running', 
                    worker_id = ?,
                    lease_expires_at = ?,
                    last_heartbeat_at = ?,
                    last_stage = 'claimed'
                WHERE id = ? AND status = 'queued'
            """, (worker_id, lease_expires, now, item_id))
            
            if cursor.rowcount > 0:
                cursor.execute("""
                    SELECT batch_id FROM batch_job_items WHERE id = ?
                """, (item_id,))
                row = cursor.fetchone()
                if row:
                    cursor.execute("""
                        UPDATE batch_jobs 
                        SET status = 'running', started_at = COALESCE(started_at, CURRENT_TIMESTAMP)
                        WHERE id = ?
                    """, (row['batch_id'],))
            
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def claim_next_queued_item_atomic(worker_id: str = None, backend: str = None, lease_seconds: int = 90) -> Optional[Dict]:
        """
        Atomically pick + claim the next queued job item (single DB round trip).
        Returns the full row as a dict, or None if nothing available.
        
        This eliminates the race window between get_next_queued_item() and claim_job_item().
        """
        if worker_id is None:
            worker_id = get_worker_id()
        
        lease_until = (datetime.utcnow() + timedelta(seconds=lease_seconds)).isoformat()
        now = datetime.utcnow().isoformat()
        
        with get_connection() as conn:
            cursor = conn.cursor()
            
            if backend:
                cursor.execute("""
                    UPDATE batch_job_items
                    SET status = 'running',
                        worker_id = ?,
                        lease_expires_at = ?,
                        started_at = COALESCE(started_at, CURRENT_TIMESTAMP),
                        last_heartbeat_at = ?,
                        last_stage = 'claimed'
                    WHERE id = (
                        SELECT ji.id
                        FROM batch_job_items ji
                        JOIN batch_jobs bj ON ji.batch_id = bj.id
                        WHERE bj.status NOT IN ('paused', 'cancelled', 'completed_early')
                        AND ji.backend = ?
                        AND (
                            ji.status = 'queued'
                            OR (ji.status = 'running' AND ji.lease_expires_at < ?)
                        )
                        ORDER BY ji.priority DESC, ji.created_at ASC
                        LIMIT 1
                    )
                """, (worker_id, lease_until, now, backend, now))
            else:
                cursor.execute("""
                    UPDATE batch_job_items
                    SET status = 'running',
                        worker_id = ?,
                        lease_expires_at = ?,
                        started_at = COALESCE(started_at, CURRENT_TIMESTAMP),
                        last_heartbeat_at = ?,
                        last_stage = 'claimed'
                    WHERE id = (
                        SELECT ji.id
                        FROM batch_job_items ji
                        JOIN batch_jobs bj ON ji.batch_id = bj.id
                        WHERE bj.status NOT IN ('paused', 'cancelled', 'completed_early')
                        AND (
                            ji.status = 'queued'
                            OR (ji.status = 'running' AND ji.lease_expires_at < ?)
                        )
                        ORDER BY ji.priority DESC, ji.created_at ASC
                        LIMIT 1
                    )
                """, (worker_id, lease_until, now, now))
            
            if cursor.rowcount > 0:
                cursor.execute("""
                    SELECT ji.*, bj.name as batch_name, bj.config_json as batch_config
                    FROM batch_job_items ji
                    JOIN batch_jobs bj ON ji.batch_id = bj.id
                    WHERE ji.worker_id = ? AND ji.status = 'running' AND ji.last_stage = 'claimed'
                    ORDER BY ji.last_heartbeat_at DESC
                    LIMIT 1
                """, (worker_id,))
                row = cursor.fetchone()
                
                if row:
                    cursor.execute("""
                        UPDATE batch_jobs 
                        SET status = 'running', started_at = COALESCE(started_at, CURRENT_TIMESTAMP)
                        WHERE id = ?
                    """, (row['batch_id'],))
                    conn.commit()
                    result = dict(row)
                    logger.info(
                        "CLAIM_OK job_id=%s ticker=%s task_type=%s job_backend=%s worker_backend=%s worker_id=%s",
                        result.get('id'), result.get('symbol'), result.get('task_type'),
                        result.get('backend'), backend, worker_id
                    )
                    return result
            
            conn.commit()
            return None
    
    @staticmethod
    def confirm_job_start(item_id: str) -> bool:
        """
        Phase 2 of job start: Confirm the job and increment attempts.
        Call this AFTER backend validation passes.
        """
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE batch_job_items 
                SET attempts = attempts + 1,
                    started_at = CURRENT_TIMESTAMP,
                    last_stage = 'starting'
                WHERE id = ? AND status = 'running'
            """, (item_id,))
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def start_job_item(item_id: str, worker_id: str = None) -> bool:
        """
        Legacy single-phase job start (for backward compatibility).
        Combines claim + confirm in one call.
        """
        if worker_id is None:
            worker_id = get_worker_id()
        
        lease_expires = (datetime.utcnow() + timedelta(seconds=LEASE_TIMEOUT_SECONDS)).isoformat()
        now = datetime.utcnow().isoformat()
        
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE batch_job_items 
                SET status = 'running', 
                    started_at = CURRENT_TIMESTAMP, 
                    attempts = attempts + 1,
                    worker_id = ?,
                    lease_expires_at = ?,
                    last_heartbeat_at = ?,
                    last_stage = 'starting'
                WHERE id = ? AND status = 'queued'
            """, (worker_id, lease_expires, now, item_id))
            
            if cursor.rowcount > 0:
                cursor.execute("""
                    SELECT batch_id FROM batch_job_items WHERE id = ?
                """, (item_id,))
                row = cursor.fetchone()
                if row:
                    cursor.execute("""
                        UPDATE batch_jobs 
                        SET status = 'running', started_at = COALESCE(started_at, CURRENT_TIMESTAMP)
                        WHERE id = ?
                    """, (row['batch_id'],))
            
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def complete_job_item(item_id: str, report: Dict, summary: str = None, artifacts_path: str = None) -> bool:
        result_id = str(uuid.uuid4())[:8]
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("SELECT batch_id, symbol, task_type FROM batch_job_items WHERE id = ?", (item_id,))
            item = cursor.fetchone()
            if not item:
                return False
            
            cursor.execute("""
                UPDATE batch_job_items 
                SET status = 'completed', completed_at = CURRENT_TIMESTAMP,
                    worker_id = NULL, lease_expires_at = NULL, last_stage = 'completed'
                WHERE id = ?
            """, (item_id,))
            
            cursor.execute("""
                INSERT INTO batch_results (id, job_item_id, batch_id, symbol, task_type, report_json, summary, artifacts_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (result_id, item_id, item['batch_id'], item['symbol'], item['task_type'], 
                  json.dumps(report), summary, artifacts_path))
            
            cursor.execute("""
                UPDATE batch_jobs SET completed_items = (
                    SELECT COUNT(DISTINCT id) FROM batch_job_items WHERE batch_id = ? AND status = 'completed'
                ) WHERE id = ?
            """, (item['batch_id'], item['batch_id']))
            
            cursor.execute("""
                SELECT total_items, completed_items, failed_items FROM batch_jobs WHERE id = ?
            """, (item['batch_id'],))
            batch = cursor.fetchone()
            if batch and (batch['completed_items'] + batch['failed_items']) >= batch['total_items']:
                cursor.execute("""
                    UPDATE batch_jobs SET status = 'completed', completed_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                """, (item['batch_id'],))
            
            conn.commit()
            return True
    
    @staticmethod
    def fail_job_item(item_id: str, error_message: str, traceback_str: str = None) -> bool:
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("SELECT batch_id FROM batch_job_items WHERE id = ?", (item_id,))
            item = cursor.fetchone()
            if not item:
                return False
            
            cursor.execute("""
                UPDATE batch_job_items 
                SET status = 'failed', completed_at = CURRENT_TIMESTAMP, error_message = ?,
                    worker_id = NULL, lease_expires_at = NULL, last_stage = 'failed',
                    last_traceback = ?
                WHERE id = ?
            """, (error_message, traceback_str, item_id))
            
            cursor.execute("""
                UPDATE batch_jobs SET failed_items = (
                    SELECT COUNT(DISTINCT id) FROM batch_job_items WHERE batch_id = ? AND status = 'failed'
                ) WHERE id = ?
            """, (item['batch_id'], item['batch_id']))
            
            cursor.execute("""
                SELECT total_items, completed_items, failed_items FROM batch_jobs WHERE id = ?
            """, (item['batch_id'],))
            batch = cursor.fetchone()
            if batch and (batch['completed_items'] + batch['failed_items']) >= batch['total_items']:
                final_status = 'completed' if batch['failed_items'] == 0 else 'completed_with_errors'
                cursor.execute("""
                    UPDATE batch_jobs SET status = ?, completed_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                """, (final_status, item['batch_id']))
            
            conn.commit()
            return True
    
    @staticmethod
    def retry_failed_items(batch_id: str) -> int:
        """Reset failed items to queued for retry with fresh attempt count. Returns count of items reset."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE batch_job_items 
                SET status = 'queued', error_message = NULL, attempts = 0, started_at = NULL
                WHERE batch_id = ? AND status = 'failed'
            """, (batch_id,))
            count = cursor.rowcount
            if count > 0:
                cursor.execute("""
                    UPDATE batch_jobs 
                    SET status = 'queued', failed_items = 0
                    WHERE id = ?
                """, (batch_id,))
            conn.commit()
            return count
    
    @staticmethod
    def update_heartbeat(item_id: str, stage: str = None) -> bool:
        """Update heartbeat and extend lease for a running job."""
        lease_expires = (datetime.utcnow() + timedelta(seconds=LEASE_TIMEOUT_SECONDS)).isoformat()
        now = datetime.utcnow().isoformat()
        
        with get_connection() as conn:
            cursor = conn.cursor()
            if stage:
                cursor.execute("""
                    UPDATE batch_job_items 
                    SET last_heartbeat_at = ?, lease_expires_at = ?, last_stage = ?
                    WHERE id = ? AND status = 'running'
                """, (now, lease_expires, stage, item_id))
            else:
                cursor.execute("""
                    UPDATE batch_job_items 
                    SET last_heartbeat_at = ?, lease_expires_at = ?
                    WHERE id = ? AND status = 'running'
                """, (now, lease_expires, item_id))
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def requeue_for_retry(item_id: str) -> bool:
        """Re-queue an item for retry after a failed attempt. Keeps attempt count."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE batch_job_items 
                SET status = 'queued', error_message = NULL, started_at = NULL,
                    worker_id = NULL, lease_expires_at = NULL, last_heartbeat_at = NULL
                WHERE id = ?
            """, (item_id,))
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def get_item_attempts(item_id: str) -> int:
        """Get current attempt count for an item."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT attempts FROM batch_job_items WHERE id = ?", (item_id,))
            row = cursor.fetchone()
            return row['attempts'] if row else 0
    
    @staticmethod
    def update_job_backend(item_id: str, backend: str) -> bool:
        """Update the backend field for a job item (for auto-correction)."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE batch_job_items 
                SET backend = ?
                WHERE id = ?
            """, (backend, item_id))
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def release_job_without_retry(item_id: str) -> bool:
        """
        Release a correctly-configured job back to queued after wrong worker claimed it.
        
        Since we use the two-phase claim/confirm API, attempts are NOT incremented
        until confirm_job_start is called. So we just release the job - no attempt
        decrement needed.
        
        The job will be picked up by the correct worker on the next poll.
        """
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE batch_job_items 
                SET status = 'queued', 
                    started_at = NULL,
                    worker_id = NULL, 
                    lease_expires_at = NULL, 
                    last_heartbeat_at = NULL,
                    last_stage = 'released_worker_mismatch'
                WHERE id = ?
            """, (item_id,))
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def correct_backend_and_requeue(item_id: str, new_backend: str) -> bool:
        """
        Atomically correct a misconfigured job's backend and requeue it.
        
        The attempt count is NOT decremented. This is intentional - the job
        was misconfigured and each correction attempt counts toward MAX_ATTEMPTS.
        This prevents infinite correction loops for persistently bad data.
        
        After correction, the job will be picked up by the correct worker.
        If corrections keep failing, the job will eventually fail with MAX_ATTEMPTS.
        """
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE batch_job_items 
                SET status = 'queued',
                    backend = ?,
                    started_at = NULL,
                    worker_id = NULL, 
                    lease_expires_at = NULL, 
                    last_heartbeat_at = NULL,
                    last_stage = 'backend_corrected'
                WHERE id = ?
            """, (new_backend, item_id))
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def fix_null_backends() -> dict:
        """
        One-time migration: fix existing queued jobs with backend=NULL.
        
        For each NULL backend job:
        - Try to infer backend from config_json.model_type or task_type
        - If successful, update the backend
        - If cannot determine, mark as failed with reason
        
        Returns dict with counts: {'fixed': N, 'failed': N, 'skipped': N}
        """
        from utils.model_backend import backend_for_model
        
        results = {'fixed': 0, 'failed': 0, 'skipped': 0}
        
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, symbol, task_type, config_json, status
                FROM batch_job_items
                WHERE backend IS NULL AND status IN ('queued', 'pending')
            """)
            rows = cursor.fetchall()
            
            for row in rows:
                item_id = row['id']
                symbol = row['symbol']
                task_type = row['task_type']
                config_json = row['config_json']
                
                try:
                    config = json.loads(config_json or '{}')
                except json.JSONDecodeError:
                    config = {}
                
                model_type = config.get('model_type') or task_type
                inferred_backend = backend_for_model(model_type)
                
                if inferred_backend:
                    cursor.execute("""
                        UPDATE batch_job_items
                        SET backend = ?
                        WHERE id = ?
                    """, (inferred_backend, item_id))
                    results['fixed'] += 1
                    logger.info(
                        "BACKEND_MIGRATED job_id=%s symbol=%s model_type=%s inferred_backend=%s",
                        item_id, symbol, model_type, inferred_backend
                    )
                else:
                    cursor.execute("""
                        UPDATE batch_job_items
                        SET status = 'failed',
                            error_message = 'Migration failed: cannot determine backend for NULL backend job'
                        WHERE id = ?
                    """, (item_id,))
                    results['failed'] += 1
                    logger.warning(
                        "BACKEND_MIGRATION_FAILED job_id=%s symbol=%s model_type=%s - cannot infer backend",
                        item_id, symbol, model_type
                    )
            
            conn.commit()
        
        logger.info(
            "NULL_BACKEND_MIGRATION_DONE fixed=%d failed=%d skipped=%d",
            results['fixed'], results['failed'], results['skipped']
        )
        return results
    
    @staticmethod
    def get_batch_results(batch_id: str) -> List[Dict]:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM batch_results 
                WHERE batch_id = ?
                ORDER BY created_at ASC
            """, (batch_id,))
            return [dict(row) for row in cursor.fetchall()]
    
    @staticmethod
    def get_result_by_symbol(batch_id: str, symbol: str) -> Optional[Dict]:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM batch_results 
                WHERE batch_id = ? AND symbol = ?
                ORDER BY created_at DESC
                LIMIT 1
            """, (batch_id, symbol.upper()))
            row = cursor.fetchone()
            if row:
                return dict(row)
        return None
    
    @staticmethod
    def update_scheduled_time(batch_id: str, new_scheduled_at: datetime) -> bool:
        """Update the scheduled time for a batch job."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE batch_jobs SET scheduled_at = ?
                WHERE id = ? AND status = 'scheduled'
            """, (new_scheduled_at, batch_id))
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def pause_batch(batch_id: str) -> bool:
        """Pause a running/queued batch. Items stay in current state but batch is marked paused."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE batch_jobs SET status = 'paused'
                WHERE id = ? AND status IN ('queued', 'running')
            """, (batch_id,))
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def resume_batch(batch_id: str) -> bool:
        """Resume a paused batch."""
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE batch_jobs SET status = 'queued'
                WHERE id = ? AND status = 'paused'
            """, (batch_id,))
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def cancel_batch(batch_id: str) -> bool:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE batch_jobs SET status = 'cancelled', completed_at = CURRENT_TIMESTAMP
                WHERE id = ? AND status IN ('draft', 'queued', 'scheduled', 'paused')
            """, (batch_id,))
            
            cursor.execute("""
                UPDATE batch_job_items SET status = 'cancelled'
                WHERE batch_id = ? AND status IN ('pending', 'queued')
            """, (batch_id,))
            
            conn.commit()
            return cursor.rowcount > 0
    
    @staticmethod
    def cancel_all_active_jobs() -> int:
        """Emergency stop - cancel all queued and running jobs."""
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                UPDATE batch_job_items SET status = 'cancelled'
                WHERE status IN ('pending', 'queued', 'running')
            """)
            cancelled_items = cursor.rowcount
            
            cursor.execute("""
                UPDATE batch_jobs SET status = 'cancelled', completed_at = CURRENT_TIMESTAMP
                WHERE status IN ('draft', 'queued', 'scheduled', 'running')
            """)
            
            conn.commit()
            return cancelled_items
    
    @staticmethod
    def end_batch_early(batch_id: str) -> Dict:
        """
        End a running batch early, keeping completed results available for bundling.
        Cancels pending/queued/running items but preserves completed ones.
        Updates batch counters so bundling and stats are accurate.
        Returns stats about what was completed vs cancelled.
        """
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT status FROM batch_jobs WHERE id = ?
            """, (batch_id,))
            row = cursor.fetchone()
            if not row or row['status'] not in ('queued', 'running'):
                return {'success': False, 'error': 'Batch not in running/queued state'}
            
            cursor.execute("""
                SELECT 
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as completed,
                    SUM(CASE WHEN status IN ('pending', 'queued') THEN 1 ELSE 0 END) as pending,
                    SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) as running,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed
                FROM batch_job_items WHERE batch_id = ?
            """, (batch_id,))
            stats = dict(cursor.fetchone())
            
            cursor.execute("""
                UPDATE batch_job_items SET status = 'cancelled'
                WHERE batch_id = ? AND status IN ('pending', 'queued', 'running')
            """, (batch_id,))
            cancelled_count = cursor.rowcount
            
            completed_count = stats['completed'] or 0
            failed_count = stats['failed'] or 0
            final_status = 'completed_early' if completed_count > 0 else 'cancelled'
            
            cursor.execute("""
                UPDATE batch_jobs 
                SET status = ?, 
                    completed_at = CURRENT_TIMESTAMP,
                    completed_items = ?,
                    failed_items = ?
                WHERE id = ?
            """, (final_status, completed_count, failed_count, batch_id))
            
            conn.commit()
            
            return {
                'success': True,
                'completed_items': completed_count,
                'cancelled_items': cancelled_count,
                'failed_items': failed_count,
                'final_status': final_status
            }
    
    @staticmethod
    def get_queue_stats() -> Dict:
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN status = 'queued' THEN 1 ELSE 0 END) as queued,
                    SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) as running,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as completed,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed
                FROM batch_job_items
            """)
            items = dict(cursor.fetchone())
            
            cursor.execute("""
                SELECT COUNT(*) as active_batches
                FROM batch_jobs
                WHERE status IN ('queued', 'running')
            """)
            batches = dict(cursor.fetchone())
            
            cursor.execute("""
                SELECT COUNT(*) as scheduled_batches
                FROM batch_jobs
                WHERE status = 'scheduled'
            """)
            scheduled = dict(cursor.fetchone())
            
            return {**items, **batches, **scheduled}


class BundleHistoryRepository:
    
    @staticmethod
    def save_bundle(name: str, tickers: List[str], source: str, file_path: str = None, config: Dict = None) -> str:
        bundle_id = str(uuid.uuid4())[:8]
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO bundle_history (id, name, tickers_json, source, file_path, config_json)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (bundle_id, name, json.dumps(tickers), source, file_path, json.dumps(config or {})))
            conn.commit()
        return bundle_id
    
    @staticmethod
    def get_all_bundles(limit: int = 50) -> List[Dict]:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, name, tickers_json, source, file_path, config_json, created_at
                FROM bundle_history
                ORDER BY created_at DESC
                LIMIT ?
            """, (limit,))
            rows = cursor.fetchall()
            return [
                {
                    'id': row['id'],
                    'name': row['name'],
                    'tickers': json.loads(row['tickers_json']),
                    'source': row['source'],
                    'file_path': row['file_path'],
                    'config': json.loads(row['config_json']) if row['config_json'] else {},
                    'created_at': row['created_at']
                }
                for row in rows
            ]
    
    @staticmethod
    def get_bundle_by_id(bundle_id: str) -> Optional[Dict]:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, name, tickers_json, source, file_path, config_json, created_at
                FROM bundle_history
                WHERE id = ?
            """, (bundle_id,))
            row = cursor.fetchone()
            if row:
                return {
                    'id': row['id'],
                    'name': row['name'],
                    'tickers': json.loads(row['tickers_json']),
                    'source': row['source'],
                    'file_path': row['file_path'],
                    'config': json.loads(row['config_json']) if row['config_json'] else {},
                    'created_at': row['created_at']
                }
            return None
    
    @staticmethod
    def delete_bundle(bundle_id: str) -> bool:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM bundle_history WHERE id = ?", (bundle_id,))
            conn.commit()
            return cursor.rowcount > 0


init_database()
