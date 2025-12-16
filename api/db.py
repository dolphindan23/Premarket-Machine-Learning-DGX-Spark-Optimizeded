"""
API Database Module - PostgreSQL tables for API service.
Handles api_tokens, credit_ledger, and api_jobs tables.
"""

import os
import uuid
import secrets
import hashlib
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
from contextlib import contextmanager
from enum import Enum

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError:
    psycopg2 = None
    RealDictCursor = None

DATABASE_URL = os.environ.get('DATABASE_URL')


class JobStatus(str, Enum):
    PENDING = 'pending'
    PROCESSING = 'processing'
    COMPLETED = 'completed'
    FAILED = 'failed'


class JobType(str, Enum):
    PREDICT = 'predict'
    AGENT_ANALYZE = 'agent_analyze'


class LedgerEntryType(str, Enum):
    PURCHASE = 'purchase'
    DEBIT = 'debit'
    REFUND = 'refund'
    ADMIN_GRANT = 'admin_grant'
    SIGNUP_BONUS = 'signup_bonus'


CREDIT_COSTS = {
    'predict_quick': 2,
    'predict_full': 5,
    'agent_quick': 3,
    'agent_debate': 10,
}


def get_db_connection():
    """Get a PostgreSQL database connection."""
    if not DATABASE_URL:
        return None
    if not psycopg2:
        return None
    try:
        conn = psycopg2.connect(DATABASE_URL)
        return conn
    except Exception as e:
        print(f"Database connection error: {e}")
        return None


@contextmanager
def get_connection():
    """Context manager for database connections."""
    conn = get_db_connection()
    if not conn:
        raise RuntimeError("Database not available")
    try:
        yield conn
    finally:
        conn.close()


def init_api_tables():
    """Initialize API-specific database tables."""
    conn = get_db_connection()
    if not conn:
        print("Cannot initialize API tables: no database connection")
        return False
    
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS api_tokens (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    token_hash VARCHAR(128) NOT NULL UNIQUE,
                    name VARCHAR(100) DEFAULT 'API Key',
                    scopes TEXT DEFAULT 'read,predict,analyze',
                    is_active BOOLEAN DEFAULT TRUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_used_at TIMESTAMP,
                    expires_at TIMESTAMP,
                    UNIQUE(user_id, name)
                )
            """)
            
            cur.execute("""
                CREATE TABLE IF NOT EXISTS credit_ledger (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    entry_type VARCHAR(20) NOT NULL,
                    amount INTEGER NOT NULL,
                    balance_after INTEGER,
                    description TEXT,
                    job_id VARCHAR(64),
                    stripe_session_id VARCHAR(128),
                    idempotency_key VARCHAR(128) UNIQUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            cur.execute("""
                CREATE TABLE IF NOT EXISTS api_jobs (
                    id VARCHAR(64) PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    job_type VARCHAR(30) NOT NULL,
                    status VARCHAR(20) DEFAULT 'pending',
                    symbol VARCHAR(20),
                    mode VARCHAR(30),
                    cost_credits INTEGER DEFAULT 0,
                    config_json TEXT,
                    result_json TEXT,
                    error_message TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    started_at TIMESTAMP,
                    completed_at TIMESTAMP
                )
            """)
            
            cur.execute("CREATE INDEX IF NOT EXISTS idx_api_tokens_user ON api_tokens(user_id)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_api_tokens_hash ON api_tokens(token_hash)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_credit_ledger_user ON credit_ledger(user_id)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_credit_ledger_created ON credit_ledger(created_at)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_api_jobs_user ON api_jobs(user_id)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_api_jobs_status ON api_jobs(status)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_api_jobs_created ON api_jobs(created_at)")
            
            cur.execute("""
                CREATE TABLE IF NOT EXISTS analysis_cache (
                    cache_key VARCHAR(128) PRIMARY KEY,
                    ticker VARCHAR(20) NOT NULL,
                    mode VARCHAR(30) NOT NULL,
                    time_window VARCHAR(30),
                    dataset_version VARCHAR(64),
                    result_json TEXT NOT NULL,
                    hit_count INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    expires_at TIMESTAMP NOT NULL
                )
            """)
            
            cur.execute("CREATE INDEX IF NOT EXISTS idx_analysis_cache_ticker ON analysis_cache(ticker)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_analysis_cache_expires ON analysis_cache(expires_at)")
            
            conn.commit()
            print("API tables initialized successfully")
            return True
    except Exception as e:
        print(f"Error initializing API tables: {e}")
        conn.rollback()
        return False
    finally:
        conn.close()


def hash_token(token: str) -> str:
    """Hash an API token for storage."""
    return hashlib.sha256(token.encode()).hexdigest()


class APITokenRepository:
    """Repository for managing API tokens."""
    
    @staticmethod
    def create_token(user_id: int, name: str = "API Key", expires_days: int = 365) -> Optional[Dict[str, Any]]:
        """Create a new API token for a user. Returns the unhashed token (only shown once)."""
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            raw_token = f"pmml_{secrets.token_urlsafe(32)}"
            token_hash = hash_token(raw_token)
            expires_at = datetime.utcnow() + timedelta(days=expires_days)
            
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    INSERT INTO api_tokens (user_id, token_hash, name, expires_at)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (user_id, name) DO UPDATE SET
                        token_hash = EXCLUDED.token_hash,
                        expires_at = EXCLUDED.expires_at,
                        is_active = TRUE,
                        created_at = CURRENT_TIMESTAMP
                    RETURNING id, name, created_at, expires_at
                """, (user_id, token_hash, name, expires_at))
                
                result = cur.fetchone()
                conn.commit()
                
                return {
                    'id': result['id'],
                    'token': raw_token,
                    'name': result['name'],
                    'created_at': result['created_at'],
                    'expires_at': result['expires_at']
                }
        except Exception as e:
            print(f"Error creating API token: {e}")
            conn.rollback()
            return None
        finally:
            conn.close()
    
    @staticmethod
    def validate_token(token: str) -> Optional[Dict[str, Any]]:
        """Validate an API token and return user info if valid."""
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            token_hash = hash_token(token)
            
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT t.id, t.user_id, t.scopes, t.expires_at, 
                           u.email, u.tier, u.is_paid
                    FROM api_tokens t
                    JOIN users u ON t.user_id = u.id
                    WHERE t.token_hash = %s 
                      AND t.is_active = TRUE
                      AND (t.expires_at IS NULL OR t.expires_at > CURRENT_TIMESTAMP)
                """, (token_hash,))
                
                result = cur.fetchone()
                
                if result:
                    cur.execute("""
                        UPDATE api_tokens SET last_used_at = CURRENT_TIMESTAMP
                        WHERE id = %s
                    """, (result['id'],))
                    conn.commit()
                    return dict(result)
                
                return None
        except Exception as e:
            print(f"Error validating token: {e}")
            return None
        finally:
            conn.close()
    
    @staticmethod
    def revoke_token(token_id: int, user_id: int) -> bool:
        """Revoke an API token."""
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE api_tokens SET is_active = FALSE
                    WHERE id = %s AND user_id = %s
                """, (token_id, user_id))
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error revoking token: {e}")
            return False
        finally:
            conn.close()
    
    @staticmethod
    def list_tokens(user_id: int) -> List[Dict[str, Any]]:
        """List all active tokens for a user (without hashes)."""
        conn = get_db_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT id, name, scopes, created_at, last_used_at, expires_at
                    FROM api_tokens
                    WHERE user_id = %s AND is_active = TRUE
                    ORDER BY created_at DESC
                """, (user_id,))
                return [dict(row) for row in cur.fetchall()]
        except Exception as e:
            print(f"Error listing tokens: {e}")
            return []
        finally:
            conn.close()


class CreditLedger:
    """Repository for managing user credits."""
    
    @staticmethod
    def get_balance(user_id: int) -> int:
        """Get current credit balance for a user."""
        conn = get_db_connection()
        if not conn:
            return 0
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT COALESCE(SUM(amount), 0) as balance
                    FROM credit_ledger
                    WHERE user_id = %s
                """, (user_id,))
                result = cur.fetchone()
                return int(result[0]) if result else 0
        except Exception as e:
            print(f"Error getting balance: {e}")
            return 0
        finally:
            conn.close()
    
    @staticmethod
    def add_credits(
        user_id: int, 
        amount: int, 
        entry_type: str,
        description: str = None,
        stripe_session_id: str = None,
        idempotency_key: str = None
    ) -> Optional[Dict[str, Any]]:
        """Add credits to a user's account."""
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                current_balance = CreditLedger.get_balance(user_id)
                new_balance = current_balance + amount
                
                cur.execute("""
                    INSERT INTO credit_ledger 
                    (user_id, entry_type, amount, balance_after, description, stripe_session_id, idempotency_key)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (idempotency_key) DO NOTHING
                    RETURNING id, amount, balance_after, created_at
                """, (user_id, entry_type, amount, new_balance, description, stripe_session_id, idempotency_key))
                
                result = cur.fetchone()
                conn.commit()
                
                if result:
                    return dict(result)
                return None
        except Exception as e:
            print(f"Error adding credits: {e}")
            conn.rollback()
            return None
        finally:
            conn.close()
    
    @staticmethod
    def debit_credits(
        user_id: int, 
        amount: int, 
        job_id: str,
        description: str = None
    ) -> Optional[Dict[str, Any]]:
        """Debit credits from a user's account. Returns None if insufficient balance."""
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT COALESCE(SUM(amount), 0) as balance FROM credit_ledger WHERE user_id = %s FOR UPDATE", (user_id,))
                result = cur.fetchone()
                current_balance = int(result['balance']) if result else 0
                
                if current_balance < amount:
                    return None
                
                new_balance = current_balance - amount
                idempotency_key = f"debit_{job_id}"
                
                cur.execute("""
                    INSERT INTO credit_ledger 
                    (user_id, entry_type, amount, balance_after, description, job_id, idempotency_key)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (idempotency_key) DO NOTHING
                    RETURNING id, amount, balance_after, created_at
                """, (user_id, LedgerEntryType.DEBIT.value, -amount, new_balance, description, job_id, idempotency_key))
                
                result = cur.fetchone()
                conn.commit()
                
                if result:
                    return dict(result)
                return None
        except Exception as e:
            print(f"Error debiting credits: {e}")
            conn.rollback()
            return None
        finally:
            conn.close()
    
    @staticmethod
    def get_history(user_id: int, limit: int = 50) -> List[Dict[str, Any]]:
        """Get credit transaction history for a user."""
        conn = get_db_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT id, entry_type, amount, balance_after, description, job_id, created_at
                    FROM credit_ledger
                    WHERE user_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                """, (user_id, limit))
                return [dict(row) for row in cur.fetchall()]
        except Exception as e:
            print(f"Error getting history: {e}")
            return []
        finally:
            conn.close()


class APIJobRepository:
    """Repository for managing API jobs."""
    
    @staticmethod
    def create_job(
        user_id: int,
        job_type: str,
        symbol: str,
        mode: str,
        cost_credits: int,
        config: Dict[str, Any] = None
    ) -> Optional[Dict[str, Any]]:
        """Create a new API job."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            job_id = f"job_{uuid.uuid4().hex[:16]}"
            config_json = json.dumps(config) if config else None
            
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    INSERT INTO api_jobs 
                    (id, user_id, job_type, symbol, mode, cost_credits, config_json)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    RETURNING id, user_id, job_type, symbol, mode, status, cost_credits, created_at
                """, (job_id, user_id, job_type, symbol, mode, cost_credits, config_json))
                
                result = cur.fetchone()
                conn.commit()
                
                return dict(result) if result else None
        except Exception as e:
            print(f"Error creating job: {e}")
            conn.rollback()
            return None
        finally:
            conn.close()
    
    @staticmethod
    def get_job(job_id: str, user_id: int = None) -> Optional[Dict[str, Any]]:
        """Get a job by ID. Optionally verify ownership."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                if user_id:
                    cur.execute("""
                        SELECT * FROM api_jobs WHERE id = %s AND user_id = %s
                    """, (job_id, user_id))
                else:
                    cur.execute("""
                        SELECT * FROM api_jobs WHERE id = %s
                    """, (job_id,))
                
                result = cur.fetchone()
                if result:
                    job = dict(result)
                    if job.get('config_json'):
                        job['config'] = json.loads(job['config_json'])
                    if job.get('result_json'):
                        job['result'] = json.loads(job['result_json'])
                    return job
                return None
        except Exception as e:
            print(f"Error getting job: {e}")
            return None
        finally:
            conn.close()
    
    @staticmethod
    def update_job_status(
        job_id: str,
        status: str,
        result: Dict[str, Any] = None,
        error_message: str = None
    ) -> bool:
        """Update job status and optionally set result."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                result_json = json.dumps(result) if result else None
                
                if status == JobStatus.PROCESSING.value:
                    cur.execute("""
                        UPDATE api_jobs SET status = %s, started_at = CURRENT_TIMESTAMP
                        WHERE id = %s
                    """, (status, job_id))
                elif status in [JobStatus.COMPLETED.value, JobStatus.FAILED.value]:
                    cur.execute("""
                        UPDATE api_jobs 
                        SET status = %s, result_json = %s, error_message = %s, completed_at = CURRENT_TIMESTAMP
                        WHERE id = %s
                    """, (status, result_json, error_message, job_id))
                else:
                    cur.execute("""
                        UPDATE api_jobs SET status = %s WHERE id = %s
                    """, (status, job_id))
                
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error updating job: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def get_pending_jobs(limit: int = 10) -> List[Dict[str, Any]]:
        """Get pending jobs for processing."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT * FROM api_jobs 
                    WHERE status = 'pending'
                    ORDER BY created_at ASC
                    LIMIT %s
                """, (limit,))
                
                jobs = []
                for row in cur.fetchall():
                    job = dict(row)
                    if job.get('config_json'):
                        job['config'] = json.loads(job['config_json'])
                    jobs.append(job)
                return jobs
        except Exception as e:
            print(f"Error getting pending jobs: {e}")
            return []
        finally:
            conn.close()
    
    @staticmethod
    def list_user_jobs(user_id: int, limit: int = 20) -> List[Dict[str, Any]]:
        """List recent jobs for a user."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT id, job_type, symbol, mode, status, cost_credits, created_at, completed_at
                    FROM api_jobs
                    WHERE user_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                """, (user_id, limit))
                return [dict(row) for row in cur.fetchall()]
        except Exception as e:
            print(f"Error listing jobs: {e}")
            return []
        finally:
            conn.close()
    
    @staticmethod
    def find_in_flight_job(
        job_type: str,
        symbol: str,
        mode: str,
        max_age_minutes: int = 30
    ) -> Optional[Dict[str, Any]]:
        """Find an existing processing job for the same ticker/mode.
        
        Used for deduplication - if a job is already running for the same
        analysis, return it instead of creating a duplicate.
        
        Only matches 'processing' jobs (not 'pending') to ensure credit debit
        has already completed for the matched job.
        
        Args:
            job_type: Type of job (e.g., 'agent_analyze')
            symbol: Stock symbol
            mode: Analysis mode ('quick' or 'debate')
            max_age_minutes: Only consider jobs created within this window
        
        Returns:
            The in-flight job dict if found, None otherwise
        """
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT j.id, j.user_id, j.job_type, j.symbol, j.mode, j.status, j.cost_credits, j.created_at
                    FROM api_jobs j
                    INNER JOIN credit_ledger cl ON cl.job_id = j.id
                    WHERE j.job_type = %s 
                      AND j.symbol = %s 
                      AND j.mode = %s
                      AND j.status = 'processing'
                      AND j.created_at > CURRENT_TIMESTAMP - (%s * INTERVAL '1 minute')
                    ORDER BY j.created_at ASC
                    LIMIT 1
                """, (job_type, symbol.upper(), mode, max_age_minutes))
                
                result = cur.fetchone()
                return dict(result) if result else None
        except Exception as e:
            print(f"Error finding in-flight job: {e}")
            return None
        finally:
            conn.close()


class AnalysisCache:
    """Repository for caching agent analysis results."""
    
    QUICK_TTL_HOURS = 12
    DEBATE_TTL_HOURS = 48
    
    AGENT_VERSION = "agents_v1"
    
    @staticmethod
    def compute_cache_key(
        ticker: str, 
        mode: str, 
        time_window: str = None, 
        dataset_version: str = None,
        agent_version: str = None,
        provider: str = None
    ) -> str:
        """Compute a deterministic cache key including agent/model versioning.
        
        Args:
            ticker: Stock symbol
            mode: 'quick' or 'debate'
            time_window: Optional time window for data
            dataset_version: Version of the dataset
            agent_version: Version of prompts/models (e.g., 'agents_v1')
            provider: Which backend ran the analysis ('thor', 'gpu_serv', etc.)
        """
        key_parts = [
            ticker.upper(),
            mode,
            time_window or 'default',
            dataset_version or 'latest',
            agent_version or AnalysisCache.AGENT_VERSION,
            provider or 'default'
        ]
        key_str = ':'.join(key_parts)
        return hashlib.sha256(key_str.encode()).hexdigest()[:64]
    
    @staticmethod
    def get_cached(
        ticker: str, 
        mode: str, 
        time_window: str = None,
        dataset_version: str = None,
        agent_version: str = None,
        provider: str = None
    ) -> Optional[Dict[str, Any]]:
        """Get cached result if exists and not expired."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            cache_key = AnalysisCache.compute_cache_key(
                ticker, mode, time_window, dataset_version, agent_version, provider
            )
            
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT result_json, hit_count, created_at
                    FROM analysis_cache
                    WHERE cache_key = %s AND expires_at > CURRENT_TIMESTAMP
                """, (cache_key,))
                
                result = cur.fetchone()
                
                if result:
                    cur.execute("""
                        UPDATE analysis_cache 
                        SET hit_count = hit_count + 1
                        WHERE cache_key = %s
                    """, (cache_key,))
                    conn.commit()
                    
                    return {
                        'result': json.loads(result['result_json']),
                        'hit_count': result['hit_count'] + 1,
                        'cached_at': result['created_at'].isoformat() if result['created_at'] else None,
                        'from_cache': True
                    }
                
                return None
        except Exception as e:
            print(f"Error getting cached result: {e}")
            return None
        finally:
            conn.close()
    
    @staticmethod
    def set_cached(
        ticker: str,
        mode: str,
        result: Dict[str, Any],
        time_window: str = None,
        dataset_version: str = None,
        agent_version: str = None,
        provider: str = None
    ) -> bool:
        """Cache an analysis result with TTL based on mode."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            cache_key = AnalysisCache.compute_cache_key(
                ticker, mode, time_window, dataset_version, agent_version, provider
            )
            result_json = json.dumps(result)
            
            ttl_hours = AnalysisCache.QUICK_TTL_HOURS if mode == 'quick' else AnalysisCache.DEBATE_TTL_HOURS
            expires_at = datetime.utcnow() + timedelta(hours=ttl_hours)
            
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO analysis_cache 
                    (cache_key, ticker, mode, time_window, dataset_version, result_json, expires_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (cache_key) DO UPDATE SET
                        result_json = EXCLUDED.result_json,
                        hit_count = 0,
                        created_at = CURRENT_TIMESTAMP,
                        expires_at = EXCLUDED.expires_at
                """, (cache_key, ticker.upper(), mode, time_window, dataset_version, result_json, expires_at))
                
                conn.commit()
                return True
        except Exception as e:
            print(f"Error caching result: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def invalidate(ticker: str = None, mode: str = None) -> int:
        """Invalidate cached results. Returns count of rows deleted."""
        conn = get_db_connection()
        if not conn:
            return 0
        
        try:
            with conn.cursor() as cur:
                if ticker and mode:
                    cur.execute("""
                        DELETE FROM analysis_cache 
                        WHERE ticker = %s AND mode = %s
                    """, (ticker.upper(), mode))
                elif ticker:
                    cur.execute("""
                        DELETE FROM analysis_cache WHERE ticker = %s
                    """, (ticker.upper(),))
                else:
                    cur.execute("DELETE FROM analysis_cache WHERE expires_at < CURRENT_TIMESTAMP")
                
                conn.commit()
                return cur.rowcount
        except Exception as e:
            print(f"Error invalidating cache: {e}")
            return 0
        finally:
            conn.close()
    
    @staticmethod
    def cleanup_expired() -> int:
        """Remove expired cache entries. Returns count of rows deleted."""
        conn = get_db_connection()
        if not conn:
            return 0
        
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM analysis_cache WHERE expires_at < CURRENT_TIMESTAMP")
                conn.commit()
                return cur.rowcount
        except Exception as e:
            print(f"Error cleaning up cache: {e}")
            return 0
        finally:
            conn.close()


init_api_tables()
