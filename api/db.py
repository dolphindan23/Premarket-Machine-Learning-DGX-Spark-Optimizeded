"""
API Database Module - PostgreSQL tables for API service.
Handles api_tokens, credit_ledger, and api_jobs tables.

LOCAL MODE: Database operations are skipped for local installations.
"""

import os
import uuid
import secrets
import hashlib
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
from contextlib import contextmanager
from enum import Enum

LOCAL_MODE = True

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


def normalize_direction(direction: str) -> str:
    """Normalize direction to canonical enum: up|down|neutral.
    
    Maps:
        bullish, bull, long, buy, oversold -> up (price expected to rise)
        bearish, bear, short, sell, overbought -> down (price expected to fall)
        neutral, hold, flat, sideways -> neutral
    
    RSI context:
        - Overbought (RSI > 70) suggests price may fall -> down
        - Oversold (RSI < 30) suggests price may rise -> up
    
    Returns the canonical direction string.
    """
    if not direction:
        return 'neutral'
    
    direction_lower = direction.lower().strip()
    
    up_terms = {'bullish', 'bull', 'long', 'buy', 'up', 'positive', 'oversold'}
    down_terms = {'bearish', 'bear', 'short', 'sell', 'down', 'negative', 'overbought'}
    neutral_terms = {'neutral', 'hold', 'flat', 'sideways', 'mixed'}
    
    if direction_lower in up_terms:
        return 'up'
    elif direction_lower in down_terms:
        return 'down'
    elif direction_lower in neutral_terms:
        return 'neutral'
    
    for term in up_terms:
        if term in direction_lower:
            return 'up'
    for term in down_terms:
        if term in direction_lower:
            return 'down'
    
    return 'neutral'


def get_db_connection():
    """Get a PostgreSQL database connection."""
    if LOCAL_MODE:
        return None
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
    """Initialize API-specific database tables.
    
    In LOCAL_MODE, silently returns True (tables not needed).
    """
    if LOCAL_MODE:
        return True
    conn = get_db_connection()
    if not conn:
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


class ReportRunStatus(str, Enum):
    QUEUED = 'queued'
    RUNNING = 'running'
    COMPLETED = 'completed'
    FAILED = 'failed'
    PARTIAL = 'partial'


class ReportArtifactStatus(str, Enum):
    PENDING = 'pending'
    COMPLETED = 'completed'
    FAILED = 'failed'


def init_scheduler_tables():
    """Initialize scheduler-specific database tables (report_runs, report_artifacts).
    
    In LOCAL_MODE, silently returns True (tables not needed).
    """
    if LOCAL_MODE:
        return True
    conn = get_db_connection()
    if not conn:
        return False
    
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS report_runs (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    schedule_name TEXT NOT NULL,
                    run_key TEXT NOT NULL,
                    as_of TIMESTAMPTZ NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    
                    is_active BOOLEAN NOT NULL DEFAULT TRUE,
                    rerun_of UUID REFERENCES report_runs(id),
                    rerun_reason TEXT,
                    
                    tickers JSONB NOT NULL DEFAULT '[]'::jsonb,
                    task_types JSONB NOT NULL DEFAULT '[]'::jsonb,
                    
                    data_source TEXT,
                    kaggle_dataset TEXT,
                    lookback_days INTEGER,
                    forecast_days INTEGER,
                    epochs INTEGER,
                    model_type TEXT,
                    prompt_version TEXT,
                    engine TEXT,
                    
                    config JSONB NOT NULL DEFAULT '{}'::jsonb,
                    
                    batch_id TEXT,
                    
                    total_items INTEGER NOT NULL DEFAULT 0,
                    completed_items INTEGER NOT NULL DEFAULT 0,
                    failed_items INTEGER NOT NULL DEFAULT 0,
                    
                    error_message TEXT,
                    
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    started_at TIMESTAMPTZ,
                    completed_at TIMESTAMPTZ,
                    published_at TIMESTAMPTZ,
                    duration_seconds DOUBLE PRECISION,
                    
                    -- Bundle output paths
                    bundle_path TEXT,
                    visibility TEXT NOT NULL DEFAULT 'draft'
                )
            """)
            
            cur.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS report_runs_idempotent_idx 
                    ON report_runs(schedule_name, run_key) WHERE is_active = TRUE
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS report_runs_schedule_date_idx 
                    ON report_runs(schedule_name, created_at DESC)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS report_runs_status_idx 
                    ON report_runs(status)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS report_runs_rerun_idx 
                    ON report_runs(rerun_of) WHERE rerun_of IS NOT NULL
            """)
            
            cur.execute("""
                CREATE TABLE IF NOT EXISTS report_artifacts (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    run_id UUID NOT NULL REFERENCES report_runs(id) ON DELETE CASCADE,
                    
                    ticker TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    mode TEXT,
                    
                    status TEXT NOT NULL DEFAULT 'pending',
                    error_message TEXT,
                    
                    schema_version INTEGER NOT NULL DEFAULT 1,
                    
                    action TEXT,
                    direction TEXT,
                    confidence DOUBLE PRECISION,
                    summary TEXT,
                    
                    result_json JSONB,
                    
                    html_path TEXT,
                    md_path TEXT,
                    pdf_path TEXT,
                    
                    engine TEXT,
                    agent_version TEXT,
                    provider TEXT,
                    
                    batch_item_id TEXT,
                    
                    processing_time_seconds DOUBLE PRECISION,
                    generated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
            """)
            
            cur.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS report_artifacts_unique_idx 
                    ON report_artifacts(run_id, ticker, task_type)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS report_artifacts_ticker_idx 
                    ON report_artifacts(ticker)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS report_artifacts_task_idx 
                    ON report_artifacts(task_type)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS report_artifacts_run_idx 
                    ON report_artifacts(run_id)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS report_artifacts_generated_idx 
                    ON report_artifacts(generated_at DESC)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS report_artifacts_ticker_task_date_idx 
                    ON report_artifacts(ticker, task_type, generated_at DESC)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS report_artifacts_status_idx 
                    ON report_artifacts(status) WHERE status != 'completed'
            """)
            
            cur.execute("""
                CREATE TABLE IF NOT EXISTS schedule_templates (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT,
                    
                    tickers JSONB NOT NULL DEFAULT '[]'::jsonb,
                    tickers_source TEXT DEFAULT 'manual',
                    
                    task_types JSONB NOT NULL DEFAULT '[]'::jsonb,
                    
                    lookback_days INTEGER DEFAULT 60,
                    forecast_days INTEGER DEFAULT 5,
                    epochs INTEGER DEFAULT 50,
                    model_type TEXT DEFAULT 'lstm',
                    
                    backend_routing JSONB DEFAULT '{}'::jsonb,
                    
                    schedule_cron TEXT,
                    is_enabled BOOLEAN NOT NULL DEFAULT FALSE,
                    
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
            """)
            
            cur.execute("""
                ALTER TABLE report_runs ADD COLUMN IF NOT EXISTS bundle_path TEXT
            """)
            cur.execute("""
                ALTER TABLE report_runs ADD COLUMN IF NOT EXISTS visibility TEXT DEFAULT 'draft'
            """)
            cur.execute("""
                ALTER TABLE report_runs ADD COLUMN IF NOT EXISTS compute_backend TEXT DEFAULT 'auto'
            """)
            cur.execute("""
                ALTER TABLE report_runs ADD COLUMN IF NOT EXISTS llm_model TEXT
            """)
            cur.execute("""
                ALTER TABLE report_runs ADD COLUMN IF NOT EXISTS vision_model TEXT
            """)
            cur.execute("""
                ALTER TABLE report_runs ADD COLUMN IF NOT EXISTS scheduled_start_time TIMESTAMPTZ
            """)
            cur.execute("""
                ALTER TABLE report_runs ADD COLUMN IF NOT EXISTS approved_at TIMESTAMPTZ
            """)
            cur.execute("""
                ALTER TABLE report_runs ADD COLUMN IF NOT EXISTS approved_by TEXT
            """)
            cur.execute("""
                ALTER TABLE report_runs ADD COLUMN IF NOT EXISTS retention_days INTEGER DEFAULT 90
            """)
            cur.execute("""
                ALTER TABLE schedule_templates ADD COLUMN IF NOT EXISTS retention_days INTEGER DEFAULT 90
            """)
            
            conn.commit()
            print("Scheduler tables initialized successfully")
            return True
    except Exception as e:
        print(f"Error initializing scheduler tables: {e}")
        conn.rollback()
        return False
    finally:
        conn.close()


class ReportRunRepository:
    """Repository for managing scheduled report runs."""
    
    @staticmethod
    def create_run(
        schedule_name: str,
        run_key: str,
        as_of: datetime,
        tickers: List[str],
        task_types: List[str],
        config: Dict[str, Any] = None,
        batch_id: str = None,
        rerun_of: str = None,
        rerun_reason: str = None,
        compute_backend: str = 'auto',
        llm_model: str = None,
        vision_model: str = None,
        scheduled_start_time: datetime = None
    ) -> Optional[Dict[str, Any]]:
        """Create a new report run. Returns None if already exists (idempotency)."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                config = config or {}
                
                cur.execute("""
                    INSERT INTO report_runs (
                        schedule_name, run_key, as_of, tickers, task_types,
                        data_source, kaggle_dataset, lookback_days, forecast_days,
                        epochs, model_type, prompt_version, engine, config,
                        batch_id, total_items, rerun_of, rerun_reason,
                        compute_backend, llm_model, vision_model, scheduled_start_time
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s
                    )
                    ON CONFLICT (schedule_name, run_key) WHERE is_active = TRUE DO NOTHING
                    RETURNING id, schedule_name, run_key, as_of, status, created_at
                """, (
                    schedule_name, run_key, as_of, 
                    json.dumps(tickers), json.dumps(task_types),
                    config.get('data_source'), config.get('kaggle_dataset'),
                    config.get('lookback_days'), config.get('forecast_days'),
                    config.get('epochs'), config.get('model_type'),
                    config.get('prompt_version'), config.get('engine'),
                    json.dumps(config), batch_id,
                    len(tickers) * len(task_types),
                    rerun_of, rerun_reason,
                    compute_backend, llm_model, vision_model, scheduled_start_time
                ))
                
                result = cur.fetchone()
                conn.commit()
                
                if result:
                    return dict(result)
                return None
        except Exception as e:
            print(f"Error creating report run: {e}")
            conn.rollback()
            return None
        finally:
            conn.close()
    
    @staticmethod
    def get_run(run_id: str) -> Optional[Dict[str, Any]]:
        """Get a report run by ID."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT * FROM report_runs WHERE id = %s", (run_id,))
                result = cur.fetchone()
                if result:
                    run = dict(result)
                    if run.get('tickers'):
                        run['tickers'] = json.loads(run['tickers']) if isinstance(run['tickers'], str) else run['tickers']
                    if run.get('task_types'):
                        run['task_types'] = json.loads(run['task_types']) if isinstance(run['task_types'], str) else run['task_types']
                    if run.get('config'):
                        run['config'] = json.loads(run['config']) if isinstance(run['config'], str) else run['config']
                    return run
                return None
        except Exception as e:
            print(f"Error getting report run: {e}")
            return None
        finally:
            conn.close()
    
    @staticmethod
    def run_exists(schedule_name: str, run_key: str) -> bool:
        """Check if a report run exists for the given schedule_name and run_key."""
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT 1 FROM report_runs 
                    WHERE schedule_name = %s AND run_key = %s AND is_active = TRUE
                    LIMIT 1
                """, (schedule_name, run_key))
                return cur.fetchone() is not None
        except Exception as e:
            print(f"Error checking run exists: {e}")
            return False
        finally:
            conn.close()
    
    @staticmethod
    def update_run_status(
        run_id: str,
        status: str,
        error_message: str = None,
        completed_items: int = None,
        failed_items: int = None
    ) -> bool:
        """Update report run status."""
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                if status == ReportRunStatus.RUNNING.value:
                    cur.execute("""
                        UPDATE report_runs 
                        SET status = %s, started_at = COALESCE(started_at, now())
                        WHERE id = %s
                    """, (status, run_id))
                elif status in [ReportRunStatus.COMPLETED.value, ReportRunStatus.FAILED.value, ReportRunStatus.PARTIAL.value]:
                    cur.execute("""
                        UPDATE report_runs 
                        SET status = %s, 
                            completed_at = now(),
                            duration_seconds = EXTRACT(EPOCH FROM (now() - started_at)),
                            error_message = COALESCE(%s, error_message),
                            completed_items = COALESCE(%s, completed_items),
                            failed_items = COALESCE(%s, failed_items)
                        WHERE id = %s
                    """, (status, error_message, completed_items, failed_items, run_id))
                else:
                    cur.execute("UPDATE report_runs SET status = %s WHERE id = %s", (status, run_id))
                
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error updating run status: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def increment_completed(run_id: str) -> bool:
        """Increment completed_items count for a run."""
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE report_runs 
                    SET completed_items = completed_items + 1
                    WHERE id = %s
                """, (run_id,))
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error incrementing completed: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def increment_failed(run_id: str) -> bool:
        """Increment failed_items count for a run."""
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE report_runs 
                    SET failed_items = failed_items + 1
                    WHERE id = %s
                """, (run_id,))
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error incrementing failed: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def publish_run(run_id: str) -> bool:
        """Mark a run as published (triggers portal visibility + email)."""
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE report_runs SET published_at = now()
                    WHERE id = %s AND published_at IS NULL
                """, (run_id,))
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error publishing run: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def approve_run(run_id: str, approved_by: str) -> bool:
        """Approve a completed run for export/publishing. Admin-only action."""
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE report_runs 
                    SET approved_at = now(), approved_by = %s
                    WHERE id = %s AND status IN ('completed', 'partial') AND approved_at IS NULL
                """, (approved_by, run_id))
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error approving run: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def is_approved(run_id: str) -> bool:
        """Check if a run has been approved."""
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT approved_at IS NOT NULL as is_approved
                    FROM report_runs WHERE id = %s
                """, (run_id,))
                row = cur.fetchone()
                return row[0] if row else False
        except Exception as e:
            print(f"Error checking approval: {e}")
            return False
        finally:
            conn.close()
    
    @staticmethod
    def set_bundle_path(run_id: str, bundle_path: str) -> bool:
        """Set the bundle path for a run after ZIP generation."""
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE report_runs SET bundle_path = %s
                    WHERE id = %s
                """, (bundle_path, run_id))
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error setting bundle path: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def deactivate_for_rerun(schedule_name: str, run_key: str) -> bool:
        """Deactivate existing run to allow a rerun with the same schedule/key."""
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE report_runs SET is_active = FALSE
                    WHERE schedule_name = %s AND run_key = %s AND is_active = TRUE
                """, (schedule_name, run_key))
                conn.commit()
                return True
        except Exception as e:
            print(f"Error deactivating run: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def list_runs(
        schedule_name: str = None,
        status: str = None,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """List recent report runs."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                query = "SELECT * FROM report_runs WHERE is_active = TRUE"
                params = []
                
                if schedule_name:
                    query += " AND schedule_name = %s"
                    params.append(schedule_name)
                if status:
                    query += " AND status = %s"
                    params.append(status)
                
                query += " ORDER BY created_at DESC LIMIT %s"
                params.append(limit)
                
                cur.execute(query, params)
                runs = []
                for row in cur.fetchall():
                    run = dict(row)
                    if run.get('tickers'):
                        run['tickers'] = json.loads(run['tickers']) if isinstance(run['tickers'], str) else run['tickers']
                    if run.get('task_types'):
                        run['task_types'] = json.loads(run['task_types']) if isinstance(run['task_types'], str) else run['task_types']
                    runs.append(run)
                return runs
        except Exception as e:
            print(f"Error listing runs: {e}")
            return []
        finally:
            conn.close()
    
    @staticmethod
    def get_latest_completed_run(schedule_name: str) -> Optional[Dict[str, Any]]:
        """Get the most recent completed run for a schedule."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT * FROM report_runs 
                    WHERE schedule_name = %s 
                      AND status = 'completed'
                      AND is_active = TRUE
                    ORDER BY completed_at DESC
                    LIMIT 1
                """, (schedule_name,))
                
                result = cur.fetchone()
                if result:
                    run = dict(result)
                    if run.get('tickers'):
                        run['tickers'] = json.loads(run['tickers']) if isinstance(run['tickers'], str) else run['tickers']
                    if run.get('task_types'):
                        run['task_types'] = json.loads(run['task_types']) if isinstance(run['task_types'], str) else run['task_types']
                    if run.get('config'):
                        run['config'] = json.loads(run['config']) if isinstance(run['config'], str) else run['config']
                    return run
                return None
        except Exception as e:
            print(f"Error getting latest completed run: {e}")
            return None
        finally:
            conn.close()


class ReportArtifactRepository:
    """Repository for managing report artifacts."""
    
    @staticmethod
    def create_artifact(
        run_id: str,
        ticker: str,
        task_type: str,
        mode: str = None,
        batch_item_id: str = None
    ) -> Optional[Dict[str, Any]]:
        """Create a pending artifact record."""
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    INSERT INTO report_artifacts (run_id, ticker, task_type, mode, batch_item_id, status)
                    VALUES (%s, %s, %s, %s, %s, 'pending')
                    ON CONFLICT (run_id, ticker, task_type) DO NOTHING
                    RETURNING id, run_id, ticker, task_type, status, generated_at
                """, (run_id, ticker.upper(), task_type, mode, batch_item_id))
                
                result = cur.fetchone()
                conn.commit()
                
                if result:
                    return dict(result)
                return None
        except Exception as e:
            print(f"Error creating artifact: {e}")
            conn.rollback()
            return None
        finally:
            conn.close()
    
    @staticmethod
    def complete_artifact(
        run_id: str,
        ticker: str,
        task_type: str,
        result_json: Dict[str, Any],
        action: str = None,
        direction: str = None,
        confidence: float = None,
        summary: str = None,
        html_path: str = None,
        md_path: str = None,
        pdf_path: str = None,
        engine: str = None,
        agent_version: str = None,
        provider: str = None,
        processing_time_seconds: float = None
    ) -> bool:
        """Complete an artifact with results."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE report_artifacts SET
                        status = 'completed',
                        result_json = %s,
                        action = %s,
                        direction = %s,
                        confidence = %s,
                        summary = %s,
                        html_path = %s,
                        md_path = %s,
                        pdf_path = %s,
                        engine = %s,
                        agent_version = %s,
                        provider = %s,
                        processing_time_seconds = %s,
                        generated_at = now()
                    WHERE run_id = %s AND ticker = %s AND task_type = %s
                """, (
                    json.dumps(result_json), action, direction, confidence, summary,
                    html_path, md_path, pdf_path, engine, agent_version, provider,
                    processing_time_seconds, run_id, ticker.upper(), task_type
                ))
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error completing artifact: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def fail_artifact(
        run_id: str,
        ticker: str,
        task_type: str,
        error_message: str,
        processing_time_seconds: float = None
    ) -> bool:
        """Mark an artifact as failed."""
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE report_artifacts SET
                        status = 'failed',
                        error_message = %s,
                        processing_time_seconds = %s,
                        generated_at = now()
                    WHERE run_id = %s AND ticker = %s AND task_type = %s
                """, (error_message, processing_time_seconds, run_id, ticker.upper(), task_type))
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error failing artifact: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def upsert_artifact(
        run_id: str,
        ticker: str,
        task_type: str,
        status: str,
        result_json: Dict[str, Any] = None,
        error_message: str = None,
        action: str = None,
        direction: str = None,
        confidence: float = None,
        summary: str = None,
        html_path: str = None,
        engine: str = None,
        agent_version: str = None,
        provider: str = None,
        processing_time_seconds: float = None,
        batch_item_id: str = None,
        mode: str = None
    ) -> bool:
        """Insert or update an artifact (useful when worker completes a job)."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO report_artifacts (
                        run_id, ticker, task_type, mode, status, result_json, error_message,
                        action, direction, confidence, summary, html_path,
                        engine, agent_version, provider, processing_time_seconds, batch_item_id
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (run_id, ticker, task_type) DO UPDATE SET
                        status = EXCLUDED.status,
                        result_json = COALESCE(EXCLUDED.result_json, report_artifacts.result_json),
                        error_message = EXCLUDED.error_message,
                        action = COALESCE(EXCLUDED.action, report_artifacts.action),
                        direction = COALESCE(EXCLUDED.direction, report_artifacts.direction),
                        confidence = COALESCE(EXCLUDED.confidence, report_artifacts.confidence),
                        summary = COALESCE(EXCLUDED.summary, report_artifacts.summary),
                        html_path = COALESCE(EXCLUDED.html_path, report_artifacts.html_path),
                        engine = COALESCE(EXCLUDED.engine, report_artifacts.engine),
                        agent_version = COALESCE(EXCLUDED.agent_version, report_artifacts.agent_version),
                        provider = COALESCE(EXCLUDED.provider, report_artifacts.provider),
                        processing_time_seconds = COALESCE(EXCLUDED.processing_time_seconds, report_artifacts.processing_time_seconds),
                        generated_at = now()
                """, (
                    run_id, ticker.upper(), task_type, mode, status,
                    json.dumps(result_json) if result_json else None, error_message,
                    action, direction, confidence, summary, html_path,
                    engine, agent_version, provider, processing_time_seconds, batch_item_id
                ))
                conn.commit()
                return True
        except Exception as e:
            print(f"Error upserting artifact: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def get_artifacts_for_run(run_id: str) -> List[Dict[str, Any]]:
        """Get all artifacts for a report run."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT * FROM report_artifacts 
                    WHERE run_id = %s
                    ORDER BY ticker, task_type
                """, (run_id,))
                
                artifacts = []
                for row in cur.fetchall():
                    artifact = dict(row)
                    if artifact.get('result_json'):
                        artifact['result_json'] = json.loads(artifact['result_json']) if isinstance(artifact['result_json'], str) else artifact['result_json']
                    artifacts.append(artifact)
                return artifacts
        except Exception as e:
            print(f"Error getting artifacts: {e}")
            return []
        finally:
            conn.close()
    
    @staticmethod
    def get_latest_artifact(
        ticker: str,
        task_type: str
    ) -> Optional[Dict[str, Any]]:
        """Get the most recent completed artifact for a ticker/task_type."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT ra.*, rr.schedule_name, rr.run_key
                    FROM report_artifacts ra
                    JOIN report_runs rr ON ra.run_id = rr.id
                    WHERE ra.ticker = %s AND ra.task_type = %s AND ra.status = 'completed'
                    ORDER BY ra.generated_at DESC
                    LIMIT 1
                """, (ticker.upper(), task_type))
                
                result = cur.fetchone()
                if result:
                    artifact = dict(result)
                    if artifact.get('result_json'):
                        artifact['result_json'] = json.loads(artifact['result_json']) if isinstance(artifact['result_json'], str) else artifact['result_json']
                    return artifact
                return None
        except Exception as e:
            print(f"Error getting latest artifact: {e}")
            return None
        finally:
            conn.close()
    
    @staticmethod
    def get_artifacts_for_ticker(
        ticker: str,
        limit: int = 30,
        task_type: str = None
    ) -> List[Dict[str, Any]]:
        """Get recent artifacts for a specific ticker."""
        
        conn = get_db_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                if task_type:
                    cur.execute("""
                        SELECT ra.id, ra.run_id, ra.ticker, ra.task_type, ra.mode,
                               ra.status, ra.action, ra.direction, ra.confidence, 
                               ra.summary, ra.engine, ra.processing_time_seconds,
                               ra.generated_at, rr.schedule_name, rr.run_key
                        FROM report_artifacts ra
                        JOIN report_runs rr ON ra.run_id = rr.id
                        WHERE ra.ticker = %s AND ra.task_type = %s
                        ORDER BY ra.generated_at DESC
                        LIMIT %s
                    """, (ticker.upper(), task_type, limit))
                else:
                    cur.execute("""
                        SELECT ra.id, ra.run_id, ra.ticker, ra.task_type, ra.mode,
                               ra.status, ra.action, ra.direction, ra.confidence, 
                               ra.summary, ra.engine, ra.processing_time_seconds,
                               ra.generated_at, rr.schedule_name, rr.run_key
                        FROM report_artifacts ra
                        JOIN report_runs rr ON ra.run_id = rr.id
                        WHERE ra.ticker = %s
                        ORDER BY ra.generated_at DESC
                        LIMIT %s
                    """, (ticker.upper(), limit))
                
                return [dict(row) for row in cur.fetchall()]
        except Exception as e:
            print(f"Error getting artifacts for ticker: {e}")
            return []
        finally:
            conn.close()


DEFAULT_TEMPLATES = {
    'daily_top25': {
        'name': 'Daily Top 25',
        'description': 'Top 25 S&P 500 stocks - daily technical + XGBoost prediction + quick agent analysis',
        'tickers': ['AAPL', 'MSFT', 'NVDA', 'GOOGL', 'AMZN', 'META', 'TSLA', 'BRK-B', 'UNH', 'XOM',
                    'JNJ', 'JPM', 'V', 'PG', 'MA', 'HD', 'CVX', 'MRK', 'ABBV', 'LLY',
                    'PEP', 'KO', 'AVGO', 'COST', 'TMO'],
        'tickers_source': 'manual',
        'task_types': ['technical_analysis', 'model_prediction', 'agent_quick'],
        'lookback_days': 60,
        'forecast_days': 5,
        'epochs': 50,
        'model_type': 'xgboost',
        'backend_routing': {'agent_quick': 'gpuserv', 'model_prediction': 'gpuserv'},
        'schedule_cron': '0 6 * * 1-5',
        'is_enabled': False
    },
    'daily_debate': {
        'name': 'Daily Debate',
        'description': 'Top 10 stocks with full multi-agent debate analysis + ensemble prediction',
        'tickers': ['AAPL', 'MSFT', 'NVDA', 'GOOGL', 'AMZN', 'META', 'TSLA', 'JPM', 'V', 'UNH'],
        'tickers_source': 'manual',
        'task_types': ['technical_analysis', 'model_prediction', 'agent_debate'],
        'lookback_days': 90,
        'forecast_days': 5,
        'epochs': 75,
        'model_type': 'ensemble',
        'backend_routing': {'agent_debate': 'gpuserv', 'model_prediction': 'gpuserv'},
        'schedule_cron': '0 7 * * 1-5',
        'is_enabled': False
    },
    'hourly_hotlist': {
        'name': 'Hourly Hotlist',
        'description': 'Fast technical analysis of volatile stocks every hour',
        'tickers': ['NVDA', 'TSLA', 'AMD', 'COIN', 'MSTR', 'PLTR', 'SMCI', 'ARM', 'AVGO', 'MU'],
        'tickers_source': 'manual',
        'task_types': ['technical_analysis', 'agent_quick'],
        'lookback_days': 30,
        'forecast_days': 1,
        'epochs': 30,
        'model_type': 'xgboost',
        'backend_routing': {'agent_quick': 'gpuserv'},
        'schedule_cron': '0 * * * 1-5',
        'is_enabled': False
    },
    'weekly_sample': {
        'name': 'Weekly Sample',
        'description': 'Weekly deep analysis of a sample portfolio with GRU model',
        'tickers': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'SPY'],
        'tickers_source': 'manual',
        'task_types': ['technical_analysis', 'model_prediction', 'agent_quick', 'agent_debate'],
        'lookback_days': 120,
        'forecast_days': 10,
        'epochs': 100,
        'model_type': 'gru',
        'backend_routing': {'agent_debate': 'gpuserv', 'agent_quick': 'gpuserv', 'model_prediction': 'gpuserv'},
        'schedule_cron': '0 8 * * 0',
        'is_enabled': False
    }
}


class ScheduleTemplateRepository:
    """Repository for managing schedule templates."""
    
    @staticmethod
    def seed_defaults():
        """Seed default templates if they don't exist."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                for template_id, template in DEFAULT_TEMPLATES.items():
                    cur.execute("""
                        INSERT INTO schedule_templates (
                            id, name, description, tickers, tickers_source, task_types,
                            lookback_days, forecast_days, epochs, model_type,
                            backend_routing, schedule_cron, is_enabled
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (id) DO NOTHING
                    """, (
                        template_id, template['name'], template['description'],
                        json.dumps(template['tickers']), template['tickers_source'],
                        json.dumps(template['task_types']),
                        template['lookback_days'], template['forecast_days'],
                        template['epochs'], template['model_type'],
                        json.dumps(template['backend_routing']),
                        template['schedule_cron'], template['is_enabled']
                    ))
                conn.commit()
                return True
        except Exception as e:
            print(f"Error seeding templates: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def get_all() -> List[Dict[str, Any]]:
        """Get all schedule templates."""
        conn = get_db_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT * FROM schedule_templates ORDER BY name")
                return [dict(row) for row in cur.fetchall()]
        except Exception as e:
            print(f"Error getting templates: {e}")
            return []
        finally:
            conn.close()
    
    @staticmethod
    def get_by_id(template_id: str) -> Optional[Dict[str, Any]]:
        """Get a template by ID."""
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT * FROM schedule_templates WHERE id = %s", (template_id,))
                row = cur.fetchone()
                return dict(row) if row else None
        except Exception as e:
            print(f"Error getting template: {e}")
            return None
        finally:
            conn.close()
    
    @staticmethod
    def update(template_id: str, updates: Dict[str, Any]) -> bool:
        """Update a template."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                set_clauses = []
                values = []
                
                for key, value in updates.items():
                    if key in ['tickers', 'task_types', 'backend_routing']:
                        set_clauses.append(f"{key} = %s")
                        values.append(json.dumps(value))
                    elif key in ['name', 'description', 'tickers_source', 'schedule_cron', 
                                 'model_type', 'is_enabled', 'lookback_days', 'forecast_days', 'epochs']:
                        set_clauses.append(f"{key} = %s")
                        values.append(value)
                
                if not set_clauses:
                    return False
                
                set_clauses.append("updated_at = now()")
                values.append(template_id)
                
                cur.execute(f"""
                    UPDATE schedule_templates 
                    SET {', '.join(set_clauses)}
                    WHERE id = %s
                """, values)
                
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error updating template: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def toggle_enabled(template_id: str, enabled: bool) -> bool:
        """Enable or disable a template."""
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE schedule_templates 
                    SET is_enabled = %s, updated_at = now()
                    WHERE id = %s
                """, (enabled, template_id))
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error toggling template: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def create(
        template_id: str,
        name: str,
        description: str = "",
        tickers: list = None,
        tickers_source: str = "manual",
        task_types: list = None,
        lookback_days: int = 60,
        forecast_days: int = 5,
        epochs: int = 50,
        model_type: str = "lstm",
        backend_routing: dict = None,
        schedule_cron: str = None,
        is_enabled: bool = True,
        retention_days: int = 90
    ) -> bool:
        """Create a new schedule template."""
        import json
        
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO schedule_templates (
                        id, name, description, tickers, tickers_source, task_types,
                        lookback_days, forecast_days, epochs, model_type,
                        backend_routing, schedule_cron, is_enabled, retention_days
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """, (
                    template_id, name, description,
                    json.dumps(tickers or []), tickers_source,
                    json.dumps(task_types or ['lstm_prediction', 'technical_analysis']),
                    lookback_days, forecast_days, epochs, model_type,
                    json.dumps(backend_routing or {'primary': 'auto'}),
                    schedule_cron, is_enabled, retention_days
                ))
                conn.commit()
                return True
        except Exception as e:
            print(f"Error creating template: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    @staticmethod
    def delete(template_id: str) -> bool:
        """Delete a schedule template."""
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM schedule_templates WHERE id = %s", (template_id,))
                conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            print(f"Error deleting template: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()


init_api_tables()
init_scheduler_tables()
ScheduleTemplateRepository.seed_defaults()
