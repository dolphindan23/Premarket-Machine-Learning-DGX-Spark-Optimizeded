import os
import logging
from datetime import datetime
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
    HAS_PSYCOPG2 = True
except ImportError:
    HAS_PSYCOPG2 = False


def get_db_connection():
    """Get database connection"""
    if not HAS_PSYCOPG2:
        return None
    
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        return None
    
    try:
        return psycopg2.connect(database_url)
    except Exception as e:
        logger.error(f"Database connection failed: {e}")
        return None


class TaskType(Enum):
    """Types of tasks that consume tokens"""
    QUICK_PREDICTION = "quick_prediction"
    ML_PREDICTION = "ml_prediction"
    LSTM_TRAINING = "lstm_training"
    GRU_TRAINING = "gru_training"
    XGBOOST_TRAINING = "xgboost_training"
    PATTERN_DETECTION = "pattern_detection"
    AI_AGENT_ANALYSIS = "ai_agent_analysis"
    BATCH_JOB = "batch_job"


TOKEN_COSTS = {
    TaskType.QUICK_PREDICTION: 2,
    TaskType.ML_PREDICTION: 10,
    TaskType.LSTM_TRAINING: 25,
    TaskType.GRU_TRAINING: 25,
    TaskType.XGBOOST_TRAINING: 15,
    TaskType.PATTERN_DETECTION: 15,
    TaskType.AI_AGENT_ANALYSIS: 20,
    TaskType.BATCH_JOB: 8,
}


@dataclass
class TokenPackage:
    """Token package for purchase"""
    id: int
    name: str
    tokens: int
    price_cents: int
    description: str
    stripe_price_id: Optional[str] = None
    
    @property
    def price_display(self) -> str:
        return f"${self.price_cents / 100:.2f}"
    
    @property
    def per_token_cost(self) -> str:
        cost = self.price_cents / self.tokens
        return f"{cost:.1f}¢"


class TokenManager:
    """Manages user token balances and transactions"""
    
    @staticmethod
    def get_token_cost(task_type: TaskType) -> int:
        """Get token cost for a task type"""
        return TOKEN_COSTS.get(task_type, 10)
    
    @staticmethod
    def get_balance(user_id: int) -> int:
        """Get user's current token balance"""
        if not HAS_PSYCOPG2:
            return 0
        
        conn = get_db_connection()
        if not conn:
            return 0
        
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT balance FROM user_wallets WHERE user_id = %s",
                    (user_id,)
                )
                result = cur.fetchone()
                return result[0] if result else 0
        except Exception as e:
            logger.error(f"Get balance failed: {e}")
            return 0
        finally:
            conn.close()
    
    @staticmethod
    def get_wallet_info(user_id: int) -> Optional[Dict[str, Any]]:
        """Get full wallet info for user"""
        if not HAS_PSYCOPG2:
            return None
        
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT balance, total_purchased, total_used, last_updated
                    FROM user_wallets WHERE user_id = %s
                    """,
                    (user_id,)
                )
                result = cur.fetchone()
                return dict(result) if result else None
        except Exception as e:
            logger.error(f"Get wallet info failed: {e}")
            return None
        finally:
            conn.close()
    
    @staticmethod
    def has_sufficient_balance(user_id: int, task_type: TaskType) -> bool:
        """Check if user has enough tokens for a task"""
        cost = TokenManager.get_token_cost(task_type)
        balance = TokenManager.get_balance(user_id)
        return balance >= cost
    
    @staticmethod
    def deduct_tokens(
        user_id: int,
        task_type: TaskType,
        job_id: Optional[str] = None,
        stock_symbol: Optional[str] = None,
        model_type: Optional[str] = None,
        server_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Deduct tokens for a task"""
        if not HAS_PSYCOPG2:
            return {"success": False, "error": "Database not available"}
        
        cost = TokenManager.get_token_cost(task_type)
        
        conn = get_db_connection()
        if not conn:
            return {"success": False, "error": "Database connection failed"}
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    "SELECT balance FROM user_wallets WHERE user_id = %s FOR UPDATE",
                    (user_id,)
                )
                wallet = cur.fetchone()
                
                if not wallet:
                    return {"success": False, "error": "Wallet not found"}
                
                current_balance = wallet["balance"]
                
                if current_balance < cost:
                    return {
                        "success": False,
                        "error": f"Insufficient tokens. Need {cost}, have {current_balance}",
                        "balance": current_balance,
                        "cost": cost
                    }
                
                new_balance = current_balance - cost
                
                cur.execute(
                    """
                    UPDATE user_wallets 
                    SET balance = %s, total_used = total_used + %s, last_updated = NOW()
                    WHERE user_id = %s
                    """,
                    (new_balance, cost, user_id)
                )
                
                cur.execute(
                    """
                    INSERT INTO token_ledger 
                    (user_id, delta, balance_after, reason, description, related_job_id)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (user_id, -cost, new_balance, task_type.value, 
                     f"Used {cost} tokens for {task_type.value}", job_id)
                )
                ledger_id = cur.fetchone()["id"]
                
                cur.execute(
                    """
                    INSERT INTO job_usage 
                    (user_id, job_type, tokens_charged, server_id, stock_symbol, model_type)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (user_id, task_type.value, cost, server_id, stock_symbol, model_type)
                )
                
                conn.commit()
                
                return {
                    "success": True,
                    "tokens_used": cost,
                    "new_balance": new_balance,
                    "ledger_id": ledger_id
                }
        
        except Exception as e:
            conn.rollback()
            logger.error(f"Token deduction failed: {e}")
            return {"success": False, "error": "Token deduction failed"}
        finally:
            conn.close()
    
    @staticmethod
    def add_tokens(
        user_id: int,
        amount: int,
        reason: str = "purchase",
        stripe_payment_id: Optional[str] = None,
        description: Optional[str] = None
    ) -> Dict[str, Any]:
        """Add tokens to user's wallet"""
        if not HAS_PSYCOPG2:
            return {"success": False, "error": "Database not available"}
        
        conn = get_db_connection()
        if not conn:
            return {"success": False, "error": "Database connection failed"}
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    "SELECT balance FROM user_wallets WHERE user_id = %s FOR UPDATE",
                    (user_id,)
                )
                wallet = cur.fetchone()
                
                if not wallet:
                    cur.execute(
                        """
                        INSERT INTO user_wallets (user_id, balance, total_purchased, total_used)
                        VALUES (%s, %s, %s, 0)
                        """,
                        (user_id, amount, amount)
                    )
                    new_balance = amount
                else:
                    new_balance = wallet["balance"] + amount
                    cur.execute(
                        """
                        UPDATE user_wallets 
                        SET balance = %s, total_purchased = total_purchased + %s, last_updated = NOW()
                        WHERE user_id = %s
                        """,
                        (new_balance, amount, user_id)
                    )
                
                cur.execute(
                    """
                    INSERT INTO token_ledger 
                    (user_id, delta, balance_after, reason, description, stripe_payment_id)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (user_id, amount, new_balance, reason, 
                     description or f"Added {amount} tokens", stripe_payment_id)
                )
                ledger_id = cur.fetchone()["id"]
                
                conn.commit()
                
                return {
                    "success": True,
                    "tokens_added": amount,
                    "new_balance": new_balance,
                    "ledger_id": ledger_id
                }
        
        except Exception as e:
            conn.rollback()
            logger.error(f"Token addition failed: {e}")
            return {"success": False, "error": "Token addition failed"}
        finally:
            conn.close()
    
    @staticmethod
    def get_packages() -> List[TokenPackage]:
        """Get available token packages"""
        if not HAS_PSYCOPG2:
            return []
        
        conn = get_db_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT id, name, tokens, price_cents, description, stripe_price_id
                    FROM token_packages 
                    WHERE is_active = TRUE 
                    ORDER BY display_order
                    """
                )
                results = cur.fetchall()
                return [TokenPackage(**dict(r)) for r in results]
        except Exception as e:
            logger.error(f"Get packages failed: {e}")
            return []
        finally:
            conn.close()
    
    @staticmethod
    def get_transaction_history(user_id: int, limit: int = 20) -> List[Dict[str, Any]]:
        """Get user's transaction history"""
        if not HAS_PSYCOPG2:
            return []
        
        conn = get_db_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT id, delta, balance_after, reason, description, created_at
                    FROM token_ledger 
                    WHERE user_id = %s 
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (user_id, limit)
                )
                return [dict(r) for r in cur.fetchall()]
        except Exception as e:
            logger.error(f"Get transaction history failed: {e}")
            return []
        finally:
            conn.close()
    
    @staticmethod
    def get_usage_history(user_id: int, limit: int = 20) -> List[Dict[str, Any]]:
        """Get user's job usage history"""
        if not HAS_PSYCOPG2:
            return []
        
        conn = get_db_connection()
        if not conn:
            return []
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT id, job_type, tokens_charged, stock_symbol, model_type, 
                           server_id, status, created_at
                    FROM job_usage 
                    WHERE user_id = %s 
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (user_id, limit)
                )
                return [dict(r) for r in cur.fetchall()]
        except Exception as e:
            logger.error(f"Get usage history failed: {e}")
            return []
        finally:
            conn.close()


def check_tokens_and_deduct(
    user_id: int,
    task_type: TaskType,
    stock_symbol: Optional[str] = None,
    model_type: Optional[str] = None,
    server_id: Optional[str] = None
) -> Dict[str, Any]:
    """Convenience function to check and deduct tokens"""
    return TokenManager.deduct_tokens(
        user_id=user_id,
        task_type=task_type,
        stock_symbol=stock_symbol,
        model_type=model_type,
        server_id=server_id
    )
