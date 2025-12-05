"""
GPU Credits Database Module

Manages user GPU credits for remote YOLO inference.
Uses SQLite for local storage - perfect for DGX Spark deployment.
"""

import os
import json
import sqlite3
from datetime import datetime
from contextlib import contextmanager
from typing import Optional, Dict, List, Any


class GPUCreditsDB:
    """Manages GPU credits with SQLite persistence"""
    
    def __init__(self):
        self.db_path = "gpu_credits.db"
        self._initialized = False
        self._use_db = True
        
        try:
            self._init_db()
        except Exception as e:
            print(f"⚠️ GPU Credits database initialization failed: {e}")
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
        """Initialize the credits tables"""
        if self._initialized:
            return
            
        create_tables_sql = """
        -- User credits balance
        CREATE TABLE IF NOT EXISTS user_credits (
            user_id TEXT PRIMARY KEY,
            credits INTEGER DEFAULT 0,
            total_purchased INTEGER DEFAULT 0,
            total_used INTEGER DEFAULT 0,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        
        -- Credit transactions (purchases and usage)
        CREATE TABLE IF NOT EXISTS credit_transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            transaction_type TEXT NOT NULL,  -- 'purchase', 'usage', 'bonus', 'refund'
            amount INTEGER NOT NULL,          -- positive for additions, negative for deductions
            balance_after INTEGER NOT NULL,
            description TEXT,
            stripe_payment_id TEXT,           -- For purchase transactions
            detection_id TEXT,                -- For usage transactions
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        
        -- Detection usage history
        CREATE TABLE IF NOT EXISTS detection_usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            symbol TEXT,
            timeframe TEXT,
            patterns_found INTEGER DEFAULT 0,
            inference_time_ms INTEGER,
            credits_used INTEGER DEFAULT 1,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        
        -- Credit packages available for purchase
        CREATE TABLE IF NOT EXISTS credit_packages (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            credits INTEGER NOT NULL,
            price_cents INTEGER NOT NULL,
            stripe_price_id TEXT,
            active INTEGER DEFAULT 1,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        
        -- Indexes for performance
        CREATE INDEX IF NOT EXISTS idx_credit_transactions_user 
            ON credit_transactions(user_id);
        CREATE INDEX IF NOT EXISTS idx_credit_transactions_created 
            ON credit_transactions(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_detection_usage_user 
            ON detection_usage(user_id);
        CREATE INDEX IF NOT EXISTS idx_detection_usage_created 
            ON detection_usage(created_at DESC);
        """
        
        with self._get_connection() as conn:
            conn.executescript(create_tables_sql)
            conn.commit()
            
            # Insert default credit packages if not exist
            self._seed_default_packages(conn)
        
        self._initialized = True
    
    def _seed_default_packages(self, conn):
        """Seed default credit packages"""
        default_packages = [
            ('starter', 'Starter Pack', 50, 499, None),      # $4.99 for 50 credits
            ('standard', 'Standard Pack', 200, 1499, None),   # $14.99 for 200 credits
            ('pro', 'Pro Pack', 500, 2999, None),             # $29.99 for 500 credits
            ('unlimited', 'Unlimited Monthly', 9999, 4999, None),  # $49.99/month unlimited
        ]
        
        insert_sql = """
        INSERT OR IGNORE INTO credit_packages (id, name, credits, price_cents, stripe_price_id)
        VALUES (?, ?, ?, ?, ?)
        """
        
        for package in default_packages:
            conn.execute(insert_sql, package)
        conn.commit()
    
    def get_user_credits(self, user_id: str) -> int:
        """Get current credit balance for a user"""
        if not self._use_db:
            return 0
        
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    "SELECT credits FROM user_credits WHERE user_id = ?",
                    (user_id,)
                )
                row = cursor.fetchone()
                return row['credits'] if row else 0
        except Exception as e:
            print(f"⚠️ Failed to get user credits: {e}")
            return 0
    
    def get_user_stats(self, user_id: str) -> Dict[str, Any]:
        """Get credit statistics for a user"""
        if not self._use_db:
            return {'credits': 0, 'total_purchased': 0, 'total_used': 0}
        
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    "SELECT credits, total_purchased, total_used FROM user_credits WHERE user_id = ?",
                    (user_id,)
                )
                row = cursor.fetchone()
                if row:
                    return {
                        'credits': row['credits'],
                        'total_purchased': row['total_purchased'],
                        'total_used': row['total_used']
                    }
                return {'credits': 0, 'total_purchased': 0, 'total_used': 0}
        except Exception as e:
            print(f"⚠️ Failed to get user stats: {e}")
            return {'credits': 0, 'total_purchased': 0, 'total_used': 0}
    
    def add_credits(self, 
                    user_id: str, 
                    amount: int, 
                    transaction_type: str = 'purchase',
                    description: str = None,
                    stripe_payment_id: str = None) -> bool:
        """Add credits to a user's balance"""
        if not self._use_db or amount <= 0:
            return False
        
        try:
            with self._get_connection() as conn:
                # Get or create user
                cursor = conn.execute(
                    "SELECT credits FROM user_credits WHERE user_id = ?",
                    (user_id,)
                )
                row = cursor.fetchone()
                
                if row:
                    new_balance = row['credits'] + amount
                    conn.execute("""
                        UPDATE user_credits 
                        SET credits = ?, 
                            total_purchased = total_purchased + ?,
                            updated_at = ?
                        WHERE user_id = ?
                    """, (new_balance, amount, datetime.now().isoformat(), user_id))
                else:
                    new_balance = amount
                    conn.execute("""
                        INSERT INTO user_credits (user_id, credits, total_purchased, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                    """, (user_id, amount, amount, datetime.now().isoformat(), datetime.now().isoformat()))
                
                # Record transaction
                conn.execute("""
                    INSERT INTO credit_transactions 
                        (user_id, transaction_type, amount, balance_after, description, stripe_payment_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (user_id, transaction_type, amount, new_balance, description, stripe_payment_id, datetime.now().isoformat()))
                
                conn.commit()
                return True
                
        except Exception as e:
            print(f"⚠️ Failed to add credits: {e}")
            return False
    
    def deduct_credits(self, 
                       user_id: str, 
                       amount: int = 1,
                       symbol: str = None,
                       timeframe: str = None,
                       patterns_found: int = 0,
                       inference_time_ms: int = 0) -> bool:
        """
        Deduct credits for a detection
        
        Returns:
            True if credits were successfully deducted, False if insufficient credits
        """
        if not self._use_db or amount <= 0:
            return False
        
        try:
            with self._get_connection() as conn:
                # Check current balance
                cursor = conn.execute(
                    "SELECT credits FROM user_credits WHERE user_id = ?",
                    (user_id,)
                )
                row = cursor.fetchone()
                
                if not row or row['credits'] < amount:
                    return False  # Insufficient credits
                
                new_balance = row['credits'] - amount
                
                # Update balance
                conn.execute("""
                    UPDATE user_credits 
                    SET credits = ?, 
                        total_used = total_used + ?,
                        updated_at = ?
                    WHERE user_id = ?
                """, (new_balance, amount, datetime.now().isoformat(), user_id))
                
                # Record transaction
                conn.execute("""
                    INSERT INTO credit_transactions 
                        (user_id, transaction_type, amount, balance_after, description, created_at)
                    VALUES (?, 'usage', ?, ?, ?, ?)
                """, (user_id, -amount, new_balance, f"Pattern detection: {symbol or 'unknown'}", datetime.now().isoformat()))
                
                # Record usage details
                conn.execute("""
                    INSERT INTO detection_usage 
                        (user_id, symbol, timeframe, patterns_found, inference_time_ms, credits_used, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (user_id, symbol, timeframe, patterns_found, inference_time_ms, amount, datetime.now().isoformat()))
                
                conn.commit()
                return True
                
        except Exception as e:
            print(f"⚠️ Failed to deduct credits: {e}")
            return False
    
    def has_credits(self, user_id: str, amount: int = 1) -> bool:
        """Check if user has sufficient credits"""
        return self.get_user_credits(user_id) >= amount
    
    def get_credit_packages(self, active_only: bool = True) -> List[Dict[str, Any]]:
        """Get available credit packages"""
        if not self._use_db:
            return []
        
        try:
            with self._get_connection() as conn:
                if active_only:
                    cursor = conn.execute(
                        "SELECT * FROM credit_packages WHERE active = 1 ORDER BY price_cents"
                    )
                else:
                    cursor = conn.execute(
                        "SELECT * FROM credit_packages ORDER BY price_cents"
                    )
                
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            print(f"⚠️ Failed to get credit packages: {e}")
            return []
    
    def update_package_stripe_id(self, package_id: str, stripe_price_id: str) -> bool:
        """Update Stripe price ID for a package"""
        if not self._use_db:
            return False
        
        try:
            with self._get_connection() as conn:
                conn.execute(
                    "UPDATE credit_packages SET stripe_price_id = ? WHERE id = ?",
                    (stripe_price_id, package_id)
                )
                conn.commit()
                return True
        except Exception as e:
            print(f"⚠️ Failed to update package Stripe ID: {e}")
            return False
    
    def get_transaction_history(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Get transaction history for a user"""
        if not self._use_db:
            return []
        
        try:
            with self._get_connection() as conn:
                cursor = conn.execute("""
                    SELECT * FROM credit_transactions 
                    WHERE user_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                """, (user_id, limit))
                
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            print(f"⚠️ Failed to get transaction history: {e}")
            return []
    
    def get_usage_history(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Get detection usage history for a user"""
        if not self._use_db:
            return []
        
        try:
            with self._get_connection() as conn:
                cursor = conn.execute("""
                    SELECT * FROM detection_usage 
                    WHERE user_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                """, (user_id, limit))
                
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            print(f"⚠️ Failed to get usage history: {e}")
            return []


# Singleton instance
_credits_db = None

def get_credits_db() -> GPUCreditsDB:
    """Get the singleton GPUCreditsDB instance"""
    global _credits_db
    if _credits_db is None:
        _credits_db = GPUCreditsDB()
    return _credits_db
