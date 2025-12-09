"""
Token Credit System for PreMarketML

Manages compute credits (tokens) for pay-per-use billing.
Users purchase tokens which are consumed by ML operations.
Admin users have unlimited tokens and are exempt from token checks.
"""

import os
import sqlite3
import streamlit as st
from datetime import datetime
from typing import Optional, Dict, List, Tuple, Any
from enum import Enum


def is_admin_user(user_id: str = None) -> bool:
    """
    Check if the specified user_id belongs to an admin.
    Admins are exempt from token restrictions.
    
    This function checks admin status by:
    1. Looking up username in user_wallets table by user_id
    2. Checking if username is in ADMIN_USERNAMES list
    3. Checking user_sessions table for stored access_level
    4. Checking if user is the repository owner (REPL_OWNER)
    
    Does NOT rely on Streamlit session state so it works in background workers.
    Admins must log in via UI at least once to create their wallet entry.
    
    Returns:
        True if user is admin, False otherwise
    """
    if not user_id:
        return False
    
    try:
        from utils.access_control import ADMIN_USERNAMES
        
        conn = sqlite3.connect(get_token_db_path())
        cursor = conn.cursor()
        cursor.execute('SELECT username FROM user_wallets WHERE user_id = ?', (user_id,))
        result = cursor.fetchone()
        conn.close()
        
        if result:
            username = result[0] if isinstance(result, tuple) else result['username']
            if username:
                if username.lower() in [u.lower() for u in ADMIN_USERNAMES]:
                    return True
                owner = os.getenv('REPL_OWNER', '')
                if owner and username.lower() == owner.lower():
                    return True
        
        from utils.access_control import get_usage_db_path
        conn = sqlite3.connect(get_usage_db_path())
        cursor = conn.cursor()
        cursor.execute('''
            SELECT access_level, username FROM user_sessions 
            WHERE user_id = ? 
            ORDER BY last_activity DESC 
            LIMIT 1
        ''', (user_id,))
        session = cursor.fetchone()
        conn.close()
        
        if session:
            access_level = session[0] if isinstance(session, tuple) else session['access_level']
            session_username = session[1] if isinstance(session, tuple) else session.get('username', '')
            if access_level == 'admin':
                return True
            if session_username:
                if session_username.lower() in [u.lower() for u in ADMIN_USERNAMES]:
                    return True
                owner = os.getenv('REPL_OWNER', '')
                if owner and session_username.lower() == owner.lower():
                    return True
        
        return False
    except Exception:
        return False


class OperationType(Enum):
    """Types of operations that consume tokens"""
    QUICK_PREDICTION = "quick_prediction"
    PATTERN_DETECTION = "pattern_detection"
    LSTM_TRAINING = "lstm_training"
    GRU_TRAINING = "gru_training"
    BILSTM_TRAINING = "bilstm_training"
    XGBOOST_TRAINING = "xgboost_training"
    RANDOM_FOREST_TRAINING = "random_forest_training"
    ENSEMBLE_TRAINING = "ensemble_training"
    BATCH_ANALYSIS = "batch_analysis"
    AI_AGENT_CALL = "ai_agent_call"
    FULL_REPORT = "full_report"


TOKEN_COSTS = {
    OperationType.QUICK_PREDICTION: 3,
    OperationType.PATTERN_DETECTION: 15,
    OperationType.LSTM_TRAINING: 40,
    OperationType.GRU_TRAINING: 40,
    OperationType.BILSTM_TRAINING: 45,
    OperationType.XGBOOST_TRAINING: 20,
    OperationType.RANDOM_FOREST_TRAINING: 15,
    OperationType.ENSEMBLE_TRAINING: 60,
    OperationType.BATCH_ANALYSIS: 50,
    OperationType.AI_AGENT_CALL: 5,
    OperationType.FULL_REPORT: 25,
}

TOKEN_PACKAGES = {
    'starter': {'tokens': 100, 'price_cents': 500, 'name': '100 Tokens', 'bonus': 0},
    'standard': {'tokens': 500, 'price_cents': 2000, 'name': '500 Tokens', 'bonus': 50},
    'premium': {'tokens': 1000, 'price_cents': 3500, 'name': '1000 Tokens', 'bonus': 150},
}

FREE_STARTER_TOKENS = 10

TOKENS_PER_DOLLAR = 20


def get_token_db_path() -> str:
    """Get path to token database"""
    return 'token_credits.db'


def init_token_db():
    """Initialize the token credit database"""
    conn = sqlite3.connect(get_token_db_path())
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_wallets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT UNIQUE NOT NULL,
            username TEXT NOT NULL,
            balance INTEGER DEFAULT 0,
            total_purchased INTEGER DEFAULT 0,
            total_spent INTEGER DEFAULT 0,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS token_transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            transaction_type TEXT NOT NULL,
            amount INTEGER NOT NULL,
            balance_after INTEGER NOT NULL,
            operation_type TEXT,
            description TEXT,
            stripe_session_id TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES user_wallets(user_id)
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS pending_operations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            operation_type TEXT NOT NULL,
            tokens_reserved INTEGER NOT NULL,
            status TEXT DEFAULT 'pending',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            completed_at DATETIME,
            FOREIGN KEY (user_id) REFERENCES user_wallets(user_id)
        )
    ''')
    
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_wallet_user_id 
        ON user_wallets(user_id)
    ''')
    
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_transactions_user 
        ON token_transactions(user_id, created_at)
    ''')
    
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_pending_user_status 
        ON pending_operations(user_id, status)
    ''')
    
    conn.commit()
    conn.close()


init_token_db()


class TokenManager:
    """Manages token credits for users"""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        self.db_path = get_token_db_path()
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def get_or_create_wallet(self, user_id: str, username: str) -> Dict[str, Any]:
        """Get user wallet or create if doesn't exist"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute(
            'SELECT * FROM user_wallets WHERE user_id = ?',
            (user_id,)
        )
        wallet = cursor.fetchone()
        
        if wallet:
            conn.close()
            return dict(wallet)
        
        cursor.execute('''
            INSERT INTO user_wallets (user_id, username, balance, total_purchased, total_spent)
            VALUES (?, ?, ?, 0, 0)
        ''', (user_id, username, FREE_STARTER_TOKENS))
        
        cursor.execute('''
            INSERT INTO token_transactions 
            (user_id, transaction_type, amount, balance_after, description)
            VALUES (?, 'credit', ?, ?, 'Welcome bonus - free starter tokens')
        ''', (user_id, FREE_STARTER_TOKENS, FREE_STARTER_TOKENS))
        
        conn.commit()
        
        cursor.execute(
            'SELECT * FROM user_wallets WHERE user_id = ?',
            (user_id,)
        )
        wallet = cursor.fetchone()
        conn.close()
        
        return dict(wallet) if wallet else None
    
    def get_balance(self, user_id: str) -> int:
        """Get user's current token balance"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute(
            'SELECT balance FROM user_wallets WHERE user_id = ?',
            (user_id,)
        )
        result = cursor.fetchone()
        conn.close()
        
        return result['balance'] if result else 0
    
    def has_sufficient_tokens(self, user_id: str, operation: OperationType) -> Tuple[bool, int, int]:
        """
        Check if user has enough tokens for an operation.
        Admin users always have sufficient tokens (unlimited).
        
        Returns:
            Tuple of (has_enough, required, current_balance)
        """
        if is_admin_user(user_id):
            return True, 0, 999999
        
        required = TOKEN_COSTS.get(operation, 0)
        balance = self.get_balance(user_id)
        return balance >= required, required, balance
    
    def deduct_tokens(self, user_id: str, operation: OperationType, 
                      description: str = None) -> Tuple[bool, str, int]:
        """
        Deduct tokens for an operation.
        Admin users are exempt from token deductions.
        
        Returns:
            Tuple of (success, message, new_balance)
        """
        if is_admin_user(user_id):
            return True, "Admin user - no tokens deducted", 999999
        
        required = TOKEN_COSTS.get(operation, 0)
        
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            cursor.execute(
                'SELECT balance FROM user_wallets WHERE user_id = ?',
                (user_id,)
            )
            result = cursor.fetchone()
            
            if not result:
                conn.close()
                return False, "No wallet found. Please sign in.", 0
            
            current_balance = result['balance']
            
            if current_balance < required:
                conn.close()
                return False, f"Insufficient tokens. Need {required}, have {current_balance}.", current_balance
            
            new_balance = current_balance - required
            
            cursor.execute('''
                UPDATE user_wallets 
                SET balance = ?, total_spent = total_spent + ?, updated_at = ?
                WHERE user_id = ?
            ''', (new_balance, required, datetime.now(), user_id))
            
            desc = description or f"Used for {operation.value}"
            cursor.execute('''
                INSERT INTO token_transactions 
                (user_id, transaction_type, amount, balance_after, operation_type, description)
                VALUES (?, 'debit', ?, ?, ?, ?)
            ''', (user_id, required, new_balance, operation.value, desc))
            
            conn.commit()
            conn.close()
            
            return True, f"Deducted {required} tokens. Remaining: {new_balance}", new_balance
            
        except Exception as e:
            conn.rollback()
            conn.close()
            return False, f"Error processing tokens: {str(e)}", 0
    
    def add_tokens(self, user_id: str, username: str, amount: int, 
                   description: str = None, stripe_session_id: str = None) -> Tuple[bool, str, int]:
        """
        Add tokens to user's wallet (after purchase)
        
        Returns:
            Tuple of (success, message, new_balance)
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            self.get_or_create_wallet(user_id, username)
            
            cursor.execute(
                'SELECT balance FROM user_wallets WHERE user_id = ?',
                (user_id,)
            )
            result = cursor.fetchone()
            current_balance = result['balance'] if result else 0
            new_balance = current_balance + amount
            
            cursor.execute('''
                UPDATE user_wallets 
                SET balance = ?, total_purchased = total_purchased + ?, updated_at = ?
                WHERE user_id = ?
            ''', (new_balance, amount, datetime.now(), user_id))
            
            desc = description or f"Purchased {amount} tokens"
            cursor.execute('''
                INSERT INTO token_transactions 
                (user_id, transaction_type, amount, balance_after, description, stripe_session_id)
                VALUES (?, 'credit', ?, ?, ?, ?)
            ''', (user_id, amount, new_balance, desc, stripe_session_id))
            
            conn.commit()
            conn.close()
            
            return True, f"Added {amount} tokens. New balance: {new_balance}", new_balance
            
        except Exception as e:
            conn.rollback()
            conn.close()
            return False, f"Error adding tokens: {str(e)}", 0
    
    def refund_tokens(self, user_id: str, amount: int, 
                      description: str = "Operation refund") -> Tuple[bool, str, int]:
        """
        Refund tokens (e.g., if operation failed)
        
        Returns:
            Tuple of (success, message, new_balance)
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            cursor.execute(
                'SELECT balance, total_spent FROM user_wallets WHERE user_id = ?',
                (user_id,)
            )
            result = cursor.fetchone()
            
            if not result:
                conn.close()
                return False, "No wallet found", 0
            
            current_balance = result['balance']
            new_balance = current_balance + amount
            
            cursor.execute('''
                UPDATE user_wallets 
                SET balance = ?, total_spent = total_spent - ?, updated_at = ?
                WHERE user_id = ?
            ''', (new_balance, amount, datetime.now(), user_id))
            
            cursor.execute('''
                INSERT INTO token_transactions 
                (user_id, transaction_type, amount, balance_after, description)
                VALUES (?, 'refund', ?, ?, ?)
            ''', (user_id, amount, new_balance, description))
            
            conn.commit()
            conn.close()
            
            return True, f"Refunded {amount} tokens. New balance: {new_balance}", new_balance
            
        except Exception as e:
            conn.rollback()
            conn.close()
            return False, f"Error refunding tokens: {str(e)}", 0
    
    def get_transaction_history(self, user_id: str, limit: int = 50) -> List[Dict]:
        """Get user's transaction history"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM token_transactions 
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT ?
        ''', (user_id, limit))
        
        transactions = [dict(row) for row in cursor.fetchall()]
        conn.close()
        
        return transactions
    
    def get_wallet_stats(self, user_id: str) -> Dict[str, Any]:
        """Get wallet statistics for a user"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute(
            'SELECT * FROM user_wallets WHERE user_id = ?',
            (user_id,)
        )
        wallet = cursor.fetchone()
        
        if not wallet:
            conn.close()
            return {
                'balance': 0,
                'total_purchased': 0,
                'total_spent': 0,
                'transaction_count': 0
            }
        
        cursor.execute(
            'SELECT COUNT(*) as count FROM token_transactions WHERE user_id = ?',
            (user_id,)
        )
        tx_count = cursor.fetchone()['count']
        
        conn.close()
        
        return {
            'balance': wallet['balance'],
            'total_purchased': wallet['total_purchased'],
            'total_spent': wallet['total_spent'],
            'transaction_count': tx_count,
            'created_at': wallet['created_at'],
            'updated_at': wallet['updated_at']
        }


def get_token_manager() -> TokenManager:
    """Get the singleton TokenManager instance"""
    return TokenManager()


def check_and_deduct_tokens(user_id: str, operation: OperationType, 
                            description: str = None) -> Tuple[bool, str]:
    """
    Convenience function to check and deduct tokens in one call
    
    Returns:
        Tuple of (success, message)
    """
    manager = get_token_manager()
    success, message, _ = manager.deduct_tokens(user_id, operation, description)
    return success, message


def get_operation_cost(operation: OperationType) -> int:
    """Get the token cost for an operation"""
    return TOKEN_COSTS.get(operation, 0)


def get_user_balance(user_id: str) -> int:
    """Get user's current token balance"""
    manager = get_token_manager()
    return manager.get_balance(user_id)


def format_token_balance(balance: int) -> str:
    """Format token balance for display"""
    if balance <= 0:
        return "0 tokens"
    elif balance == 1:
        return "1 token"
    else:
        return f"{balance:,} tokens"


def get_low_balance_warning(balance: int) -> Optional[str]:
    """Get warning message if balance is low"""
    if balance <= 0:
        return "You're out of tokens! Purchase more to continue using ML features."
    elif balance < 10:
        return f"Low balance: Only {balance} tokens remaining. Consider buying more."
    elif balance < 25:
        return f"Your token balance ({balance}) is running low."
    return None
