"""
User database for PreMarketML
Handles user subscription status and Stripe integration.
"""

import os
import logging
from typing import Optional, Dict, Any
from datetime import datetime

import psycopg2
from psycopg2.extras import RealDictCursor

logger = logging.getLogger(__name__)

DATABASE_URL = os.environ.get('DATABASE_URL')


def get_db_connection():
    """Get a database connection."""
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL not configured")
    return psycopg2.connect(DATABASE_URL)


def init_user_tables() -> None:
    """Initialize user tables if they don't exist."""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                replit_user_id VARCHAR(255) UNIQUE NOT NULL,
                username VARCHAR(255),
                email VARCHAR(255),
                profile_image TEXT,
                stripe_customer_id VARCHAR(255),
                subscription_status VARCHAR(50) DEFAULT 'free',
                subscription_id VARCHAR(255),
                subscription_end_date TIMESTAMP,
                is_admin BOOLEAN DEFAULT FALSE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_users_replit_id ON users(replit_user_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_users_stripe_customer ON users(stripe_customer_id)
        """)
        
        conn.commit()
        cur.close()
        conn.close()
        logger.info("User tables initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize user tables: {e}")


def get_or_create_user(replit_user_id: str, username: str = None, 
                       email: str = None, profile_image: str = None) -> Dict[str, Any]:
    """Get existing user or create new one."""
    try:
        conn = get_db_connection()
        cur = conn.cursor(cursor_factory=RealDictCursor)
        
        cur.execute(
            "SELECT * FROM users WHERE replit_user_id = %s",
            (replit_user_id,)
        )
        user = cur.fetchone()
        
        if user:
            if username or email or profile_image:
                cur.execute("""
                    UPDATE users 
                    SET username = COALESCE(%s, username),
                        email = COALESCE(%s, email),
                        profile_image = COALESCE(%s, profile_image),
                        updated_at = CURRENT_TIMESTAMP
                    WHERE replit_user_id = %s
                    RETURNING *
                """, (username, email, profile_image, replit_user_id))
                user = cur.fetchone()
                conn.commit()
        else:
            cur.execute("""
                INSERT INTO users (replit_user_id, username, email, profile_image)
                VALUES (%s, %s, %s, %s)
                RETURNING *
            """, (replit_user_id, username, email, profile_image))
            user = cur.fetchone()
            conn.commit()
        
        cur.close()
        conn.close()
        return dict(user) if user else {}
    except Exception as e:
        logger.error(f"Failed to get/create user: {e}")
        return {}


def get_user_subscription_status(replit_user_id: str) -> Optional[Dict[str, Any]]:
    """Get user's subscription status."""
    try:
        conn = get_db_connection()
        cur = conn.cursor(cursor_factory=RealDictCursor)
        
        cur.execute("""
            SELECT subscription_status, subscription_end_date, is_admin,
                   stripe_customer_id, subscription_id
            FROM users WHERE replit_user_id = %s
        """, (replit_user_id,))
        
        result = cur.fetchone()
        cur.close()
        conn.close()
        
        if result:
            is_paid = result['subscription_status'] in ['active', 'trialing']
            if result['subscription_end_date']:
                is_paid = is_paid and result['subscription_end_date'] > datetime.utcnow()
            
            return {
                'is_paid': is_paid,
                'is_admin': result['is_admin'],
                'status': result['subscription_status'],
                'stripe_customer_id': result['stripe_customer_id'],
                'subscription_id': result['subscription_id'],
                'end_date': result['subscription_end_date']
            }
        return None
    except Exception as e:
        logger.error(f"Failed to get subscription status: {e}")
        return None


def update_subscription(replit_user_id: str, stripe_customer_id: str,
                       subscription_id: str, status: str,
                       end_date: datetime = None) -> bool:
    """Update user subscription after Stripe webhook or checkout."""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            UPDATE users
            SET stripe_customer_id = %s,
                subscription_id = %s,
                subscription_status = %s,
                subscription_end_date = %s,
                updated_at = CURRENT_TIMESTAMP
            WHERE replit_user_id = %s
        """, (stripe_customer_id, subscription_id, status, end_date, replit_user_id))
        
        conn.commit()
        cur.close()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Failed to update subscription: {e}")
        return False


def set_admin_status(replit_user_id: str, is_admin: bool) -> bool:
    """Set admin status for a user."""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            UPDATE users SET is_admin = %s, updated_at = CURRENT_TIMESTAMP
            WHERE replit_user_id = %s
        """, (is_admin, replit_user_id))
        
        conn.commit()
        cur.close()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Failed to set admin status: {e}")
        return False


try:
    if DATABASE_URL:
        init_user_tables()
except Exception as e:
    logger.warning(f"Could not initialize user tables on import: {e}")
