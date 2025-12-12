"""
User Database Management
Handles user registration, authentication, and payment status.
"""
import os
import bcrypt
import psycopg2
from datetime import datetime
from typing import Optional, Dict, Any

def get_db_connection():
    """Get database connection"""
    return psycopg2.connect(os.environ.get('DATABASE_URL'))

def hash_password(password: str) -> str:
    """Hash password using bcrypt with salt"""
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()

def verify_password(password: str, password_hash: str) -> bool:
    """Verify password against bcrypt hash"""
    try:
        return bcrypt.checkpw(password.encode(), password_hash.encode())
    except:
        return False

def create_user(email: str, password: str) -> Optional[Dict[str, Any]]:
    """Create a new user"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        password_hash = hash_password(password)
        
        cur.execute("""
            INSERT INTO users (email, password_hash)
            VALUES (%s, %s)
            RETURNING id, email, is_paid, created_at
        """, (email.lower(), password_hash))
        
        row = cur.fetchone()
        conn.commit()
        cur.close()
        conn.close()
        
        if row:
            return {
                'id': row[0],
                'email': row[1],
                'is_paid': row[2],
                'created_at': row[3]
            }
        return None
    except psycopg2.errors.UniqueViolation:
        return None
    except Exception as e:
        print(f"Error creating user: {e}")
        return None

def authenticate_user(email: str, password: str) -> Optional[Dict[str, Any]]:
    """Authenticate user with email and password"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            SELECT id, email, is_paid, stripe_customer_id, created_at, password_hash
            FROM users
            WHERE email = %s
        """, (email.lower(),))
        
        row = cur.fetchone()
        cur.close()
        conn.close()
        
        if row and verify_password(password, row[5] or ''):
            return {
                'id': row[0],
                'email': row[1],
                'is_paid': row[2],
                'stripe_customer_id': row[3],
                'created_at': row[4]
            }
        return None
    except Exception as e:
        print(f"Error authenticating user: {e}")
        return None

def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    """Get user by email"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            SELECT id, email, is_paid, stripe_customer_id, created_at
            FROM users
            WHERE email = %s
        """, (email.lower(),))
        
        row = cur.fetchone()
        cur.close()
        conn.close()
        
        if row:
            return {
                'id': row[0],
                'email': row[1],
                'is_paid': row[2],
                'stripe_customer_id': row[3],
                'created_at': row[4]
            }
        return None
    except Exception as e:
        print(f"Error getting user: {e}")
        return None

def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """Get user by ID"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            SELECT id, email, is_paid, stripe_customer_id, created_at
            FROM users
            WHERE id = %s
        """, (user_id,))
        
        row = cur.fetchone()
        cur.close()
        conn.close()
        
        if row:
            return {
                'id': row[0],
                'email': row[1],
                'is_paid': row[2],
                'stripe_customer_id': row[3],
                'created_at': row[4]
            }
        return None
    except Exception as e:
        print(f"Error getting user: {e}")
        return None

def update_stripe_customer(user_id: int, stripe_customer_id: str) -> bool:
    """Update user's Stripe customer ID"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            UPDATE users
            SET stripe_customer_id = %s, updated_at = NOW()
            WHERE id = %s
        """, (stripe_customer_id, user_id))
        
        conn.commit()
        cur.close()
        conn.close()
        return True
    except Exception as e:
        print(f"Error updating Stripe customer: {e}")
        return False

def set_user_paid(user_id: int, is_paid: bool = True) -> bool:
    """Set user's paid status"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            UPDATE users
            SET is_paid = %s, updated_at = NOW()
            WHERE id = %s
        """, (is_paid, user_id))
        
        conn.commit()
        cur.close()
        conn.close()
        return True
    except Exception as e:
        print(f"Error updating paid status: {e}")
        return False

def set_user_paid_by_email(email: str, is_paid: bool = True) -> bool:
    """Set user's paid status by email"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            UPDATE users
            SET is_paid = %s, updated_at = NOW()
            WHERE email = %s
        """, (is_paid, email.lower()))
        
        conn.commit()
        cur.close()
        conn.close()
        return True
    except Exception as e:
        print(f"Error updating paid status: {e}")
        return False

def set_user_paid_by_stripe_customer(stripe_customer_id: str, is_paid: bool = True) -> bool:
    """Set user's paid status by Stripe customer ID"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            UPDATE users
            SET is_paid = %s, updated_at = NOW()
            WHERE stripe_customer_id = %s
        """, (is_paid, stripe_customer_id))
        
        conn.commit()
        cur.close()
        conn.close()
        return True
    except Exception as e:
        print(f"Error updating paid status: {e}")
        return False
