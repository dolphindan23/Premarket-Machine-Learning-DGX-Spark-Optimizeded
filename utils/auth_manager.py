import os
import hashlib
import secrets
import logging
from datetime import datetime
from typing import Optional, Dict, Any
import streamlit as st

logger = logging.getLogger(__name__)

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
    HAS_PSYCOPG2 = True
except ImportError:
    HAS_PSYCOPG2 = False
    logger.warning("psycopg2 not available - auth features disabled")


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


def hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
    """Hash password with salt"""
    if salt is None:
        salt = secrets.token_hex(16)
    
    combined = f"{salt}{password}"
    hashed = hashlib.sha256(combined.encode()).hexdigest()
    return f"{salt}:{hashed}", salt


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify password against stored hash"""
    try:
        salt, _ = stored_hash.split(":")
        test_hash, _ = hash_password(password, salt)
        return test_hash == stored_hash
    except Exception:
        return False


class AuthManager:
    """Manages user authentication"""
    
    @staticmethod
    def register_user(email: str, password: str) -> Dict[str, Any]:
        """Register a new user"""
        if not HAS_PSYCOPG2:
            return {"success": False, "error": "Database not available"}
        
        email = email.lower().strip()
        
        if len(password) < 6:
            return {"success": False, "error": "Password must be at least 6 characters"}
        
        if "@" not in email or "." not in email:
            return {"success": False, "error": "Invalid email format"}
        
        conn = get_db_connection()
        if not conn:
            return {"success": False, "error": "Database connection failed"}
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT id FROM users WHERE email = %s", (email,))
                if cur.fetchone():
                    return {"success": False, "error": "Email already registered"}
                
                password_hash, _ = hash_password(password)
                
                cur.execute(
                    """
                    INSERT INTO users (email, password_hash, created_at)
                    VALUES (%s, %s, NOW())
                    RETURNING id, email, created_at
                    """,
                    (email, password_hash)
                )
                user = dict(cur.fetchone())
                
                cur.execute(
                    """
                    INSERT INTO user_wallets (user_id, balance, total_purchased, total_used)
                    VALUES (%s, 0, 0, 0)
                    """,
                    (user["id"],)
                )
                
                conn.commit()
                
                return {"success": True, "user": user}
        
        except Exception as e:
            conn.rollback()
            logger.error(f"Registration failed: {e}")
            return {"success": False, "error": "Registration failed"}
        finally:
            conn.close()
    
    @staticmethod
    def login_user(email: str, password: str) -> Dict[str, Any]:
        """Authenticate user"""
        if not HAS_PSYCOPG2:
            return {"success": False, "error": "Database not available"}
        
        email = email.lower().strip()
        
        conn = get_db_connection()
        if not conn:
            return {"success": False, "error": "Database connection failed"}
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT id, email, password_hash, is_active, created_at
                    FROM users WHERE email = %s
                    """,
                    (email,)
                )
                user = cur.fetchone()
                
                if not user:
                    return {"success": False, "error": "Invalid email or password"}
                
                if not user["is_active"]:
                    return {"success": False, "error": "Account is disabled"}
                
                if not verify_password(password, user["password_hash"]):
                    return {"success": False, "error": "Invalid email or password"}
                
                cur.execute(
                    "UPDATE users SET last_login = NOW() WHERE id = %s",
                    (user["id"],)
                )
                conn.commit()
                
                user_data = {
                    "id": user["id"],
                    "email": user["email"],
                    "created_at": user["created_at"]
                }
                
                return {"success": True, "user": user_data}
        
        except Exception as e:
            logger.error(f"Login failed: {e}")
            return {"success": False, "error": "Login failed"}
        finally:
            conn.close()
    
    @staticmethod
    def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
        """Get user by ID"""
        if not HAS_PSYCOPG2:
            return None
        
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT id, email, stripe_customer_id, created_at, last_login
                    FROM users WHERE id = %s AND is_active = TRUE
                    """,
                    (user_id,)
                )
                user = cur.fetchone()
                return dict(user) if user else None
        except Exception as e:
            logger.error(f"Get user failed: {e}")
            return None
        finally:
            conn.close()
    
    @staticmethod
    def update_stripe_customer_id(user_id: int, stripe_customer_id: str) -> bool:
        """Update user's Stripe customer ID"""
        if not HAS_PSYCOPG2:
            return False
        
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE users SET stripe_customer_id = %s WHERE id = %s",
                    (stripe_customer_id, user_id)
                )
                conn.commit()
                return True
        except Exception as e:
            logger.error(f"Update Stripe customer failed: {e}")
            return False
        finally:
            conn.close()


def init_session_state():
    """Initialize auth-related session state"""
    if "user" not in st.session_state:
        st.session_state.user = None
    if "auth_message" not in st.session_state:
        st.session_state.auth_message = None


def get_current_user() -> Optional[Dict[str, Any]]:
    """Get currently logged in user"""
    init_session_state()
    return st.session_state.get("user")


def is_logged_in() -> bool:
    """Check if user is logged in"""
    return get_current_user() is not None


def login(user_data: Dict[str, Any]):
    """Set user as logged in"""
    init_session_state()
    st.session_state.user = user_data


def logout():
    """Log out current user"""
    init_session_state()
    st.session_state.user = None


def render_auth_ui():
    """Render authentication UI in sidebar or main area"""
    init_session_state()
    
    user = get_current_user()
    
    if user:
        st.sidebar.markdown(f"**👤 {user['email']}**")
        if st.sidebar.button("🚪 Sign Out", use_container_width=True):
            logout()
            st.rerun()
    else:
        with st.sidebar.expander("🔐 Sign In / Register", expanded=False):
            tab1, tab2 = st.tabs(["Sign In", "Register"])
            
            with tab1:
                email = st.text_input("Email", key="login_email")
                password = st.text_input("Password", type="password", key="login_password")
                
                if st.button("Sign In", use_container_width=True):
                    if email and password:
                        result = AuthManager.login_user(email, password)
                        if result["success"]:
                            login(result["user"])
                            st.success("Signed in successfully!")
                            st.rerun()
                        else:
                            st.error(result["error"])
                    else:
                        st.error("Please enter email and password")
            
            with tab2:
                new_email = st.text_input("Email", key="register_email")
                new_password = st.text_input("Password", type="password", key="register_password")
                confirm_password = st.text_input("Confirm Password", type="password", key="register_confirm")
                
                if st.button("Create Account", use_container_width=True):
                    if new_email and new_password:
                        if new_password != confirm_password:
                            st.error("Passwords don't match")
                        else:
                            result = AuthManager.register_user(new_email, new_password)
                            if result["success"]:
                                login(result["user"])
                                st.success("Account created!")
                                st.rerun()
                            else:
                                st.error(result["error"])
                    else:
                        st.error("Please fill all fields")
