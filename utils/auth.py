"""
Simple email/password authentication for PreMarketML.
Stores users in PostgreSQL with bcrypt password hashing.
Supports Google OAuth via Streamlit's native st.login().
"""

import os
import bcrypt
import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime
from typing import Optional, Dict, Any
import streamlit as st

DATABASE_URL = os.environ.get('DATABASE_URL')

def _inject_google_oauth_config():
    """Inject Google OAuth config from environment variables into st.secrets."""
    client_id = os.environ.get('GOOGLE_CLIENT_ID')
    client_secret = os.environ.get('GOOGLE_CLIENT_SECRET')
    cookie_secret = os.environ.get('GOOGLE_COOKIE_SECRET')
    redirect_uri = os.environ.get('GOOGLE_REDIRECT_URI', 'https://premarketml.com/oauth2callback')
    
    if not all([client_id, client_secret, cookie_secret]):
        return False
    
    try:
        from streamlit.runtime.secrets import secrets_singleton
        
        auth_config = {
            "redirect_uri": redirect_uri,
            "cookie_secret": cookie_secret,
            "client_id": client_id,
            "client_secret": client_secret,
            "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration",
        }
        
        if secrets_singleton._secrets is None:
            secrets_singleton._secrets = {}
        
        secrets_singleton._secrets["auth"] = auth_config
        return True
    except Exception as e:
        print(f"Failed to inject OAuth config: {e}")
        return False


def _is_google_oauth_configured():
    """Check if Google OAuth is properly configured."""
    return all([
        os.environ.get('GOOGLE_CLIENT_ID'),
        os.environ.get('GOOGLE_CLIENT_SECRET'),
        os.environ.get('GOOGLE_COOKIE_SECRET'),
    ])


def sync_google_user_to_db(email: str, name: str = None) -> Optional[Dict[str, Any]]:
    """
    Sync a Google OAuth user to the database.
    Creates user if doesn't exist, returns user data.
    """
    import uuid
    email = email.lower().strip()
    
    conn = get_db_connection()
    if not conn:
        return None
    
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT id, user_id, email, tier, is_paid, created_at FROM users WHERE email = %s",
                (email,)
            )
            user = cur.fetchone()
            
            if user:
                cur.execute(
                    "UPDATE users SET updated_at = %s WHERE id = %s",
                    (datetime.utcnow(), user['id'])
                )
                conn.commit()
                user_data = dict(user)
                user_data['subscription_tier'] = user_data.get('tier', 'free')
                user_data['username'] = name
                return user_data
            else:
                user_id = str(uuid.uuid4())
                cur.execute(
                    """INSERT INTO users (user_id, email, tier, is_paid, created_at) 
                       VALUES (%s, %s, 'free', false, %s) RETURNING id, user_id, email, tier, created_at""",
                    (user_id, email, datetime.utcnow())
                )
                new_user = cur.fetchone()
                conn.commit()
                
                user_data = dict(new_user)
                user_data['subscription_tier'] = 'free'
                user_data['is_paid'] = False
                user_data['username'] = name
                return user_data
    except Exception as e:
        print(f"Error syncing Google user: {e}")
        return None
    finally:
        conn.close()


def get_db_connection():
    """Get a database connection."""
    if not DATABASE_URL:
        return None
    try:
        return psycopg2.connect(DATABASE_URL)
    except Exception as e:
        st.error(f"Database connection failed: {e}")
        return None


def hash_password(password: str) -> str:
    """Hash a password using bcrypt."""
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a password against its hash."""
    try:
        return bcrypt.checkpw(password.encode('utf-8'), password_hash.encode('utf-8'))
    except Exception:
        return False


def register_user(email: str, password: str) -> Dict[str, Any]:
    """
    Register a new user.
    Returns: {'success': bool, 'message': str, 'user': dict or None}
    """
    import uuid
    email = email.lower().strip()
    
    if not email or '@' not in email:
        return {'success': False, 'message': 'Please enter a valid email address', 'user': None}
    
    if len(password) < 6:
        return {'success': False, 'message': 'Password must be at least 6 characters', 'user': None}
    
    conn = get_db_connection()
    if not conn:
        return {'success': False, 'message': 'Database not available', 'user': None}
    
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT id FROM users WHERE email = %s", (email,))
            if cur.fetchone():
                return {'success': False, 'message': 'An account with this email already exists', 'user': None}
            
            password_hash = hash_password(password)
            user_id = str(uuid.uuid4())
            cur.execute(
                """INSERT INTO users (user_id, email, password_hash, tier, is_paid, created_at) 
                   VALUES (%s, %s, %s, 'free', false, %s) RETURNING id, user_id, email, tier, created_at""",
                (user_id, email, password_hash, datetime.utcnow())
            )
            user = cur.fetchone()
            conn.commit()
            
            user_data = dict(user)
            user_data['subscription_tier'] = user_data.get('tier', 'free')
            return {'success': True, 'message': 'Account created successfully!', 'user': user_data}
    except Exception as e:
        return {'success': False, 'message': f'Registration failed: {str(e)}', 'user': None}
    finally:
        conn.close()


def login_user(email: str, password: str) -> Dict[str, Any]:
    """
    Authenticate a user.
    Returns: {'success': bool, 'message': str, 'user': dict or None}
    """
    email = email.lower().strip()
    
    conn = get_db_connection()
    if not conn:
        return {'success': False, 'message': 'Database not available', 'user': None}
    
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT id, user_id, email, password_hash, tier, is_paid, created_at FROM users WHERE email = %s",
                (email,)
            )
            user = cur.fetchone()
            
            if not user:
                return {'success': False, 'message': 'Invalid email or password', 'user': None}
            
            if not verify_password(password, user['password_hash']):
                return {'success': False, 'message': 'Invalid email or password', 'user': None}
            
            cur.execute(
                "UPDATE users SET updated_at = %s WHERE id = %s",
                (datetime.utcnow(), user['id'])
            )
            conn.commit()
            
            user_data = {
                'id': user['id'],
                'user_id': user['user_id'],
                'email': user['email'],
                'tier': user['tier'] or 'free',
                'subscription_tier': user['tier'] or 'free',
                'is_paid': user['is_paid'] or False,
                'created_at': user['created_at']
            }
            
            return {'success': True, 'message': 'Login successful!', 'user': user_data}
    except Exception as e:
        return {'success': False, 'message': f'Login failed: {str(e)}', 'user': None}
    finally:
        conn.close()


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """Get user by ID."""
    conn = get_db_connection()
    if not conn:
        return None
    
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT id, email, subscription_tier, stripe_customer_id, created_at FROM users WHERE id = %s",
                (user_id,)
            )
            user = cur.fetchone()
            return dict(user) if user else None
    except Exception:
        return None
    finally:
        conn.close()


def update_subscription(user_id: int, tier: str, stripe_customer_id: str = None, stripe_subscription_id: str = None) -> bool:
    """Update user subscription tier."""
    conn = get_db_connection()
    if not conn:
        return False
    
    try:
        with conn.cursor() as cur:
            cur.execute(
                """UPDATE users SET tier = %s, is_paid = %s, stripe_customer_id = %s, subscription_id = %s 
                   WHERE id = %s""",
                (tier, tier in ('premium', 'pro', 'paid'), stripe_customer_id, stripe_subscription_id, user_id)
            )
            conn.commit()
            return True
    except Exception:
        return False
    finally:
        conn.close()


def update_user_to_premium(email: str, stripe_customer_id: str = None, stripe_subscription_id: str = None) -> bool:
    """Update user to premium tier after successful payment."""
    conn = get_db_connection()
    if not conn:
        return False
    
    try:
        with conn.cursor() as cur:
            cur.execute(
                """UPDATE users SET tier = 'premium', is_paid = true, 
                   stripe_customer_id = COALESCE(%s, stripe_customer_id), 
                   subscription_id = COALESCE(%s, subscription_id),
                   updated_at = NOW()
                   WHERE email = %s""",
                (stripe_customer_id, stripe_subscription_id, email.lower().strip())
            )
            conn.commit()
            return cur.rowcount > 0
    except Exception as e:
        print(f"Error updating user to premium: {e}")
        return False
    finally:
        conn.close()


def is_premium_user(user: Optional[Dict[str, Any]]) -> bool:
    """Check if user has premium/paid subscription or admin access."""
    if not user:
        return False
    
    # Check is_paid flag first
    if user.get('is_paid'):
        return True
    
    # Check both 'tier' and 'subscription_tier' for admin/premium
    tier = user.get('subscription_tier', user.get('tier', 'free'))
    if tier in ('premium', 'pro', 'paid', 'admin'):
        return True
    
    # Also check the raw tier field
    raw_tier = user.get('tier', '')
    if raw_tier in ('premium', 'pro', 'paid', 'admin'):
        return True
    
    return False


def init_session_state():
    """Initialize authentication session state."""
    if 'user' not in st.session_state:
        st.session_state.user = None
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False
    
    if not st.session_state.logged_in:
        if _is_google_oauth_configured():
            _inject_google_oauth_config()
            try:
                if hasattr(st, 'user') and st.user.is_logged_in:
                    google_user = sync_google_user_to_db(
                        email=st.user.email,
                        name=st.user.name
                    )
                    if google_user:
                        st.session_state.user = google_user
                        st.session_state.logged_in = True
                        st.session_state.auth_method = 'google'
                        return
            except Exception:
                pass
        
        try:
            from utils.replit_auth import get_authenticated_user
            replit_user = get_authenticated_user()
            if replit_user:
                st.session_state.user = replit_user
                st.session_state.logged_in = True
                st.session_state.auth_method = 'replit'
        except Exception:
            pass


def logout():
    """Log out the current user."""
    auth_method = st.session_state.get('auth_method')
    st.session_state.user = None
    st.session_state.logged_in = False
    st.session_state.auth_method = None
    
    if auth_method == 'google':
        try:
            if hasattr(st, 'logout'):
                st.logout()
        except Exception:
            pass


def get_current_user() -> Optional[Dict[str, Any]]:
    """Get currently logged in user (supports Google OAuth, Replit Auth, and email/password)."""
    init_session_state()
    
    if _is_google_oauth_configured():
        _inject_google_oauth_config()
        try:
            if hasattr(st, 'user') and st.user.is_logged_in:
                google_user = sync_google_user_to_db(
                    email=st.user.email,
                    name=st.user.name
                )
                if google_user:
                    st.session_state.user = google_user
                    st.session_state.logged_in = True
                    st.session_state.auth_method = 'google'
                    return google_user
        except Exception:
            pass
    
    try:
        from utils.replit_auth import get_authenticated_user
        replit_user = get_authenticated_user()
        if replit_user:
            st.session_state.user = replit_user
            st.session_state.logged_in = True
            st.session_state.auth_method = 'replit'
            return replit_user
    except Exception:
        pass
    
    return st.session_state.user if st.session_state.logged_in else None


def require_login() -> bool:
    """Check if user is logged in, return False if not."""
    init_session_state()
    return st.session_state.logged_in


def require_premium(feature_name: str = "this feature") -> bool:
    """
    Check if user has premium access.
    Shows upgrade prompt if not.
    Returns True if user can proceed, False otherwise.
    """
    user = get_current_user()
    
    if not user:
        st.warning("Please log in to access this feature.")
        return False
    
    if is_premium_user(user):
        return True
    
    return False


def render_login_page():
    """Render the login/register page with Google OAuth as primary option."""
    init_session_state()
    
    if _is_google_oauth_configured():
        _inject_google_oauth_config()
    
    st.markdown("""
    <style>
    .auth-container {
        max-width: 400px;
        margin: 0 auto;
        padding: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("## 📈 PreMarketML")
        st.markdown("*AI-Powered Stock Market Predictions*")
        st.markdown("---")
        
        st.markdown("### Sign In")
        
        if _is_google_oauth_configured():
            if st.button("Sign in with Google", use_container_width=True, type="primary"):
                try:
                    st.login()
                except Exception as e:
                    st.error(f"Google sign-in failed: {str(e)}")
            
            st.markdown("---")
            st.caption("Or use email/password:")
        
        tab_login, tab_register = st.tabs(["🔑 Login", "📝 Register"])
        
        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Email", placeholder="your@email.com")
                password = st.text_input("Password", type="password", placeholder="••••••••")
                submit = st.form_submit_button("Login", use_container_width=True)
                
                if submit:
                    if email and password:
                        result = login_user(email, password)
                        if result['success']:
                            st.session_state.user = result['user']
                            st.session_state.logged_in = True
                            st.success(result['message'])
                            st.rerun()
                        else:
                            st.error(result['message'])
                    else:
                        st.error("Please enter email and password")
        
        with tab_register:
            with st.form("register_form"):
                new_email = st.text_input("Email", placeholder="your@email.com", key="reg_email")
                new_password = st.text_input("Password", type="password", placeholder="Min 6 characters", key="reg_pass")
                confirm_password = st.text_input("Confirm Password", type="password", placeholder="••••••••", key="reg_confirm")
                register = st.form_submit_button("Create Account", use_container_width=True)
                
                if register:
                    if not new_email or not new_password:
                        st.error("Please fill in all fields")
                    elif new_password != confirm_password:
                        st.error("Passwords don't match")
                    else:
                        result = register_user(new_email, new_password)
                        if result['success']:
                            st.session_state.user = result['user']
                            st.session_state.logged_in = True
                            st.success(result['message'])
                            st.rerun()
                        else:
                            st.error(result['message'])
        
        st.markdown("---")
        st.markdown("### Free Features")
        st.markdown("""
        - 📊 Market Overview & Trending Stocks
        - 📈 Technical Charts & Indicators  
        - 📥 Data Fetching & Upload
        - 💹 Options Calculator
        """)
        
        st.markdown("### Premium Features (GPU Access)")
        st.markdown("""
        - 🤖 AI Model Training (LSTM/GRU/XGBoost)
        - 🎯 Multi-day Price Predictions
        - 🔍 Pattern Detection (YOLOv8)
        - 🤖 AI Agent Analysis
        - 📦 Batch Processing
        """)


def render_upgrade_prompt(feature_name: str = "GPU Training"):
    """Render an upgrade prompt for premium features."""
    st.warning(f"⚡ **{feature_name}** requires a Premium subscription for GPU server access.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        **Premium Benefits:**
        - Full GPU server access for fast training
        - LSTM, GRU, BiLSTM, XGBoost models
        - YOLOv8 pattern detection
        - AI agent market analysis
        - Priority processing
        """)
    
    with col2:
        st.markdown("### $49.99/month")
        st.caption("Unlimited GPU access")
        
        user = get_current_user()
        if user:
            if st.button("🚀 Upgrade Now", use_container_width=True, type="primary", key=f"upgrade_{feature_name}"):
                try:
                    from utils.stripe_client import create_checkout_session
                    import os
                    
                    base_url = os.environ.get('REPLIT_DEV_DOMAIN', '')
                    if base_url:
                        base_url = f"https://{base_url}"
                    else:
                        domains = os.environ.get('REPLIT_DOMAINS', '')
                        if domains:
                            base_url = f"https://{domains.split(',')[0]}"
                        else:
                            base_url = "http://localhost:5000"
                    
                    success_url = f"{base_url}/?subscription=success"
                    cancel_url = f"{base_url}/?subscription=cancelled"
                    
                    checkout_url = create_checkout_session(
                        user_email=user['email'],
                        user_id=str(user.get('user_id', user.get('id', ''))),
                        success_url=success_url,
                        cancel_url=cancel_url
                    )
                    
                    if checkout_url:
                        st.session_state.checkout_url = checkout_url
                        st.rerun()
                    else:
                        st.error("Unable to create checkout session. Please try again.")
                except Exception as e:
                    st.error(f"Payment system error: {str(e)}")
            
            if 'checkout_url' in st.session_state and st.session_state.checkout_url:
                st.markdown("---")
                st.success("✅ Checkout session created!")
                st.link_button("🔗 Complete Payment on Stripe", st.session_state.checkout_url, use_container_width=True, type="primary")
                if st.button("Cancel", use_container_width=True):
                    del st.session_state.checkout_url
                    st.rerun()
        else:
            st.info("Please log in to upgrade")


def render_user_menu():
    """Render user menu in sidebar."""
    user = get_current_user()
    if user:
        tier = user.get('tier', 'free')
        tier_badges = {
            'admin': '👑 Admin',
            'premium': '⭐ Premium', 
            'pro': '⭐ Pro',
            'paid': '⭐ Paid',
            'free': '🆓 Free'
        }
        tier_badge = tier_badges.get(tier, '🆓 Free')
        
        display_name = user.get('username') or user.get('email', 'User')
        if user.get('username'):
            st.markdown(f"**@{display_name}**")
        else:
            st.markdown(f"**{display_name}**")
        
        st.caption(f"Plan: {tier_badge}")
        
        if tier == 'admin':
            st.success("Admin access active")
        
        auth_method = st.session_state.get('auth_method', 'email')
        if auth_method != 'replit':
            if st.button("Logout", use_container_width=True):
                logout()
                st.rerun()
