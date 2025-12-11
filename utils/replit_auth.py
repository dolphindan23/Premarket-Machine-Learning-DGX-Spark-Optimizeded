"""
Replit Auth integration for Streamlit.
Uses Replit's built-in authentication via request headers.
"""
import os
import logging
from typing import Optional, Dict, Any
import streamlit as st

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


def get_replit_user_from_headers() -> Optional[Dict[str, Any]]:
    """Extract Replit Auth user information from request headers"""
    try:
        try:
            headers = st.context.headers
        except AttributeError:
            from streamlit.web.server.websocket_headers import _get_websocket_headers
            headers = _get_websocket_headers()
        
        if headers is None:
            return None
        
        user_id = headers.get("X-Replit-User-Id")
        user_name = headers.get("X-Replit-User-Name")
        user_roles = headers.get("X-Replit-User-Roles", "")
        
        if user_id:
            return {
                "replit_user_id": user_id,
                "username": user_name,
                "roles": user_roles
            }
        return None
    except Exception as e:
        logger.debug(f"Could not get Replit headers: {e}")
        return None


def get_or_create_user(replit_user_id: str, username: str) -> Optional[Dict[str, Any]]:
    """Get existing user or create new one from Replit Auth"""
    if not HAS_PSYCOPG2:
        return None
    
    conn = get_db_connection()
    if not conn:
        return None
    
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT id, user_id, username, created_at FROM users WHERE user_id = %s",
                (replit_user_id,)
            )
            user = cur.fetchone()
            
            if user:
                if user.get("username") != username:
                    cur.execute(
                        "UPDATE users SET username = %s, updated_at = NOW() WHERE id = %s",
                        (username, user["id"])
                    )
                    conn.commit()
                result = dict(user)
                result["replit_user_id"] = result.pop("user_id", replit_user_id)
                return result
            
            cur.execute(
                """
                INSERT INTO users (user_id, username, created_at, updated_at)
                VALUES (%s, %s, NOW(), NOW())
                RETURNING id, user_id, username, created_at
                """,
                (replit_user_id, username)
            )
            new_user = dict(cur.fetchone())
            new_user["replit_user_id"] = new_user.pop("user_id", replit_user_id)
            
            cur.execute(
                """
                INSERT INTO user_wallets (user_id, balance, total_purchased, total_used)
                VALUES (%s, 0, 0, 0)
                ON CONFLICT (user_id) DO NOTHING
                """,
                (new_user["id"],)
            )
            
            conn.commit()
            logger.info(f"Created new user from Replit Auth: {username} (ID: {new_user['id']})")
            return new_user
    
    except Exception as e:
        conn.rollback()
        logger.error(f"Failed to get/create user: {e}")
        return None
    finally:
        conn.close()


def get_current_user() -> Optional[Dict[str, Any]]:
    """Get the current authenticated user via Replit Auth"""
    if "replit_user" not in st.session_state:
        st.session_state.replit_user = None
    
    replit_info = get_replit_user_from_headers()
    
    if replit_info:
        if st.session_state.replit_user is None or \
           st.session_state.replit_user.get("replit_user_id") != replit_info["replit_user_id"]:
            user = get_or_create_user(replit_info["replit_user_id"], replit_info["username"])
            if user:
                user["replit_user_id"] = replit_info["replit_user_id"]
                user["username"] = replit_info["username"]
                st.session_state.replit_user = user
        
        return st.session_state.replit_user
    
    return None


def is_logged_in() -> bool:
    """Check if user is authenticated via Replit Auth"""
    return get_current_user() is not None


def render_login_button():
    """Render login button that redirects to Replit Auth.
    
    Uses a redirect-based approach that sends users to the Replit login page,
    then returns them to the app with authentication headers set.
    """
    import streamlit.components.v1 as components
    
    st.markdown("""
    <div style="text-align: center; padding: 15px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 12px; margin: 10px 0;">
        <p style="color: white; margin: 0 0 10px 0; font-weight: 600; font-size: 16px;">🔐 Sign In with Replit</p>
        <p style="color: rgba(255,255,255,0.8); margin: 0; font-size: 11px;">
            Click the button below to sign in
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    login_html = """
    <div style="display: flex; justify-content: center; padding: 10px; background: transparent;">
        <button onclick="
            var currentUrl = window.top.location.href;
            window.top.location.href = 'https://replit.com/auth_with_repl_site?domain=' + encodeURIComponent(window.top.location.host);
        " style="
            padding: 12px 24px;
            background: linear-gradient(135deg, #5865F2 0%, #7289DA 100%);
            border: none;
            border-radius: 8px;
            color: white;
            font-weight: 600;
            font-size: 14px;
            cursor: pointer;
            display: flex;
            align-items: center;
            gap: 8px;
            box-shadow: 0 4px 15px rgba(88, 101, 242, 0.4);
            transition: all 0.3s ease;
        " onmouseover="this.style.transform='translateY(-2px)'; this.style.boxShadow='0 6px 20px rgba(88, 101, 242, 0.5)';"
           onmouseout="this.style.transform='translateY(0)'; this.style.boxShadow='0 4px 15px rgba(88, 101, 242, 0.4)';">
            <svg width="20" height="20" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M7 5.5C7 4.67157 7.67157 4 8.5 4H15.5C16.3284 4 17 4.67157 17 5.5V7H8.5C7.67157 7 7 7.67157 7 8.5V23.5C7 24.3284 7.67157 25 8.5 25H17V26.5C17 27.3284 16.3284 28 15.5 28H8.5C7.67157 28 7 27.3284 7 26.5V5.5Z" fill="white"/>
                <path d="M17 7H23.5C24.3284 7 25 7.67157 25 8.5V23.5C25 24.3284 24.3284 25 23.5 25H17V7Z" fill="white" fill-opacity="0.7"/>
            </svg>
            Sign In with Replit
        </button>
    </div>
    """
    components.html(login_html, height=70)
    
    st.caption("Secure • Instant • Free")


def render_auth_status():
    """Render authentication status in sidebar"""
    user = get_current_user()
    
    if user:
        st.sidebar.markdown(f"**👤 {user.get('username', 'User')}**")
        st.sidebar.caption(f"ID: {user.get('id', 'N/A')}")
    else:
        st.sidebar.warning("🔐 Sign in to access premium features")
        render_login_button()
