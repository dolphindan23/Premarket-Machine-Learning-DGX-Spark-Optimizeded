"""
Replit Auth integration for PreMarketML Streamlit app.
Handles authentication via Replit's built-in auth system which supports Google login.
"""

import os
import streamlit as st
from typing import Optional, Dict, Any
from datetime import datetime
import psycopg2
from psycopg2.extras import RealDictCursor
import uuid

DATABASE_URL = os.environ.get('DATABASE_URL')

ADMIN_EMAILS = [
    "danquevas@gmail.com",
]

ADMIN_USERNAMES = [
    "danquevas",
]


def get_db_connection():
    """Get a database connection."""
    if not DATABASE_URL:
        return None
    try:
        return psycopg2.connect(DATABASE_URL)
    except Exception as e:
        return None


def get_replit_user_info() -> Optional[Dict[str, Any]]:
    """
    Get user info from Replit Auth headers.
    Returns None if user is not authenticated via Replit.
    Uses st.context.headers which is available in Streamlit 1.31+.
    """
    try:
        headers = st.context.headers
        
        user_id = headers.get("X-Replit-User-Id") or headers.get("x-replit-user-id")
        user_name = headers.get("X-Replit-User-Name") or headers.get("x-replit-user-name")
        user_roles = headers.get("X-Replit-User-Roles") or headers.get("x-replit-user-roles") or ""
        
        if user_id and user_name:
            return {
                "replit_user_id": user_id,
                "username": user_name,
                "roles": user_roles.split(",") if user_roles else [],
                "is_owner": "Owner" in user_roles if user_roles else False
            }
    except Exception:
        pass
    
    return None


def is_replit_authenticated() -> bool:
    """Check if user is authenticated via Replit Auth."""
    return get_replit_user_info() is not None


def sync_replit_user_to_db(replit_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Sync Replit user to the database.
    Creates user if doesn't exist, returns user dict with tier info.
    """
    conn = get_db_connection()
    if not conn:
        return create_user_dict_from_replit(replit_info)
    
    username = replit_info.get("username", "")
    email = f"{username}@replit.user"
    
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT id, user_id, email, username, tier, is_paid, created_at FROM users WHERE username = %s OR email = %s",
                (username, email)
            )
            existing_user = cur.fetchone()
            
            if existing_user:
                user_data = dict(existing_user)
                user_data['subscription_tier'] = user_data.get('tier', 'free')
                user_data['replit_info'] = replit_info
                
                if is_admin_user(username, email):
                    if user_data.get('tier') != 'admin' or not user_data.get('is_paid'):
                        cur.execute(
                            "UPDATE users SET tier = 'admin', is_paid = true, updated_at = %s WHERE id = %s",
                            (datetime.utcnow(), existing_user['id'])
                        )
                        conn.commit()
                        user_data['tier'] = 'admin'
                        user_data['subscription_tier'] = 'admin'
                        user_data['is_paid'] = True
                
                return user_data
            else:
                user_uuid = str(uuid.uuid4())
                is_admin = is_admin_user(username, email)
                tier = 'admin' if is_admin else 'free'
                is_paid = is_admin
                
                cur.execute(
                    """INSERT INTO users (user_id, email, username, tier, is_paid, created_at) 
                       VALUES (%s, %s, %s, %s, %s, %s) 
                       RETURNING id, user_id, email, username, tier, is_paid, created_at""",
                    (user_uuid, email, username, tier, is_paid, datetime.utcnow())
                )
                new_user = cur.fetchone()
                conn.commit()
                
                user_data = dict(new_user)
                user_data['subscription_tier'] = tier
                user_data['replit_info'] = replit_info
                return user_data
                
    except Exception as e:
        return create_user_dict_from_replit(replit_info)
    finally:
        conn.close()


def create_user_dict_from_replit(replit_info: Dict[str, Any]) -> Dict[str, Any]:
    """Create a user dict from Replit info when DB is unavailable."""
    username = replit_info.get("username", "")
    email = f"{username}@replit.user"
    is_admin = is_admin_user(username, email) or replit_info.get("is_owner", False)
    
    return {
        'id': None,
        'user_id': replit_info.get("replit_user_id"),
        'email': email,
        'username': username,
        'tier': 'admin' if is_admin else 'free',
        'subscription_tier': 'admin' if is_admin else 'free',
        'is_paid': is_admin,
        'replit_info': replit_info
    }


def is_admin_user(username: str, email: str = None) -> bool:
    """Check if user is an admin based on username or email."""
    if username.lower() in [u.lower() for u in ADMIN_USERNAMES]:
        return True
    if email and email.lower() in [e.lower() for e in ADMIN_EMAILS]:
        return True
    return False


def get_authenticated_user() -> Optional[Dict[str, Any]]:
    """
    Get the currently authenticated user via Replit Auth.
    Returns None if not authenticated.
    """
    replit_info = get_replit_user_info()
    if replit_info:
        return sync_replit_user_to_db(replit_info)
    return None


def render_replit_login_button():
    """Render a login button that triggers Replit Auth."""
    import os
    
    replit_domain = os.environ.get('REPLIT_DEV_DOMAIN', '')
    if not replit_domain:
        domains = os.environ.get('REPLIT_DOMAINS', '')
        if domains:
            replit_domain = domains.split(',')[0]
    
    login_script = f"""
    <script>
        function loginWithReplit() {{
            var domain = "{replit_domain}";
            if (!domain) {{
                domain = window.parent.location.host || window.top.location.host || location.host;
            }}
            if (!domain) {{
                alert("Unable to detect domain. Please try again or use email login.");
                return;
            }}
            window.addEventListener("message", authComplete);
            var authWindow = window.open("https://replit.com/auth_with_repl_site?domain=" + encodeURIComponent(domain));
            function authComplete(e) {{
                if (e.data === "auth_complete") {{
                    window.removeEventListener("message", authComplete);
                    authWindow.close();
                    window.parent.location.reload();
                }}
            }}
        }}
    </script>
    <div style="text-align: center; margin: 20px 0;">
        <button onclick="loginWithReplit()" style="
            background: linear-gradient(135deg, #ff00ff 0%, #00ffff 100%);
            color: white;
            border: none;
            padding: 12px 32px;
            font-size: 16px;
            font-weight: bold;
            border-radius: 8px;
            cursor: pointer;
            font-family: 'Courier New', monospace;
            box-shadow: 0 4px 15px rgba(255, 0, 255, 0.3);
            transition: all 0.3s ease;
        " onmouseover="this.style.transform='scale(1.05)'" onmouseout="this.style.transform='scale(1)'">
            Sign in with Replit (Google Login)
        </button>
    </div>
    """
    st.components.v1.html(login_script, height=80)


def render_replit_user_menu():
    """Render user info and logout option for Replit Auth users."""
    user = get_authenticated_user()
    if user:
        username = user.get('username', user.get('email', 'User'))
        tier = user.get('tier', 'free')
        
        tier_badges = {
            'admin': '👑 Admin',
            'premium': '⭐ Premium', 
            'pro': '⭐ Pro',
            'paid': '⭐ Paid',
            'free': '🆓 Free'
        }
        tier_badge = tier_badges.get(tier, '🆓 Free')
        
        st.markdown(f"**@{username}**")
        st.caption(f"Plan: {tier_badge}")
        
        if tier == 'admin':
            st.success("Full admin access enabled")
        
        return True
    return False


def require_replit_auth(show_login: bool = True) -> Optional[Dict[str, Any]]:
    """
    Require Replit Auth for access.
    Returns user dict if authenticated, None otherwise.
    Shows login button if not authenticated and show_login is True.
    """
    user = get_authenticated_user()
    if user:
        return user
    
    if show_login:
        st.warning("Please sign in to continue")
        render_replit_login_button()
    
    return None
