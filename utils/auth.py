"""
Replit Auth integration for PreMarketML
Handles user authentication, session management, and role-based access control.
"""

import os
import streamlit as st
from typing import Optional, Dict, Any
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

REPLIT_USER_ID_HEADER = "X-Replit-User-Id"
REPLIT_USER_NAME_HEADER = "X-Replit-User-Name"
REPLIT_USER_ROLES_HEADER = "X-Replit-User-Roles"
REPLIT_USER_PROFILE_IMAGE_HEADER = "X-Replit-User-Profile-Image"

class UserRole:
    FREE = "free"
    PAID = "paid"
    ADMIN = "admin"


def get_replit_user_from_headers() -> Optional[Dict[str, Any]]:
    """Get user info from Replit's authentication headers."""
    try:
        headers = None
        
        if hasattr(st, 'context') and hasattr(st.context, 'headers'):
            headers = st.context.headers
        else:
            try:
                from streamlit.web.server.websocket_headers import _get_websocket_headers
                headers = _get_websocket_headers()
            except ImportError:
                pass
        
        if headers is None:
            return None
        
        user_id = headers.get(REPLIT_USER_ID_HEADER)
        user_name = headers.get(REPLIT_USER_NAME_HEADER)
        
        if not user_id or not user_name:
            return None
        
        return {
            "id": user_id,
            "name": user_name,
            "roles": headers.get(REPLIT_USER_ROLES_HEADER, ""),
            "profile_image": headers.get(REPLIT_USER_PROFILE_IMAGE_HEADER, ""),
            "authenticated_at": datetime.utcnow().isoformat()
        }
    except Exception as e:
        logger.debug(f"Could not get Replit headers: {e}")
        return None


def init_auth() -> None:
    """Initialize authentication state in session."""
    if 'user' not in st.session_state:
        st.session_state.user = None
    if 'user_role' not in st.session_state:
        st.session_state.user_role = UserRole.FREE
    if 'subscription_status' not in st.session_state:
        st.session_state.subscription_status = None
    
    user = get_replit_user_from_headers()
    if user:
        st.session_state.user = user
        
        try:
            from utils.user_db import get_or_create_user
            get_or_create_user(
                replit_user_id=user["id"],
                username=user.get("name"),
                profile_image=user.get("profile_image")
            )
        except Exception as e:
            logger.debug(f"Could not sync user to DB: {e}")
        
        st.session_state.user_role = get_user_role(user["id"])


def get_current_user() -> Optional[Dict[str, Any]]:
    """Get the currently authenticated user."""
    if 'user' not in st.session_state:
        init_auth()
    return st.session_state.get('user')


def is_authenticated() -> bool:
    """Check if user is authenticated."""
    user = get_current_user()
    return user is not None and user.get('id') is not None


def get_user_role(user_id: str) -> str:
    """
    Get user role from database.
    Returns 'admin', 'paid', or 'free'.
    """
    try:
        from utils.user_db import get_user_subscription_status
        status = get_user_subscription_status(user_id)
        
        if status and status.get('is_admin'):
            return UserRole.ADMIN
        elif status and status.get('is_paid'):
            return UserRole.PAID
        else:
            return UserRole.FREE
    except Exception as e:
        logger.debug(f"Could not get user role from DB: {e}")
        return UserRole.FREE


def is_paid_user() -> bool:
    """Check if current user has paid access."""
    if not is_authenticated():
        return False
    return st.session_state.get('user_role') in [UserRole.PAID, UserRole.ADMIN]


def is_admin() -> bool:
    """Check if current user is admin."""
    if not is_authenticated():
        return False
    return st.session_state.get('user_role') == UserRole.ADMIN


def require_login(feature_name: str = "this feature") -> bool:
    """
    Check if user is logged in, show login prompt if not.
    Returns True if authenticated, False otherwise.
    """
    if is_authenticated():
        return True
    
    st.warning(f"🔒 Please log in to access {feature_name}")
    render_login_button()
    return False


def require_paid(feature_name: str = "this feature") -> bool:
    """
    Check if user has paid access, show upgrade prompt if not.
    Returns True if paid, False otherwise.
    """
    if not require_login(feature_name):
        return False
    
    if is_paid_user():
        return True
    
    st.warning(f"⭐ {feature_name} requires a premium subscription")
    render_upgrade_button()
    return False


def render_login_button() -> None:
    """Render the login button using Replit Auth."""
    login_url = "/__replauthui/login"
    st.markdown(f"""
    <a href="{login_url}" target="_self">
        <button style="
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 12px 24px;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 8px;
            transition: transform 0.2s, box-shadow 0.2s;
        ">
            🔐 Sign in with Google
        </button>
    </a>
    """, unsafe_allow_html=True)


def render_logout_button() -> None:
    """Render the logout button."""
    logout_url = "/__replauthui/logout"
    st.markdown(f"""
    <a href="{logout_url}" target="_self" style="text-decoration: none;">
        <button style="
            background: #ef4444;
            color: white;
            padding: 6px 12px;
            border: none;
            border-radius: 4px;
            font-size: 12px;
            cursor: pointer;
        ">
            Logout
        </button>
    </a>
    """, unsafe_allow_html=True)


def render_upgrade_button() -> None:
    """Render the upgrade/subscribe button."""
    st.markdown("""
    <a href="?tab=upgrade" target="_self">
        <button style="
            background: linear-gradient(135deg, #f59e0b 0%, #ef4444 100%);
            color: white;
            padding: 12px 24px;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 8px;
        ">
            ⭐ Upgrade to Premium
        </button>
    </a>
    """, unsafe_allow_html=True)


def is_auth_available() -> bool:
    """Check if Replit Auth is properly configured and available."""
    return False


def render_user_sidebar() -> None:
    """Render user info in sidebar."""
    if not is_auth_available():
        st.info("🔐 User accounts coming soon!")
        st.caption("All features are currently free and open.")
        return
    
    user = get_current_user()
    
    if user:
        col1, col2 = st.columns([1, 3])
        with col1:
            if user.get('profile_image'):
                st.image(user['profile_image'], width=40)
            else:
                st.markdown("👤")
        with col2:
            st.markdown(f"**{user['name']}**")
            role = st.session_state.get('user_role', UserRole.FREE)
            if role == UserRole.ADMIN:
                st.caption("🛡️ Admin")
            elif role == UserRole.PAID:
                st.caption("⭐ Premium")
            else:
                st.caption("Free tier")
        
        render_logout_button()
    else:
        st.markdown("**Not logged in**")
        render_login_button()
