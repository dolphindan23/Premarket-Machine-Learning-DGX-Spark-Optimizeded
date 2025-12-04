"""
Simple authentication module using Replit's built-in auth.
Only allows the owner account access to the full app.
"""

import os
import streamlit as st
from typing import Optional, Dict


AUTHORIZED_USERS = [
    os.getenv('REPL_OWNER', ''),
]


def get_replit_user() -> Optional[Dict[str, str]]:
    """
    Get the current Replit user from headers.
    Returns None if not logged in via Replit.
    """
    try:
        headers = st.context.headers
        user_id = headers.get('X-Replit-User-Id', '')
        user_name = headers.get('X-Replit-User-Name', '')
        
        if user_id and user_name:
            return {
                'id': user_id,
                'name': user_name,
                'profile_image': headers.get('X-Replit-User-Profile-Image', ''),
                'roles': headers.get('X-Replit-User-Roles', ''),
            }
    except Exception:
        pass
    
    return None


def is_authenticated() -> bool:
    """Check if user is logged in via Replit."""
    user = get_replit_user()
    return user is not None


def is_authorized() -> bool:
    """Check if logged in user is in the authorized list."""
    user = get_replit_user()
    if not user:
        return False
    
    owner = os.getenv('REPL_OWNER', '')
    if owner and user['name'] == owner:
        return True
    
    if user['name'] in AUTHORIZED_USERS:
        return True
    
    return False


def get_current_user() -> Optional[Dict[str, str]]:
    """Get current user info if authenticated and authorized."""
    if is_authorized():
        return get_replit_user()
    return None


def render_login_button():
    """Render a login button that triggers Replit auth."""
    st.markdown("""
    <div style="text-align: center; margin: 2rem 0;">
        <script>
            function login() {
                window.location.href = "/__replauthcallback?redirect=" + encodeURIComponent(window.location.href);
            }
        </script>
        <button onclick="login()" style="
            background: linear-gradient(135deg, #ff00ff, #00ffff);
            border: none;
            padding: 1rem 2rem;
            font-size: 1.2rem;
            font-weight: bold;
            color: black;
            border-radius: 8px;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        " onmouseover="this.style.transform='scale(1.05)'; this.style.boxShadow='0 0 20px #ff00ff80';"
           onmouseout="this.style.transform='scale(1)'; this.style.boxShadow='none';">
            🔐 Login with Replit
        </button>
    </div>
    """, unsafe_allow_html=True)


def render_user_menu():
    """Render user info in sidebar if logged in."""
    user = get_replit_user()
    if user:
        with st.sidebar:
            st.markdown("---")
            col1, col2 = st.columns([1, 3])
            with col1:
                if user.get('profile_image'):
                    st.image(user['profile_image'], width=40)
                else:
                    st.markdown("👤")
            with col2:
                st.markdown(f"**{user['name']}**")
                st.caption("Owner Access")


def render_unauthorized_message():
    """Show message for authenticated but unauthorized users."""
    user = get_replit_user()
    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, #1a1a1a, #2a2a2a);
        border: 2px solid #ff6600;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 2rem auto;
        max-width: 600px;
    ">
        <h2 style="color: #ff6600;">⚠️ Access Restricted</h2>
        <p style="color: #e0e0e0;">
            Hi <strong>{user['name'] if user else 'there'}</strong>! This app is currently in development 
            and only available to authorized users.
        </p>
        <p style="color: #888; font-size: 0.9rem;">
            Check back soon or contact the owner for access.
        </p>
    </div>
    """, unsafe_allow_html=True)
