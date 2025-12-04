"""
Simple authentication module using Replit's built-in auth.
Only allows the owner account access to the full app.
"""

import os
import streamlit as st
from typing import Optional, Dict


def is_dev_mode() -> bool:
    """
    Check if running in development mode.
    In dev mode, we may bypass auth for easier testing.
    """
    replit_dev = os.getenv('REPLIT_DEV_DOMAIN', '')
    replit_deployment = os.getenv('REPLIT_DEPLOYMENT', '')
    
    if replit_deployment == '1':
        return False
    
    if replit_dev:
        return True
    
    return False


def get_replit_user() -> Optional[Dict[str, str]]:
    """
    Get the current Replit user from headers.
    Returns None if not logged in via Replit or headers unavailable.
    """
    try:
        headers = st.context.headers
        if headers is None:
            return None
            
        user_id = headers.get('X-Replit-User-Id', '')
        user_name = headers.get('X-Replit-User-Name', '')
        
        if user_id and user_name:
            return {
                'id': user_id,
                'name': user_name,
                'profile_image': headers.get('X-Replit-User-Profile-Image', ''),
                'roles': headers.get('X-Replit-User-Roles', ''),
            }
    except Exception as e:
        pass
    
    return None


def is_authenticated() -> bool:
    """Check if user is logged in via Replit or in dev mode."""
    if is_dev_mode():
        return True
    
    user = get_replit_user()
    return user is not None


def is_authorized() -> bool:
    """Check if logged in user is the owner or in dev mode."""
    if is_dev_mode():
        return True
    
    user = get_replit_user()
    if not user:
        return False
    
    owner = os.getenv('REPL_OWNER', '')
    if owner and user['name'] == owner:
        return True
    
    return False


def get_current_user() -> Optional[Dict[str, str]]:
    """Get current user info if authenticated and authorized."""
    if is_authorized():
        return get_replit_user()
    return None


def render_login_button():
    """Render a Replit login button using Streamlit's native components."""
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #1a1a1a, #2a2a2a);
            border: 2px solid #ff00ff;
            border-radius: 16px;
            padding: 2rem;
            text-align: center;
            margin: 1rem 0;
        ">
            <h3 style="color: #ff00ff; margin-bottom: 1rem;">🔐 Login Required</h3>
            <p style="color: #e0e0e0; margin-bottom: 1.5rem;">
                Sign in with your Replit account to access the app.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        login_html = """
        <style>
            .replit-login-btn {
                display: inline-block;
                background: linear-gradient(135deg, #ff00ff, #00ffff);
                color: black;
                padding: 1rem 2rem;
                font-size: 1.1rem;
                font-weight: bold;
                border-radius: 8px;
                text-decoration: none;
                transition: all 0.3s ease;
            }
            .replit-login-btn:hover {
                transform: scale(1.05);
                box-shadow: 0 0 20px #ff00ff80;
            }
        </style>
        <div style="text-align: center;">
            <a href="/__replauthcallback" class="replit-login-btn">
                🚀 Login with Replit
            </a>
        </div>
        """
        st.markdown(login_html, unsafe_allow_html=True)


def render_user_menu():
    """Render user info in sidebar if logged in."""
    user = get_replit_user()
    
    if is_dev_mode() and not user:
        with st.sidebar:
            st.markdown("---")
            st.info("Development Mode - Auth bypassed")
        return
    
    if user:
        with st.sidebar:
            st.markdown("---")
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #1a1a1a, #2a2a2a);
                border: 1px solid #ff00ff;
                border-radius: 8px;
                padding: 10px;
                display: flex;
                align-items: center;
                gap: 10px;
            ">
                <div style="
                    width: 40px;
                    height: 40px;
                    border-radius: 50%;
                    background: linear-gradient(135deg, #ff00ff, #00ffff);
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    font-size: 1.2rem;
                ">U</div>
                <div>
                    <div style="color: #e0e0e0; font-weight: bold;">{user['name']}</div>
                    <div style="color: #ff00ff; font-size: 0.8rem;">Owner Access</div>
                </div>
            </div>
            """, unsafe_allow_html=True)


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
