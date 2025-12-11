"""
Replit Authentication for Streamlit

Provides user authentication via Replit's built-in auth system.
Users log in with their Replit account.
"""

import streamlit as st
from typing import Optional, Dict

def get_user_info() -> Optional[Dict[str, str]]:
    """
    Get the current Replit user info from request headers.
    
    Returns:
        Dictionary with user_id, username, and roles if authenticated,
        None if not authenticated.
    """
    try:
        headers = st.context.headers
        
        if headers:
            user_id = headers.get('X-Replit-User-Id')
            user_name = headers.get('X-Replit-User-Name')
            user_roles = headers.get('X-Replit-User-Roles', '')
            profile_image = headers.get('X-Replit-User-Profile-Image', '')
            
            if user_id:
                return {
                    'user_id': user_id,
                    'username': user_name,
                    'roles': user_roles,
                    'profile_image': profile_image
                }
    except Exception:
        pass
    
    return None


def is_authenticated() -> bool:
    """Check if a user is currently authenticated."""
    return get_user_info() is not None


def require_auth() -> Optional[Dict[str, str]]:
    """
    Require authentication to access the app.
    Shows login button if not authenticated.
    
    Returns:
        User info dict if authenticated, None if not (and shows login UI).
    """
    user = get_user_info()
    
    if user:
        return user
    
    st.warning("Please log in to access this app")
    render_login_button()
    return None


def render_login_button():
    """Render the Replit login button as a styled link."""
    st.markdown("""
        <a href="/__replauthlogin" target="_self" style="
            display: inline-block;
            padding: 8px 16px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            text-decoration: none;
            border-radius: 6px;
            font-size: 14px;
            font-weight: 500;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        ">🔐 Log in with Replit</a>
    """, unsafe_allow_html=True)


def render_user_info(user: Dict[str, str], show_logout: bool = True):
    """
    Render user info in the sidebar.
    
    Args:
        user: User info dictionary from get_user_info()
        show_logout: Whether to show logout button
    """
    col1, col2 = st.columns([1, 3])
    
    with col1:
        if user.get('profile_image'):
            st.image(user['profile_image'], width=40)
        else:
            st.markdown("👤")
    
    with col2:
        st.markdown(f"**{user['username']}**")
    
    if show_logout:
        st.markdown("""
            <a href="/__replauthlogout" style="
                display: inline-block;
                padding: 4px 12px;
                background: #333;
                color: white;
                text-decoration: none;
                border-radius: 4px;
                font-size: 12px;
            ">Log out</a>
        """, unsafe_allow_html=True)


def get_username() -> Optional[str]:
    """Get the current user's username, or None if not logged in."""
    user = get_user_info()
    return user['username'] if user else None


def get_user_id() -> Optional[str]:
    """Get the current user's ID, or None if not logged in."""
    user = get_user_info()
    return user['user_id'] if user else None
