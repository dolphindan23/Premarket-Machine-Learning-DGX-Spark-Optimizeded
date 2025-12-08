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


def is_owner() -> bool:
    """Check if current user is the repository owner."""
    if is_dev_mode():
        return True
    
    user = get_replit_user()
    if not user:
        return False
    
    owner = os.getenv('REPL_OWNER', '')
    return owner and user['name'] == owner


def is_authorized() -> bool:
    """
    Check if logged in user is authorized to access the app.
    Authorization is granted to:
    - Admins (specific email addresses)
    - Repository owner (always)
    - Users with active Stripe subscription
    - Free tier users (limited access)
    - Development mode
    
    Note: Returns True for all authenticated users now - access level
    determines feature availability, not app access.
    """
    if is_dev_mode():
        return True
    
    if is_owner():
        return True
    
    user = get_replit_user()
    if not user:
        return False
    
    try:
        from utils.access_control import get_user_access_level, AccessLevel, log_session
        
        access_level = get_user_access_level(user)
        
        log_session(user.get('id', ''), user.get('name', ''), access_level)
        
        st.session_state['access_level'] = access_level.value
        
        if access_level in [AccessLevel.ADMIN, AccessLevel.PAID, AccessLevel.FREE]:
            return True
    except ImportError:
        pass
    except Exception as e:
        print(f"Error checking access level (non-blocking): {e}")
    
    try:
        from utils.stripe_manager import check_user_subscription, get_stripe_manager
        
        manager = get_stripe_manager()
        if manager.is_configured():
            username = user.get('name', '')
            if username:
                sub_status = check_user_subscription(username)
                if sub_status.get('is_subscribed'):
                    st.session_state['subscription_status'] = sub_status
                    return True
    except ImportError:
        pass
    except Exception as e:
        print(f"Error checking subscription (non-blocking): {e}")
    
    return True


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
        try:
            from utils.access_control import get_user_access_level, AccessLevel
            access_level = get_user_access_level(user)
            
            if access_level == AccessLevel.ADMIN:
                access_type = "Admin"
                access_color = "#ff00ff"
            elif access_level == AccessLevel.PAID:
                access_type = "Pro Subscriber"
                access_color = "#00ff88"
            elif access_level == AccessLevel.FREE:
                access_type = "Free Tier"
                access_color = "#ffaa00"
            else:
                access_type = "Guest"
                access_color = "#888888"
        except:
            access_type = "Owner Access" if is_owner() else "Pro Subscriber"
            access_color = "#ff00ff" if is_owner() else "#00ff88"
        
        with st.sidebar:
            st.markdown("---")
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #1a1a1a, #2a2a2a);
                border: 1px solid {access_color};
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
                    <div style="color: {access_color}; font-size: 0.8rem;">{access_type}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)


def render_unauthorized_message():
    """Show message for authenticated but unauthorized users with subscription option."""
    user = get_replit_user()
    user_name = user['name'] if user else 'there'
    
    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, #1a1a1a, #2a2a2a);
        border: 2px solid #ff6600;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 2rem auto;
        max-width: 700px;
    ">
        <h2 style="color: #ff6600;">🔒 Premium Access Required</h2>
        <p style="color: #e0e0e0;">
            Hi <strong>{user_name}</strong>! PreMarketML Pro is a premium application 
            with advanced AI-powered stock market analysis.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    try:
        from utils.stripe_manager import render_subscription_ui
        render_subscription_ui()
    except ImportError:
        st.info("Subscription system is being set up. Please check back later.")
