"""
OAuth authentication module for PreMarketML.
Supports Google, GitHub, and Reddit OAuth providers.
Uses streamlit-oauth for OAuth2 flow.
"""

import os
import streamlit as st
from streamlit_oauth import OAuth2Component
import requests
from typing import Optional, Dict, Any
from utils.database import create_or_get_user, get_user_subscription, check_subscription_access


GOOGLE_CLIENT_ID = os.getenv('GOOGLE_CLIENT_ID', '')
GOOGLE_CLIENT_SECRET = os.getenv('GOOGLE_CLIENT_SECRET', '')

GITHUB_CLIENT_ID = os.getenv('GITHUB_CLIENT_ID', '')
GITHUB_CLIENT_SECRET = os.getenv('GITHUB_CLIENT_SECRET', '')

REDDIT_CLIENT_ID = os.getenv('REDDIT_CLIENT_ID', '')
REDDIT_CLIENT_SECRET = os.getenv('REDDIT_CLIENT_SECRET', '')


def get_redirect_uri():
    """Get the OAuth redirect URI based on environment."""
    if os.getenv('REPLIT_DEV_DOMAIN'):
        return f"https://{os.getenv('REPLIT_DEV_DOMAIN')}/component/streamlit_oauth.authorize_button"
    return "http://localhost:5000/component/streamlit_oauth.authorize_button"


def init_session_state():
    """Initialize authentication session state."""
    if 'user' not in st.session_state:
        st.session_state.user = None
    if 'auth_token' not in st.session_state:
        st.session_state.auth_token = None
    if 'subscription' not in st.session_state:
        st.session_state.subscription = None


def is_logged_in() -> bool:
    """Check if user is logged in."""
    return st.session_state.get('user') is not None


def get_current_user() -> Optional[Dict[str, Any]]:
    """Get current logged in user."""
    return st.session_state.get('user')


def logout():
    """Log out current user."""
    st.session_state.user = None
    st.session_state.auth_token = None
    st.session_state.subscription = None
    st.rerun()


def fetch_google_user_info(access_token: str) -> Dict[str, Any]:
    """Fetch user info from Google."""
    response = requests.get(
        'https://www.googleapis.com/oauth2/v2/userinfo',
        headers={'Authorization': f'Bearer {access_token}'}
    )
    if response.status_code == 200:
        return response.json()
    return {}


def fetch_github_user_info(access_token: str) -> Dict[str, Any]:
    """Fetch user info from GitHub."""
    response = requests.get(
        'https://api.github.com/user',
        headers={
            'Authorization': f'Bearer {access_token}',
            'Accept': 'application/vnd.github.v3+json'
        }
    )
    if response.status_code == 200:
        user_data = response.json()
        if not user_data.get('email'):
            email_response = requests.get(
                'https://api.github.com/user/emails',
                headers={
                    'Authorization': f'Bearer {access_token}',
                    'Accept': 'application/vnd.github.v3+json'
                }
            )
            if email_response.status_code == 200:
                emails = email_response.json()
                primary_email = next((e['email'] for e in emails if e['primary']), None)
                user_data['email'] = primary_email or (emails[0]['email'] if emails else None)
        return user_data
    return {}


def fetch_reddit_user_info(access_token: str) -> Dict[str, Any]:
    """Fetch user info from Reddit."""
    response = requests.get(
        'https://oauth.reddit.com/api/v1/me',
        headers={
            'Authorization': f'Bearer {access_token}',
            'User-Agent': 'PreMarketML/1.0'
        }
    )
    if response.status_code == 200:
        return response.json()
    return {}


def process_oauth_result(provider: str, result: Dict) -> Optional[Dict[str, Any]]:
    """Process OAuth result and create/get user."""
    if not result or 'token' not in result:
        return None
    
    token = result['token']
    access_token = token.get('access_token')
    
    if not access_token:
        return None
    
    user_info = {}
    
    if provider == 'google':
        user_info = fetch_google_user_info(access_token)
        email = user_info.get('email')
        name = user_info.get('name', email)
        avatar = user_info.get('picture')
        provider_id = user_info.get('id')
        
    elif provider == 'github':
        user_info = fetch_github_user_info(access_token)
        email = user_info.get('email') or f"{user_info.get('login')}@github.local"
        name = user_info.get('name') or user_info.get('login')
        avatar = user_info.get('avatar_url')
        provider_id = str(user_info.get('id'))
        
    elif provider == 'reddit':
        user_info = fetch_reddit_user_info(access_token)
        email = f"{user_info.get('name')}@reddit.local"
        name = user_info.get('name')
        avatar = user_info.get('icon_img', '').split('?')[0] if user_info.get('icon_img') else None
        provider_id = user_info.get('id')
    
    else:
        return None
    
    if not email or not provider_id:
        st.error("Could not retrieve user information from OAuth provider")
        return None
    
    try:
        user = create_or_get_user(
            email=email,
            name=name,
            provider=provider,
            provider_user_id=provider_id,
            avatar_url=avatar
        )
        
        st.session_state.user = user
        st.session_state.auth_token = token
        
        subscription = get_user_subscription(user['id'])
        st.session_state.subscription = subscription
        
        return user
    except Exception as e:
        st.error(f"Error creating user account: {str(e)}")
        return None


def render_login_buttons():
    """Render OAuth login buttons."""
    redirect_uri = get_redirect_uri()
    
    st.markdown("### Choose your login method")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET:
            google_oauth = OAuth2Component(
                client_id=GOOGLE_CLIENT_ID,
                client_secret=GOOGLE_CLIENT_SECRET,
                authorize_endpoint="https://accounts.google.com/o/oauth2/v2/auth",
                token_endpoint="https://oauth2.googleapis.com/token",
                refresh_token_endpoint="https://oauth2.googleapis.com/token",
                revoke_token_endpoint="https://oauth2.googleapis.com/revoke"
            )
            
            result = google_oauth.authorize_button(
                name="Login with Google",
                icon="https://www.google.com/favicon.ico",
                redirect_uri=redirect_uri,
                scope="openid email profile",
                use_container_width=True,
                key="google_oauth"
            )
            
            if result:
                user = process_oauth_result('google', result)
                if user:
                    st.rerun()
        else:
            st.button("🔑 Google Login", disabled=True, use_container_width=True, 
                     help="Google OAuth not configured")
    
    with col2:
        if GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET:
            github_oauth = OAuth2Component(
                client_id=GITHUB_CLIENT_ID,
                client_secret=GITHUB_CLIENT_SECRET,
                authorize_endpoint="https://github.com/login/oauth/authorize",
                token_endpoint="https://github.com/login/oauth/access_token",
                refresh_token_endpoint=None,
                revoke_token_endpoint=None
            )
            
            result = github_oauth.authorize_button(
                name="Login with GitHub",
                icon="https://github.githubassets.com/favicons/favicon.png",
                redirect_uri=redirect_uri,
                scope="user:email read:user",
                use_container_width=True,
                key="github_oauth"
            )
            
            if result:
                user = process_oauth_result('github', result)
                if user:
                    st.rerun()
        else:
            st.button("🐙 GitHub Login", disabled=True, use_container_width=True,
                     help="GitHub OAuth not configured")
    
    with col3:
        if REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET:
            reddit_oauth = OAuth2Component(
                client_id=REDDIT_CLIENT_ID,
                client_secret=REDDIT_CLIENT_SECRET,
                authorize_endpoint="https://www.reddit.com/api/v1/authorize",
                token_endpoint="https://www.reddit.com/api/v1/access_token",
                refresh_token_endpoint="https://www.reddit.com/api/v1/access_token",
                revoke_token_endpoint="https://www.reddit.com/api/v1/revoke_token"
            )
            
            result = reddit_oauth.authorize_button(
                name="Login with Reddit",
                icon="https://www.reddit.com/favicon.ico",
                redirect_uri=redirect_uri,
                scope="identity",
                use_container_width=True,
                key="reddit_oauth",
                extras_params={"duration": "permanent"}
            )
            
            if result:
                user = process_oauth_result('reddit', result)
                if user:
                    st.rerun()
        else:
            st.button("🤖 Reddit Login", disabled=True, use_container_width=True,
                     help="Reddit OAuth not configured")
    
    all_disabled = not (GOOGLE_CLIENT_ID or GITHUB_CLIENT_ID or REDDIT_CLIENT_ID)
    if all_disabled:
        st.warning("⚠️ OAuth providers not configured. Please set up API credentials in Settings.")


def render_user_menu():
    """Render user menu in sidebar when logged in."""
    user = get_current_user()
    if not user:
        return
    
    with st.sidebar:
        st.markdown("---")
        st.markdown("### 👤 Account")
        
        col1, col2 = st.columns([1, 3])
        with col1:
            if user.get('avatar_url'):
                st.image(user['avatar_url'], width=40)
            else:
                st.markdown("👤")
        with col2:
            st.markdown(f"**{user.get('name', 'User')}**")
            st.caption(user.get('email', ''))
        
        subscription = st.session_state.get('subscription')
        if subscription:
            tier = subscription.get('tier', 'free_trial')
            status = subscription.get('status', 'unknown')
            
            tier_labels = {
                'free_trial': '🎁 Free Trial',
                'weekly': '📅 Weekly',
                'monthly': '📆 Monthly',
                'yearly': '🎯 Annual'
            }
            
            st.markdown(f"**Plan:** {tier_labels.get(tier, tier)}")
            
            if tier == 'free_trial' and subscription.get('trial_ends_at'):
                from datetime import datetime
                ends_at = subscription['trial_ends_at']
                if hasattr(ends_at, 'replace'):
                    ends_at = ends_at.replace(tzinfo=None)
                remaining = ends_at - datetime.utcnow()
                hours = int(remaining.total_seconds() // 3600)
                minutes = int((remaining.total_seconds() % 3600) // 60)
                if remaining.total_seconds() > 0:
                    st.caption(f"⏰ {hours}h {minutes}m remaining")
                else:
                    st.caption("⚠️ Trial expired")
        
        if st.button("🚪 Logout", use_container_width=True):
            logout()
