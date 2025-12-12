"""
Simple Dev-Only Authentication
Single-user authentication for development/testing.
"""
import streamlit as st
import hashlib

DEV_USER = {
    "email": "danquevas@gmail.com",
    "password_hash": hashlib.sha256("danquevas".encode()).hexdigest()
}

def hash_password(password: str) -> str:
    """Hash password using SHA-256"""
    return hashlib.sha256(password.encode()).hexdigest()

def check_auth() -> bool:
    """Check if user is authenticated"""
    return st.session_state.get('authenticated', False)

def get_current_user() -> str:
    """Get current user email"""
    return st.session_state.get('user_email', '')

def login(email: str, password: str) -> bool:
    """Attempt login with email and password"""
    if email.lower() == DEV_USER["email"] and hash_password(password) == DEV_USER["password_hash"]:
        st.session_state.authenticated = True
        st.session_state.user_email = email.lower()
        return True
    return False

def logout():
    """Log out current user"""
    st.session_state.authenticated = False
    st.session_state.user_email = ''

def render_login_page():
    """Render the login page"""
    st.markdown("""
    <style>
    .login-container {
        max-width: 400px;
        margin: 100px auto;
        padding: 40px;
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 16px;
        border: 1px solid #0f3460;
        box-shadow: 0 20px 60px rgba(0,0,0,0.5);
    }
    </style>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("## 🔐 PreMarketML")
        st.markdown("##### Developer Access")
        st.markdown("---")
        
        email = st.text_input("Email", key="login_email", placeholder="Enter your email")
        password = st.text_input("Password", type="password", key="login_password", placeholder="Enter password")
        
        if st.button("🔓 Login", use_container_width=True, type="primary"):
            if login(email, password):
                st.success("✅ Welcome back!")
                st.rerun()
            else:
                st.error("❌ Invalid credentials")
        
        st.markdown("---")
        st.caption("🔒 Development mode - authorized users only")

def render_logout_button():
    """Render logout button in sidebar"""
    with st.sidebar:
        st.markdown("---")
        col1, col2 = st.columns([3, 1])
        with col1:
            st.caption(f"👤 {get_current_user()}")
        with col2:
            if st.button("🚪", help="Logout"):
                logout()
                st.rerun()

def require_auth(func):
    """Decorator to require authentication"""
    def wrapper(*args, **kwargs):
        if not check_auth():
            render_login_page()
            st.stop()
        return func(*args, **kwargs)
    return wrapper
