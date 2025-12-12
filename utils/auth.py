"""
User Authentication System
Handles registration, login, and payment status verification.
"""
import streamlit as st
from typing import Optional, Dict, Any

DEV_EMAIL = "danquevas@gmail.com"

def check_auth() -> bool:
    """Check if user is authenticated"""
    return st.session_state.get('authenticated', False)

def get_current_user() -> Optional[Dict[str, Any]]:
    """Get current user data"""
    return st.session_state.get('user_data')

def get_current_user_email() -> str:
    """Get current user email"""
    user = get_current_user()
    return user.get('email', '') if user else ''

def is_paid_user() -> bool:
    """Check if current user has paid"""
    user = get_current_user()
    if not user:
        return False
    if user.get('email') == DEV_EMAIL:
        return True
    return user.get('is_paid', False)

def is_dev_user() -> bool:
    """Check if current user is the developer"""
    user = get_current_user()
    return user.get('email') == DEV_EMAIL if user else False

def login(email: str, password: str) -> tuple[bool, str]:
    """Attempt login with email and password"""
    from utils.user_db import authenticate_user
    
    user = authenticate_user(email, password)
    if user:
        st.session_state.authenticated = True
        st.session_state.user_data = user
        return True, "Login successful"
    return False, "Invalid email or password"

def register(email: str, password: str) -> tuple[bool, str]:
    """Register a new user"""
    from utils.user_db import create_user, get_user_by_email
    
    if len(password) < 6:
        return False, "Password must be at least 6 characters"
    
    existing = get_user_by_email(email)
    if existing:
        return False, "Email already registered. Please login."
    
    user = create_user(email, password)
    if user:
        st.session_state.authenticated = True
        st.session_state.user_data = user
        return True, "Account created successfully"
    return False, "Error creating account"

def logout():
    """Log out current user"""
    st.session_state.authenticated = False
    st.session_state.user_data = None

def refresh_user_data():
    """Refresh user data from database (e.g., after payment)"""
    user = get_current_user()
    if user:
        from utils.user_db import get_user_by_id
        updated = get_user_by_id(user['id'])
        if updated:
            st.session_state.user_data = updated

def render_login_page():
    """Render the login/register page"""
    st.markdown("""
    <style>
    .auth-container {
        max-width: 450px;
        margin: 50px auto;
        padding: 30px;
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 16px;
        border: 1px solid #0f3460;
        box-shadow: 0 20px 60px rgba(0,0,0,0.5);
    }
    </style>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("## 📈 PreMarketML")
        st.markdown("##### AI Stock Market Predictions")
        st.markdown("---")
        
        tab_login, tab_register = st.tabs(["🔓 Login", "📝 Register"])
        
        with tab_login:
            email = st.text_input("Email", key="login_email", placeholder="your@email.com")
            password = st.text_input("Password", type="password", key="login_password", placeholder="Enter password")
            
            if st.button("Login", use_container_width=True, type="primary", key="btn_login"):
                if email and password:
                    success, message = login(email, password)
                    if success:
                        st.success(f"✅ {message}")
                        st.rerun()
                    else:
                        st.error(f"❌ {message}")
                else:
                    st.warning("Please enter email and password")
        
        with tab_register:
            reg_email = st.text_input("Email", key="reg_email", placeholder="your@email.com")
            reg_password = st.text_input("Password", type="password", key="reg_password", placeholder="Min 6 characters")
            reg_confirm = st.text_input("Confirm Password", type="password", key="reg_confirm", placeholder="Confirm password")
            
            if st.button("Create Account", use_container_width=True, type="primary", key="btn_register"):
                if reg_email and reg_password:
                    if reg_password != reg_confirm:
                        st.error("❌ Passwords don't match")
                    else:
                        success, message = register(reg_email, reg_password)
                        if success:
                            st.success(f"✅ {message}")
                            st.rerun()
                        else:
                            st.error(f"❌ {message}")
                else:
                    st.warning("Please fill all fields")
        
        st.markdown("---")
        st.caption("🔒 Secure authentication")

def render_user_status():
    """Render user status in sidebar"""
    user = get_current_user()
    if not user:
        return
    
    with st.sidebar:
        st.markdown("---")
        
        if is_paid_user():
            st.success(f"⭐ Pro User")
        else:
            st.warning("🔒 Free Account")
            if st.button("⬆️ Upgrade to Pro", use_container_width=True):
                st.session_state.show_upgrade = True
        
        col1, col2 = st.columns([3, 1])
        with col1:
            st.caption(f"👤 {user.get('email', '')}")
        with col2:
            if st.button("🚪", help="Logout"):
                logout()
                st.rerun()

def render_upgrade_modal():
    """Render upgrade to Pro modal"""
    if not st.session_state.get('show_upgrade'):
        return
    
    user = get_current_user()
    if not user:
        return
    
    with st.container():
        st.markdown("### ⬆️ Upgrade to PreMarketML Pro")
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Free Account")
            st.markdown("""
            - ✅ Basic stock data
            - ✅ Simple charts
            - ❌ AI Predictions
            - ❌ Pattern Detection
            - ❌ AI Agents
            - ❌ Full Reports
            """)
        
        with col2:
            st.markdown("#### ⭐ Pro Account - $49.99")
            st.markdown("""
            - ✅ All stock data
            - ✅ Advanced charts
            - ✅ **AI Predictions**
            - ✅ **Pattern Detection**
            - ✅ **AI Agents**
            - ✅ **Full Reports**
            """)
        
        st.markdown("---")
        
        if st.button("💳 Upgrade Now - $49.99", use_container_width=True, type="primary"):
            from utils.stripe_payments import create_checkout_session
            import os
            
            base_url = os.environ.get('REPLIT_DOMAINS', 'localhost:5000').split(',')[0]
            if not base_url.startswith('http'):
                base_url = f"https://{base_url}"
            
            success_url = f"{base_url}/?payment=success"
            cancel_url = f"{base_url}/?payment=cancelled"
            
            checkout_url = create_checkout_session(
                user['email'],
                user['id'],
                success_url,
                cancel_url
            )
            
            if checkout_url:
                st.markdown(f'<meta http-equiv="refresh" content="0;url={checkout_url}">', unsafe_allow_html=True)
                st.info("Redirecting to payment...")
            else:
                st.error("Error creating checkout session. Please try again.")
        
        if st.button("Cancel", use_container_width=True):
            st.session_state.show_upgrade = False
            st.rerun()

def handle_payment_callback():
    """Handle payment success/cancel callbacks"""
    import streamlit as st
    
    query_params = st.query_params
    payment_status = query_params.get('payment')
    
    if payment_status == 'success':
        refresh_user_data()
        if is_paid_user():
            st.success("🎉 Payment successful! Welcome to PreMarketML Pro!")
        else:
            st.info("⏳ Payment processing... Please refresh in a moment.")
        st.query_params.clear()
    elif payment_status == 'cancelled':
        st.warning("Payment cancelled.")
        st.query_params.clear()

def require_paid(feature_name: str = "this feature") -> bool:
    """Check if user has paid access. Returns True if allowed, False otherwise."""
    if is_paid_user():
        return True
    
    st.warning(f"⭐ **Pro Feature**: {feature_name} requires a Pro account.")
    if st.button(f"⬆️ Upgrade to unlock {feature_name}", key=f"upgrade_{feature_name}"):
        st.session_state.show_upgrade = True
        st.rerun()
    return False
