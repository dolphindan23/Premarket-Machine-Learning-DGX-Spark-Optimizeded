import streamlit as st
import streamlit_authenticator as stauth
from utils.database import Database

class Auth:
    def __init__(self):
        self.db = Database()
        
    def init_session_state(self):
        """Initialize authentication session state"""
        if 'authentication_status' not in st.session_state:
            st.session_state['authentication_status'] = None
        if 'username' not in st.session_state:
            st.session_state['username'] = None
        if 'user_id' not in st.session_state:
            st.session_state['user_id'] = None
        if 'user_data' not in st.session_state:
            st.session_state['user_data'] = None
    
    def login_form(self):
        """Display login/signup form"""
        self.init_session_state()
        
        if st.session_state['authentication_status']:
            return True
        
        tab1, tab2 = st.tabs(["Login", "Sign Up"])
        
        with tab1:
            st.markdown("### 🔐 Login to Your Account")
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submit = st.form_submit_button("Login", use_container_width=True)
                
                if submit:
                    if username and password:
                        user_data = self.db.get_or_create_user(
                            user_id=username,
                            username=username
                        )
                        
                        st.session_state['authentication_status'] = True
                        st.session_state['username'] = username
                        st.session_state['user_id'] = username
                        st.session_state['user_data'] = user_data
                        st.success("✓ Login successful!")
                        st.rerun()
                    else:
                        st.error("Please enter both username and password")
        
        with tab2:
            st.markdown("### 📝 Create New Account")
            with st.form("signup_form"):
                new_username = st.text_input("Choose Username")
                new_email = st.text_input("Email Address")
                new_password = st.text_input("Choose Password", type="password")
                confirm_password = st.text_input("Confirm Password", type="password")
                submit_signup = st.form_submit_button("Create Account", use_container_width=True)
                
                if submit_signup:
                    if not all([new_username, new_email, new_password, confirm_password]):
                        st.error("Please fill in all fields")
                    elif new_password != confirm_password:
                        st.error("Passwords do not match")
                    else:
                        user_data = self.db.get_or_create_user(
                            user_id=new_username,
                            email=new_email,
                            username=new_username
                        )
                        
                        st.session_state['authentication_status'] = True
                        st.session_state['username'] = new_username
                        st.session_state['user_id'] = new_username
                        st.session_state['user_data'] = user_data
                        st.success("✓ Account created successfully!")
                        st.rerun()
        
        return False
    
    def logout(self):
        """Logout current user"""
        st.session_state['authentication_status'] = None
        st.session_state['username'] = None
        st.session_state['user_id'] = None
        st.session_state['user_data'] = None
        st.rerun()
    
    def require_auth(self):
        """Require authentication to access content"""
        self.init_session_state()
        
        if not st.session_state['authentication_status']:
            st.warning("🔒 Please login to access this feature")
            self.login_form()
            st.stop()
        
        return True
    
    def get_current_user(self):
        """Get current logged in user data"""
        if st.session_state.get('user_id'):
            return self.db.get_or_create_user(st.session_state['user_id'])
        return None
