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
    
    SIMPLIFIED: All authenticated users can access the app.
    Feature-level restrictions are handled by the token system.
    """
    if is_dev_mode():
        return True
    
    user = get_replit_user()
    if not user:
        return False
    
    try:
        from utils.access_control import get_user_access_level, log_session
        
        access_level = get_user_access_level(user)
        log_session(user.get('id', ''), user.get('name', ''), access_level)
        st.session_state['access_level'] = access_level.value
    except Exception:
        st.session_state['access_level'] = 'free'
    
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
            <a href="/__replauth" class="replit-login-btn">
                🚀 Login with Replit
            </a>
        </div>
        """
        st.markdown(login_html, unsafe_allow_html=True)


def render_user_menu():
    """Render user info in sidebar if logged in, or login/signup buttons if not."""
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
            
            st.markdown("""
            <div style="text-align: center; margin-top: 10px;">
                <a href="/__replauth/logout" style="
                    display: inline-block;
                    background: linear-gradient(135deg, #333, #444);
                    color: #e0e0e0;
                    padding: 8px 20px;
                    font-size: 0.9rem;
                    font-weight: bold;
                    border-radius: 6px;
                    text-decoration: none;
                    border: 1px solid #555;
                ">🚪 Logout</a>
            </div>
            """, unsafe_allow_html=True)
    else:
        with st.sidebar:
            st.markdown("---")
            st.markdown("""
            <div style="
                background: linear-gradient(135deg, #1a1a1a, #2a2a2a);
                border: 1px solid #555;
                border-radius: 8px;
                padding: 15px;
                text-align: center;
            ">
                <div style="color: #e0e0e0; font-weight: bold; margin-bottom: 10px;">👤 Not logged in</div>
                <div style="display: flex; gap: 10px; justify-content: center; flex-wrap: wrap;">
                    <a href="/__replauth" style="
                        display: inline-block;
                        background: #9933ff;
                        color: #ffffff;
                        padding: 10px 18px;
                        font-size: 0.95rem;
                        font-weight: 700;
                        border-radius: 6px;
                        text-decoration: none;
                        text-shadow: 0 1px 2px rgba(0,0,0,0.3);
                        box-shadow: 0 2px 8px rgba(153, 51, 255, 0.4);
                    ">🔑 Login</a>
                    <a href="/__replauth" style="
                        display: inline-block;
                        background: #00cc66;
                        color: #ffffff;
                        padding: 10px 18px;
                        font-size: 0.95rem;
                        font-weight: 700;
                        border-radius: 6px;
                        text-decoration: none;
                        text-shadow: 0 1px 2px rgba(0,0,0,0.3);
                        box-shadow: 0 2px 8px rgba(0, 204, 102, 0.4);
                    ">✨ Sign Up</a>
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
        <h2 style="color: #ff6600;">🔒 Local Pro Access Required</h2>
        <p style="color: #e0e0e0;">
            Hi <strong>{user_name}</strong>! PreMarketML is a powerful AI-powered stock analysis tool 
            designed to run on your own hardware for maximum performance and privacy.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #0a1a0a, #1a2a1a);
        border: 1px solid #00ff88;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem auto;
        max-width: 700px;
    ">
        <h3 style="color: #00ff88; margin-bottom: 1rem;">How It Works</h3>
        <div style="display: flex; gap: 1rem; flex-wrap: wrap;">
            <div style="flex: 1; min-width: 200px; text-align: center; padding: 1rem;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">1️⃣</div>
                <div style="color: #00ff88; font-weight: bold;">Subscribe</div>
                <div style="color: #b0b0b0; font-size: 0.9rem;">$29/month for full access</div>
            </div>
            <div style="flex: 1; min-width: 200px; text-align: center; padding: 1rem;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">2️⃣</div>
                <div style="color: #00ff88; font-weight: bold;">Download</div>
                <div style="color: #b0b0b0; font-size: 0.9rem;">Get the app for your hardware</div>
            </div>
            <div style="flex: 1; min-width: 200px; text-align: center; padding: 1rem;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">3️⃣</div>
                <div style="color: #00ff88; font-weight: bold;">Run Locally</div>
                <div style="color: #b0b0b0; font-size: 0.9rem;">Full GPU power, 100% private</div>
            </div>
        </div>
        <p style="color: #888; font-size: 0.85rem; text-align: center; margin-top: 1rem;">
            Requires NVIDIA GPU (DGX Spark, RTX 3000+, or any CUDA-capable card). 
            CPU-only mode available with reduced performance.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    try:
        from utils.stripe_manager import render_subscription_ui
        render_subscription_ui()
    except ImportError:
        st.info("Subscription system is being set up. Please check back later.")


def render_onboarding_checklist():
    """Show onboarding checklist for new paid subscribers."""
    st.markdown("""
    <style>
        .onboarding-card {
            background: linear-gradient(135deg, #1a1a2e, #0a1a3e);
            border: 2px solid #00ff88;
            border-radius: 16px;
            padding: 2rem;
            margin: 1rem 0;
        }
        .onboarding-title {
            color: #00ff88;
            font-size: 1.5rem;
            font-weight: bold;
            margin-bottom: 1rem;
        }
        .onboarding-step {
            background: rgba(0, 255, 136, 0.1);
            border-left: 4px solid #00ff88;
            padding: 1rem;
            margin: 0.75rem 0;
            border-radius: 0 8px 8px 0;
        }
        .step-number {
            display: inline-block;
            background: #00ff88;
            color: black;
            width: 28px;
            height: 28px;
            border-radius: 50%;
            text-align: center;
            line-height: 28px;
            font-weight: bold;
            margin-right: 0.75rem;
        }
        .step-title {
            color: #00ff88;
            font-weight: bold;
            font-size: 1.1rem;
        }
        .step-desc {
            color: #b0b0b0;
            margin-top: 0.5rem;
            padding-left: 2.5rem;
        }
    </style>
    """, unsafe_allow_html=True)
    
    with st.expander("📋 Getting Started Checklist", expanded=False):
        st.markdown("""
        <div class="onboarding-card">
            <div class="onboarding-title">Welcome to PreMarketML Local Pro!</div>
            <p style="color: #e0e0e0; margin-bottom: 1.5rem;">
                Follow these steps to get the full experience on your own hardware:
            </p>
            
            <div class="onboarding-step">
                <span class="step-number">1</span>
                <span class="step-title">System Requirements</span>
                <div class="step-desc">
                    <strong>Recommended:</strong> NVIDIA DGX Spark GB10 or RTX 3080+ with 12GB+ VRAM<br>
                    <strong>Minimum:</strong> Any NVIDIA GPU with CUDA support, 8GB+ RAM<br>
                    <strong>Software:</strong> Python 3.10+, CUDA 12.0+, Ollama (for AI agents)
                </div>
            </div>
            
            <div class="onboarding-step">
                <span class="step-number">2</span>
                <span class="step-title">Clone the Repository</span>
                <div class="step-desc">
                    <code style="background: #1a1a1a; padding: 4px 8px; border-radius: 4px;">
                        git clone https://github.com/danquevas/premarketml.git
                    </code><br>
                    Or download the ZIP from your account dashboard.
                </div>
            </div>
            
            <div class="onboarding-step">
                <span class="step-number">3</span>
                <span class="step-title">Install Dependencies</span>
                <div class="step-desc">
                    <code style="background: #1a1a1a; padding: 4px 8px; border-radius: 4px;">
                        pip install -r requirements.txt
                    </code><br>
                    This installs TensorFlow, PyTorch, YOLOv8, and all analysis libraries.
                </div>
            </div>
            
            <div class="onboarding-step">
                <span class="step-number">4</span>
                <span class="step-title">Install Ollama (for AI Agents)</span>
                <div class="step-desc">
                    Download from <a href="https://ollama.ai" style="color: #00ffff;">ollama.ai</a><br>
                    Then run: <code style="background: #1a1a1a; padding: 4px 8px; border-radius: 4px;">
                        ollama pull qwen3:8b
                    </code>
                </div>
            </div>
            
            <div class="onboarding-step">
                <span class="step-number">5</span>
                <span class="step-title">Launch the App</span>
                <div class="step-desc">
                    <code style="background: #1a1a1a; padding: 4px 8px; border-radius: 4px;">
                        streamlit run app.py --server.port 5000
                    </code><br>
                    Open <a href="http://localhost:5000" style="color: #00ffff;">localhost:5000</a> in your browser.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.info("Need help? Contact support@premarketml.com or check the documentation.")
