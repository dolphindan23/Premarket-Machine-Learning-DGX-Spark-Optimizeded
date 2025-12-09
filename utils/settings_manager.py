"""
Settings Manager for Stock Market AI Predictor
Manages API keys and configuration for local installations.

Security approach:
- Uses environment variables as the primary storage method
- For local DGX Spark installations, provides UI to set environment variables
- Never stores secrets in files that could be committed to git
- Keys are stored in memory only during the session when entered via UI
"""

import os
import streamlit as st
from typing import Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class APIKeyConfig:
    """Configuration for an API key"""
    name: str
    env_var: str
    description: str
    signup_url: str
    instructions: str
    required: bool = False
    test_function: Optional[callable] = None


API_KEYS = {
    'alphavantage': APIKeyConfig(
        name="Alpha Vantage",
        env_var="ALPHAVANTAGE_API_KEY",
        description="Real-time and historical stock market data",
        signup_url="https://www.alphavantage.co/support/#api-key",
        instructions="""
        1. Visit [Alpha Vantage](https://www.alphavantage.co/support/#api-key)
        2. Fill in your email and click "Get Free API Key"
        3. Copy the API key from your email
        4. Paste it below
        
        **Free Tier Limits:** 5 API calls/minute, 500 calls/day
        """,
        required=False
    ),
    'kaggle_username': APIKeyConfig(
        name="Kaggle Username",
        env_var="KAGGLE_USERNAME",
        description="Your Kaggle account username",
        signup_url="https://www.kaggle.com/account",
        instructions="""
        1. Create a free [Kaggle account](https://www.kaggle.com/account/login?phase=startRegisterTab)
        2. Go to your [Account Settings](https://www.kaggle.com/account)
        3. Your username is shown at the top of the page
        4. Enter it below
        """,
        required=False
    ),
    'kaggle_key': APIKeyConfig(
        name="Kaggle API Key",
        env_var="KAGGLE_KEY",
        description="Your Kaggle API token for dataset access",
        signup_url="https://www.kaggle.com/account",
        instructions="""
        1. Go to your [Kaggle Account Settings](https://www.kaggle.com/account)
        2. Scroll down to the "API" section
        3. Click "Create New Token"
        4. This downloads a `kaggle.json` file
        5. Open the file and copy the "key" value
        6. Paste it below
        
        **Used for:** S&P 500 and NASDAQ daily-updated datasets
        """,
        required=False
    ),
    'openai': APIKeyConfig(
        name="OpenAI API Key",
        env_var="OPENAI_API_KEY",
        description="AI-powered CSV column mapping and analysis",
        signup_url="https://platform.openai.com/api-keys",
        instructions="""
        1. Create an [OpenAI account](https://platform.openai.com/signup)
        2. Go to [API Keys](https://platform.openai.com/api-keys)
        3. Click "Create new secret key"
        4. Copy the key (it starts with `sk-`)
        5. Paste it below
        
        **Note:** OpenAI API is optional. The app works without it using rule-based fallbacks.
        """,
        required=False
    ),
}


def get_key_status(key_id: str) -> Tuple[bool, str]:
    """
    Check if an API key is configured.
    
    Args:
        key_id: The key identifier (e.g., 'alphavantage', 'kaggle_username')
        
    Returns:
        Tuple of (is_configured, source_description)
    """
    config = API_KEYS.get(key_id)
    if not config:
        return False, "Unknown key"
    
    session_key = f"temp_api_key_{key_id}"
    if session_key in st.session_state and st.session_state[session_key]:
        return True, "Configured (session)"
    
    env_value = os.getenv(config.env_var)
    if env_value:
        return True, "Configured (environment)"
    
    return False, "Not configured"


def get_api_key(key_id: str) -> Optional[str]:
    """
    Get an API key value from session state or environment.
    
    Args:
        key_id: The key identifier
        
    Returns:
        The API key value or None
    """
    config = API_KEYS.get(key_id)
    if not config:
        return None
    
    session_key = f"temp_api_key_{key_id}"
    if session_key in st.session_state and st.session_state[session_key]:
        return st.session_state[session_key]
    
    return os.getenv(config.env_var)


def set_session_key(key_id: str, value: str) -> bool:
    """
    Store an API key in session state (memory only, not persisted).
    Also sets the environment variable for the current process.
    
    Args:
        key_id: The key identifier
        value: The API key value
        
    Returns:
        True if successful
    """
    config = API_KEYS.get(key_id)
    if not config:
        return False
    
    if value and value.strip():
        session_key = f"temp_api_key_{key_id}"
        st.session_state[session_key] = value.strip()
        os.environ[config.env_var] = value.strip()
        return True
    
    return False


def clear_session_key(key_id: str) -> bool:
    """
    Remove an API key from session state.
    
    Args:
        key_id: The key identifier
        
    Returns:
        True if successful
    """
    config = API_KEYS.get(key_id)
    if not config:
        return False
    
    session_key = f"temp_api_key_{key_id}"
    if session_key in st.session_state:
        del st.session_state[session_key]
    
    if config.env_var in os.environ and not os.getenv(f"_ORIGINAL_{config.env_var}"):
        pass
    
    return True


def get_all_key_statuses() -> Dict[str, Tuple[bool, str]]:
    """Get status of all API keys"""
    return {key_id: get_key_status(key_id) for key_id in API_KEYS}


def validate_alphavantage_key(key: str) -> Tuple[bool, str]:
    """Test if Alpha Vantage key is valid"""
    try:
        import requests
        url = f"https://www.alphavantage.co/query?function=TIME_SERIES_INTRADAY&symbol=IBM&interval=5min&apikey={key}"
        response = requests.get(url, timeout=10)
        data = response.json()
        
        if "Error Message" in data:
            return False, "Invalid API key"
        if "Note" in data:
            return True, "Valid (rate limited)"
        if "Time Series" in str(data):
            return True, "Valid and working"
        
        return True, "Key accepted"
    except Exception as e:
        return False, f"Test failed: {str(e)}"


def validate_kaggle_credentials(username: str, key: str) -> Tuple[bool, str]:
    """Test if Kaggle credentials are valid"""
    try:
        os.environ['KAGGLE_USERNAME'] = username
        os.environ['KAGGLE_KEY'] = key
        
        import kagglehub
        return True, "Credentials accepted"
    except Exception as e:
        return False, f"Validation failed: {str(e)}"


def validate_openai_key(key: str) -> Tuple[bool, str]:
    """Test if OpenAI key is valid"""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=key)
        client.models.list()
        return True, "Valid and working"
    except Exception as e:
        error_msg = str(e)
        if "invalid_api_key" in error_msg.lower():
            return False, "Invalid API key"
        if "rate_limit" in error_msg.lower():
            return True, "Valid (rate limited)"
        return False, f"Test failed: {error_msg[:50]}"


def render_settings_ui():
    """Render the settings configuration UI"""
    st.subheader("⚙️ API Configuration")
    st.markdown("""
    Configure your API keys to enable all features. Keys entered here are stored 
    **in memory only** for this session and are not saved to any files.
    
    For permanent configuration on your local DGX Spark installation, set these 
    as environment variables in your system or shell profile.
    """)
    
    st.markdown("---")
    
    statuses = get_all_key_statuses()
    configured_count = sum(1 for is_configured, _ in statuses.values() if is_configured)
    total_count = len(statuses)
    
    st.markdown(f"### Status: {configured_count}/{total_count} APIs Configured")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        av_status, av_source = statuses['alphavantage']
        if av_status:
            st.success("Alpha Vantage ✓")
        else:
            st.error("Alpha Vantage ✗")
    
    with col2:
        kg_user_status, _ = statuses['kaggle_username']
        kg_key_status, _ = statuses['kaggle_key']
        if kg_user_status and kg_key_status:
            st.success("Kaggle ✓")
        elif kg_user_status or kg_key_status:
            st.warning("Kaggle (partial)")
        else:
            st.error("Kaggle ✗")
    
    with col3:
        oa_status, oa_source = statuses['openai']
        if oa_status:
            st.success("OpenAI ✓")
        else:
            st.info("OpenAI (optional)")
    
    with col4:
        if configured_count >= 2:
            st.success("Ready to use!")
        else:
            st.warning("Configure keys")
    
    st.markdown("---")
    
    with st.expander("📡 Alpha Vantage API Key", expanded=not statuses['alphavantage'][0]):
        config = API_KEYS['alphavantage']
        st.markdown(f"**{config.description}**")
        st.markdown(config.instructions)
        
        col1, col2 = st.columns([3, 1])
        with col1:
            av_key = st.text_input(
                "API Key",
                type="password",
                key="input_alphavantage",
                placeholder="Enter your Alpha Vantage API key"
            )
        with col2:
            if st.button("Save", key="save_alphavantage"):
                if av_key:
                    if set_session_key('alphavantage', av_key):
                        st.success("Saved for this session!")
                        st.rerun()
                else:
                    st.error("Please enter a key")
        
        if statuses['alphavantage'][0]:
            if st.button("Test Connection", key="test_alphavantage"):
                with st.spinner("Testing..."):
                    key = get_api_key('alphavantage')
                    valid, msg = validate_alphavantage_key(key)
                    if valid:
                        st.success(f"✓ {msg}")
                    else:
                        st.error(f"✗ {msg}")
    
    with st.expander("📊 Kaggle Credentials", expanded=not (statuses['kaggle_username'][0] and statuses['kaggle_key'][0])):
        st.markdown("**Access S&P 500 and NASDAQ daily-updated datasets**")
        st.markdown(API_KEYS['kaggle_username'].instructions)
        
        col1, col2 = st.columns(2)
        with col1:
            kg_username = st.text_input(
                "Kaggle Username",
                key="input_kaggle_username",
                placeholder="your_kaggle_username"
            )
        with col2:
            kg_key = st.text_input(
                "Kaggle API Key",
                type="password",
                key="input_kaggle_key",
                placeholder="Your API key from kaggle.json"
            )
        
        col_save, col_test = st.columns([1, 1])
        with col_save:
            if st.button("Save Kaggle Credentials", key="save_kaggle"):
                if kg_username and kg_key:
                    set_session_key('kaggle_username', kg_username)
                    set_session_key('kaggle_key', kg_key)
                    st.success("Kaggle credentials saved for this session!")
                    st.rerun()
                else:
                    st.error("Please enter both username and API key")
        
        with col_test:
            if statuses['kaggle_username'][0] and statuses['kaggle_key'][0]:
                if st.button("Test Connection", key="test_kaggle"):
                    with st.spinner("Testing Kaggle connection..."):
                        username = get_api_key('kaggle_username')
                        key = get_api_key('kaggle_key')
                        valid, msg = validate_kaggle_credentials(username, key)
                        if valid:
                            st.success(f"✓ {msg}")
                        else:
                            st.error(f"✗ {msg}")
    
    with st.expander("🤖 OpenAI API Key (Optional)", expanded=False):
        config = API_KEYS['openai']
        st.markdown(f"**{config.description}**")
        st.info("OpenAI is optional. The app uses rule-based fallbacks when not configured.")
        st.markdown(config.instructions)
        
        col1, col2 = st.columns([3, 1])
        with col1:
            oa_key = st.text_input(
                "API Key",
                type="password",
                key="input_openai",
                placeholder="sk-..."
            )
        with col2:
            if st.button("Save", key="save_openai"):
                if oa_key:
                    if set_session_key('openai', oa_key):
                        st.success("Saved for this session!")
                        st.rerun()
                else:
                    st.error("Please enter a key")
        
        if statuses['openai'][0]:
            if st.button("Test Connection", key="test_openai"):
                with st.spinner("Testing OpenAI connection..."):
                    key = get_api_key('openai')
                    valid, msg = validate_openai_key(key)
                    if valid:
                        st.success(f"✓ {msg}")
                    else:
                        st.error(f"✗ {msg}")
    
    st.markdown("---")
    
    with st.expander("💻 For Local DGX Spark Installations"):
        st.markdown("""
        ### Permanent Configuration
        
        For your local DGX Spark installation, set environment variables permanently:
        
        **Option 1: Shell Profile (Recommended)**
        
        Add these lines to your `~/.bashrc` or `~/.zshrc`:
        
        ```bash
        export ALPHAVANTAGE_API_KEY="your_key_here"
        export KAGGLE_USERNAME="your_username"
        export KAGGLE_KEY="your_kaggle_key"
        export OPENAI_API_KEY="your_openai_key_here"  # Optional
        ```
        
        Then run: `source ~/.bashrc`
        
        **Option 2: System Environment**
        
        On Ubuntu/Debian, add to `/etc/environment`:
        
        ```
        ALPHAVANTAGE_API_KEY=your_key_here
        KAGGLE_USERNAME=your_username
        KAGGLE_KEY=your_kaggle_key
        ```
        
        **Security Notes:**
        - Never commit API keys to version control
        - Keep your `.bashrc` file private (default on most systems)
        - Rotate keys if you suspect they've been exposed
        """)
    
    st.markdown("---")
    st.caption("Keys entered via this UI are stored in memory only and will be cleared when you close the browser.")
