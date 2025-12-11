import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import os
import io

from utils.csv_cleaner import CSVCleaner
from utils.data_viz import StockVisualizer
from utils.prediction_history_db import get_prediction_db
from tradingagents_integration.analysis_context import ContextManager
from utils.replit_auth import get_current_user, is_logged_in, render_auth_status, render_login_button
from utils.token_manager import TokenManager, TaskType, TOKEN_COSTS

SUPPORT_EMAIL = "cavemanlabs@outlook.com"

@st.cache_resource(show_spinner=False)
def get_cached_visualizer():
    """Cache the StockVisualizer singleton for fast tab switching"""
    return StockVisualizer()

@st.cache_resource(show_spinner=False)
def get_cached_trainer():
    """Cache the ModelTrainer - only loads TensorFlow when first called"""
    from utils.ml_trainer import ModelTrainer
    return ModelTrainer()

@st.cache_resource(show_spinner=False)
def get_cached_predictor():
    """Cache the StockPredictor - only loads when predictions are made"""
    from utils.predictor import StockPredictor
    return StockPredictor()

@st.cache_resource(show_spinner=False)
def get_cached_pattern_detector():
    """Cache the PatternDetector - only loads PyTorch/YOLOv8 when first called"""
    from utils.pattern_detector import PatternDetector
    return PatternDetector()

st.set_page_config(
    page_title="PreMarketML - AI Stock Predictions",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

TERMINAL_CSS = """
<style>
    /* === TERMINAL THEME: Black & Magenta (preserving red/green for stock data) === */
    
    /* Root variables for easy customization */
    :root {
        --neon-magenta: #ff00ff;
        --neon-cyan: #00ffff;
        --neon-yellow: #ffff00;
        --stock-green: #00ff41;
        --stock-red: #ff4444;
        --terminal-black: #0a0a0a;
        --terminal-dark: #1a1a1a;
        --terminal-gray: #2a2a2a;
        --text-light: #e0e0e0;
        --glow-magenta: 0 0 5px #ff00ff40;
        --glow-cyan: 0 0 5px #00ffff40;
    }
    
    /* Main container backgrounds */
    .stApp {
        background-color: var(--terminal-black) !important;
    }
    
    .main .block-container {
        background-color: var(--terminal-black) !important;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: var(--terminal-dark) !important;
        border-right: 1px solid var(--neon-magenta) !important;
    }
    
    section[data-testid="stSidebar"] .stMarkdown {
        color: var(--text-light) !important;
    }
    
    /* Headers with subtle glow */
    h1, h2, h3 {
        color: var(--neon-magenta) !important;
        text-shadow: var(--glow-magenta) !important;
        font-family: 'Courier New', monospace !important;
    }
    
    h1 {
        border-bottom: 2px solid var(--neon-magenta) !important;
        padding-bottom: 10px !important;
    }
    
    /* Body text in light gray (neutral) */
    p, span, label, .stMarkdown {
        color: var(--text-light) !important;
    }
    
    /* Input fields - terminal style */
    .stTextInput input, .stNumberInput input, .stTextArea textarea {
        background-color: var(--terminal-dark) !important;
        color: var(--text-light) !important;
        border: 1px solid var(--neon-magenta) !important;
        border-radius: 0 !important;
        font-family: 'Courier New', monospace !important;
    }
    
    .stTextInput input:focus, .stNumberInput input:focus, .stTextArea textarea:focus {
        box-shadow: var(--glow-magenta) !important;
        border-color: var(--neon-cyan) !important;
    }
    
    /* Select boxes */
    .stSelectbox > div > div {
        background-color: var(--terminal-dark) !important;
        color: var(--text-light) !important;
        border: 1px solid var(--neon-magenta) !important;
        border-radius: 0 !important;
    }
    
    /* Buttons - magenta accent */
    .stButton > button {
        background-color: transparent !important;
        color: var(--neon-magenta) !important;
        border: 2px solid var(--neon-magenta) !important;
        border-radius: 0 !important;
        font-family: 'Courier New', monospace !important;
        font-weight: bold !important;
        text-transform: uppercase !important;
        letter-spacing: 2px !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton > button:hover {
        background-color: var(--neon-magenta) !important;
        color: var(--terminal-black) !important;
        box-shadow: var(--glow-magenta) !important;
    }
    
    /* Primary buttons - cyan accent */
    .stButton > button[kind="primary"] {
        border-color: var(--neon-cyan) !important;
        color: var(--neon-cyan) !important;
    }
    
    .stButton > button[kind="primary"]:hover {
        background-color: var(--neon-cyan) !important;
        box-shadow: var(--glow-cyan) !important;
    }
    
    /* Download buttons - cyan */
    .stDownloadButton > button {
        background-color: transparent !important;
        color: var(--neon-cyan) !important;
        border: 2px solid var(--neon-cyan) !important;
        border-radius: 0 !important;
    }
    
    .stDownloadButton > button:hover {
        background-color: var(--neon-cyan) !important;
        color: var(--terminal-black) !important;
        box-shadow: var(--glow-cyan) !important;
    }
    
    /* Metrics - neutral color, let delta show red/green */
    [data-testid="stMetricValue"] {
        color: var(--neon-cyan) !important;
        text-shadow: none !important;
        font-family: 'Courier New', monospace !important;
        font-size: 2rem !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: var(--text-light) !important;
        font-family: 'Courier New', monospace !important;
        text-transform: uppercase !important;
    }
    
    [data-testid="stMetricDelta"] {
        font-family: 'Courier New', monospace !important;
    }
    
    /* Tabs - magenta underline */
    .stTabs [data-baseweb="tab-list"] {
        background-color: var(--terminal-dark) !important;
        border-bottom: 1px solid var(--neon-magenta) !important;
    }
    
    .stTabs [data-baseweb="tab"] {
        color: var(--text-light) !important;
        font-family: 'Courier New', monospace !important;
        background-color: transparent !important;
    }
    
    .stTabs [aria-selected="true"] {
        color: var(--neon-magenta) !important;
        border-bottom: 3px solid var(--neon-magenta) !important;
        text-shadow: none !important;
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        background-color: var(--terminal-dark) !important;
        color: var(--text-light) !important;
        border: 1px solid var(--neon-magenta) !important;
        font-family: 'Courier New', monospace !important;
    }
    
    .streamlit-expanderContent {
        background-color: var(--terminal-dark) !important;
        border: 1px solid var(--neon-magenta) !important;
        border-top: none !important;
    }
    
    /* DataFrames and tables */
    .stDataFrame {
        border: 1px solid var(--neon-magenta) !important;
    }
    
    .stDataFrame [data-testid="stTable"] {
        background-color: var(--terminal-dark) !important;
    }
    
    /* Table headers */
    thead tr th {
        background-color: var(--terminal-gray) !important;
        color: var(--neon-cyan) !important;
        font-family: 'Courier New', monospace !important;
        border-bottom: 2px solid var(--neon-magenta) !important;
    }
    
    /* Table cells */
    tbody tr td {
        background-color: var(--terminal-dark) !important;
        color: var(--text-light) !important;
        font-family: 'Courier New', monospace !important;
        border-bottom: 1px solid var(--terminal-gray) !important;
    }
    
    tbody tr:hover td {
        background-color: var(--terminal-gray) !important;
    }
    
    /* Alerts and messages */
    .stAlert {
        background-color: var(--terminal-dark) !important;
        border-radius: 0 !important;
        font-family: 'Courier New', monospace !important;
    }
    
    /* Success alert - keep green for positive feedback */
    [data-testid="stAlert"][data-baseweb="notification"]:has([data-testid="stAlertContentSuccess"]) {
        border-left: 4px solid var(--stock-green) !important;
    }
    
    /* Warning alert */
    .stWarning {
        border-left: 4px solid var(--neon-yellow) !important;
        color: var(--neon-yellow) !important;
    }
    
    /* Error alert - keep red for errors */
    .stError {
        border-left: 4px solid var(--stock-red) !important;
        color: var(--stock-red) !important;
    }
    
    /* Info alert */
    .stInfo {
        border-left: 4px solid var(--neon-cyan) !important;
        color: var(--neon-cyan) !important;
    }
    
    /* Progress bar */
    .stProgress > div > div {
        background-color: var(--neon-magenta) !important;
        box-shadow: var(--glow-magenta) !important;
    }
    
    /* Slider */
    .stSlider [data-baseweb="slider"] [role="slider"] {
        background-color: var(--neon-magenta) !important;
        box-shadow: var(--glow-magenta) !important;
    }
    
    .stSlider [data-testid="stTickBar"] > div {
        background-color: var(--neon-magenta) !important;
    }
    
    /* Checkbox and radio */
    .stCheckbox label, .stRadio label {
        color: var(--text-light) !important;
        font-family: 'Courier New', monospace !important;
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        border: 2px dashed var(--neon-magenta) !important;
        background-color: var(--terminal-dark) !important;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: var(--neon-cyan) !important;
        box-shadow: var(--glow-cyan) !important;
    }
    
    /* Code blocks */
    .stCodeBlock {
        background-color: var(--terminal-dark) !important;
        border: 1px solid var(--neon-magenta) !important;
    }
    
    code {
        color: var(--neon-cyan) !important;
        background-color: var(--terminal-gray) !important;
        font-family: 'Courier New', monospace !important;
    }
    
    /* Plotly charts - dark theme */
    .js-plotly-plot .plotly .modebar {
        background-color: var(--terminal-dark) !important;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: var(--neon-magenta) !important;
    }
    
    /* Horizontal rule */
    hr {
        border-color: var(--neon-magenta) !important;
        box-shadow: none !important;
    }
    
    /* Links */
    a {
        color: var(--neon-cyan) !important;
        text-decoration: none !important;
    }
    
    a:hover {
        color: var(--neon-magenta) !important;
        text-shadow: none !important;
    }
    
    /* Multiselect */
    .stMultiSelect [data-baseweb="tag"] {
        background-color: var(--terminal-gray) !important;
        color: var(--text-light) !important;
        border: 1px solid var(--neon-magenta) !important;
    }
    
    /* Date input */
    .stDateInput input {
        background-color: var(--terminal-dark) !important;
        color: var(--text-light) !important;
        border: 1px solid var(--neon-magenta) !important;
    }
    
    /* Toast notifications */
    [data-testid="stToast"] {
        background-color: var(--terminal-dark) !important;
        border: 1px solid var(--neon-magenta) !important;
        color: var(--text-light) !important;
    }
    
    /* Column dividers */
    [data-testid="column"] {
        border-right: 1px solid var(--terminal-gray) !important;
    }
    
    /* Scrollbar styling */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: var(--terminal-dark);
    }
    
    ::-webkit-scrollbar-thumb {
        background: var(--neon-magenta);
        border-radius: 0;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: var(--neon-cyan);
        box-shadow: var(--glow-cyan);
    }
    
    /* Terminal cursor blink effect for inputs */
    @keyframes blink {
        0%, 50% { opacity: 1; }
        51%, 100% { opacity: 0; }
    }
    
    /* Special styling for navigation buttons */
    .stButton > button[data-testid*="baseButton"] {
        font-size: 0.9rem !important;
    }
    
    /* JSON viewer */
    .stJson {
        background-color: var(--terminal-dark) !important;
        border: 1px solid var(--neon-magenta) !important;
    }
    
    /* Caption text */
    .stCaption {
        color: #888 !important;
        font-family: 'Courier New', monospace !important;
    }
    
    /* Divider */
    [data-testid="stVerticalBlock"] > [style*="flex-direction: column"] > [data-testid="stVerticalBlock"] {
        border-left: 1px solid var(--terminal-gray) !important;
    }
</style>
"""

st.markdown(TERMINAL_CSS, unsafe_allow_html=True)

# Top-right corner menu with sign-in, tokens, and purchase options
def render_header_menu():
    """Render the top-right corner dropdown menu with auth and token info"""
    user = get_current_user()
    
    if user:
        balance = TokenManager.get_balance(user["id"])
        
        header_col1, header_col2 = st.columns([0.85, 0.15])
        with header_col2:
            with st.popover("⋮", use_container_width=False):
                st.markdown(f"**👤 {user.get('username', 'User')}**")
                st.markdown(f"### 🪙 {balance} tokens")
                st.markdown("---")
                st.markdown("**Buy Tokens:**")
                if st.button("💎 100 for $9.99", key="header_buy_starter", use_container_width=True):
                    st.session_state.pending_package = "starter"
                    st.session_state.active_workspace = "💳 Account"
                    st.rerun()
                if st.button("🚀 500 for $39.99", key="header_buy_pro", use_container_width=True):
                    st.session_state.pending_package = "pro"
                    st.session_state.active_workspace = "💳 Account"
                    st.rerun()
                if st.button("⚡ 2000 for $99.99", key="header_buy_power", use_container_width=True):
                    st.session_state.pending_package = "power"
                    st.session_state.active_workspace = "💳 Account"
                    st.rerun()
    else:
        header_col1, header_col2 = st.columns([0.85, 0.15])
        with header_col2:
            with st.popover("⋮", use_container_width=False):
                st.markdown("**🔐 Sign In**")
                st.caption("Sign in to access AI features")
                render_login_button(style="compact")

render_header_menu()

if 'theme' not in st.session_state:
    st.session_state.theme = 'dark'

if 'active_tab' not in st.session_state:
    st.session_state.active_tab = "📚 How to Use"

if 'get_data_subtab' not in st.session_state:
    st.session_state.get_data_subtab = "🌐 Fetch Live Data"

if 'fetch_subtab' not in st.session_state:
    st.session_state.fetch_subtab = "🔍 Search & Fetch"

if 'charts_subtab' not in st.session_state:
    st.session_state.charts_subtab = "📊 Multi-Graph Dashboard"

if 'predictions_subtab' not in st.session_state:
    st.session_state.predictions_subtab = "🧠 Train Model"

if 'insights_subtab' not in st.session_state:
    st.session_state.insights_subtab = "🤖 AI Market Analysis"

if 'agents_subtab' not in st.session_state:
    st.session_state.agents_subtab = "🤖 Multi-Agent Analysis"

if 'settings_subtab' not in st.session_state:
    st.session_state.settings_subtab = "🔑 API Keys"

def init_alpha_data():
    """Initialize unified Alpha Vantage data bundle for persistent cross-tab access"""
    if 'alpha_data' not in st.session_state:
        st.session_state.alpha_data = {
            'symbol': '',
            'company_name': '',
            'cleaned_df': None,
            'last_close': None,
            'last_date': None,
            'cleaning_report': '',
            'timestamp': None,
            'quote_data': None,
            'overview_data': None
        }

init_alpha_data()

def init_prediction_history():
    """Initialize prediction history storage for tracking all predictions"""
    if 'prediction_history' not in st.session_state:
        st.session_state.prediction_history = []

init_prediction_history()

def log_prediction(symbol, company_name, prediction_data, metrics, settings):
    """Log a prediction to the history (in-memory and database)"""
    import uuid
    from datetime import datetime
    
    history_entry = {
        'id': str(uuid.uuid4())[:8],
        'timestamp': datetime.now().isoformat(),
        'symbol': symbol or 'Unknown',
        'company_name': company_name or 'Unknown',
        'settings': {
            'data_range': settings.get('data_range', 'N/A'),
            'prediction_horizon': settings.get('prediction_horizon', 1),
            'mc_samples': settings.get('mc_samples', 30),
            'forecast_mode': settings.get('forecast_mode', 'Single'),
            'model_name': settings.get('model_name', 'Session Model'),
            'lookback': settings.get('lookback', 60),
        },
        'results': {
            'current_price': float(prediction_data['close'].iloc[-1]) if 'close' in prediction_data.columns else None,
            'target_price': float(prediction_data['predicted_price'].iloc[-1]) if 'predicted_price' in prediction_data.columns else None,
            'uncertainty': float(prediction_data['uncertainty'].iloc[-1]) if 'uncertainty' in prediction_data.columns else None,
            'signal': str(prediction_data['signal'].iloc[-1]) if 'signal' in prediction_data.columns else 'N/A',
            'prob_up': float(prediction_data['prob_up'].iloc[-1]) if 'prob_up' in prediction_data.columns else None,
            'price_change_pct': None,
            'data_points_used': len(prediction_data),
        },
        'metrics': {
            'mae': metrics.get('mae') if metrics else None,
            'rmse': metrics.get('rmse') if metrics else None,
            'mape': metrics.get('mape') if metrics else None,
            'r2': metrics.get('r2') if metrics else None,
            'direction_accuracy': metrics.get('direction_accuracy') if metrics else None,
            'confidence': metrics.get('confidence') if metrics else None,
        },
        'future_forecast': None,
    }
    
    if history_entry['results']['current_price'] and history_entry['results']['target_price']:
        current = history_entry['results']['current_price']
        target = history_entry['results']['target_price']
        history_entry['results']['price_change_pct'] = ((target - current) / current) * 100
    
    if 'future_forecast' in prediction_data.columns:
        try:
            future_data = prediction_data['future_forecast'].iloc[0]
            if future_data and isinstance(future_data, dict):
                history_entry['future_forecast'] = {
                    'days_ahead': future_data.get('days_ahead', 0),
                    'predictions': future_data.get('predictions', []),
                    'uncertainties': future_data.get('uncertainties', []),
                    'final_price': future_data['predictions'][-1] if future_data.get('predictions') else None,
                }
        except Exception:
            pass
    
    st.session_state.prediction_history.append(history_entry)
    
    try:
        db = get_prediction_db()
        db.save_prediction(history_entry)
    except Exception as e:
        print(f"⚠️ Could not save to database: {e}")
    
    return history_entry['id']

def load_prediction_history():
    """Load prediction history from database and merge with session state"""
    try:
        db = get_prediction_db()
        if db.is_available:
            db_history = db.load_all_predictions()
            existing_ids = {entry['id'] for entry in st.session_state.prediction_history}
            for entry in db_history:
                if entry['id'] not in existing_ids:
                    st.session_state.prediction_history.append(entry)
            st.session_state.prediction_history.sort(
                key=lambda x: x.get('timestamp', ''), 
                reverse=True
            )
    except Exception as e:
        print(f"⚠️ Could not load from database: {e}")

def get_data_source_label():
    """Get a friendly label for the current data source"""
    alpha = st.session_state.alpha_data
    
    source = alpha.get('source')
    if source:
        source_labels = {
            'kaggle_sp500': 'Kaggle S&P 500',
            'kaggle_maanng': 'Kaggle MAANNG',
            'kaggle_maang': 'Kaggle MAANNG',
            'kaggle_nasdaq': 'Kaggle NASDAQ',
            'alpha_vantage': 'Alpha Vantage API',
            'csv_upload': 'Uploaded CSV'
        }
        return source_labels.get(source, source)
    
    report = alpha.get('cleaning_report', '')
    
    if 'Alpha Vantage' in report:
        return "Alpha Vantage API"
    elif 'Kaggle' in report:
        if 'S&P 500' in report or 'S&P 100' in report:
            return "Kaggle S&P 500"
        if 'MAANNG' in report or 'MAANG' in report:
            return "Kaggle MAANNG"
        elif 'NASDAQ' in report:
            return "Kaggle NASDAQ"
        return "Kaggle Dataset"
    elif st.session_state.get('cleaned_df') is not None:
        return "Uploaded CSV"
    return None

def has_valid_data():
    """Check if valid data is loaded in session state"""
    alpha = st.session_state.alpha_data
    if alpha.get('cleaned_df') is not None and len(alpha.get('cleaned_df', [])) > 0:
        return True
    if st.session_state.get('cleaned_df') is not None and len(st.session_state.get('cleaned_df', [])) > 0:
        return True
    return False

def show_data_indicator():
    """Display banner showing currently loaded symbol and data status"""
    alpha = st.session_state.alpha_data
    source = get_data_source_label()
    
    if alpha['cleaned_df'] is not None and alpha['symbol']:
        col1, col2 = st.columns([4, 1])
        with col1:
            timestamp_str = ""
            if alpha.get('timestamp'):
                from datetime import datetime
                age = datetime.now() - alpha['timestamp']
                mins = int(age.total_seconds() / 60)
                if mins < 60:
                    timestamp_str = f" | Loaded {mins}m ago"
                else:
                    hrs = mins // 60
                    timestamp_str = f" | Loaded {hrs}h ago"
            
            st.success(f"✅ **{alpha['symbol']}** - {alpha['company_name']} | {len(alpha['cleaned_df']):,} days | Last: ${alpha['last_close']:.2f} ({alpha['last_date']}) | Source: {source}{timestamp_str}")
        with col2:
            if st.button("🗑️ Clear", type="secondary", width='stretch', key='clear_data_banner', help="Clear loaded data"):
                st.session_state.alpha_data.update({
                    'symbol': '',
                    'company_name': '',
                    'cleaned_df': None,
                    'last_close': None,
                    'last_date': None,
                    'cleaning_report': '',
                    'timestamp': None,
                    'quote_data': None,
                    'overview_data': None
                })
                st.session_state.cleaned_df = None
                if 'fetch_symbol_input' in st.session_state:
                    del st.session_state.fetch_symbol_input
                if 'quote_symbol_input' in st.session_state:
                    del st.session_state.quote_symbol_input
                if 'overview_symbol_input' in st.session_state:
                    del st.session_state.overview_symbol_input
                st.rerun()
    elif st.session_state.get('cleaned_df') is not None:
        df = st.session_state.get('cleaned_df')
        st.success(f"✅ **CSV Data Loaded** | {len(df):,} rows | Ready for analysis")
    else:
        st.info("📊 **No data loaded yet** — Use **Get Data** tab to fetch stock data from Alpha Vantage, Kaggle, or upload a CSV file.")

def apply_custom_css():
    if st.session_state.theme == 'dark':
        bg_color = '#0e1117'
        text_color = '#fafafa'
        card_bg = '#262730'
        accent = '#00ff88'
    else:
        bg_color = '#ffffff'
        text_color = '#31333F'
        card_bg = '#f0f2f6'
        accent = '#00cc70'
    
    st.markdown(f"""
        <style>
        .main {{
            background-color: {bg_color};
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px 8px 0px 0px;
            padding: 10px 20px;
            background-color: {card_bg};
        }}
        .metric-card {{
            background-color: {card_bg};
            padding: 20px;
            border-radius: 10px;
            border-left: 4px solid {accent};
            margin: 10px 0;
        }}
        .buy-signal {{
            color: #00ff88;
            font-weight: bold;
            font-size: 1.2em;
        }}
        .hold-signal {{
            color: #888888;
            font-weight: bold;
            font-size: 1.2em;
        }}
        .sell-signal {{
            color: #ff4444;
            font-weight: bold;
            font-size: 1.2em;
        }}
        h1, h2, h3 {{
            color: {text_color};
        }}
        .stButton>button {{
            border-radius: 8px;
            padding: 10px 24px;
            font-weight: 600;
        }}
        </style>
    """, unsafe_allow_html=True)

apply_custom_css()

with st.sidebar:
    st.title("📈 Stock AI Predictor")
    st.markdown("---")
    
    user = get_current_user()
    
    if user:
        st.markdown(f"**👤 {user.get('username', 'User')}**")
        
        balance = TokenManager.get_balance(user["id"])
        st.markdown(f"### 🪙 {balance} tokens")
        
        with st.expander("💳 Buy More Tokens", expanded=False):
            st.markdown("**Token Packages:**")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("100 tokens\n$9.99", key="buy_starter", use_container_width=True):
                    st.session_state.pending_package = "starter"
                    st.session_state.active_workspace = "💳 Account"
                    st.rerun()
            with col2:
                if st.button("500 tokens\n$39.99", key="buy_pro", use_container_width=True):
                    st.session_state.pending_package = "pro"
                    st.session_state.active_workspace = "💳 Account"
                    st.rerun()
            
            if st.button("2000 tokens - $99.99", key="buy_power", use_container_width=True):
                st.session_state.pending_package = "power"
                st.session_state.active_workspace = "💳 Account"
                st.rerun()
        
        st.markdown("---")
        st.caption("**Token Costs:**")
        st.caption("• Quick Predict: 2")
        st.caption("• ML Predict: 10")
        st.caption("• Pattern Detect: 15")
        st.caption("• AI Analysis: 20")
        st.caption("• ML Training: 25")
    else:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); 
                    border: 1px solid #667eea; border-radius: 12px; padding: 15px; margin: 10px 0;">
            <p style="color: #e0e0e0; text-align: center; margin: 0 0 5px 0; font-size: 14px;">
                🔐 <strong>Sign in to unlock AI features</strong>
            </p>
            <p style="color: #888; text-align: center; margin: 0; font-size: 11px;">
                ML Training • Predictions • Pattern Detection
            </p>
        </div>
        """, unsafe_allow_html=True)
        render_login_button(style="prominent")
        st.markdown("""
        <div style="text-align: center; padding: 5px 0;">
            <p style="color: #888; font-size: 11px; margin: 0;">
                ✨ Sign in with Replit • No password needed
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    theme_toggle = st.toggle("Dark Mode", value=st.session_state.theme == 'dark', key='theme_toggle')
    if theme_toggle != (st.session_state.theme == 'dark'):
        st.session_state.theme = 'dark' if theme_toggle else 'light'
    
    st.markdown("---")
    
    @st.cache_data(ttl=30)
    def check_backend_api():
        """Check if backend APIs are accessible"""
        import requests
        results = {}
        
        ollama_url = os.environ.get('OLLAMA_TUNNEL_URL', '')
        thor_url = os.environ.get('THOR_API_URL', '')
        
        if ollama_url:
            try:
                response = requests.get(f"{ollama_url}/api/tags", timeout=5)
                if response.status_code == 200:
                    data = response.json()
                    model_count = len(data.get("models", []))
                    results["ollama"] = {"status": "connected", "models": model_count}
                else:
                    results["ollama"] = {"status": "error", "code": response.status_code}
            except:
                results["ollama"] = {"status": "disconnected"}
        else:
            results["ollama"] = {"status": "not_configured"}
        
        if thor_url:
            try:
                response = requests.get(f"{thor_url}/", timeout=5)
                if response.status_code == 200:
                    results["thor_api"] = {"status": "connected"}
                else:
                    results["thor_api"] = {"status": "error", "code": response.status_code}
            except:
                results["thor_api"] = {"status": "disconnected"}
        else:
            results["thor_api"] = {"status": "not_configured"}
        
        return results
    
    try:
        from utils.dgx_optimizer import (
            IS_DGX_SPARK, IS_ARM64, IS_BLACKWELL, IS_HOPPER, IS_AMPERE,
            GPU_AVAILABLE, GPU_NAME, ARCH
        )
        dgx_available = True
    except ImportError:
        dgx_available = False
        IS_DGX_SPARK = False
        IS_ARM64 = False
        IS_BLACKWELL = False
        GPU_AVAILABLE = False
        GPU_NAME = None
        ARCH = "unknown"
    
    api_status = check_backend_api()
    ollama_ok = api_status.get("ollama", {}).get("status") == "connected"
    thor_ok = api_status.get("thor_api", {}).get("status") == "connected"
    
    if IS_DGX_SPARK:
        status_icon = "🚀"
        status_text = "DGX Spark Active"
    elif GPU_AVAILABLE:
        status_icon = "🎮"
        status_text = "GPU Mode"
    else:
        status_icon = "💻"
        status_text = "CPU Mode"
    
    api_count = sum([ollama_ok, thor_ok])
    api_text = f"{api_count}/2 APIs"
    
    st.markdown(f"### {status_icon} {status_text} | {api_text}")
    
    with st.expander("System Details", expanded=False):
        st.markdown("**Hardware**")
        if IS_DGX_SPARK:
            st.caption("✅ DGX Spark GB10 (ARM Grace + Blackwell)")
        elif IS_ARM64 and IS_BLACKWELL:
            st.caption("✅ ARM + Blackwell GPU")
        elif GPU_AVAILABLE and GPU_NAME:
            st.caption(f"🎮 {GPU_NAME}")
        else:
            st.caption(f"💻 {ARCH.upper()} CPU")
        
        st.markdown("**APIs**")
        if ollama_ok:
            model_count = api_status["ollama"].get("models", 0)
            st.caption(f"🟢 Ollama ({model_count} models)")
        else:
            st.caption("🔴 Ollama: Disconnected")
        
        if thor_ok:
            st.caption("🟢 Thor API")
        else:
            st.caption("🔴 Thor API: Disconnected")
        
        st.markdown("**Processing**")
        st.caption("🔒 100% Local • Zero Latency")
    
    try:
        from utils.remote_compute_client import render_remote_compute_status, get_remote_compute_client
        render_remote_compute_status()
    except ImportError:
        pass
    
    st.markdown("---")
    
    with st.expander("About & Features", expanded=False):
        st.markdown("""
        **AI Stock Predictor** helps you:
        - Fetch & clean market data
        - Visualize trends & indicators
        - Train LSTM neural networks
        - Generate multi-day forecasts
        - Detect chart patterns (YOLOv8)
        - Monte Carlo uncertainty
        """)
    
    with st.expander("⚠️ Disclaimer", expanded=False):
        st.markdown("""
        **For Testing & Educational Purposes Only**
        
        Not financial advice. The creator is NOT responsible 
        for any decisions based on this tool. Consult qualified 
        professionals before trading.
        """)

st.title("🤖 AI Stock Market Prediction Dashboard")
st.markdown("*Powered by LSTM Neural Networks with Monte Carlo Dropout*")

if 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
    ticker = st.session_state.get('ticker', 'Unknown')
    company_name = st.session_state.get('company_name', 'Unknown Company')
    last_close = st.session_state.get('last_close')
    last_date = st.session_state.get('last_date')
    
    date_str = last_date.strftime('%Y-%m-%d') if last_date and hasattr(last_date, 'strftime') else (str(last_date) if last_date else 'N/A')
    last_close_str = f"${last_close:.2f}" if last_close is not None else "N/A"
    
    st.markdown(f"""
    <div style='background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%); 
                padding: 20px; 
                border-radius: 10px; 
                margin-bottom: 20px;
                border-left: 5px solid #60a5fa;'>
        <div style='display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;'>
            <div style='margin: 10px;'>
                <div style='font-size: 0.9em; color: #93c5fd; margin-bottom: 5px;'>TICKER SYMBOL</div>
                <div style='font-size: 1.8em; font-weight: bold; color: #ffffff;'>{ticker}</div>
            </div>
            <div style='margin: 10px;'>
                <div style='font-size: 0.9em; color: #93c5fd; margin-bottom: 5px;'>COMPANY</div>
                <div style='font-size: 1.2em; font-weight: 600; color: #ffffff;'>{company_name}</div>
            </div>
            <div style='margin: 10px;'>
                <div style='font-size: 0.9em; color: #93c5fd; margin-bottom: 5px;'>LAST CLOSE</div>
                <div style='font-size: 1.5em; font-weight: bold; color: #34d399;'>{last_close_str}</div>
            </div>
            <div style='margin: 10px;'>
                <div style='font-size: 0.9em; color: #93c5fd; margin-bottom: 5px;'>DATE</div>
                <div style='font-size: 1.2em; font-weight: 600; color: #ffffff;'>{date_str}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

tab_options = [
    "📚 Quick Start",
    "🌍 Market Overview",
    "📥 Get Data",
    "📊 Technical Charts",
    "🎯 Predictions",
    "📈 Market Insights",
    "💹 Options Lab",
    "🤖 AI Agents",
    "📦 Batch Lab",
    "📄 Full Report",
    "👤 Account",
    "⚙️ Settings",
    "💡 Support"
]

old_to_new_tab_mapping = {
    "📚 How to Use": "📚 Quick Start",
    "📡 Live Data Fetch": "📥 Get Data",
    "📤 Data Upload & Cleaning": "📥 Get Data",
    "📊 Data Explorer": "📊 Technical Charts",
    "🧠 ML Training": "🎯 Predictions",
    "🧠 Predictions": "🎯 Predictions",
    "🤖 AI Market Analysis": "📈 Market Insights",
    "📈 Advanced Technical": "📊 Technical Charts",
    "📉 Performance Analysis": "📈 Market Insights",
    "📜 Prediction History": "🎯 Predictions",
    "💾 Models": "🎯 Predictions",
    "👁️ Vision Prediction Tools": "📊 Technical Charts",
    "📉 Options Trading": "💹 Options Lab",
    "💝 Support the Project": "💡 Support",
    "👥 Community": "💡 Support",
    "💝 Support": "💡 Support"
}

if st.session_state.active_tab not in tab_options:
    st.session_state.active_tab = old_to_new_tab_mapping.get(st.session_state.active_tab, "📚 Quick Start")

previous_tab = st.session_state.get('_previous_tab', None)

st.session_state.active_tab = st.radio(
    "Navigation",
    tab_options,
    index=tab_options.index(st.session_state.active_tab) if st.session_state.active_tab in tab_options else 0,
    key='main_navigation',
    horizontal=True,
    label_visibility='collapsed'
)

if previous_tab is not None and previous_tab != st.session_state.active_tab:
    components.html(
        """
        <script>
            window.parent.document.querySelector('.main').scrollTo({top: 0, behavior: 'instant'});
            window.parent.scrollTo({top: 0, behavior: 'instant'});
        </script>
        """,
        height=0
    )

st.session_state._previous_tab = st.session_state.active_tab

st.markdown("---")

if st.session_state.active_tab == "📚 Quick Start":
    st.header("📚 Quick Start Guide")
    
    st.markdown("""
    <div style='background: linear-gradient(135deg, #0a0a0a 0%, #1a1a2e 50%, #16213e 100%); 
                padding: 25px; 
                border-radius: 12px; 
                border: 2px solid #ff00ff;
                margin-bottom: 25px;
                box-shadow: 0 0 20px rgba(255, 0, 255, 0.2);'>
        <div style='text-align: center;'>
            <div style='color: #ff00ff; font-weight: bold; font-size: 1.8em; margin-bottom: 12px;'>
                💎 The Best Deal in ML Stock Analysis
            </div>
            <div style='color: #e0e0e0; font-size: 1.1em; line-height: 1.6; max-width: 800px; margin: 0 auto 20px auto;'>
                The only platform where <b style='color: #00ffff;'>YOU select your own training data</b>. 
                No black boxes. No hidden algorithms. Just pure numbers and real machine learning predictions.
            </div>
            <div style='display: flex; justify-content: center; gap: 40px; flex-wrap: wrap; margin-top: 20px;'>
                <div style='text-align: center;'>
                    <div style='color: #00ff41; font-size: 1.4em; font-weight: bold;'>✓</div>
                    <div style='color: #e0e0e0; font-size: 0.95em;'>Your Data</div>
                </div>
                <div style='text-align: center;'>
                    <div style='color: #00ff41; font-size: 1.4em; font-weight: bold;'>✓</div>
                    <div style='color: #e0e0e0; font-size: 0.95em;'>Your Models</div>
                </div>
                <div style='text-align: center;'>
                    <div style='color: #00ff41; font-size: 1.4em; font-weight: bold;'>✓</div>
                    <div style='color: #e0e0e0; font-size: 0.95em;'>Pure Numbers</div>
                </div>
                <div style='text-align: center;'>
                    <div style='color: #00ff41; font-size: 1.4em; font-weight: bold;'>✓</div>
                    <div style='color: #e0e0e0; font-size: 0.95em;'>No Jargon</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    col_guide, col_tips = st.columns([2, 1])
    
    with col_guide:
        st.markdown("""
        Welcome to the **AI Stock Market Prediction Dashboard**! Get started in minutes:
        
        **Step 1: Get Your Data**  
        Go to **Get Data** tab → Fetch live data from Alpha Vantage or upload a CSV file
        
        **Step 2: Explore Charts**  
        Go to **Technical Charts** → View candlestick charts with technical indicators (SMA, EMA, MACD, RSI)
        
        **Step 3: Train & Predict**  
        Go to **Predictions** → Train an LSTM neural network → Generate multi-day forecasts
        
        **Step 4: Advanced Analysis**  
        Use **Market Insights** for AI analysis, **Options Lab** for options pricing, or **AI Agents** for multi-agent trading recommendations
        """)
        
        st.info("**🚀 Quick Start:** Get Data → Train Model → View Predictions")
    
    with col_tips:
        st.markdown("### 💡 Tips for Best Results")
        st.markdown("""
        **Data:** Use 500+ data points for reliable training
        
        **Training:** Start with default settings (60-day sequence, 50 epochs)
        
        **Predictions:** Shorter windows (1-7 days) are more accurate
        
        **Confidence:** Higher confidence % = more reliable prediction
        """)
        
    
    st.markdown("---")
    st.subheader("📧 Need Help?")
    st.info(f"**Contact Support:** {SUPPORT_EMAIL}")
    
    st.markdown("---")
    st.subheader("🖼️ Feature Showcase")
    st.markdown("*See what PreMarketML can do for your stock analysis - click any image to explore*")
    
    feature_gallery = [
        ("attached_assets/Screenshot_from_2025-12-08_23-54-32_1765269573459.png", "📊 Get Data", "Fetch live data from Alpha Vantage or load from Kaggle datasets"),
        ("attached_assets/Screenshot_from_2025-12-08_23-55-35_1765269573459.png", "📈 Kaggle Datasets", "Access S&P 500, MAANNG, and NASDAQ historical data"),
        ("attached_assets/Screenshot_from_2025-12-08_23-56-49_1765269573459.png", "📉 Technical Charts", "Multi-graph dashboard with candlesticks, volume, and indicators"),
        ("attached_assets/Screenshot_from_2025-12-08_23-58-04_1765269573459.png", "🧠 Neural Network", "Visual LSTM architecture preview before training"),
        ("attached_assets/Screenshot_from_2025-12-08_23-58-33_1765269573459.png", "⚙️ Model Training", "Animated neural network training with live metrics"),
        ("attached_assets/Screenshot_from_2025-12-08_23-59-44_1765269573459.png", "📊 Training Results", "Training and validation loss curves"),
        ("attached_assets/Screenshot_from_2025-12-09_00-01-10_1765269573459.png", "🔮 Predictions", "Monte Carlo predictions with uncertainty visualization"),
        ("attached_assets/Screenshot_from_2025-12-09_00-06-53_1765269573459.png", "🎯 Price Targets", "Main price target with detailed metrics"),
        ("attached_assets/Screenshot_from_2025-12-09_00-07-28_1765269573459.png", "📈 Future Forecast", "3-day forecast with confidence bands"),
        ("attached_assets/Screenshot_from_2025-12-09_00-08-23_1765269573459.png", "💡 Market Insights", "AI-powered market analysis and indicators"),
        ("attached_assets/Screenshot_from_2025-12-09_00-08-55_1765269573459.png", "📊 Options Lab", "Black-Scholes options pricing with Greeks"),
        ("attached_assets/Screenshot_from_2025-12-09_00-09-48_1765269573459.png", "📐 Options Strategy", "3D price surface and multi-leg strategy builder"),
        ("attached_assets/Screenshot_from_2025-12-09_15-12-57_1765321984162.png", "🤖 AI Agents", "Multi-agent stock analysis with LLM-powered insights"),
        ("attached_assets/Screenshot_from_2025-12-09_00-18-58_1765269573459.png", "📋 Agent Reports", "Detailed analyst team reports with recommendations"),
        ("attached_assets/Screenshot_from_2025-12-09_00-19-22_1765269573459.png", "🐂🐻 Research Debate", "Bull vs Bear case analysis with trading decisions"),
        ("attached_assets/Screenshot_from_2025-12-09_00-19-54_1765269573459.png", "📄 Export Reports", "Download analysis reports in JSON or Markdown"),
        ("attached_assets/Screenshot_from_2025-12-09_00-20-22_1765269573459.png", "📦 Batch Lab", "Queue multiple stocks for batch analysis"),
    ]
    
    gallery_tab_options = ["All Features", "Data & Charts", "Predictions & AI", "Options & Batch"]
    if 'gallery_subtab' not in st.session_state:
        st.session_state.gallery_subtab = "All Features"
    
    gallery_subtab = st.radio(
        "Feature Category",
        gallery_tab_options,
        index=gallery_tab_options.index(st.session_state.gallery_subtab) if st.session_state.gallery_subtab in gallery_tab_options else 0,
        horizontal=True,
        key='gallery_nav'
    )
    st.session_state.gallery_subtab = gallery_subtab
    
    if gallery_subtab == "All Features":
        display_gallery = feature_gallery
    elif gallery_subtab == "Data & Charts":
        display_gallery = feature_gallery[:6]
    elif gallery_subtab == "Predictions & AI":
        display_gallery = feature_gallery[6:12]
    else:
        display_gallery = feature_gallery[12:]
    
    for i in range(0, len(display_gallery), 2):
        cols = st.columns(2)
        for j, col in enumerate(cols):
            if i + j < len(display_gallery):
                img_path, title, desc = display_gallery[i + j]
                with col:
                    st.markdown("""
                    <div style='border: 2px solid #555; border-radius: 8px; padding: 5px; margin-bottom: 10px; background: #1a1a1a;'>
                    """, unsafe_allow_html=True)
                    try:
                        st.image(img_path, caption=f"{title}: {desc}", use_container_width=True)
                    except Exception:
                        st.info(f"Screenshot: {title}")
                    st.markdown("</div>", unsafe_allow_html=True)

elif st.session_state.active_tab == "🌍 Market Overview":
    st.header("🌍 Market Overview")
    st.markdown("*Real-time market trends, top movers, and market health metrics*")
    
    from utils.trending_stocks import (
        get_top_trending, get_trending_score, search_trending_stocks,
        get_sector_trending_summary, format_market_cap, format_volume
    )
    from utils.market_intelligence import (
        fetch_market_data_alphavantage, fetch_spy_quote, calculate_market_sentiment,
        check_alphavantage_available
    )
    
    market_overview_options = ["📈 Trending Stocks", "🏆 Winners & Losers", "📊 Market Metrics"]
    if 'market_overview_subtab' not in st.session_state:
        st.session_state.market_overview_subtab = "📈 Trending Stocks"
    
    current_mo_index = market_overview_options.index(st.session_state.market_overview_subtab) if st.session_state.market_overview_subtab in market_overview_options else 0
    selected_mo_subtab = st.radio(
        "Market View",
        market_overview_options,
        index=current_mo_index,
        horizontal=True,
        label_visibility='collapsed'
    )
    if selected_mo_subtab != st.session_state.market_overview_subtab:
        st.session_state.market_overview_subtab = selected_mo_subtab
        st.rerun()
    st.markdown("---")
    
    if st.session_state.market_overview_subtab == "📈 Trending Stocks":
        st.subheader("📈 Trending Stocks")
        st.markdown("*Most trending stocks on Yahoo Finance (2025 data from Hugging Face dataset)*")
        
        col_filter, col_search = st.columns([1, 2])
        
        with col_filter:
            num_stocks = st.selectbox("Show Top", [10, 25, 50, 100], index=1)
        
        with col_search:
            search_query = st.text_input("🔍 Search stock by ticker or name", placeholder="e.g., NVDA or NVIDIA")
        
        if search_query:
            search_results = search_trending_stocks(search_query, limit=20)
            if search_results is not None and not search_results.empty:
                st.success(f"Found {len(search_results)} matching stocks")
                
                for _, row in search_results.iterrows():
                    trend_badge = ""
                    if row['rank'] <= 10:
                        trend_badge = "🔥 Top 10"
                    elif row['rank'] <= 25:
                        trend_badge = "📈 Hot"
                    elif row['rank'] <= 50:
                        trend_badge = "⭐ Trending"
                    
                    with st.expander(f"**{row['symbol']}** - {row['name']} | Rank #{row['rank']} {trend_badge}"):
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Times Trended", int(row['times_trended']))
                        with col2:
                            st.metric("Best Rank", f"#{int(row['best_rank'])}")
                        with col3:
                            st.metric("Avg Rank", f"#{row['avg_rank']:.1f}")
                        with col4:
                            st.metric("Max Price", f"${row['max_price']:.2f}" if pd.notna(row['max_price']) else "N/A")
                        
                        st.caption(f"Max Market Cap: {format_market_cap(row['max_market_cap'])} | Max Volume: {format_volume(row['max_volume'])}")
            else:
                st.warning(f"No stocks found matching '{search_query}'")
        else:
            trending_df = get_top_trending(limit=num_stocks)
            
            if trending_df is not None and not trending_df.empty:
                st.success(f"Showing top {len(trending_df)} trending stocks")
                
                col_a, col_b = st.columns([1, 1])
                
                sectors = get_sector_trending_summary()
                with col_a:
                    st.markdown("#### 🏷️ Hot Sectors")
                    for sector, symbols in list(sectors.items())[:5]:
                        st.markdown(f"**{sector}**: {', '.join(symbols[:4])}")
                
                with col_b:
                    st.markdown("#### 📊 Dataset Info")
                    st.markdown(f"""
                    - **Source**: Yahoo Finance Trending (via Hugging Face)
                    - **Period**: July 2024 - October 2025
                    - **Total Stocks**: {len(trending_df)} ranked
                    - **Updated**: Monthly
                    """)
                
                st.markdown("---")
                st.markdown("#### 📋 Full Trending Rankings")
                
                display_df = trending_df[['rank', 'symbol', 'name', 'times_trended', 'best_rank', 'avg_rank', 'max_price', 'max_market_cap']].copy()
                display_df['max_price'] = display_df['max_price'].apply(lambda x: f"${x:.2f}" if pd.notna(x) else "N/A")
                display_df['max_market_cap'] = display_df['max_market_cap'].apply(format_market_cap)
                display_df['avg_rank'] = display_df['avg_rank'].apply(lambda x: f"{x:.1f}")
                display_df.columns = ['Rank', 'Symbol', 'Company', 'Times Trended', 'Best Rank', 'Avg Rank', 'Max Price', 'Market Cap']
                
                st.dataframe(display_df, width='stretch', hide_index=True)
                
                st.download_button(
                    "📥 Download Trending Data (CSV)",
                    trending_df.to_csv(index=False),
                    file_name="trending_stocks_2025.csv",
                    mime="text/csv"
                )
            else:
                st.warning("Could not fetch trending stocks data. Please check your internet connection.")
    
    elif st.session_state.market_overview_subtab == "🏆 Winners & Losers":
        st.subheader("🏆 Today's Winners & Losers")
        st.markdown("*Real-time top gainers, losers, and most active stocks via Alpha Vantage*")
        
        api_available, api_status = check_alphavantage_available()
        
        if not api_available:
            st.warning("⚠️ Alpha Vantage API key not configured. Go to **Settings** to add your API key.")
            st.info("Get a free API key at [alphavantage.co](https://www.alphavantage.co/support/#api-key)")
        else:
            market_data = fetch_market_data_alphavantage()
            spy_data = fetch_spy_quote()
            
            if spy_data:
                col_spy1, col_spy2, col_spy3 = st.columns(3)
                with col_spy1:
                    st.metric("S&P 500 (SPY)", f"${spy_data['price']:.2f}", f"{spy_data['change_pct']:+.2f}%")
                with col_spy2:
                    st.metric("Change", f"${spy_data['change']:.2f}")
                with col_spy3:
                    st.metric("Volume", f"{spy_data['volume']:,}")
            
            if market_data:
                sentiment = calculate_market_sentiment(
                    market_data.get('top_gainers', []),
                    market_data.get('top_losers', []),
                    spy_data
                )
                
                st.markdown("---")
                
                col_sentiment, col_updated = st.columns([2, 1])
                with col_sentiment:
                    score = sentiment.get('score', 50)
                    trend = sentiment.get('trend', 'Neutral')
                    if score >= 65:
                        st.success(f"📈 Market Sentiment: **{trend}** (Score: {score}/100)")
                    elif score <= 35:
                        st.error(f"📉 Market Sentiment: **{trend}** (Score: {score}/100)")
                    else:
                        st.info(f"➖ Market Sentiment: **{trend}** (Score: {score}/100)")
                
                with col_updated:
                    st.caption(f"Last updated: {market_data.get('last_updated', 'N/A')}")
                
                st.markdown("---")
                
                col_gainers, col_losers = st.columns(2)
                
                with col_gainers:
                    st.markdown("### 🚀 Top Gainers")
                    gainers = market_data.get('top_gainers', [])
                    if gainers:
                        for g in gainers[:10]:
                            change_pct = g.get('change_pct', 0)
                            if isinstance(change_pct, str):
                                change_pct = float(change_pct.replace('%', ''))
                            st.markdown(f"**{g.get('symbol', 'N/A')}** — ${g.get('price', 0):.2f} (+{change_pct:.1f}%)")
                    else:
                        st.info("No gainers data available")
                
                with col_losers:
                    st.markdown("### 📉 Top Losers")
                    losers = market_data.get('top_losers', [])
                    if losers:
                        for l in losers[:10]:
                            change_pct = l.get('change_pct', 0)
                            if isinstance(change_pct, str):
                                change_pct = float(change_pct.replace('%', ''))
                            st.markdown(f"**{l.get('symbol', 'N/A')}** — ${l.get('price', 0):.2f} ({change_pct:.1f}%)")
                    else:
                        st.info("No losers data available")
                
                st.markdown("---")
                st.markdown("### 🔥 Most Active")
                most_active = market_data.get('most_active', [])
                if most_active:
                    active_cols = st.columns(5)
                    for i, stock in enumerate(most_active[:5]):
                        with active_cols[i]:
                            vol = stock.get('volume', 0)
                            if isinstance(vol, str):
                                vol = int(vol.replace(',', ''))
                            st.metric(
                                stock.get('symbol', 'N/A'),
                                f"${stock.get('price', 0):.2f}",
                                f"Vol: {vol/1e6:.1f}M" if vol > 1e6 else f"Vol: {vol:,}"
                            )
                else:
                    st.info("No most active data available")
            else:
                st.warning("Could not fetch market data. API may be rate-limited (5 calls/min, 25 calls/day).")
    
    elif st.session_state.market_overview_subtab == "📊 Market Metrics":
        st.subheader("📊 Market Metrics & Sector Performance")
        st.markdown("*Overall market health indicators and sector breakdown*")
        
        trending_df = get_top_trending(limit=100)
        sectors = get_sector_trending_summary()
        
        api_available, _ = check_alphavantage_available()
        spy_data = None
        if api_available:
            spy_data = fetch_spy_quote()
        
        st.markdown("#### 📈 Major Indices (via SPY)")
        if spy_data:
            idx_col1, idx_col2, idx_col3, idx_col4 = st.columns(4)
            with idx_col1:
                change_color = "normal" if spy_data['change_pct'] >= 0 else "inverse"
                st.metric("S&P 500 (SPY)", f"${spy_data['price']:.2f}", f"{spy_data['change_pct']:+.2f}%", delta_color=change_color)
            with idx_col2:
                st.metric("Trading Day", spy_data.get('latest_trading_day', 'N/A'))
            with idx_col3:
                st.metric("Volume", f"{spy_data['volume']:,}")
            with idx_col4:
                if spy_data['change_pct'] > 1:
                    st.success("🟢 Bullish")
                elif spy_data['change_pct'] < -1:
                    st.error("🔴 Bearish")
                else:
                    st.info("⚪ Neutral")
        else:
            st.info("Configure Alpha Vantage API key in Settings to see live index data.")
        
        st.markdown("---")
        st.markdown("#### 🏷️ Sector Trending Heatmap")
        st.markdown("*Based on which stocks are trending most frequently in each sector*")
        
        if sectors:
            import plotly.graph_objects as go
            
            sector_names = list(sectors.keys())
            sector_counts = [len(stocks) for stocks in sectors.values()]
            
            fig = go.Figure(data=[
                go.Bar(
                    x=sector_counts,
                    y=sector_names,
                    orientation='h',
                    marker=dict(
                        color=sector_counts,
                        colorscale='Blues',
                        showscale=True,
                        colorbar=dict(title="Stock Count")
                    ),
                    text=[', '.join(stocks[:3]) for stocks in sectors.values()],
                    textposition='inside',
                    insidetextanchor='start'
                )
            ])
            
            fig.update_layout(
                title="Trending Stocks by Sector",
                xaxis_title="Number of Trending Stocks",
                yaxis_title="Sector",
                height=400,
                margin=dict(l=150),
                template="plotly_dark"
            )
            
            st.plotly_chart(fig, width='stretch')
            
            st.markdown("---")
            st.markdown("#### 📊 Sector Details")
            for sector, stocks in sectors.items():
                with st.expander(f"**{sector}** ({len(stocks)} trending)"):
                    for symbol in stocks:
                        score_info = get_trending_score(symbol)
                        if score_info:
                            st.markdown(f"**{symbol}** ({score_info['name']}) — Rank #{score_info['rank']}, Trended {score_info['times_trended']}x {score_info['trend_badge']}")
                        else:
                            st.markdown(f"**{symbol}**")
        else:
            st.warning("Could not load sector data.")
        
        st.markdown("---")
        st.markdown("#### 📈 Trending Leaders")
        if trending_df is not None and not trending_df.empty:
            top_5 = trending_df.head(5)
            leader_cols = st.columns(5)
            for i, (_, row) in enumerate(top_5.iterrows()):
                with leader_cols[i]:
                    st.metric(
                        f"#{row['rank']} {row['symbol']}",
                        f"Trended {int(row['times_trended'])}x",
                        f"Best: #{int(row['best_rank'])}"
                    )
            
            st.caption("Leaders are stocks that have trended most frequently on Yahoo Finance in 2025.")
        else:
            st.warning("Could not load trending leaders data.")

elif st.session_state.active_tab == "📥 Get Data":
    st.header("📥 Get Data")
    show_data_indicator()
    
    get_data_options = ["🌐 Fetch Live Data", "📤 Upload CSV File", "📊 Kaggle Datasets"]
    current_index = get_data_options.index(st.session_state.get_data_subtab) if st.session_state.get_data_subtab in get_data_options else 0
    selected_subtab = st.radio(
        "Select Data Source",
        get_data_options,
        index=current_index,
        horizontal=True,
        label_visibility='collapsed'
    )
    if selected_subtab != st.session_state.get_data_subtab:
        st.session_state.get_data_subtab = selected_subtab
        st.rerun()
    st.markdown("---")
    
    if st.session_state.get_data_subtab == "🌐 Fetch Live Data":
        st.subheader("🌐 Fetch Live Stock Data")
        st.markdown("*Get real-time and historical data from Alpha Vantage*")
        
        from utils.alphavantage_fetcher import AlphaVantageFetcher, AlphaVantageError
        
        try:
            fetcher = AlphaVantageFetcher()
            api_status = "✅ Connected"
        except AlphaVantageError as e:
            st.error(f"❌ API Error: {str(e)}")
            st.info("Please add your ALPHAVANTAGE_API_KEY to Replit Secrets")
            api_status = "❌ Not Connected"
            fetcher = None
        
        col_status, col_info = st.columns([2, 1])
        
        with col_status:
            st.markdown(f"### API Status: {api_status}")
            if fetcher:
                st.warning("⚠️ **Free tier: 25 requests per day** (5 per minute)")
                st.caption("Each search, quote, fetch, or company info = 1 request")
        
        with col_info:
            with st.expander("ℹ️ About Alpha Vantage"):
                st.markdown("""
                **Features:**
                - Real-time stock quotes
                - 20+ years historical data
                - Company fundamentals
                - Symbol search
                
                **Free API Key:**
                Get yours at [alphavantage.co](https://www.alphavantage.co/support/#api-key)
                """)
        
        st.markdown("---")
        
        if fetcher:
            fetch_options = ["🔍 Search & Fetch", "📈 Real-Time Quote", "🏢 Company Info"]
            fetch_index = fetch_options.index(st.session_state.fetch_subtab) if st.session_state.fetch_subtab in fetch_options else 0
            selected_fetch = st.radio(
                "Alpha Vantage Options",
                fetch_options,
                index=fetch_index,
                horizontal=True,
                label_visibility='collapsed'
            )
            if selected_fetch != st.session_state.fetch_subtab:
                st.session_state.fetch_subtab = selected_fetch
                st.rerun()
            st.markdown("")
        
            if st.session_state.fetch_subtab == "🔍 Search & Fetch":
                st.markdown("### 🔍 Search for Stocks")
            
                col_search, col_fetch = st.columns([1, 1])
            
                with col_search:
                    search_query = st.text_input(
                        "Search by ticker or company name",
                        placeholder="e.g., AAPL, Apple, Microsoft, TSLA",
                        key='stock_search'
                    )
                
                    search_button = st.button("🔍 Search", type="secondary", width='stretch', key='search_btn')
                
                    if search_button and search_query and len(search_query) >= 1:
                        with st.spinner(f"Searching for '{search_query}'..."):
                            try:
                                matches = fetcher.search_symbol(search_query)
                            
                                if matches:
                                    st.session_state.search_results = matches
                                    st.success(f"Found {len(matches)} matching symbols")
                                else:
                                    st.session_state.search_results = []
                                    st.warning("No matches found. Try a different search term.")
                                
                            except AlphaVantageError as e:
                                st.error(f"Search error: {str(e)}")
                                st.session_state.search_results = []
                
                    if 'search_results' in st.session_state and st.session_state.search_results:
                        st.markdown("---")
                        st.markdown("**Search Results:**")
                        for match in st.session_state.search_results[:10]:
                            with st.container():
                                col1, col2, col3 = st.columns([2, 2, 1])
                                with col1:
                                    st.markdown(f"**{match['symbol']}**")
                                with col2:
                                    st.markdown(f"{match['name']}")
                                with col3:
                                    if st.button("Select", key=f"select_{match['symbol']}", width='stretch'):
                                        st.session_state.alpha_data['symbol'] = match['symbol']
                                        st.session_state.alpha_data['company_name'] = match['name']
                                        st.session_state.selected_symbol = match['symbol']
                                        st.session_state.selected_company = match['name']
                                        st.rerun()
                                st.caption(f"{match['type']} • {match['region']}")
                                st.markdown("---")
            
                with col_fetch:
                    st.markdown("### 📊 Fetch Historical Data")
                
                    default_symbol = st.session_state.alpha_data['symbol'] or st.session_state.get('selected_symbol', '')
                    if default_symbol and 'fetch_symbol_input' not in st.session_state:
                        st.session_state.fetch_symbol_input = default_symbol
                
                    symbol_input = st.text_input(
                        "Ticker Symbol",
                        placeholder="e.g., AAPL",
                        key='fetch_symbol_input'
                    )
                
                    data_range = st.selectbox(
                        "Data Range",
                        ["Compact (100 days)", "Full (20+ years - Premium only)"],
                        key='data_range_select'
                    )
                
                    if 'Full' in data_range:
                        st.caption("⚠️ Full data range requires Alpha Vantage premium subscription")
                
                    outputsize = 'full' if 'Full' in data_range else 'compact'
                
                    if st.button("📥 Fetch Data", type="primary", width='stretch', key='fetch_data_btn'):
                        if not symbol_input:
                            st.error("Please enter a ticker symbol")
                        else:
                            with st.spinner(f"Fetching data for {symbol_input.upper()}..."):
                                try:
                                    df = fetcher.get_daily_data(symbol_input, outputsize=outputsize)
                                
                                    company = st.session_state.alpha_data['company_name'] if st.session_state.alpha_data['symbol'] == symbol_input.upper() else symbol_input.upper()
                                
                                    st.session_state.alpha_data.update({
                                        'symbol': symbol_input.upper(),
                                        'company_name': company,
                                        'cleaned_df': df,
                                        'last_close': df['close'].iloc[-1],
                                        'last_date': df['date'].iloc[-1],
                                        'cleaning_report': f"Fetched {len(df)} days of data from Alpha Vantage API",
                                        'timestamp': datetime.now(),
                                        'source': 'alpha_vantage'
                                    })
                                
                                    st.session_state.cleaned_df = df
                                    st.session_state.ticker = symbol_input.upper()
                                    st.session_state.company_name = company
                                    st.session_state.last_close = df['close'].iloc[-1]
                                    st.session_state.last_date = df['date'].iloc[-1]
                                    st.session_state.cleaning_report = f"Fetched {len(df)} days of data from Alpha Vantage API"
                                
                                    st.success(f"✅ Successfully fetched {len(df)} days of data for {symbol_input.upper()}. Data cleaned and ready — proceed to **Technical Charts** or **Predictions** tabs!")
                                
                                    st.markdown("### 📊 Data Preview")
                                    st.dataframe(df.tail(20), width='stretch')
                                
                                    st.markdown("### 📈 Quick Stats")
                                    col1, col2, col3, col4 = st.columns(4)
                                    with col1:
                                        st.metric("Total Days", len(df))
                                    with col2:
                                        st.metric("Latest Close", f"${df['close'].iloc[-1]:.2f}")
                                    with col3:
                                        total_change = ((df['close'].iloc[-1] / df['close'].iloc[0]) - 1) * 100
                                        st.metric("Total Change", f"{total_change:.2f}%")
                                    with col4:
                                        st.metric("Avg Volume", f"{df['volume'].mean()/1e6:.2f}M")
                                
                                    csv = df.to_csv(index=False)
                                    st.download_button(
                                        label="💾 Download CSV",
                                        data=csv,
                                        file_name=f"{symbol_input.upper()}_data_{datetime.now().strftime('%Y%m%d')}.csv",
                                        mime="text/csv",
                                        width='stretch'
                                    )
                                
                                
                                except AlphaVantageError as e:
                                    st.error(f"❌ Fetch error: {str(e)}")
                                except Exception as e:
                                    st.error(f"❌ Unexpected error: {str(e)}")
        
            elif st.session_state.fetch_subtab == "📈 Real-Time Quote":
                st.markdown("### 📈 Real-Time Quote")
            
                default_quote_symbol = st.session_state.alpha_data['symbol']
                if default_quote_symbol and 'quote_symbol_input' not in st.session_state:
                    st.session_state.quote_symbol_input = default_quote_symbol
            
                quote_symbol = st.text_input(
                    "Enter ticker symbol for real-time quote",
                    placeholder="e.g., AAPL, MSFT, TSLA",
                    key='quote_symbol_input'
                )
            
                if st.button("📊 Get Quote", type="primary", width='stretch', key='get_quote_btn'):
                    if not quote_symbol:
                        st.error("Please enter a ticker symbol")
                    else:
                        with st.spinner(f"Fetching quote for {quote_symbol.upper()}..."):
                            try:
                                quote = fetcher.get_quote(quote_symbol)
                            
                                st.session_state.alpha_data['quote_data'] = quote
                                if not st.session_state.alpha_data['symbol']:
                                    st.session_state.alpha_data['symbol'] = quote_symbol.upper()
                            
                                st.markdown(f"### {quote['symbol']} - Latest Quote")
                                st.caption(f"Latest Trading Day: {quote['latest_trading_day']}")
                            
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    change_color = "green" if float(quote['change']) >= 0 else "red"
                                    st.markdown(f"<h2 style='color: {change_color};'>${quote['price']:.2f}</h2>", unsafe_allow_html=True)
                                    st.caption("Current Price")
                            
                                with col2:
                                    st.metric("Change", f"${quote['change']:.2f}", f"{quote['change_percent']}%")
                            
                                with col3:
                                    st.metric("Volume", f"{quote['volume']:,}")
                            
                                st.markdown("---")
                            
                                col4, col5, col6, col7 = st.columns(4)
                                with col4:
                                    st.metric("Open", f"${quote['open']:.2f}")
                                with col5:
                                    st.metric("High", f"${quote['high']:.2f}")
                                with col6:
                                    st.metric("Low", f"${quote['low']:.2f}")
                                with col7:
                                    st.metric("Prev Close", f"${quote['previous_close']:.2f}")
                            
                            except AlphaVantageError as e:
                                st.error(f"❌ Quote error: {str(e)}")
                            except Exception as e:
                                st.error(f"❌ Unexpected error: {str(e)}")
        
            elif st.session_state.fetch_subtab == "🏢 Company Info":
                st.markdown("### 🏢 Company Overview")
            
                default_overview_symbol = st.session_state.alpha_data['symbol']
                if default_overview_symbol and 'overview_symbol_input' not in st.session_state:
                    st.session_state.overview_symbol_input = default_overview_symbol
            
                overview_symbol = st.text_input(
                    "Enter ticker symbol for company information",
                    placeholder="e.g., AAPL, MSFT, GOOGL",
                    key='overview_symbol_input'
                )
            
                if st.button("🔍 Get Company Info", type="primary", width='stretch', key='get_overview_btn'):
                    if not overview_symbol:
                        st.error("Please enter a ticker symbol")
                    else:
                        with st.spinner(f"Fetching company info for {overview_symbol.upper()}..."):
                            try:
                                overview = fetcher.get_company_overview(overview_symbol)
                            
                                st.session_state.alpha_data['overview_data'] = overview
                                if not st.session_state.alpha_data['symbol']:
                                    st.session_state.alpha_data['symbol'] = overview_symbol.upper()
                                if not st.session_state.alpha_data['company_name']:
                                    st.session_state.alpha_data['company_name'] = overview['name']
                            
                                st.markdown(f"### {overview['name']} ({overview['symbol']})")
                                st.caption(f"{overview['exchange']} • {overview['sector']} • {overview['industry']}")
                            
                                st.markdown("#### Description")
                                st.write(overview['description'])
                            
                                st.markdown("---")
                                st.markdown("#### Key Metrics")
                            
                                col1, col2, col3, col4 = st.columns(4)
                                with col1:
                                    market_cap = overview.get('market_cap', 'N/A')
                                    if market_cap != 'N/A' and market_cap:
                                        market_cap_b = float(market_cap) / 1e9
                                        st.metric("Market Cap", f"${market_cap_b:.2f}B")
                                    else:
                                        st.metric("Market Cap", "N/A")
                            
                                with col2:
                                    pe = overview.get('pe_ratio', 'N/A')
                                    st.metric("P/E Ratio", pe if pe else 'N/A')
                            
                                with col3:
                                    div_yield = overview.get('dividend_yield', 'N/A')
                                    if div_yield and div_yield != 'N/A':
                                        st.metric("Dividend Yield", f"{float(div_yield)*100:.2f}%")
                                    else:
                                        st.metric("Dividend Yield", "N/A")
                            
                                with col4:
                                    st.metric("Currency", overview.get('currency', 'N/A'))
                            
                                st.markdown("---")
                            
                                col5, col6 = st.columns(2)
                                with col5:
                                    week_high = overview.get('52_week_high', 'N/A')
                                    st.metric("52 Week High", f"${week_high}" if week_high != 'N/A' else 'N/A')
                            
                                with col6:
                                    week_low = overview.get('52_week_low', 'N/A')
                                    st.metric("52 Week Low", f"${week_low}" if week_low != 'N/A' else 'N/A')
                            
                            except AlphaVantageError as e:
                                st.error(f"❌ Overview error: {str(e)}")
                            except Exception as e:
                                st.error(f"❌ Unexpected error: {str(e)}")
            
            st.markdown("---")
            st.markdown("### ⚠️ Important: Daily Limit")
            st.error("""
            **FREE TIER LIMIT: 25 REQUESTS PER DAY**
            
            You have a very limited number of API calls. Each action uses 1 request:
            - Search = 1 request
            - Fetch Data = 1 request  
            - Real-Time Quote = 1 request
            - Company Info = 1 request
            
            **Example daily usage:**
            - 5 searches + 5 data fetches + 5 quotes = 15 requests (10 remaining)
            - Or: 25 data fetches for different stocks
            
            **How to conserve requests:**
            ✓ Fetch data once and save/download it
            ✓ Use the downloaded CSV for future analysis (upload via "Upload CSV File" tab)
            ✓ Skip unnecessary searches - if you know the ticker, use it directly
            ✓ Avoid fetching the same stock multiple times
            """)
            
            st.markdown("### 💡 Best Practices")
            st.markdown("""
            **Efficient Workflow:**
            1. Know your ticker symbol beforehand (search online if needed)
            2. Fetch "Full (20+ years)" data once per stock
            3. Download the CSV immediately
            4. Use "Upload CSV File" tab for subsequent sessions
            
            **Rate Limiting:**
            - Minimum 12 seconds between requests (automatically enforced)
            - This prevents exceeding the 5 requests/minute limit
            
            **Data Quality:**
            - Daily data includes dividend and split adjustments
            - "Full" range provides 20+ years of historical data
            - Perfect for training ML models with sufficient data
            
            **Need More Requests?**
            - Premium plans start at $49.99/month with unlimited daily requests
            - Visit: https://www.alphavantage.co/premium/
            """)
    
    elif st.session_state.get_data_subtab == "📤 Upload CSV File":
        st.subheader("📤 Smart CSV Upload & Cleaning")
        st.markdown("Upload any CSV file with stock data. The AI agent will automatically identify and extract the required columns.")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            uploaded_file = st.file_uploader(
                "Upload your stock data CSV",
                type=['csv'],
                help="Upload a CSV file with stock data. It should contain date, open, high, low, close, and volume data.",
                key='csv_uploader'
            )
            
            st.markdown("**OR**")
            
            if st.button("📊 Load Sample Data", help="Load a sample stock dataset to try the application", key='load_sample_data'):
                st.session_state.sample_data_loaded = True
            
            df_raw = None
            filename = None
            
            if uploaded_file is not None:
                df_raw = pd.read_csv(uploaded_file)
                filename = uploaded_file.name
                st.success(f"✓ Loaded {len(df_raw)} rows and {len(df_raw.columns)} columns")
            elif st.session_state.get('sample_data_loaded', False):
                df_raw = pd.read_csv("sample_stock_data.csv")
                filename = "sample_stock_data.csv"
                st.info(f"✓ Loaded {len(df_raw)} rows of sample stock data")
                
                cleaner = CSVCleaner()
                result = cleaner.clean_csv(df_raw, filename=filename)
                
                if result['success']:
                    st.session_state.cleaned_df = result['cleaned_df']
                    st.session_state.cleaning_report = result['report']
                    st.session_state.ticker = result.get('ticker', 'AAPL')
                    st.session_state.company_name = result.get('company_name', 'Apple Inc.')
                    st.session_state.last_close = result.get('last_close')
                    st.session_state.last_date = result.get('last_date')
                    
                    st.session_state.alpha_data.update({
                        'symbol': result.get('ticker', 'SAMPLE'),
                        'company_name': result.get('company_name', 'Sample Data'),
                        'cleaned_df': result['cleaned_df'],
                        'last_close': result.get('last_close'),
                        'last_date': result.get('last_date'),
                        'cleaning_report': result['report'],
                        'timestamp': datetime.now(),
                        'source': 'csv_upload'
                    })
            
            if df_raw is not None:
                try:
                    st.subheader("Raw Data Preview")
                    st.dataframe(df_raw.head(10), width='stretch')
                    
                    st.subheader("Column Information")
                    col_info = pd.DataFrame({
                        'Column': df_raw.columns,
                        'Type': df_raw.dtypes.values,
                        'Non-Null': df_raw.count().values,
                        'Sample': [str(df_raw[col].iloc[0])[:50] if len(df_raw) > 0 else '' for col in df_raw.columns]
                    })
                    st.dataframe(col_info, width='stretch')
                    
                    if st.button("🤖 Clean with AI Agent", type="primary", width='stretch', key='clean_data_btn'):
                        with st.spinner("AI is analyzing your data and identifying required columns..."):
                            cleaner = CSVCleaner()
                            result = cleaner.clean_csv(df_raw, filename=filename)
                            
                            if result['success']:
                                st.session_state.cleaned_df = result['cleaned_df']
                                st.session_state.cleaning_report = result['report']
                                st.session_state.ticker = result.get('ticker', 'Unknown')
                                st.session_state.company_name = result.get('company_name', 'Unknown Company')
                                st.session_state.last_close = result.get('last_close')
                                st.session_state.last_date = result.get('last_date')
                                
                                st.session_state.alpha_data.update({
                                    'symbol': result.get('ticker', 'CSV'),
                                    'company_name': result.get('company_name', 'Uploaded CSV'),
                                    'cleaned_df': result['cleaned_df'],
                                    'last_close': result.get('last_close'),
                                    'last_date': result.get('last_date'),
                                    'cleaning_report': result['report'],
                                    'timestamp': datetime.now(),
                                    'source': 'csv_upload'
                                })
                                st.success("✓ Data cleaned successfully! Scroll down to see the results.")
                            else:
                                st.error(f"Error: {result['error']}")
                    
                    if 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
                        st.markdown("---")
                        st.subheader("✨ Cleaned Data")
                        st.dataframe(st.session_state.cleaned_df.head(20), width='stretch')
                        
                        st.subheader("📋 Cleaning Report")
                        if 'cleaning_report' in st.session_state:
                            st.info(st.session_state.cleaning_report)
                        
                        st.subheader("📊 Data Statistics")
                        st.dataframe(st.session_state.cleaned_df.describe(), width='stretch')
                        
                        csv = st.session_state.cleaned_df.to_csv(index=False)
                        st.download_button(
                            label="💾 Download Cleaned CSV",
                            data=csv,
                            file_name=f"cleaned_stock_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                            width='stretch'
                        )
                        
                except Exception as e:
                    st.error(f"Error loading file: {str(e)}")
        
        with col2:
            st.markdown("### Required Columns")
            st.markdown("""
            The AI will identify and extract:
            - **Date**: Trading date
            - **Open**: Opening price
            - **High**: Highest price
            - **Low**: Lowest price
            - **Close**: Closing price
            - **Volume**: Trading volume
            """)
            
            st.markdown("### Features")
            st.markdown("""
            ✓ Auto-detect columns  
            ✓ Handle missing data  
            ✓ Convert data types  
            ✓ Remove duplicates  
            ✓ Sort by date  
            ✓ Validate ranges  
            """)
        
        from utils.educational_content import get_data_education, render_education_section
        st.markdown("---")
        render_education_section(get_data_education())
    
    elif st.session_state.get_data_subtab == "📊 Kaggle Datasets":
        st.subheader("📊 Kaggle Daily Datasets")
        st.markdown("*Auto-updated S&P 500, MAANNG (incl. NVIDIA), and NASDAQ historical data from Kaggle*")
        
        from utils.kaggle_fetcher import get_kaggle_fetcher, check_kaggle_available, KaggleDataError
        
        kaggle_available, kaggle_msg = check_kaggle_available()
        
        if not kaggle_available:
            st.warning(f"⚠️ {kaggle_msg}")
            st.info("Please add KAGGLE_USERNAME and KAGGLE_KEY to your Replit Secrets (or via Settings tab)")
            with st.expander("How to get Kaggle API credentials", expanded=True):
                st.markdown("""
                1. Go to [kaggle.com/settings](https://www.kaggle.com/settings)
                2. Scroll to API section
                3. Click "Create New Token"
                4. Copy the username and key to Replit Secrets
                """)
        
        st.markdown("---")
        
        kaggle_source = st.radio(
            "Select Dataset",
            ["S&P 500 (500 stocks)", "MAANNG (6 tech giants)", "NASDAQ (3,300+ stocks)"],
            horizontal=True,
            key="kaggle_source_select"
        )
        
        if kaggle_available:
            col_status, col_refresh = st.columns([3, 1])
            with col_status:
                st.success("✅ Kaggle API connected")
            with col_refresh:
                if st.button("🔄 Force Refresh", key="kaggle_refresh_btn", width='stretch', help="Re-download latest data from Kaggle"):
                    with st.spinner("Downloading latest data from Kaggle..."):
                        try:
                            fetcher = get_kaggle_fetcher()
                            fetcher.force_refresh_all()
                            for key in ['kaggle_sp500_symbols', 'kaggle_sp500_companies', 'kaggle_nasdaq_symbols',
                                        'kaggle_sp500_date_range', 'kaggle_maanng_date_range', 'kaggle_nasdaq_date_range']:
                                if key in st.session_state:
                                    del st.session_state[key]
                            st.cache_data.clear()
                            st.success("✅ Data refreshed from Kaggle!")
                            st.rerun()
                        except KaggleDataError as e:
                            st.error(f"Refresh failed: {e}")
            
            st.markdown("---")
            
            if "S&P 500" in kaggle_source:
                st.markdown("### S&P 500 Stocks")
                st.markdown("*Daily updated data for top 500 S&P companies*")
                
                sp500_symbol_input = st.text_input(
                    "Enter Stock Symbol",
                    placeholder="e.g., AAPL, MSFT, GOOGL",
                    key="kaggle_sp500_symbol_input",
                    help="Enter a stock symbol from the S&P 500 index"
                )
                
                col_load, col_browse = st.columns(2)
                with col_load:
                    load_sp500_btn = st.button("📥 Load Stock Data", type="primary", width='stretch', key="kaggle_load_sp500")
                with col_browse:
                    browse_sp500_btn = st.button("📋 Browse All S&P 500", width='stretch', key="kaggle_browse_sp500", help="Load the full list of S&P 500 stocks (may take a moment)")
                
                if browse_sp500_btn:
                    with st.spinner("Loading S&P 500 symbol list..."):
                        try:
                            fetcher = get_kaggle_fetcher()
                            symbols = fetcher.list_sp500_symbols()
                            companies_df = fetcher.load_sp500_companies()
                            st.session_state.kaggle_sp500_symbols = symbols
                            st.session_state.kaggle_sp500_companies = companies_df
                        except Exception as e:
                            st.error(f"Failed to load S&P 500 list: {e}")
                
                if 'kaggle_sp500_symbols' in st.session_state and st.session_state.kaggle_sp500_symbols:
                    symbols = st.session_state.kaggle_sp500_symbols
                    companies_df = st.session_state.get('kaggle_sp500_companies')
                    
                    search_term = st.text_input("Filter by symbol or name", placeholder="Type to filter...", key="kaggle_sp500_filter")
                    
                    filtered_symbols = symbols
                    if search_term and companies_df is not None:
                        search_lower = search_term.lower()
                        mask = (
                            companies_df['Symbol'].str.lower().str.contains(search_lower, na=False) |
                            companies_df.get('Shortname', companies_df.get('Longname', pd.Series(['']))).str.lower().str.contains(search_lower, na=False)
                        )
                        filtered_df = companies_df[mask]
                        filtered_symbols = filtered_df['Symbol'].tolist()
                    
                    if filtered_symbols:
                        selected_symbol = st.selectbox(
                            f"Select Stock ({len(filtered_symbols)} available)",
                            filtered_symbols,
                            key="kaggle_sp500_symbol"
                        )
                        if selected_symbol:
                            st.session_state.kaggle_sp500_selected = selected_symbol
                    else:
                        st.warning("No matching stocks found")
                
                symbol_to_use = sp500_symbol_input or st.session_state.get('kaggle_sp500_selected', '')
                if load_sp500_btn and symbol_to_use:
                    symbol_to_load = symbol_to_use.upper().strip()
                    with st.spinner(f"Loading {symbol_to_load} from S&P 500 dataset..."):
                        try:
                            fetcher = get_kaggle_fetcher()
                            stock_df = fetcher.get_sp500_stock(symbol_to_load)
                            
                            if stock_df is not None and not stock_df.empty:
                                st.session_state.cleaned_df = stock_df
                                st.session_state.ticker = symbol_to_load
                                st.session_state.company_name = symbol_to_load
                                st.session_state.last_close = stock_df['close'].iloc[-1] if 'close' in stock_df.columns else None
                                st.session_state.last_date = stock_df['date'].iloc[-1] if 'date' in stock_df.columns else None
                                st.session_state.cleaning_report = f"Loaded {len(stock_df)} days from Kaggle S&P 500 dataset"
                                
                                st.session_state.alpha_data.update({
                                    'symbol': symbol_to_load,
                                    'company_name': symbol_to_load,
                                    'cleaned_df': stock_df,
                                    'last_close': st.session_state.last_close,
                                    'last_date': st.session_state.last_date,
                                    'cleaning_report': st.session_state.cleaning_report,
                                    'timestamp': datetime.now(),
                                    'source': 'kaggle_sp500'
                                })
                                
                                st.success(f"✅ Loaded {len(stock_df)} days of {symbol_to_load} data!")
                                
                                st.markdown("### 📊 Data Preview")
                                st.dataframe(stock_df.tail(10), width='stretch')
                                
                                cols = st.columns(4)
                                with cols[0]:
                                    st.metric("Total Days", len(stock_df))
                                with cols[1]:
                                    if 'close' in stock_df.columns:
                                        st.metric("Latest Close", f"${stock_df['close'].iloc[-1]:.2f}")
                                with cols[2]:
                                    if 'close' in stock_df.columns and len(stock_df) > 1:
                                        change = ((stock_df['close'].iloc[-1] / stock_df['close'].iloc[0]) - 1) * 100
                                        st.metric("Total Change", f"{change:+.2f}%")
                                with cols[3]:
                                    if 'volume' in stock_df.columns:
                                        st.metric("Avg Volume", f"{stock_df['volume'].mean()/1e6:.2f}M")
                            else:
                                st.error(f"No data found for {symbol_to_load} in S&P 500 dataset")
                                st.info("💡 **Tip:** Try the **NASDAQ** dataset - it has 3,300+ stocks.")
                        except KaggleDataError as e:
                            st.error(f"Error loading data: {e}")
                elif load_sp500_btn:
                    st.warning("Please enter a stock symbol first")
            
            elif "MAANNG" in kaggle_source:
                st.markdown("### MAANNG Tech Giants")
                st.markdown("*Daily updated data for Meta, Amazon, Apple, **NVIDIA**, Netflix, and Google*")
                
                maanng_companies = {
                    "META": "Meta (Facebook)",
                    "AMZN": "Amazon",
                    "AAPL": "Apple",
                    "NVDA": "NVIDIA Corporation",
                    "NFLX": "Netflix",
                    "GOOGL": "Google (Alphabet)"
                }
                
                selected_maanng = st.selectbox(
                    "Select Company",
                    list(maanng_companies.keys()),
                    format_func=lambda x: f"{x} - {maanng_companies[x]}",
                    key="kaggle_maanng_symbol"
                )
                
                if selected_maanng:
                    st.markdown(f"**Selected:** {maanng_companies[selected_maanng]} ({selected_maanng})")
                    
                    if st.button("📥 Load Stock Data", type="primary", width='stretch', key="kaggle_load_maanng"):
                        with st.spinner(f"Loading {selected_maanng} data..."):
                            try:
                                fetcher = get_kaggle_fetcher()
                                stock_df = fetcher.get_maanng_stock(selected_maanng)
                                
                                if stock_df is not None and not stock_df.empty:
                                    company_name_full = maanng_companies.get(selected_maanng, selected_maanng)
                                    
                                    st.session_state.cleaned_df = stock_df
                                    st.session_state.ticker = selected_maanng
                                    st.session_state.company_name = company_name_full
                                    st.session_state.last_close = stock_df['close'].iloc[-1] if 'close' in stock_df.columns else None
                                    st.session_state.last_date = stock_df['date'].iloc[-1] if 'date' in stock_df.columns else None
                                    st.session_state.cleaning_report = f"Loaded {len(stock_df)} days from Kaggle MAANNG dataset"
                                    
                                    st.session_state.alpha_data.update({
                                        'symbol': selected_maanng,
                                        'company_name': company_name_full,
                                        'cleaned_df': stock_df,
                                        'last_close': st.session_state.last_close,
                                        'last_date': st.session_state.last_date,
                                        'cleaning_report': st.session_state.cleaning_report,
                                        'timestamp': datetime.now(),
                                        'source': 'kaggle_maanng'
                                    })
                                    
                                    st.success(f"✅ Loaded {len(stock_df)} days of {company_name_full} data!")
                                    
                                    st.markdown("### 📊 Data Preview")
                                    st.dataframe(stock_df.tail(10), width='stretch')
                                    
                                    cols = st.columns(4)
                                    with cols[0]:
                                        st.metric("Total Days", len(stock_df))
                                    with cols[1]:
                                        if 'close' in stock_df.columns:
                                            st.metric("Latest Close", f"${stock_df['close'].iloc[-1]:.2f}")
                                    with cols[2]:
                                        if 'close' in stock_df.columns and len(stock_df) > 1:
                                            change = ((stock_df['close'].iloc[-1] / stock_df['close'].iloc[0]) - 1) * 100
                                            st.metric("Total Change", f"{change:+.2f}%")
                                    with cols[3]:
                                        if 'volume' in stock_df.columns:
                                            st.metric("Avg Volume", f"{stock_df['volume'].mean()/1e6:.2f}M")
                                else:
                                    st.error(f"No data found for {selected_maanng}")
                            except KaggleDataError as e:
                                st.error(f"Error loading data: {e}")
                
            elif "NASDAQ" in kaggle_source:
                st.markdown("### NASDAQ Stocks")
                st.markdown("*Daily updated data for 3,300+ NASDAQ-listed companies*")
                
                nasdaq_symbol_input = st.text_input(
                    "Enter Stock Symbol",
                    placeholder="e.g., AAPL, MSFT, TSLA, NVDA",
                    key="kaggle_nasdaq_symbol_input",
                    help="Enter any NASDAQ-listed stock symbol"
                )
                
                col_load, col_browse = st.columns(2)
                with col_load:
                    load_nasdaq_btn = st.button("📥 Load Stock Data", type="primary", width='stretch', key="kaggle_load_nasdaq")
                with col_browse:
                    browse_nasdaq_btn = st.button("📋 Browse All NASDAQ", width='stretch', key="kaggle_browse_nasdaq", help="Load the full list of 3,300+ NASDAQ stocks (may take a moment)")
                
                if browse_nasdaq_btn:
                    with st.spinner("Loading NASDAQ symbol list (3,300+ stocks)..."):
                        try:
                            fetcher = get_kaggle_fetcher()
                            symbols = fetcher.list_nasdaq_symbols()
                            st.session_state.kaggle_nasdaq_symbols = symbols
                        except Exception as e:
                            st.error(f"Failed to load NASDAQ list: {e}")
                
                if 'kaggle_nasdaq_symbols' in st.session_state and st.session_state.kaggle_nasdaq_symbols:
                    symbols = st.session_state.kaggle_nasdaq_symbols
                    
                    search_term = st.text_input("Filter by symbol", placeholder="Type to filter...", key="kaggle_nasdaq_filter")
                    
                    filtered_symbols = symbols
                    if search_term:
                        search_upper = search_term.upper()
                        filtered_symbols = [s for s in symbols if search_upper in s]
                    
                    if filtered_symbols:
                        selected_symbol = st.selectbox(
                            f"Select Stock ({len(filtered_symbols)} available)",
                            filtered_symbols[:500],
                            key="kaggle_nasdaq_symbol"
                        )
                        if len(filtered_symbols) > 500:
                            st.caption("Showing first 500 matches. Use filter to narrow down.")
                        if selected_symbol:
                            st.session_state.kaggle_nasdaq_selected = selected_symbol
                    else:
                        st.warning("No matching stocks found")
                
                symbol_to_use = nasdaq_symbol_input or st.session_state.get('kaggle_nasdaq_selected', '')
                if load_nasdaq_btn and symbol_to_use:
                    symbol_to_load = symbol_to_use.upper().strip()
                    with st.spinner(f"Loading {symbol_to_load} from NASDAQ dataset..."):
                        try:
                            fetcher = get_kaggle_fetcher()
                            stock_df = fetcher.get_nasdaq_stock(symbol_to_load)
                            
                            if stock_df is not None and not stock_df.empty:
                                st.session_state.cleaned_df = stock_df
                                st.session_state.ticker = symbol_to_load
                                st.session_state.company_name = symbol_to_load
                                st.session_state.last_close = stock_df['close'].iloc[-1] if 'close' in stock_df.columns else None
                                st.session_state.last_date = stock_df['date'].iloc[-1] if 'date' in stock_df.columns else None
                                st.session_state.cleaning_report = f"Loaded {len(stock_df)} days from Kaggle NASDAQ dataset"
                                
                                st.session_state.alpha_data.update({
                                    'symbol': symbol_to_load,
                                    'company_name': symbol_to_load,
                                    'cleaned_df': stock_df,
                                    'last_close': st.session_state.last_close,
                                    'last_date': st.session_state.last_date,
                                    'cleaning_report': st.session_state.cleaning_report,
                                    'timestamp': datetime.now(),
                                    'source': 'kaggle_nasdaq'
                                })
                                
                                st.success(f"✅ Loaded {len(stock_df)} days of {symbol_to_load} data!")
                                
                                st.markdown("### 📊 Data Preview")
                                st.dataframe(stock_df.tail(10), width='stretch')
                                
                                cols = st.columns(4)
                                with cols[0]:
                                    st.metric("Total Days", len(stock_df))
                                with cols[1]:
                                    if 'close' in stock_df.columns:
                                        st.metric("Latest Close", f"${stock_df['close'].iloc[-1]:.2f}")
                                with cols[2]:
                                    if 'close' in stock_df.columns and len(stock_df) > 1:
                                        change = ((stock_df['close'].iloc[-1] / stock_df['close'].iloc[0]) - 1) * 100
                                        st.metric("Total Change", f"{change:+.2f}%")
                                with cols[3]:
                                    if 'volume' in stock_df.columns:
                                        st.metric("Avg Volume", f"{stock_df['volume'].mean()/1e6:.2f}M")
                            else:
                                st.error(f"No data found for {symbol_to_load} in NASDAQ dataset")
                        except KaggleDataError as e:
                            st.error(f"Error loading data: {e}")
                elif load_nasdaq_btn:
                    st.warning("Please enter a stock symbol first")
            
            st.markdown("---")
            with st.expander("ℹ️ About Kaggle Datasets"):
                st.markdown("""
                **Data Sources (all updated daily):**
                - **S&P 500**: Top 500 S&P companies
                - **MAANNG**: Meta, Amazon, Apple, **NVIDIA**, Netflix, Google
                - **NASDAQ**: 3,300+ NASDAQ stocks
                
                **Features:**
                - Historical data going back 20+ years
                - No API rate limits (data is cached locally)
                
                **⚠️ Tip:** For real-time data, use **Alpha Vantage** in the "Fetch Live Data" tab.
                """)
            
            from utils.educational_content import get_data_education, render_education_section
            st.markdown("---")
            render_education_section(get_data_education())

elif st.session_state.active_tab == "📊 Technical Charts":
    st.header("📊 Technical Charts & Analysis")
    show_data_indicator()
    st.markdown("---")
    
    charts_options = ["📊 Data Explorer", "👁 Pattern Detection"]
    charts_index = charts_options.index(st.session_state.charts_subtab) if st.session_state.charts_subtab in charts_options else 0
    selected_charts = st.radio(
        "Chart Options",
        charts_options,
        index=charts_index,
        horizontal=True,
        label_visibility='collapsed'
    )
    if selected_charts != st.session_state.charts_subtab:
        st.session_state.charts_subtab = selected_charts
        st.rerun()
    st.markdown("---")
    
    if st.session_state.charts_subtab == "📊 Data Explorer":
        if 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
            df = st.session_state.cleaned_df
            symbol = st.session_state.alpha_data.get('symbol', 'Stock') if 'alpha_data' in st.session_state else 'Stock'
            
            from utils.advanced_analysis import StockAnalyzer
            analyzer = StockAnalyzer()
            
            close_col = analyzer._get_column(df, ['Close', 'close', 'Adj Close', 'adj_close'])
            high_col = analyzer._get_column(df, ['High', 'high'])
            low_col = analyzer._get_column(df, ['Low', 'low'])
            volume_col = analyzer._get_column(df, ['Volume', 'volume'])
            
            col1, col2, col3, col4, col5 = st.columns(5)
            
            with col1:
                st.metric("Total Days", len(df))
            
            with col2:
                if close_col:
                    latest_price = df[close_col].iloc[-1]
                    st.metric("Latest Close", f"${latest_price:.2f}")
            
            with col3:
                if close_col and len(df) > 1:
                    price_change = ((df[close_col].iloc[-1] / df[close_col].iloc[0]) - 1) * 100
                    st.metric("Total Change", f"{price_change:+.2f}%")
            
            with col4:
                if high_col and low_col and close_col:
                    high_52w = df[high_col].max()
                    low_52w = df[low_col].min()
                    st.metric("52W High/Low", f"${high_52w:.0f} / ${low_52w:.0f}")
            
            with col5:
                if volume_col:
                    avg_vol = df[volume_col].mean()
                    st.metric("Avg Volume", f"{avg_vol/1e6:.2f}M")
            
            st.markdown("---")
            
            explorer_view = st.radio(
                "View Mode",
                ["📊 Multi-Graph Dashboard", "📈 Single Chart View", "📋 Data Table"],
                horizontal=True,
                key="explorer_view_mode"
            )
            
            viz = get_cached_visualizer()
            
            if explorer_view == "📊 Multi-Graph Dashboard":
                from utils.advanced_analysis import create_advanced_chart, create_performance_charts, create_returns_heatmap, StockAnalyzer
                from plotly.subplots import make_subplots
                
                dashboard_analyzer = StockAnalyzer()
                
                st.subheader(f"📊 {symbol} Multi-Graph Dashboard")
                
                col_range, col_empty = st.columns([1, 3])
                with col_range:
                    dash_range = st.selectbox(
                        "Data Range",
                        ["Last 30 Days", "Last 60 Days", "Last 90 Days", "Last 180 Days", "All Data"],
                        index=2,
                        key="dashboard_range"
                    )
                    range_map = {"Last 30 Days": 30, "Last 60 Days": 60, "Last 90 Days": 90, "Last 180 Days": 180, "All Data": len(df)}
                    df_display = df.tail(range_map[dash_range])
                
                st.subheader("📊 Key Statistics")
                
                metrics = dashboard_analyzer.calculate_performance_metrics(df_display)
                
                if metrics:
                    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
                    
                    with stat_col1:
                        st.markdown("**Returns**")
                        st.write(f"Total: {metrics.get('total_return', 0):.2f}%")
                        st.write(f"Annual: {metrics.get('annual_return', 0):.2f}%")
                    
                    with stat_col2:
                        st.markdown("**Risk**")
                        st.write(f"Volatility: {metrics.get('annual_volatility', 0):.2f}%")
                        st.write(f"Max DD: {metrics.get('max_drawdown', 0):.2f}%")
                    
                    with stat_col3:
                        st.markdown("**Risk-Adjusted**")
                        st.write(f"Sharpe: {metrics.get('sharpe_ratio', 0):.2f}")
                        st.write(f"Sortino: {metrics.get('sortino_ratio', 0):.2f}")
                    
                    with stat_col4:
                        st.markdown("**Trading Stats**")
                        st.write(f"Win Rate: {metrics.get('win_rate', 0):.1f}%")
                        st.write(f"Days: {metrics.get('total_days', 0)}")
                
                st.markdown("---")
                
                advanced_fig = create_advanced_chart(df_display, symbol)
                if advanced_fig:
                    st.plotly_chart(advanced_fig, width='stretch', key="explorer_advanced_chart")
                
                st.markdown("---")
                
                col_perf1, col_perf2 = st.columns(2)
                
                cumulative_fig, drawdown_fig, volatility_fig = create_performance_charts(df_display, symbol)
                
                with col_perf1:
                    if cumulative_fig:
                        st.plotly_chart(cumulative_fig, width='stretch', key="explorer_cumulative_chart")
                
                with col_perf2:
                    if drawdown_fig:
                        st.plotly_chart(drawdown_fig, width='stretch', key="explorer_drawdown_chart")
                
                st.markdown("---")
                
                col_vol, col_heat = st.columns(2)
                
                with col_vol:
                    if volatility_fig:
                        st.plotly_chart(volatility_fig, width='stretch', key="explorer_volatility_chart")
                
                with col_heat:
                    heatmap_fig = create_returns_heatmap(df)
                    if heatmap_fig:
                        st.plotly_chart(heatmap_fig, width='stretch', key="explorer_heatmap_chart")
                    else:
                        st.info("Monthly heatmap requires date-indexed data")
            
            elif explorer_view == "📈 Single Chart View":
                if 'chart_type' not in st.session_state:
                    st.session_state.chart_type = "Candlestick"
                
                if 'selected_indicators' not in st.session_state:
                    st.session_state.selected_indicators = ["Moving Average (20)"]
                
                col_chart, col_ind = st.columns([1, 2])
                
                with col_chart:
                    chart_type = st.selectbox(
                        "Chart Type", 
                        ["Candlestick", "Line Chart", "OHLC"],
                        key="chart_type_selector",
                        index=["Candlestick", "Line Chart", "OHLC"].index(st.session_state.chart_type)
                    )
                    st.session_state.chart_type = chart_type
                
                with col_ind:
                    indicators = st.multiselect(
                        "Technical Indicators",
                        [
                            "Moving Average (20)",
                            "Moving Average (50)",
                            "SMA (100)",
                            "SMA (200)",
                            "EMA (20)",
                            "EMA (50)",
                            "RSI",
                            "MACD",
                            "Bollinger Bands"
                        ],
                        default=st.session_state.selected_indicators,
                        key="indicator_selector"
                    )
                    st.session_state.selected_indicators = indicators
                
                if chart_type == "Candlestick":
                    fig = viz.create_candlestick(df, indicators)
                elif chart_type == "Line Chart":
                    fig = viz.create_line_chart(df, indicators)
                else:
                    fig = viz.create_ohlc(df, indicators)
                
                st.plotly_chart(fig, width='stretch')
                
                show_volume = st.checkbox("Show Volume Chart", key='show_volume_chart')
                
                if show_volume:
                    volume_fig = viz.create_volume_chart(df)
                    st.plotly_chart(volume_fig, width='stretch')
            
            else:
                st.subheader("📋 Data Table")
                
                df_with_ind = analyzer.calculate_technical_indicators(df)
                
                show_indicators = st.checkbox("Include Technical Indicators", value=True, key="show_table_indicators")
                
                if show_indicators:
                    st.dataframe(df_with_ind.tail(100), width='stretch')
                else:
                    st.dataframe(df.tail(100), width='stretch')
                
                csv_data = df_with_ind.to_csv() if show_indicators else df.to_csv()
                st.download_button(
                    label="💾 Download Data",
                    data=csv_data,
                    file_name=f"{symbol}_data.csv",
                    mime="text/csv"
                )
        else:
            st.info("👆 Please upload and clean a CSV file in the 'Data Upload & Cleaning' tab first.")
    
    elif st.session_state.charts_subtab == "👁 Pattern Detection":
        st.subheader("👁️ Pattern Detection")
        
        from utils.remote_compute_client import get_remote_compute_client, use_remote_compute
        remote_client = get_remote_compute_client()
        remote_available = remote_client.is_available()
        
        if remote_available:
            st.markdown("*🌐 Remote GPU Processing via Jetson Thor (Cloudflare Tunnel)*")
        else:
            st.markdown("*🚀 Local GPU-Accelerated Processing on DGX Spark GB10*")
        
        if 'force_enable_vision' not in st.session_state:
            st.session_state.force_enable_vision = False
        
        with st.expander("⚙️ Advanced Options (for testing)"):
            st.session_state.force_enable_vision = st.checkbox(
                "Force enable pattern detection (bypass dependency check)",
                value=st.session_state.force_enable_vision,
                help="Enable this if you have ultralytics installed on your system and want to test pattern detection",
                key='force_vision_checkbox_subtab'
            )
            if st.session_state.force_enable_vision:
                st.info("🔓 Pattern detection forced enabled. Make sure ultralytics is installed on your system.")
        
        detector_status = {
            'success': False,
            'model_loaded': False,
            'gpu_available': False,
            'device': 'cpu',
            'error': 'Dependencies not checked yet'
        }
        
        vision_detector = None
        
        if st.session_state.force_enable_vision:
            st.info("🔓 **Bypass Mode Active** - Pattern detection will be attempted when you analyze data. Make sure ultralytics is installed.")
            detector_status = {
                'success': True,
                'model_loaded': True,
                'gpu_available': False,
                'device': 'cpu',
                'error': None,
                'bypass_mode': True
            }
        else:
            try:
                vision_detector = get_cached_pattern_detector()
                detector_status = vision_detector.check_status()
            except Exception as e:
                detector_status = {
                    'success': False,
                    'model_loaded': False,
                    'gpu_available': False,
                    'device': 'cpu',
                    'error': str(e),
                    'bypass_mode': False
                }
        
        st.markdown("### 🖥️ DGX Spark System Status")
        col_status, col_info = st.columns([2, 1])
        
        with col_status:
            if detector_status.get('model_loaded'):
                st.success("✅ YOLOv8 Pattern Detection: Ready")
                st.success("✅ Kaleido Image Engine: Ready")
                
                if detector_status.get('gpu_available'):
                    st.success(f"🎮 GPU: {detector_status.get('gpu_name', 'Blackwell GPU')}")
                    st.info("⚡ **Blackwell GPU Acceleration Enabled**")
                else:
                    st.info("💻 CPU Mode (GPU available on DGX Spark)")
            else:
                st.warning(f"⚠️ Pattern Detection: Not Available ({detector_status.get('error', 'dependencies missing')})")
                
                with st.expander("📋 DGX Spark Installation Instructions"):
                    st.markdown("""
                    **Install dependencies on your DGX Spark GB10:**
                    
                    ```bash
                    # Step 1: Install PyTorch with CUDA 13.0+ support
                    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
                    
                    # Step 2: Install DGX-specific dependencies
                    pip install .[dgx]
                    
                    # Step 3: Verify installation
                    python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
                    python -c "from ultralytics import YOLO; print('YOLOv8 ready')"
                    ```
                    
                    **What gets installed:**
                    - ultralytics (YOLOv8 for pattern detection)
                    - torch + torchvision (PyTorch with CUDA support)
                    - pynvml (GPU monitoring)
                    
                    See `requirements-dgx-spark.txt` for full instructions.
                    """)
        
        with col_info:
            st.success("✅ **100% Local Processing**")
            with st.expander("ℹ️ How it works"):
                st.markdown("""
                **DGX Spark Local Detection:**
                - Zero-latency local processing
                - Grace Blackwell GPU acceleration
                - YOLOv8 pattern recognition
                - Detects: Head & Shoulders, Triangles, Double Tops/Bottoms
                - Complete data privacy (never leaves your system)
                - Optimized for GB10 architecture
                """)
        
        st.markdown("---")
        
        if 'cleaned_df' not in st.session_state or st.session_state.cleaned_df is None:
            st.info("📊 Load stock data via **Get Data** tab to use pattern detection.")
        elif not detector_status.get('model_loaded'):
            pass
        else:
            df = st.session_state.cleaned_df
            viz = get_cached_visualizer()
            
            st.markdown("### 📐 Analysis Configuration")
            
            col_range, col_resolution = st.columns(2)
            
            with col_range:
                analysis_range = st.selectbox(
                    "📅 Time Range to Analyze",
                    [
                        "Last 30 Days",
                        "Last 60 Days",
                        "Last 90 Days",
                        "Last 6 Months",
                        "Last Year",
                        "All Data"
                    ],
                    help="Select which portion of your data to analyze",
                    key='vision_analysis_range_subtab'
                )
            
            with col_resolution:
                analysis_resolution = st.selectbox(
                    "🔍 Chart Resolution",
                    ["Standard (1200x800)", "High (1600x1000)", "Ultra (2000x1200)"],
                    help="Higher resolution provides more detail for pattern detection",
                    key='vision_analysis_resolution_subtab'
                )
            
            range_mapping = {
                "Last 30 Days": 30,
                "Last 60 Days": 60,
                "Last 90 Days": 90,
                "Last 6 Months": 180,
                "Last Year": 365,
                "All Data": len(df)
            }
            
            resolution_mapping = {
                "Standard (1200x800)": (1200, 800),
                "High (1600x1000)": (1600, 1000),
                "Ultra (2000x1200)": (2000, 1200)
            }
            
            days_to_analyze = range_mapping[analysis_range]
            width, height = resolution_mapping[analysis_resolution]
            df_analyze = df.tail(days_to_analyze)
            
            st.info(f"📊 Ready to analyze {len(df_analyze)} days of data at {width}x{height} resolution")
            
            indicators = st.multiselect(
                "Add Technical Indicators to Chart",
                [
                    "Moving Average (20)",
                    "Moving Average (50)",
                    "SMA (100)",
                    "SMA (200)",
                    "EMA (20)",
                    "EMA (50)",
                    "RSI",
                    "MACD",
                    "Bollinger Bands"
                ],
                default=["Moving Average (20)", "Moving Average (50)"],
                key='vision_indicators_subtab'
            )
            
            st.markdown("---")
            
            run_analysis = st.button("🚀 Detect Chart Patterns", type="primary", key='detect_patterns_subtab_btn')
            st.caption("⚡ Local DGX Spark GPU-accelerated detection (zero latency)")
            
            if run_analysis:
                pattern_user = get_current_user()
                can_run_pattern = True
                if not pattern_user:
                    st.error("🔐 Please sign in to run pattern detection. Go to Account tab or use the sidebar to sign in.")
                    can_run_pattern = False
                elif not TokenManager.has_sufficient_balance(pattern_user["id"], TaskType.PATTERN_DETECTION):
                    pd_cost = TokenManager.get_token_cost(TaskType.PATTERN_DETECTION)
                    pd_balance = TokenManager.get_balance(pattern_user["id"])
                    st.error(f"🪙 Insufficient tokens! You need {pd_cost} tokens but have {pd_balance}. Go to Account tab to purchase more.")
                    can_run_pattern = False
                
                if can_run_pattern:
                    st.markdown("---")
                    st.markdown("### 🖥️ Analysis Console")
                    
                    console_output = st.empty()
                    log_messages = []
                    
                    def log(msg):
                        log_messages.append(msg)
                        console_output.code("\n".join(log_messages), language="bash")
                    
                    log("=" * 60)
                    log("DGX SPARK LOCAL PATTERN DETECTION")
                    log("=" * 60)
                    log(f"[INFO] Analysis Region: {analysis_range} ({len(df_analyze)} days)")
                    log(f"[INFO] Chart Resolution: {width}x{height}")
                    log(f"[INFO] Technical Indicators: {len(indicators)} active")
                    log(f"[INFO] Processing Device: {detector_status.get('device', 'cpu').upper()}")
                    log("[INFO] Generating high-resolution chart visualization...")
                    
                    analysis_fig = viz.create_candlestick(df_analyze, indicators)
                    
                    if detector_status.get('bypass_mode'):
                        try:
                            if vision_detector is None:
                                vision_detector = get_cached_pattern_detector()
                            chart_img = vision_detector.plotly_to_image(analysis_fig, width, height)
                        except Exception as e:
                            log(f"[ERROR] Failed to initialize PatternDetector: {str(e)}")
                            st.error(f"❌ Pattern detection failed: {str(e)}")
                            st.info("Make sure ultralytics and torch are installed: `pip install .[dgx]`")
                            chart_img = None
                    else:
                        chart_img = vision_detector.plotly_to_image(analysis_fig, width, height)
                    
                    pattern_detections = None
                    
                    if chart_img is None:
                        log("[ERROR] Chart conversion failed - check kaleido installation")
                        st.error("❌ Failed to convert chart to image")
                    else:
                        log("[SUCCESS] Chart visualization complete")
                        log("")
                        log("[LOCAL GPU] Running YOLOv8 pattern detection...")
                        log("-" * 60)
                        
                        if remote_available and use_remote_compute():
                            log("[INFO] Using remote GPU via Cloudflare Tunnel (Jetson Thor)...")
                            log("[INFO] Sending chart to remote YOLOv8 endpoint...")
                            try:
                                from io import BytesIO
                                import base64
                                buffer = BytesIO()
                                chart_img.save(buffer, format='PNG')
                                buffer.seek(0)
                                
                                remote_result = remote_client.detect_patterns(
                                    chart_image=buffer.getvalue(),
                                    timeframe=analysis_range,
                                    confidence_threshold=0.5
                                )
                                
                                if remote_result.get('status') == 'success':
                                    patterns_data = remote_result.get('patterns', {})
                                    detections = patterns_data.get('detections', [])
                                    
                                    formatted_detections = []
                                    for det in detections:
                                        formatted_detections.append({
                                            'pattern': det.get('class', det.get('pattern', 'Unknown')),
                                            'label': det.get('class', det.get('pattern', 'Unknown')),
                                            'confidence': det.get('confidence', 0),
                                            'score': det.get('confidence', 0),
                                            'bbox': det.get('bbox', [])
                                        })
                                    
                                    pattern_detections = {
                                        'success': True,
                                        'count': patterns_data.get('patterns_found', len(formatted_detections)),
                                        'detections': formatted_detections,
                                        'inference_time_ms': 0,
                                        'source': 'remote_jetson_thor',
                                        'annotated_image': chart_img
                                    }
                                    log(f"[SUCCESS] Remote detection complete: {pattern_detections['count']} pattern(s)")
                                else:
                                    log(f"[WARNING] Remote detection failed, falling back to local...")
                                    pattern_detections = None
                            except Exception as e:
                                log(f"[WARNING] Remote compute error: {str(e)}, falling back to local...")
                                pattern_detections = None
                        
                        if pattern_detections is None:
                            log("[INFO] Initializing Blackwell GPU accelerated inference...")
                            log("[INFO] Loading YOLOv8 stock pattern detection model...")
                            log("[INFO] Running detection on local hardware...")
                            
                            pattern_detections = vision_detector.detect_patterns(chart_img, "chart.png")
                        
                        if pattern_detections.get('success', False):
                            inference_time = pattern_detections.get('inference_time_ms', 0)
                            log(f"[SUCCESS] Pattern detection complete: {pattern_detections.get('count', 0)} pattern(s) detected")
                            log(f"[PERFORMANCE] Inference time: {inference_time:.2f}ms on {detector_status.get('device', 'cpu').upper()}")
                        else:
                            log(f"[ERROR] Pattern detection failed: {pattern_detections.get('error', 'Unknown error')}")
                        
                        log("")
                        log("=" * 60)
                        log("ANALYSIS COMPLETE")
                        log("=" * 60)
                        
                        if pattern_detections.get('success', False):
                            pd_token_result = TokenManager.deduct_tokens(
                                user_id=pattern_user["id"],
                                task_type=TaskType.PATTERN_DETECTION,
                                stock_symbol=st.session_state.get('ticker', 'UNKNOWN')
                            )
                            if pd_token_result["success"]:
                                st.info(f"🪙 {pd_token_result['tokens_used']} tokens used. Balance: {pd_token_result['new_balance']}")
                        
                        st.markdown("---")
                        st.markdown("### 📊 Detected Patterns")
                    
                    if pattern_detections.get('success', False):
                        pattern_count = pattern_detections.get('count', 0)
                        
                        if pattern_count > 0:
                            st.success(f"✓ Found {pattern_count} chart pattern(s)")
                            
                            col_img, col_details = st.columns([2, 1])
                            
                            with col_img:
                                st.markdown("**Annotated Chart**")
                                if 'annotated_image_url' in pattern_detections:
                                    st.image(pattern_detections['annotated_image_url'], width='stretch', caption="YOLOv8 Pattern Detection")
                                elif 'annotated_image' in pattern_detections:
                                    st.image(pattern_detections['annotated_image'], width='stretch')
                                else:
                                    st.warning("Annotated image not available in response")
                            
                            with col_details:
                                st.markdown("**Detected Patterns**")
                                if 'detections' in pattern_detections and len(pattern_detections['detections']) > 0:
                                    for i, detection in enumerate(pattern_detections['detections'], 1):
                                        pattern_name = detection.get('pattern', detection.get('label', 'Unknown'))
                                        st.markdown(f"**{i}. {pattern_name}**")
                                        
                                        confidence = detection.get('confidence', detection.get('score', 0))
                                        confidence_pct = confidence * 100 if confidence < 1.5 else confidence
                                        st.metric("Confidence", f"{confidence_pct:.1f}%")
                                        st.markdown("---")
                                    
                                    pattern_names = [d.get('pattern', d.get('label', '')) for d in pattern_detections['detections']]
                                    
                                    st.markdown("**Trading Signal:**")
                                    implications = ""
                                    if any('Head and shoulders top' in p for p in pattern_names) or any('M_Head' in p for p in pattern_names):
                                        st.warning("⚠️ **Bearish Reversal**")
                                        implications = "Bearish reversal pattern detected - potential downside"
                                    elif any('Head and shoulders bottom' in p for p in pattern_names) or any('W_Bottom' in p for p in pattern_names):
                                        st.success("✅ **Bullish Reversal**")
                                        implications = "Bullish reversal pattern detected - potential upside"
                                    elif any('Triangle' in p for p in pattern_names):
                                        st.info("📊 **Continuation Pattern**")
                                        implications = "Continuation pattern - trend likely to continue"
                                    
                                    alpha = st.session_state.alpha_data
                                    symbol = alpha.get('symbol', '') or st.session_state.get('ticker_symbol', 'Unknown')
                                    pattern_list = []
                                    for det in pattern_detections['detections']:
                                        conf = det.get('confidence', det.get('score', 0))
                                        conf_val = conf if conf <= 1 else conf / 100
                                        pattern_list.append({
                                            'name': det.get('pattern', det.get('label', 'Unknown')),
                                            'confidence': conf_val
                                        })
                                    
                                    dominant = pattern_list[0]['name'] if pattern_list else None
                                    avg_conf = sum(p['confidence'] for p in pattern_list) / len(pattern_list) if pattern_list else 0
                                    
                                    ContextManager.update_pattern_signals(
                                        symbol=symbol,
                                        patterns=pattern_list,
                                        timeframe=f"{chart_resolution}min" if chart_resolution else "Daily",
                                        dominant_pattern=dominant,
                                        implications=implications,
                                        overall_confidence=avg_conf * 100,
                                        source="YOLOv8 Local Detection"
                                    )
                                else:
                                    st.info("Detection data not available in response")
                        else:
                            st.info("No classic chart patterns detected in this region. Try a different time range or resolution.")
                    else:
                        error_msg = pattern_detections.get('error', 'Unknown error occurred')
                        st.error(f"❌ Pattern detection failed: {error_msg}")
                        st.info("Check System Status above. Install ultralytics if running on DGX Spark: `pip install ultralytics`")
        
        st.markdown("---")
        st.markdown("### ℹ️ About Pattern Detection")
        st.markdown("""
        **Technology:** YOLOv8 Object Detection (Local GPU Processing)  
        **Model Accuracy:** 93.2% mAP@0.5
        
        **Detected Patterns:**
        - Head and Shoulders Top/Bottom (reversal patterns)
        - M_Head (Double Top) / W_Bottom (Double Bottom)
        - Triangle (continuation pattern)
        - StockLine (trendlines and support/resistance)
        
        **Important Notes:**
        - Uses visual pattern recognition, not numerical data analysis
        - Complements your LSTM predictions with chart pattern insights
        - Pattern detection accuracy depends on chart quality and clarity
        - Not financial advice - combine with other analysis methods
        """)
    
    st.markdown("---")
    from utils.educational_content import get_technical_charts_education, render_education_section
    render_education_section(get_technical_charts_education())

elif st.session_state.active_tab == "🎯 Predictions":
    st.header("🎯 Predictions & ML Models")
    show_data_indicator()
    st.markdown("---")
    
    pred_options = ["🧠 Train Model", "🔮 Make Predictions", "📜 History", "💾 Saved Models"]
    pred_index = pred_options.index(st.session_state.predictions_subtab) if st.session_state.predictions_subtab in pred_options else 0
    selected_pred = st.radio(
        "Prediction Options",
        pred_options,
        index=pred_index,
        horizontal=True,
        label_visibility='collapsed'
    )
    if selected_pred != st.session_state.predictions_subtab:
        st.session_state.predictions_subtab = selected_pred
        st.rerun()
    st.markdown("---")
    
    if st.session_state.predictions_subtab == "🧠 Train Model":
        if 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
            df = st.session_state.cleaned_df
            
            st.info("🖥️ Training on DGX Spark (Local GPU/CPU)")
            
            st.markdown("---")
            st.markdown("### Model Configuration")
            
            ml_method = st.selectbox(
                "🔬 Select ML Method",
                [
                    "LSTM (Long Short-Term Memory)",
                    "GRU (Gated Recurrent Unit)",
                    "Bidirectional LSTM",
                    "XGBoost (Coming Soon)",
                    "Transformer (Coming Soon)"
                ],
                index=0,
                help="Choose the machine learning algorithm for stock prediction.",
                key='ml_method_selector'
            )
            
            model_type_mapping = {
                "LSTM (Long Short-Term Memory)": "lstm",
                "GRU (Gated Recurrent Unit)": "gru",
                "Bidirectional LSTM": "bidirectional_lstm",
                "XGBoost (Coming Soon)": "xgboost",
                "Transformer (Coming Soon)": "transformer"
            }
            
            selected_model_type = model_type_mapping[ml_method]
            
            if ml_method in ["XGBoost (Coming Soon)", "Transformer (Coming Soon)"]:
                st.info("🚧 This ML method is not yet implemented. Currently LSTM, GRU, and Bidirectional LSTM are available.")
            else:
                model_descriptions = {
                    "LSTM (Long Short-Term Memory)": "📘 LSTM excels at learning long-term dependencies in time series data. Uses memory cells to remember important patterns over time.",
                    "GRU (Gated Recurrent Unit)": "⚡ GRU is similar to LSTM but simpler and faster to train. Great for when you need quick results with good accuracy.",
                    "Bidirectional LSTM": "🔄 Bi-LSTM processes data in both forward and backward directions, capturing context from past and future. Best for complex patterns."
                }
                if ml_method in model_descriptions:
                    st.info(model_descriptions[ml_method])
            
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if selected_model_type in ['lstm', 'gru', 'bidirectional_lstm']:
                    layer_name = "LSTM" if selected_model_type == 'lstm' else "GRU" if selected_model_type == 'gru' else "Bi-LSTM"
                    st.subheader(f"{layer_name} Architecture")
                    lstm_units_1 = st.slider(f"{layer_name} Layer 1 Units", 32, 256, 128, 32, key='lstm_units_1')
                    lstm_units_2 = st.slider(f"{layer_name} Layer 2 Units", 32, 128, 64, 32, key='lstm_units_2')
                    dropout_rate = st.slider("Dropout Rate", 0.1, 0.5, 0.2, 0.05, key='dropout_rate')
                else:
                    lstm_units_1 = 128
                    lstm_units_2 = 64
                    dropout_rate = 0.2
                
            with col2:
                st.subheader("Training Parameters")
                epochs = st.slider("Epochs", 10, 200, 50, 10, key='epochs_slider')
                batch_size = st.selectbox("Batch Size", [16, 32, 64, 128], index=1, key='batch_size_selector')
                lookback = st.slider("Lookback Period (days)", 10, 90, 60, 5, key='lookback_slider')
            
            st.markdown("---")
            
            st.subheader("🧠 Neural Network Architecture Preview")
            from utils.nn_visualizer import NeuralNetworkVisualizer
            nn_viz = NeuralNetworkVisualizer()
            
            preview_config = {
                'model_type': selected_model_type,
                'lookback': lookback,
                'lstm_units_1': lstm_units_1,
                'lstm_units_2': lstm_units_2
            }
            architecture = nn_viz.get_architecture_from_config(preview_config)
            preview_fig = nn_viz.create_network_diagram(architecture, title="🔮 Your Neural Network Architecture")
            st.plotly_chart(preview_fig, width='stretch')
            
            st.markdown("---")
            
            st.markdown("""
            <div style='background: #1a1a2e; padding: 10px 15px; border-radius: 6px; border-left: 3px solid #00ffff; margin-bottom: 15px;'>
                <span style='color: #00ffff; font-weight: bold;'>💡 Why train here?</span>
                <span style='color: #e0e0e0;'> You choose the data. You see every metric. Pure ML, zero fluff.</span>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("🚀 Start Training", type="primary", width='stretch', key='start_training_btn'):
                train_user = get_current_user()
                can_train = True
                if not train_user:
                    st.error("🔐 Please sign in to train ML models. Go to Account tab or use the sidebar to sign in.")
                    can_train = False
                elif not TokenManager.has_sufficient_balance(train_user["id"], TaskType.ML_TRAINING):
                    tr_cost = TokenManager.get_token_cost(TaskType.ML_TRAINING)
                    tr_balance = TokenManager.get_balance(train_user["id"])
                    st.error(f"🪙 Insufficient tokens! You need {tr_cost} tokens but have {tr_balance}. Go to Account tab to purchase more.")
                    can_train = False
                
                if can_train:
                    config = {
                        'model_type': selected_model_type,
                        'lstm_units_1': lstm_units_1,
                        'lstm_units_2': lstm_units_2,
                        'dropout_rate': dropout_rate,
                        'epochs': epochs,
                        'batch_size': batch_size,
                        'lookback': lookback
                    }
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    nn_animation_placeholder = st.empty()
                    
                    with st.spinner("Training model locally... This may take a few minutes."):
                        status_text.text("🔧 Training model on local CPU/GPU...")
                        trainer = get_cached_trainer()
                        
                        architecture = nn_viz.get_architecture_from_config(config)
                        training_html = nn_viz.create_animated_training_html(architecture)
                        
                        try:
                            with nn_animation_placeholder.container():
                                components.html(training_html, height=600, scrolling=False)
                            
                            result = trainer.train_model(df, config, progress_bar, status_text)
                        finally:
                            nn_animation_placeholder.empty()
                        
                        if result.get('success', False):
                            st.session_state.trained_model = result['model']
                            st.session_state.training_history = result['history']
                            st.session_state.model_config = config
                            st.session_state.scaler = trainer.scaler
                            st.session_state.training_backend = 'local'
                            
                            tr_token_result = TokenManager.deduct_tokens(
                                user_id=train_user["id"],
                                task_type=TaskType.ML_TRAINING,
                                stock_symbol=st.session_state.get('ticker', 'UNKNOWN')
                            )
                            if tr_token_result["success"]:
                                st.info(f"🪙 {tr_token_result['tokens_used']} tokens used. Balance: {tr_token_result['new_balance']}")
                            
                            st.success("✓ Model trained successfully!")
                            
                            col1, col2 = st.columns(2)
                            with col1:
                                st.subheader("Training Loss")
                                fig_loss = trainer.plot_training_history(result['history'], 'loss')
                                st.plotly_chart(fig_loss, width='stretch')
                            
                            with col2:
                                st.subheader("Validation Loss")
                                fig_val = trainer.plot_training_history(result['history'], 'val_loss')
                                st.plotly_chart(fig_val, width='stretch')
                            
                            symbol = st.session_state.get('ticker', 'UNKNOWN')
                            model_id = trainer.save_to_registry(
                                symbol=symbol,
                                model=result['model'],
                                config=config,
                                result=result,
                                source='interactive'
                            )
                            st.session_state.active_model_id = model_id
                            
                            from utils.model_registry import ModelRegistry
                            ModelRegistry.set_active_model(model_id)
                            
                            st.info(f"✅ Model saved to registry (ID: {model_id})")
                            
                            model_name = f"lstm_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                            trainer.save_model(result['model'], model_name, config)
                            st.caption(f"Legacy backup: {model_name}")
                        else:
                            st.error(f"Training failed: {result.get('error', 'Unknown error')}")
            
            if 'training_history' in st.session_state:
                st.markdown("---")
                st.subheader("📈 Training Metrics")
                
                history = st.session_state.training_history
                metrics_df = pd.DataFrame({
                    'Epoch': range(1, len(history['loss']) + 1),
                    'Training Loss': history['loss'],
                    'Validation Loss': history.get('val_loss', [0] * len(history['loss']))
                })
                st.dataframe(metrics_df, width='stretch')
        
        else:
            st.info("📊 **Ready to train!** Load stock data first using the **Get Data** tab (Alpha Vantage, Kaggle, or CSV upload).")

    elif st.session_state.predictions_subtab == "🔮 Make Predictions":
        st.error("⚠️ **IMPORTANT DISCLAIMER**")
        st.markdown("""
        **This is NOT financial advice.** Predictions shown here are generated by machine learning models 
        for testing and educational purposes only. The creator is **NOT responsible** for any financial 
        losses or decisions made based on these predictions.
        
        **Always do your own research** and consult qualified financial advisors before making investment decisions.
        """)
        st.markdown("---")
        
        if 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
            df = st.session_state.cleaned_df
            
            st.info("🖥️ Running predictions on DGX Spark (Local GPU/CPU)")
            
            st.markdown("---")
            st.markdown("### ⚙️ Prediction Settings")
            
            col1, col2 = st.columns(2)
            
            valid_data_ranges = [
                "Last Week",
                "Last 2 Weeks",
                "Last 30 Days",
                "Last 60 Days",
                "Last 100 Days",
                "Last 200 Days"
            ]
            if 'prediction_data_range' in st.session_state and st.session_state.prediction_data_range not in valid_data_ranges:
                st.session_state.prediction_data_range = "Last 200 Days"
            
            with col1:
                data_range = st.selectbox(
                    "📅 Data Range",
                    valid_data_ranges,
                    index=5,
                    help="Select how much historical data to use (max 200 days for optimal predictions). Less data = faster predictions.",
                    key='prediction_data_range'
                )
                
                range_mapping = {
                    "Last Week": 7,
                    "Last 2 Weeks": 14,
                    "Last 30 Days": 30,
                    "Last 60 Days": 60,
                    "Last 100 Days": 100,
                    "Last 200 Days": 200
                }
                num_days = range_mapping[data_range]
                df_filtered = df.tail(num_days).copy()
                
                st.caption(f"Using {len(df_filtered)} days of data")
            
            with col2:
                prediction_horizon = st.slider(
                    "📅 Prediction Horizon (Days Ahead)",
                    min_value=1,
                    max_value=30,
                    value=1,
                    step=1,
                    help="How many days into the future to predict. 1 = next day only, 30 = full month forecast.",
                    key='prediction_horizon_slider'
                )
                
                if prediction_horizon > 1:
                    st.caption(f"🔮 Forecasting {prediction_horizon} days into the future")
                else:
                    st.caption("📊 Single-day ahead prediction")
            
            col3, col4 = st.columns(2)
            
            with col3:
                mc_samples = st.slider(
                    "🎲 Monte Carlo Samples",
                    min_value=5,
                    max_value=50,
                    value=30,
                    step=5,
                    help="More samples = more accurate but slower. 10-15 samples is usually fast and accurate enough.",
                    key='mc_samples_slider'
                )
                
                speed_estimate = "⚡ Very Fast" if mc_samples <= 10 else "🚀 Fast" if mc_samples <= 20 else "⏱️ Moderate" if mc_samples <= 30 else "🐌 Slower"
                st.caption(f"Speed: {speed_estimate}")
            
            with col4:
                forecast_mode = st.radio(
                    "Forecast Method",
                    ["Recursive", "Direct"],
                    index=0,
                    help="Recursive: Each prediction feeds into next (good for short-term). Direct: Independent predictions (experimental).",
                    key='forecast_mode_radio'
                ) if prediction_horizon > 1 else "Single"
            
            st.markdown("---")
            
            model_choice = st.selectbox(
                "Select Model",
                ["Current Session Model"] + [f for f in os.listdir('models') if f.endswith('.h5')] if os.path.exists('models') else ["Current Session Model"],
                key='model_choice_selector'
            )
            
            st.markdown("""
            <div style='background: #1a1a2e; padding: 10px 15px; border-radius: 6px; border-left: 3px solid #ff00ff; margin-bottom: 15px;'>
                <span style='color: #ff00ff; font-weight: bold;'>🎯 Real predictions</span>
                <span style='color: #e0e0e0;'> — Your data + Monte Carlo uncertainty = honest probability ranges.</span>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("🔮 Generate Predictions", type="primary", width='stretch', key='generate_predictions_btn'):
                pred_user = get_current_user()
                if not pred_user:
                    st.error("🔐 Please sign in to make predictions. Go to Account tab or use the sidebar to sign in.")
                elif not TokenManager.has_sufficient_balance(pred_user["id"], TaskType.ML_PREDICTION):
                    cost = TokenManager.get_token_cost(TaskType.ML_PREDICTION)
                    balance = TokenManager.get_balance(pred_user["id"])
                    st.error(f"🪙 Insufficient tokens! You need {cost} tokens but have {balance}. Go to Account tab to purchase more.")
                elif 'trained_model' not in st.session_state:
                    st.error("❌ No trained model available. Please train a model first in the Train Model tab.")
                else:
                    lookback = st.session_state.get('model_config', {}).get('lookback', 60)
                    
                    if len(df_filtered) <= lookback:
                        st.error(f"⚠️ Not enough data! You need at least {lookback + 1} days of data, but you selected {len(df_filtered)} days. Please increase the data range.")
                    else:
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        nn_prediction_placeholder = st.empty()
                        
                        status_text.text(f"🔄 Generating predictions with {mc_samples} Monte Carlo samples...")
                        
                        from utils.nn_visualizer import NeuralNetworkVisualizer
                        import streamlit.components.v1 as components
                        
                        nn_viz = NeuralNetworkVisualizer()
                        model_config = st.session_state.get('model_config', {})
                        architecture = nn_viz.get_architecture_from_config(model_config)
                        prediction_html = nn_viz.create_animated_prediction_html(architecture, days_ahead=prediction_horizon)
                        
                        with nn_prediction_placeholder:
                            components.html(prediction_html, height=600, scrolling=False)
                        
                        predictor = get_cached_predictor()
                        
                        try:
                            scaler = st.session_state.get('scaler', None)
                            predictions = predictor.predict(
                                st.session_state.trained_model,
                                df_filtered,
                                st.session_state.get('model_config', {}),
                                scaler=scaler,
                                days_ahead=prediction_horizon,
                                mc_samples=mc_samples,
                                progress_callback=lambda p: progress_bar.progress(p / 100)
                            )
                        finally:
                            nn_prediction_placeholder.empty()
                        
                        progress_bar.progress(1.0)
                        status_text.text("✅ Predictions complete!")
                        
                        if len(predictions) == 0 or 'predicted_price' not in predictions.columns:
                            st.error("⚠️ Prediction generation failed. The model encountered an error. Please try with fewer Monte Carlo samples or a shorter prediction horizon.")
                        else:
                            st.session_state.predictions = predictions
                            
                            st.success("✓ Predictions generated!")
                            
                            latest = predictions.iloc[-1]
                            price_min = latest['predicted_price'] - latest['uncertainty']
                            price_max = latest['predicted_price'] + latest['uncertainty']
                            
                            st.markdown("### 🎯 Main Price Target")
                            col1, col2 = st.columns([1, 1])
                            with col1:
                                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                st.metric("Target Price", f"${latest['predicted_price']:.2f}", 
                                         f"{((latest['predicted_price'] - latest['close']) / latest['close'] * 100):+.2f}%")
                                st.markdown('</div>', unsafe_allow_html=True)
                            
                            with col2:
                                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                st.markdown(f"**Price Range:** ${price_min:.2f} - ${price_max:.2f}")
                                st.markdown(f"**Confidence:** ±${latest['uncertainty']:.2f}")
                                st.markdown('</div>', unsafe_allow_html=True)
                            
                            st.markdown("---")
                            st.markdown("### 📊 Detailed Metrics")
                            
                            metrics = predictor.calculate_metrics(predictions)
                            
                            alpha = st.session_state.alpha_data
                            symbol = alpha.get('symbol', '') or st.session_state.get('ticker_symbol', 'Unknown')
                            company_name = alpha.get('company_name', '') or symbol
                            prediction_settings = {
                                'data_range': data_range,
                                'prediction_horizon': prediction_horizon,
                                'mc_samples': mc_samples,
                                'forecast_mode': forecast_mode if prediction_horizon > 1 else 'Single',
                                'model_name': model_choice,
                                'lookback': st.session_state.get('model_config', {}).get('lookback', 60),
                            }
                            log_prediction(symbol, company_name, predictions, metrics, prediction_settings)
                            
                            token_result = TokenManager.deduct_tokens(
                                user_id=pred_user["id"],
                                task_type=TaskType.ML_PREDICTION,
                                stock_symbol=symbol,
                                model_type=model_choice
                            )
                            if token_result["success"]:
                                st.info(f"🪙 {token_result['tokens_used']} tokens used. Balance: {token_result['new_balance']}")
                            
                            current_price = latest['close']
                            predicted_price = latest['predicted_price']
                            price_change_pct_calc = ((predicted_price - current_price) / current_price) * 100
                            direction = "UP" if price_change_pct_calc > 0 else "DOWN" if price_change_pct_calc < 0 else "FLAT"
                            
                            ContextManager.update_model_insights(
                                symbol=symbol,
                                direction=direction,
                                predicted_change_pct=price_change_pct_calc,
                                confidence=metrics.get('confidence', 50.0),
                                horizon_days=prediction_horizon,
                                model_accuracy=metrics.get('accuracy'),
                                mc_low=price_min,
                                mc_high=price_max,
                                train_loss=st.session_state.get('training_history', {}).get('loss', [None])[-1] if st.session_state.get('training_history') else None,
                                val_loss=st.session_state.get('training_history', {}).get('val_loss', [None])[-1] if st.session_state.get('training_history') else None,
                                source=f"LSTM Model ({model_choice})"
                            )
                            
                            col1, col2, col3, col4, col5 = st.columns(5)
                            
                            with col1:
                                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                st.metric("Current Price", f"${latest['close']:.2f}")
                                st.markdown('</div>', unsafe_allow_html=True)
                            
                            with col2:
                                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                st.metric("Min Target", f"${price_min:.2f}")
                                st.markdown('</div>', unsafe_allow_html=True)
                            
                            with col3:
                                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                st.metric("Max Target", f"${price_max:.2f}")
                                st.markdown('</div>', unsafe_allow_html=True)
                            
                            with col4:
                                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                confidence_score = metrics.get('confidence')
                                if confidence_score is not None:
                                    confidence_color = '#00ff88' if confidence_score >= 70 else '#ffa500' if confidence_score >= 50 else '#ff4444'
                                    st.markdown(f'<p style="color: {confidence_color}; font-weight: bold; font-size: 1.2em;">Confidence</p>', unsafe_allow_html=True)
                                    st.markdown(f'<p style="color: {confidence_color}; font-weight: bold; font-size: 1.5em;">{confidence_score:.1f}%</p>', unsafe_allow_html=True)
                                else:
                                    st.markdown('<p style="color: #ffa500; font-weight: bold; font-size: 1.2em;">Confidence</p>', unsafe_allow_html=True)
                                    st.markdown('<p style="color: #ffa500; font-weight: bold; font-size: 1.2em;">Unavailable</p>', unsafe_allow_html=True)
                                    st.caption("⚠️ Invalid data")
                                st.markdown('</div>', unsafe_allow_html=True)
                            
                            with col5:
                                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                signal = latest['signal']
                                prob_up = latest['prob_up'] * 100
                                signal_class = 'buy-signal' if signal == 'BUY' else 'hold-signal'
                                st.markdown(f'<p class="{signal_class}">{signal} ({prob_up:.1f}%)</p>', unsafe_allow_html=True)
                                st.markdown('</div>', unsafe_allow_html=True)
                            
                            st.markdown("---")
                            
                            if prediction_horizon > 1 and 'future_forecast' in predictions.columns:
                                st.subheader(f"🔮 {prediction_horizon}-Day Future Forecast")
                                
                                future_data = predictions['future_forecast'].iloc[0]
                                if future_data and isinstance(future_data, dict):
                                    last_date = predictions['date'].iloc[-1] if 'date' in predictions.columns else None
                                    forecast_fig = predictor.plot_future_forecast(predictions, last_date)
                                    
                                    if forecast_fig:
                                        st.plotly_chart(forecast_fig, width='stretch')
                                        
                                        st.markdown("### 📈 Future Price Targets")
                                        forecast_df = pd.DataFrame({
                                            'Day': range(1, len(future_data['predictions']) + 1),
                                            'Predicted Price': [f"${p:.2f}" for p in future_data['predictions']],
                                            'Uncertainty': [f"±${u:.2f}" for u in future_data['uncertainties']]
                                        })
                                        st.dataframe(forecast_df, width='stretch')
                                        
                                        final_forecast = future_data['predictions'][-1]
                                        current_price = predictions['close'].iloc[-1]
                                        price_change_pct = ((final_forecast - current_price) / current_price) * 100
                                        
                                        st.info(f"📊 **{prediction_horizon}-Day Forecast Summary:** "
                                               f"Starting at ${current_price:.2f}, "
                                               f"predicted to reach ${final_forecast:.2f} "
                                               f"({price_change_pct:+.2f}%) in {prediction_horizon} days.")
                                
                                st.markdown("---")
                            
                            st.subheader("📊 Historical Predictions vs Actual")
                            
                            fig = predictor.plot_predictions(predictions)
                            st.plotly_chart(fig, width='stretch')
                            
                            st.markdown("---")
                            st.subheader("📋 Prediction Details")
                            st.dataframe(predictions.tail(20), width='stretch')
                            
                            csv = predictions.to_csv(index=False)
                            st.download_button(
                                label="💾 Download Predictions",
                                data=csv,
                                file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                mime="text/csv"
                            )
        
        else:
            st.info("📊 **Ready to predict!** Load stock data first using the **Get Data** tab to generate predictions.")
    
    elif st.session_state.predictions_subtab == "📜 History":
        load_prediction_history()
        
        st.markdown("""
        Track all your stock predictions in one place. Review past predictions, compare results, 
        and export your history for analysis.
        """)
        st.markdown("---")
        
        db = get_prediction_db()
        db_status = "🟢 Database Connected" if db.is_available else "🟡 Session Storage Only"
        st.caption(f"Storage: {db_status}")
        
        history = st.session_state.prediction_history
        
        if not history:
            st.info("📊 No predictions yet! Generate predictions in the 'Make Predictions' tab to start building your history.")
            st.markdown("""
            ### Getting Started
            1. **Load Data** - Go to 'Get Data' to load stock data
            2. **Train Model** - Use 'Train Model' tab to build your prediction model
            3. **Generate Predictions** - Run predictions in the 'Make Predictions' tab
            4. **Track History** - All predictions will automatically appear here!
            """)
        else:
            col1, col2, col3 = st.columns([2, 2, 1])
            
            with col1:
                unique_symbols = list(set(entry.get('symbol', 'Unknown') for entry in history))
                unique_symbols.sort()
                filter_symbol = st.selectbox(
                    "🔍 Filter by Symbol",
                    ["All Symbols"] + unique_symbols,
                    key="history_symbol_filter"
                )
            
            with col2:
                sort_options = {
                    "Newest First": ("timestamp", True),
                    "Oldest First": ("timestamp", False),
                    "Highest Confidence": ("confidence", True),
                    "Lowest Confidence": ("confidence", False),
                    "Symbol A-Z": ("symbol", False),
                }
                sort_choice = st.selectbox(
                    "📊 Sort By",
                    list(sort_options.keys()),
                    key="history_sort_choice"
                )
            
            with col3:
                if st.button("🗑️ Clear All", type="secondary", help="Delete all prediction history"):
                    st.session_state.prediction_history = []
                    if db.is_available:
                        db.clear_all_predictions()
                    st.rerun()
            
            filtered_history = history.copy()
            if filter_symbol != "All Symbols":
                filtered_history = [e for e in filtered_history if e.get('symbol') == filter_symbol]
            
            sort_key, reverse = sort_options[sort_choice]
            if sort_key == "confidence":
                filtered_history.sort(
                    key=lambda x: x.get('metrics', {}).get('confidence') or 0,
                    reverse=reverse
                )
            elif sort_key == "timestamp":
                filtered_history.sort(
                    key=lambda x: x.get('timestamp', ''),
                    reverse=reverse
                )
            else:
                filtered_history.sort(
                    key=lambda x: x.get(sort_key, ''),
                    reverse=reverse
                )
            
            st.markdown(f"### 📈 {len(filtered_history)} Prediction{'s' if len(filtered_history) != 1 else ''}")
            st.markdown("---")
            
            history_tab1, history_tab2, history_tab3 = st.tabs(["📋 Summary Table", "📊 Detailed Cards", "📥 Export"])
            
            with history_tab1:
                if filtered_history:
                    table_data = []
                    for entry in filtered_history:
                        results = entry.get('results', {})
                        metrics = entry.get('metrics', {})
                        settings = entry.get('settings', {})
                        
                        try:
                            ts = datetime.fromisoformat(entry.get('timestamp', ''))
                            formatted_time = ts.strftime('%Y-%m-%d %H:%M')
                        except:
                            formatted_time = entry.get('timestamp', 'N/A')[:16]
                        
                        current = results.get('current_price')
                        target = results.get('target_price')
                        change_pct = results.get('price_change_pct')
                        
                        table_data.append({
                            'ID': entry.get('id', 'N/A'),
                            'Timestamp': formatted_time,
                            'Symbol': entry.get('symbol', 'Unknown'),
                            'Current $': f"${current:.2f}" if current else 'N/A',
                            'Target $': f"${target:.2f}" if target else 'N/A',
                            'Change %': f"{change_pct:+.2f}%" if change_pct else 'N/A',
                            'Signal': results.get('signal', 'N/A'),
                            'Confidence': f"{metrics.get('confidence', 0):.1f}%" if metrics.get('confidence') else 'N/A',
                            'Horizon': f"{settings.get('prediction_horizon', 1)} day{'s' if settings.get('prediction_horizon', 1) > 1 else ''}",
                            'Data Range': settings.get('data_range', 'N/A'),
                        })
                    
                    df_history = pd.DataFrame(table_data)
                    
                    st.dataframe(
                        df_history,
                        width='stretch',
                        hide_index=True,
                        column_config={
                            'ID': st.column_config.TextColumn('ID', width='small'),
                            'Timestamp': st.column_config.TextColumn('Date/Time', width='medium'),
                            'Symbol': st.column_config.TextColumn('Symbol', width='small'),
                            'Current $': st.column_config.TextColumn('Current', width='small'),
                            'Target $': st.column_config.TextColumn('Target', width='small'),
                            'Change %': st.column_config.TextColumn('Change', width='small'),
                            'Signal': st.column_config.TextColumn('Signal', width='small'),
                            'Confidence': st.column_config.TextColumn('Confidence', width='small'),
                            'Horizon': st.column_config.TextColumn('Horizon', width='small'),
                            'Data Range': st.column_config.TextColumn('Data Range', width='medium'),
                        }
                    )
            
            with history_tab2:
                for i, entry in enumerate(filtered_history):
                    results = entry.get('results', {})
                    metrics = entry.get('metrics', {})
                    settings = entry.get('settings', {})
                    future_forecast = entry.get('future_forecast')
                    
                    try:
                        ts = datetime.fromisoformat(entry.get('timestamp', ''))
                        formatted_time = ts.strftime('%B %d, %Y at %I:%M %p')
                    except:
                        formatted_time = entry.get('timestamp', 'Unknown time')
                    
                    signal = results.get('signal', 'N/A')
                    signal_color = '#00ff88' if signal == 'BUY' else '#ffa500' if signal == 'HOLD' else '#ff4444'
                    
                    with st.expander(f"**{entry.get('symbol', 'Unknown')}** - {entry.get('company_name', '')} | {formatted_time}", expanded=(i == 0)):
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            current = results.get('current_price')
                            st.metric("Current Price", f"${current:.2f}" if current else 'N/A')
                        
                        with col2:
                            target = results.get('target_price')
                            change_pct = results.get('price_change_pct')
                            st.metric(
                                "Target Price", 
                                f"${target:.2f}" if target else 'N/A',
                                f"{change_pct:+.2f}%" if change_pct else None
                            )
                        
                        with col3:
                            uncertainty = results.get('uncertainty')
                            st.metric("Uncertainty", f"±${uncertainty:.2f}" if uncertainty else 'N/A')
                        
                        with col4:
                            prob_up = results.get('prob_up')
                            st.markdown(f"""
                            <div style='text-align: center; padding: 10px; background: {signal_color}20; border-radius: 8px; border: 1px solid {signal_color};'>
                                <span style='font-size: 1.5em; font-weight: bold; color: {signal_color};'>{signal}</span>
                                <br><span style='color: #888;'>{prob_up*100:.1f}% probability</span>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        st.markdown("---")
                        
                        detail_col1, detail_col2 = st.columns(2)
                        
                        with detail_col1:
                            st.markdown("**📊 Prediction Metrics**")
                            metrics_data = {
                                'MAE': f"${metrics.get('mae', 0):.4f}" if metrics.get('mae') else 'N/A',
                                'RMSE': f"${metrics.get('rmse', 0):.4f}" if metrics.get('rmse') else 'N/A',
                                'MAPE': f"{metrics.get('mape', 0):.2f}%" if metrics.get('mape') else 'N/A',
                                'R² Score': f"{metrics.get('r2', 0):.4f}" if metrics.get('r2') else 'N/A',
                                'Direction Accuracy': f"{metrics.get('direction_accuracy', 0):.1f}%" if metrics.get('direction_accuracy') else 'N/A',
                                'Confidence': f"{metrics.get('confidence', 0):.1f}%" if metrics.get('confidence') else 'N/A',
                            }
                            for key, value in metrics_data.items():
                                st.markdown(f"- **{key}:** {value}")
                        
                        with detail_col2:
                            st.markdown("**⚙️ Prediction Settings**")
                            st.markdown(f"- **Data Range:** {settings.get('data_range', 'N/A')}")
                            st.markdown(f"- **Prediction Horizon:** {settings.get('prediction_horizon', 1)} day{'s' if settings.get('prediction_horizon', 1) > 1 else ''}")
                            st.markdown(f"- **Monte Carlo Samples:** {settings.get('mc_samples', 30)}")
                            st.markdown(f"- **Forecast Mode:** {settings.get('forecast_mode', 'Single')}")
                            st.markdown(f"- **Model:** {settings.get('model_name', 'Session Model')}")
                            st.markdown(f"- **Lookback Period:** {settings.get('lookback', 60)} days")
                            st.markdown(f"- **Data Points Used:** {results.get('data_points_used', 'N/A')}")
                        
                        if future_forecast and future_forecast.get('predictions'):
                            st.markdown("---")
                            st.markdown(f"**🔮 {future_forecast.get('days_ahead', 0)}-Day Future Forecast**")
                            
                            forecast_fig = go.Figure()
                            days = list(range(1, len(future_forecast['predictions']) + 1))
                            predictions_list = future_forecast['predictions']
                            uncertainties_list = future_forecast.get('uncertainties', [])
                            
                            forecast_fig.add_trace(go.Scatter(
                                x=days,
                                y=predictions_list,
                                mode='lines+markers',
                                name='Predicted Price',
                                line=dict(color='#00ff88', width=2),
                                marker=dict(size=8)
                            ))
                            
                            if uncertainties_list:
                                upper = [p + u for p, u in zip(predictions_list, uncertainties_list)]
                                lower = [p - u for p, u in zip(predictions_list, uncertainties_list)]
                                
                                forecast_fig.add_trace(go.Scatter(
                                    x=days + days[::-1],
                                    y=upper + lower[::-1],
                                    fill='toself',
                                    fillcolor='rgba(0, 255, 136, 0.1)',
                                    line=dict(color='rgba(0,0,0,0)'),
                                    name='Uncertainty Range'
                                ))
                            
                            forecast_fig.update_layout(
                                title=f"Price Forecast - Next {future_forecast.get('days_ahead', 0)} Days",
                                xaxis_title="Days Ahead",
                                yaxis_title="Predicted Price ($)",
                                template='plotly_dark',
                                height=300,
                                showlegend=True
                            )
                            
                            st.plotly_chart(forecast_fig, width='stretch')
                        
                        col_del1, col_del2 = st.columns([4, 1])
                        with col_del2:
                            if st.button("🗑️ Delete", key=f"del_{entry.get('id', i)}", type="secondary"):
                                st.session_state.prediction_history = [
                                    e for e in st.session_state.prediction_history 
                                    if e.get('id') != entry.get('id')
                                ]
                                if db.is_available:
                                    db.delete_prediction(entry.get('id', ''))
                                st.rerun()
            
            with history_tab3:
                st.markdown("### 📥 Export Prediction History")
                st.markdown("Download your prediction history in various formats for further analysis.")
                
                export_data = []
                for entry in filtered_history:
                    results = entry.get('results', {})
                    metrics = entry.get('metrics', {})
                    settings = entry.get('settings', {})
                    future = entry.get('future_forecast', {}) or {}
                    
                    export_row = {
                        'ID': entry.get('id', ''),
                        'Timestamp': entry.get('timestamp', ''),
                        'Symbol': entry.get('symbol', ''),
                        'Company': entry.get('company_name', ''),
                        'Current_Price': results.get('current_price'),
                        'Target_Price': results.get('target_price'),
                        'Uncertainty': results.get('uncertainty'),
                        'Price_Change_Pct': results.get('price_change_pct'),
                        'Signal': results.get('signal'),
                        'Prob_Up': results.get('prob_up'),
                        'Data_Points': results.get('data_points_used'),
                        'MAE': metrics.get('mae'),
                        'RMSE': metrics.get('rmse'),
                        'MAPE': metrics.get('mape'),
                        'R2': metrics.get('r2'),
                        'Direction_Accuracy': metrics.get('direction_accuracy'),
                        'Confidence': metrics.get('confidence'),
                        'Data_Range': settings.get('data_range'),
                        'Prediction_Horizon': settings.get('prediction_horizon'),
                        'MC_Samples': settings.get('mc_samples'),
                        'Forecast_Mode': settings.get('forecast_mode'),
                        'Model_Name': settings.get('model_name'),
                        'Lookback': settings.get('lookback'),
                        'Future_Days': future.get('days_ahead'),
                        'Future_Final_Price': future.get('final_price'),
                    }
                    export_data.append(export_row)
                
                df_export = pd.DataFrame(export_data)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    csv_data = df_export.to_csv(index=False)
                    st.download_button(
                        label="📄 Download as CSV",
                        data=csv_data,
                        file_name=f"prediction_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        width='stretch'
                    )
                
                with col2:
                    import json
                    json_data = json.dumps(filtered_history, indent=2, default=str)
                    st.download_button(
                        label="📋 Download as JSON",
                        data=json_data,
                        file_name=f"prediction_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json",
                        width='stretch'
                    )
                
                st.markdown("---")
                st.markdown("### 📊 Statistics Summary")
                
                if filtered_history:
                    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
                    
                    with stat_col1:
                        st.metric("Total Predictions", len(filtered_history))
                    
                    with stat_col2:
                        buy_signals = sum(1 for e in filtered_history if e.get('results', {}).get('signal') == 'BUY')
                        st.metric("BUY Signals", buy_signals)
                    
                    with stat_col3:
                        confidences = [e.get('metrics', {}).get('confidence') for e in filtered_history if e.get('metrics', {}).get('confidence')]
                        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
                        st.metric("Avg Confidence", f"{avg_confidence:.1f}%")
                    
                    with stat_col4:
                        unique_sym = len(set(e.get('symbol', '') for e in filtered_history))
                        st.metric("Unique Symbols", unique_sym)
        
        st.markdown("---")
        st.caption("⚠️ **Disclaimer:** Past predictions do not guarantee future performance. Always do your own research.")
    
    elif st.session_state.predictions_subtab == "💾 Saved Models":
        from utils.model_registry import ModelRegistry, init_model_registry
        init_model_registry()
        
        current_symbol = st.session_state.get('ticker', None)
        
        col1, col2 = st.columns([2, 1])
        with col1:
            view_mode = st.radio(
                "View Mode",
                ["All Models", "Current Symbol Only"] if current_symbol else ["All Models"],
                horizontal=True,
                label_visibility="collapsed",
                key="model_view_mode"
            )
        
        with col2:
            sort_by = st.selectbox(
                "Sort by",
                ["created_at", "val_loss", "symbol"],
                format_func=lambda x: {"created_at": "Date", "val_loss": "Loss", "symbol": "Symbol"}[x],
                key="model_sort"
            )
        
        st.markdown("---")
        
        if view_mode == "Current Symbol Only" and current_symbol:
            models = ModelRegistry.get_models_for_symbol(current_symbol, limit=50)
        else:
            models = ModelRegistry.get_all_models(limit=50, order_by=sort_by)
        
        if models:
            st.subheader(f"📁 {len(models)} Saved Models")
            
            active_model_id = st.session_state.get('active_model_id')
            
            for model_info in models:
                model_id = model_info['id']
                is_active = model_info.get('is_active', False) or model_id == active_model_id
                
                status_icon = "🟢" if is_active else "⚪"
                model_type_icon = {"lstm": "🧠", "gru": "⚡", "bidirectional_lstm": "🔄", "xgboost": "🌲"}.get(model_info['model_type'], "📊")
                
                header = f"{status_icon} {model_type_icon} {model_info['symbol']} - {model_info['model_type'].upper()} ({model_id})"
                
                with st.expander(header, expanded=is_active):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown("**Performance**")
                        val_loss = model_info.get('val_loss')
                        val_mae = model_info.get('val_mae')
                        if val_loss:
                            st.metric("Validation Loss", f"{val_loss:.6f}")
                        if val_mae:
                            st.metric("Validation MAE", f"{val_mae:.6f}")
                    
                    with col2:
                        st.markdown("**Configuration**")
                        st.caption(f"Lookback: {model_info.get('lookback', 'N/A')} days")
                        st.caption(f"Epochs: {model_info.get('epochs', 'N/A')}")
                        st.caption(f"Batch Size: {model_info.get('batch_size', 'N/A')}")
                        if model_info.get('gpu_used'):
                            st.caption("🎮 GPU Trained")
                    
                    with col3:
                        st.markdown("**Metadata**")
                        created = model_info.get('created_at', 'Unknown')
                        if isinstance(created, str):
                            created = created[:16]
                        st.caption(f"Created: {created}")
                        st.caption(f"Source: {model_info.get('source', 'interactive')}")
                    
                    st.markdown("---")
                    
                    btn_col1, btn_col2, btn_col3 = st.columns(3)
                    
                    with btn_col1:
                        if not is_active:
                            if st.button("✅ Set Active", key=f"activate_{model_id}", type="primary"):
                                try:
                                    model, scaler, info = ModelRegistry.load_model(model_id)
                                    st.session_state.trained_model = model
                                    st.session_state.scaler = scaler
                                    st.session_state.active_model_id = model_id
                                    st.session_state.model_config = json.loads(info.get('config_json', '{}'))
                                    ModelRegistry.set_active_model(model_id)
                                    st.success(f"Model {model_id} is now active!")
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Failed to load model: {e}")
                        else:
                            st.success("Currently Active")
                    
                    with btn_col2:
                        if st.button("📊 Compare", key=f"compare_{model_id}"):
                            if 'compare_models' not in st.session_state:
                                st.session_state.compare_models = []
                            if model_id not in st.session_state.compare_models:
                                st.session_state.compare_models.append(model_id)
                                st.info(f"Added to comparison ({len(st.session_state.compare_models)} models)")
                    
                    with btn_col3:
                        if st.button("🗑️ Delete", key=f"delete_{model_id}"):
                            if ModelRegistry.delete_model(model_id):
                                if st.session_state.get('active_model_id') == model_id:
                                    st.session_state.pop('active_model_id', None)
                                st.success(f"Model {model_id} deleted")
                                st.rerun()
            
            if 'compare_models' in st.session_state and len(st.session_state.compare_models) >= 2:
                st.markdown("---")
                st.subheader("📊 Model Comparison")
                
                comparison = ModelRegistry.compare_models(st.session_state.compare_models)
                
                if comparison:
                    compare_df = pd.DataFrame(comparison)
                    display_cols = ['id', 'symbol', 'model_type', 'val_loss', 'val_mae', 'epochs', 'lookback']
                    available_cols = [c for c in display_cols if c in compare_df.columns]
                    st.dataframe(compare_df[available_cols], width='stretch')
                    
                    if st.button("Clear Comparison", key="clear_compare"):
                        st.session_state.compare_models = []
                        st.rerun()
        else:
            st.info("No saved models yet. Train your first model in the 'Train Model' tab!")
            
        st.markdown("---")
        st.subheader("💡 Model Management Tips")
        st.markdown("""
        - **🟢 Active Model**: Used for predictions and AI agents
        - **Compare Models**: Select multiple models to compare their performance
        - **Set Active**: Switch between trained models for predictions
        - Train different architectures (LSTM, GRU, BiLSTM) and compare results
        """)
    
    st.markdown("---")
    from utils.educational_content import get_predictions_education, render_education_section
    render_education_section(get_predictions_education())

elif st.session_state.active_tab == "📈 Market Insights":
    st.header("📈 Market Insights & Analysis")
    show_data_indicator()
    st.markdown("---")
    
    insights_options = ["🤖 AI Analysis", "📊 Performance"]
    insights_index = insights_options.index(st.session_state.insights_subtab) if st.session_state.insights_subtab in insights_options else 0
    selected_insights = st.radio(
        "Insights Options",
        insights_options,
        index=insights_index,
        horizontal=True,
        label_visibility='collapsed'
    )
    if selected_insights != st.session_state.insights_subtab:
        st.session_state.insights_subtab = selected_insights
        st.rerun()
    st.markdown("---")
    
    if st.session_state.insights_subtab == "🤖 AI Analysis":
        from utils.advanced_analysis import StockAnalyzer, create_advanced_chart
        
        df = None
        symbol = "Stock"
        
        if 'alpha_data' in st.session_state and st.session_state.alpha_data.get('cleaned_df') is not None:
            df = st.session_state.alpha_data['cleaned_df']
            symbol = st.session_state.alpha_data.get('symbol', 'Stock')
        elif 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
            df = st.session_state.cleaned_df
        
        if df is not None and not df.empty:
            analyzer = StockAnalyzer()
            
            signal_info = analyzer.get_signal_strength(df)
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, {signal_info['color']}22, {signal_info['color']}44); 
                            padding: 20px; border-radius: 10px; text-align: center; border: 2px solid {signal_info['color']};'>
                    <div style='font-size: 2.5em; font-weight: bold; color: {signal_info['color']};'>{signal_info['score']}</div>
                    <div style='font-size: 1.2em; color: {signal_info['color']};'>{signal_info['signal']}</div>
                    <div style='font-size: 0.9em; color: #888; margin-top: 5px;'>Signal Strength</div>
                </div>
                """, unsafe_allow_html=True)
            
            df_with_indicators = analyzer.calculate_technical_indicators(df)
            latest = df_with_indicators.iloc[-1]
            
            close_col = analyzer._get_column(df, ['Close', 'close', 'Adj Close', 'adj_close'])
            current_price = latest[close_col] if close_col else 0
            
            with col2:
                rsi = latest.get('RSI', 50)
                rsi_color = '#ff4444' if rsi > 70 else '#00ff88' if rsi < 30 else '#ffff00'
                st.markdown(f"""
                <div style='background: rgba(0,0,0,0.3); padding: 20px; border-radius: 10px; text-align: center;'>
                    <div style='font-size: 2em; font-weight: bold; color: {rsi_color};'>{rsi:.1f}</div>
                    <div style='font-size: 1em; color: #888;'>RSI (14)</div>
                    <div style='font-size: 0.8em; color: {rsi_color};'>{'Overbought' if rsi > 70 else 'Oversold' if rsi < 30 else 'Neutral'}</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                macd = latest.get('MACD', 0)
                macd_signal = latest.get('MACD_signal', 0)
                macd_diff = macd - macd_signal if pd.notna(macd) and pd.notna(macd_signal) else 0
                macd_color = '#00ff88' if macd_diff > 0 else '#ff4444'
                st.markdown(f"""
                <div style='background: rgba(0,0,0,0.3); padding: 20px; border-radius: 10px; text-align: center;'>
                    <div style='font-size: 2em; font-weight: bold; color: {macd_color};'>{macd:.3f}</div>
                    <div style='font-size: 1em; color: #888;'>MACD</div>
                    <div style='font-size: 0.8em; color: {macd_color};'>{'Bullish' if macd_diff > 0 else 'Bearish'}</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                atr = latest.get('ATR', 0)
                atr_pct = (atr / current_price * 100) if current_price > 0 and pd.notna(atr) else 0
                vol_color = '#ff9500' if atr_pct > 3 else '#00ff88'
                st.markdown(f"""
                <div style='background: rgba(0,0,0,0.3); padding: 20px; border-radius: 10px; text-align: center;'>
                    <div style='font-size: 2em; font-weight: bold; color: {vol_color};'>{atr_pct:.2f}%</div>
                    <div style='font-size: 1em; color: #888;'>ATR Volatility</div>
                    <div style='font-size: 0.8em; color: {vol_color};'>{'High' if atr_pct > 3 else 'Normal'}</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            st.subheader("📝 AI Market Narrative")
            
            analysis = analyzer.generate_market_analysis(df, symbol)
            
            for point in analysis:
                st.markdown(point)
            
            st.markdown("---")
            
            st.subheader("📊 Technical Indicator Summary")
            
            col_ind1, col_ind2 = st.columns(2)
            
            with col_ind1:
                st.markdown("##### Moving Averages")
                sma_20 = latest.get('SMA_20')
                sma_50 = latest.get('SMA_50')
                sma_200 = latest.get('SMA_200')
                
                ma_data = []
                if pd.notna(sma_20):
                    status = "Above" if current_price > sma_20 else "Below"
                    color = "🟢" if current_price > sma_20 else "🔴"
                    ma_data.append({"Indicator": "SMA 20", "Value": f"${sma_20:.2f}", "Price vs MA": f"{color} {status}"})
                if pd.notna(sma_50):
                    status = "Above" if current_price > sma_50 else "Below"
                    color = "🟢" if current_price > sma_50 else "🔴"
                    ma_data.append({"Indicator": "SMA 50", "Value": f"${sma_50:.2f}", "Price vs MA": f"{color} {status}"})
                if pd.notna(sma_200):
                    status = "Above" if current_price > sma_200 else "Below"
                    color = "🟢" if current_price > sma_200 else "🔴"
                    ma_data.append({"Indicator": "SMA 200", "Value": f"${sma_200:.2f}", "Price vs MA": f"{color} {status}"})
                
                if ma_data:
                    st.dataframe(pd.DataFrame(ma_data), hide_index=True, width='stretch')
            
            with col_ind2:
                st.markdown("##### Momentum Indicators")
                
                momentum_data = []
                
                rsi = latest.get('RSI')
                if pd.notna(rsi):
                    signal = "Overbought" if rsi > 70 else "Oversold" if rsi < 30 else "Neutral"
                    color = "🔴" if rsi > 70 else "🟢" if rsi < 30 else "🟡"
                    momentum_data.append({"Indicator": "RSI (14)", "Value": f"{rsi:.1f}", "Signal": f"{color} {signal}"})
                
                stoch_k = latest.get('Stoch_K')
                if pd.notna(stoch_k):
                    signal = "Overbought" if stoch_k > 80 else "Oversold" if stoch_k < 20 else "Neutral"
                    color = "🔴" if stoch_k > 80 else "🟢" if stoch_k < 20 else "🟡"
                    momentum_data.append({"Indicator": "Stochastic %K", "Value": f"{stoch_k:.1f}", "Signal": f"{color} {signal}"})
                
                macd = latest.get('MACD')
                macd_sig = latest.get('MACD_signal')
                if pd.notna(macd) and pd.notna(macd_sig):
                    signal = "Bullish" if macd > macd_sig else "Bearish"
                    color = "🟢" if macd > macd_sig else "🔴"
                    momentum_data.append({"Indicator": "MACD", "Value": f"{macd:.4f}", "Signal": f"{color} {signal}"})
                
                if momentum_data:
                    st.dataframe(pd.DataFrame(momentum_data), hide_index=True, width='stretch')
            
            st.markdown("---")
            
            st.subheader("📈 Bollinger Bands Analysis")
            
            bb_upper = latest.get('BB_upper')
            bb_middle = latest.get('BB_middle')
            bb_lower = latest.get('BB_lower')
            
            if all(pd.notna(x) for x in [bb_upper, bb_middle, bb_lower]):
                bb_width = ((bb_upper - bb_lower) / bb_middle) * 100
                
                if current_price > bb_upper:
                    bb_position = "Above Upper Band (Overbought)"
                    bb_color = "#ff4444"
                elif current_price < bb_lower:
                    bb_position = "Below Lower Band (Oversold)"
                    bb_color = "#00ff88"
                elif current_price > bb_middle:
                    bb_position = "Between Middle and Upper Band"
                    bb_color = "#ffff00"
                else:
                    bb_position = "Between Lower and Middle Band"
                    bb_color = "#ffff00"
                
                col_bb1, col_bb2, col_bb3 = st.columns(3)
                with col_bb1:
                    st.metric("Upper Band", f"${bb_upper:.2f}")
                with col_bb2:
                    st.metric("Middle Band (SMA 20)", f"${bb_middle:.2f}")
                with col_bb3:
                    st.metric("Lower Band", f"${bb_lower:.2f}")
                
                st.markdown(f"**Current Position:** <span style='color: {bb_color};'>{bb_position}</span>", unsafe_allow_html=True)
                st.markdown(f"**Band Width:** {bb_width:.2f}% (Volatility indicator)")
            
            rsi_val = latest.get('RSI', 50)
            rsi_sig = "Overbought" if rsi_val > 70 else "Oversold" if rsi_val < 30 else "Neutral"
            macd_val = latest.get('MACD', 0)
            macd_sig_val = latest.get('MACD_signal', 0)
            macd_sig_text = "Bullish" if (pd.notna(macd_val) and pd.notna(macd_sig_val) and macd_val > macd_sig_val) else "Bearish"
            
            sma_20 = latest.get('SMA_20')
            sma_50 = latest.get('SMA_50')
            ma_trend = "Bullish" if (pd.notna(sma_20) and pd.notna(sma_50) and sma_20 > sma_50) else "Bearish"
            
            volume_col = analyzer._get_column(df, ['Volume', 'volume'])
            volume_trend = "Above Average" if (volume_col and latest.get(volume_col, 0) > df[volume_col].mean()) else "Below Average"
            
            support = bb_lower if pd.notna(bb_lower) else None
            resistance = bb_upper if pd.notna(bb_upper) else None
            
            ContextManager.update_indicator_summary(
                symbol=symbol,
                overall_signal=signal_info['signal'],
                signal_strength=signal_info['score'],
                rsi=rsi_val if pd.notna(rsi_val) else None,
                rsi_signal=rsi_sig,
                macd_signal=macd_sig_text,
                ma_trend=ma_trend,
                bb_position=bb_position if 'bb_position' in dir() else None,
                volume_trend=volume_trend,
                support=support,
                resistance=resistance,
                source="AI Market Analysis"
            )
        else:
            st.info("📈 **Ready to analyze!** Load stock data via **Get Data** tab to see AI-powered market insights.")
            st.markdown("""
            ### What you'll see here:
            - **Signal Strength Score** - Overall buy/sell signal from 0-100
            - **AI Market Narrative** - Intelligent analysis of price action, momentum, and trends
            - **Technical Indicator Summary** - Quick view of all key indicators
            - **Bollinger Bands Analysis** - Volatility and price position analysis
            """)
    
    elif st.session_state.insights_subtab == "📊 Performance":
        from utils.advanced_analysis import StockAnalyzer, create_performance_charts, create_returns_heatmap
        
        df = None
        symbol = "Stock"
        
        if 'alpha_data' in st.session_state and st.session_state.alpha_data.get('cleaned_df') is not None:
            df = st.session_state.alpha_data['cleaned_df']
            symbol = st.session_state.alpha_data.get('symbol', 'Stock')
        elif 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
            df = st.session_state.cleaned_df
        
        if df is not None and not df.empty:
            analyzer = StockAnalyzer()
            metrics = analyzer.calculate_performance_metrics(df)
            
            if metrics:
                st.subheader("📊 Key Performance Metrics")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    total_ret = metrics.get('total_return', 0)
                    ret_color = '#00ff88' if total_ret >= 0 else '#ff4444'
                    st.markdown(f"""
                    <div style='background: rgba(0,0,0,0.3); padding: 15px; border-radius: 10px; text-align: center;'>
                        <div style='font-size: 1.8em; font-weight: bold; color: {ret_color};'>{total_ret:+.2f}%</div>
                        <div style='font-size: 0.9em; color: #888;'>Total Return</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    annual_ret = metrics.get('annual_return', 0)
                    ret_color = '#00ff88' if annual_ret >= 0 else '#ff4444'
                    st.markdown(f"""
                    <div style='background: rgba(0,0,0,0.3); padding: 15px; border-radius: 10px; text-align: center;'>
                        <div style='font-size: 1.8em; font-weight: bold; color: {ret_color};'>{annual_ret:+.2f}%</div>
                        <div style='font-size: 0.9em; color: #888;'>Annualized Return</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    sharpe = metrics.get('sharpe_ratio', 0)
                    sharpe_color = '#00ff88' if sharpe >= 1 else '#ffff00' if sharpe >= 0 else '#ff4444'
                    st.markdown(f"""
                    <div style='background: rgba(0,0,0,0.3); padding: 15px; border-radius: 10px; text-align: center;'>
                        <div style='font-size: 1.8em; font-weight: bold; color: {sharpe_color};'>{sharpe:.2f}</div>
                        <div style='font-size: 0.9em; color: #888;'>Sharpe Ratio</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col4:
                    max_dd = metrics.get('max_drawdown', 0)
                    st.markdown(f"""
                    <div style='background: rgba(0,0,0,0.3); padding: 15px; border-radius: 10px; text-align: center;'>
                        <div style='font-size: 1.8em; font-weight: bold; color: #ff4444;'>{max_dd:.2f}%</div>
                        <div style='font-size: 0.9em; color: #888;'>Max Drawdown</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("")
                
                col5, col6, col7, col8 = st.columns(4)
                
                with col5:
                    vol = metrics.get('annual_volatility', 0)
                    st.metric("Annual Volatility", f"{vol:.2f}%")
                
                with col6:
                    sortino = metrics.get('sortino_ratio', 0)
                    st.metric("Sortino Ratio", f"{sortino:.2f}")
                
                with col7:
                    win_rate = metrics.get('win_rate', 0)
                    st.metric("Win Rate", f"{win_rate:.1f}%")
                
                with col8:
                    avg_gain = metrics.get('avg_gain', 0)
                    avg_loss = metrics.get('avg_loss', 0)
                    st.metric("Avg Gain / Loss", f"{avg_gain:.2f}% / {avg_loss:.2f}%")
                
                st.markdown("---")
                
                cumulative_fig, drawdown_fig, volatility_fig = create_performance_charts(df, symbol)
                
                st.subheader("📈 Cumulative Returns")
                if cumulative_fig:
                    st.plotly_chart(cumulative_fig, width='stretch', key="insights_cumulative_chart")
                
                col_charts1, col_charts2 = st.columns(2)
                
                with col_charts1:
                    st.subheader("📉 Drawdown Analysis")
                    if drawdown_fig:
                        st.plotly_chart(drawdown_fig, width='stretch', key="insights_drawdown_chart")
                
                with col_charts2:
                    st.subheader("📊 Volatility & Distribution")
                    if volatility_fig:
                        st.plotly_chart(volatility_fig, width='stretch', key="insights_volatility_chart")
                
                st.markdown("---")
                
                st.subheader("📅 Monthly Returns Heatmap")
                heatmap_fig = create_returns_heatmap(df)
                if heatmap_fig:
                    st.plotly_chart(heatmap_fig, width='stretch', key="insights_heatmap_chart")
                else:
                    st.info("Monthly heatmap requires data with proper date index.")
                
                st.markdown("---")
                
                st.subheader("📋 Detailed Metrics Summary")
                
                metrics_summary = {
                    "Total Return": f"{metrics.get('total_return', 0):.2f}%",
                    "Annualized Return": f"{metrics.get('annual_return', 0):.2f}%",
                    "Annualized Volatility": f"{metrics.get('annual_volatility', 0):.2f}%",
                    "Sharpe Ratio": f"{metrics.get('sharpe_ratio', 0):.3f}",
                    "Sortino Ratio": f"{metrics.get('sortino_ratio', 0):.3f}",
                    "Maximum Drawdown": f"{metrics.get('max_drawdown', 0):.2f}%",
                    "Win Rate": f"{metrics.get('win_rate', 0):.1f}%",
                    "Positive Days": f"{metrics.get('positive_days', 0)}",
                    "Total Trading Days": f"{metrics.get('total_days', 0)}",
                    "Average Gain (when up)": f"{metrics.get('avg_gain', 0):.3f}%",
                    "Average Loss (when down)": f"{metrics.get('avg_loss', 0):.3f}%",
                }
                
                metrics_df = pd.DataFrame(list(metrics_summary.items()), columns=['Metric', 'Value'])
                st.dataframe(metrics_df, hide_index=True, width='stretch')
                
                ContextManager.update_performance_metrics(
                    symbol=symbol,
                    total_return=metrics.get('total_return', 0),
                    annualized_return=metrics.get('annual_return'),
                    volatility=metrics.get('annual_volatility'),
                    sharpe_ratio=metrics.get('sharpe_ratio'),
                    sortino_ratio=metrics.get('sortino_ratio'),
                    max_drawdown=metrics.get('max_drawdown'),
                    win_rate=metrics.get('win_rate'),
                    best_day=metrics.get('best_day'),
                    worst_day=metrics.get('worst_day'),
                    source="Performance Analysis"
                )
            else:
                st.warning("Unable to calculate performance metrics. Please check your data.")
        else:
            st.info("📊 **Ready for performance analysis!** Load stock data via **Get Data** tab to see detailed metrics.")
            st.markdown("""
            ### What you'll see here:
            - **Key Performance Metrics** - Total return, Sharpe ratio, max drawdown
            - **Cumulative Returns Chart** - Visual tracking of investment growth
            - **Drawdown Analysis** - Identify and measure peak-to-trough declines
            - **Volatility Analysis** - Rolling volatility and returns distribution
            - **Monthly Returns Heatmap** - Color-coded monthly performance by year
            """)
    
    st.markdown("---")
    from utils.educational_content import get_market_insights_education, render_education_section
    render_education_section(get_market_insights_education())

elif st.session_state.active_tab == "💹 Options Lab":
    st.header("📉 Options Trading Dashboard")
    st.markdown("*Black-Scholes Options Pricing with GPU Acceleration*")
    
    from options import OptionsService
    from options.core import OptionSpec
    
    # Auto-populate from Alpha Vantage data
    alpha = st.session_state.alpha_data
    
    # Initialize options state with persistent chart storage
    if 'options_state' not in st.session_state:
        st.session_state.options_state = {
            'strategy_legs': [],
            'use_gpu': False,
            'calculated': False,
            'result': None,
            'spec': None,
            'greeks_charts': None,
            'iv_results': None,
            'scenario_chart': None,
            'strategy_payoff': None,
            'data_symbol': None
        }
    
    # Clear generated charts if stock data changed
    current_symbol = alpha['symbol'] if alpha['symbol'] else None
    if st.session_state.options_state.get('data_symbol') != current_symbol:
        st.session_state.options_state['greeks_charts'] = None
        st.session_state.options_state['iv_results'] = None
        st.session_state.options_state['scenario_chart'] = None
        st.session_state.options_state['strategy_payoff'] = None
        st.session_state.options_state['calculated'] = False
        st.session_state.options_state['result'] = None
        st.session_state.options_state['data_symbol'] = current_symbol
    default_spot = alpha['last_close'] if alpha['last_close'] else 100.0
    default_symbol = alpha['symbol'] if alpha['symbol'] else 'SPY'
    
    # Check GPU availability
    try:
        from options.gpu import CUPY_AVAILABLE
        gpu_available = CUPY_AVAILABLE
    except:
        gpu_available = False
    
    # GPU toggle in header
    col_gpu1, col_gpu2 = st.columns([3, 1])
    with col_gpu1:
        show_data_indicator()
    with col_gpu2:
        if gpu_available:
            st.session_state.options_state['use_gpu'] = st.checkbox(
                "⚡ GPU Acceleration",
                value=st.session_state.options_state['use_gpu'],
                help="Enable DGX Spark GPU acceleration",
                key='options_gpu_toggle'
            )
        else:
            st.info("💻 CPU Mode")
    
    # Initialize service
    service = OptionsService(use_gpu=st.session_state.options_state['use_gpu'])
    
    st.markdown("---")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # UNIFIED INPUT PANEL - Shared across all analysis tools
    # ═══════════════════════════════════════════════════════════════════════════
    
    with st.container():
        st.subheader("📋 Option Parameters")
        st.caption("These inputs are shared across all analysis tools below")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            option_type = st.selectbox(
                "Option Type",
                ["call", "put"],
                key='unified_option_type',
                help="Call = right to buy, Put = right to sell"
            )
            spot_price = st.number_input(
                "Spot Price ($)",
                value=float(default_spot),
                min_value=0.01,
                step=1.0,
                key='unified_spot',
                help="Current price of the underlying asset"
            )
        
        with col2:
            strike_price = st.number_input(
                "Strike Price ($)",
                value=float(default_spot * 1.05),
                min_value=0.01,
                step=1.0,
                key='unified_strike',
                help="Price at which option can be exercised"
            )
            days_to_expiry = st.number_input(
                "Days to Expiry",
                value=30,
                min_value=1,
                max_value=730,
                step=1,
                key='unified_days',
                help="Trading days until option expires"
            )
        
        with col3:
            volatility = st.slider(
                "Volatility (σ)",
                min_value=0.01,
                max_value=2.0,
                value=0.25,
                step=0.01,
                key='unified_vol',
                help="Annualized volatility (0.25 = 25%)"
            )
            risk_free_rate = st.slider(
                "Risk-Free Rate (r)",
                min_value=0.0,
                max_value=0.20,
                value=0.05,
                step=0.001,
                key='unified_rate',
                help="Annual risk-free rate (0.05 = 5%)"
            )
        
        with col4:
            div_yield = st.slider(
                "Dividend Yield (q)",
                min_value=0.0,
                max_value=0.10,
                value=0.0,
                step=0.001,
                key='unified_div',
                help="Annual dividend yield"
            )
            maturity = days_to_expiry / 365.0
            st.metric("Time to Maturity", f"{maturity:.4f} yrs")
            if default_symbol:
                st.caption(f"Symbol: {default_symbol}")
    
    # Calculate button that updates all sections
    if st.button("🔄 Calculate All", type="primary", width='stretch', key='unified_calc_btn'):
        spec = OptionSpec(
            spot=spot_price,
            strike=strike_price,
            rate=risk_free_rate,
            volatility=volatility,
            maturity=maturity,
            div_yield=div_yield,
            option_type=option_type
        )
        result = service.price_option(spec)
        st.session_state.options_state['calculated'] = True
        st.session_state.options_state['result'] = result
        st.session_state.options_state['spec'] = spec
    
    st.markdown("---")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # RESULTS DASHBOARD - All outputs in one view
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Always show pricing and Greeks if calculated
    if st.session_state.options_state.get('calculated') and st.session_state.options_state.get('result'):
        result = st.session_state.options_state['result']
        
        # Pricing & Greeks Cards in a row
        st.subheader("💰 Option Price & Greeks")
        
        col_p1, col_p2, col_p3, col_p4, col_p5 = st.columns(5)
        
        with col_p1:
            st.metric("Option Price", f"${result['price']:.4f}")
            intrinsic = max(0, (spot_price - strike_price) if option_type == 'call' else (strike_price - spot_price))
            time_value = result['price'] - intrinsic
            st.caption(f"Time Value: ${time_value:.2f}")
        
        with col_p2:
            st.metric("Delta (Δ)", f"{result['delta']:.4f}")
            st.caption("Price sensitivity")
        
        with col_p3:
            st.metric("Gamma (Γ)", f"{result['gamma']:.6f}")
            st.caption("Delta change rate")
        
        with col_p4:
            st.metric("Theta (Θ)", f"{result['theta']:.4f}")
            st.caption("Daily time decay")
        
        with col_p5:
            st.metric("Vega (ν)", f"{result['vega']:.4f}")
            st.caption("Vol sensitivity")
        
        # Additional Greeks
        col_g1, col_g2, col_g3 = st.columns(3)
        with col_g1:
            st.metric("Rho (ρ)", f"{result['rho']:.4f}", help="Interest rate sensitivity")
        with col_g2:
            st.metric("Vanna", f"{result['vanna']:.6f}", help="Delta sensitivity to volatility")
        with col_g3:
            moneyness = "ITM" if (option_type == 'call' and spot_price > strike_price) or (option_type == 'put' and spot_price < strike_price) else "OTM" if (option_type == 'call' and spot_price < strike_price) or (option_type == 'put' and spot_price > strike_price) else "ATM"
            st.metric("Moneyness", moneyness)
        
        alpha = st.session_state.alpha_data
        symbol = alpha.get('symbol', '') or st.session_state.get('ticker_symbol', 'Unknown')
        if symbol:
            ContextManager.update_options_lab(
                symbol=symbol,
                option_type=option_type.upper(),
                strike=strike_price,
                days_to_expiry=days_to_expiry,
                price=result['price'],
                iv=volatility,
                delta=result['delta'],
                gamma=result['gamma'],
                theta=result['theta'],
                vega=result['vega'],
                moneyness=moneyness,
                source="Black-Scholes Engine"
            )
        
        st.markdown("---")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ANALYSIS TOOLS - Expandable sections for detailed analysis
    # ═══════════════════════════════════════════════════════════════════════════
    
    st.subheader("🔬 Analysis Tools")
    
    # Greeks Charts
    with st.expander("📊 Greeks Sensitivity Charts", expanded=False):
        st.markdown("Visualize how Greeks change across different spot prices")
        
        if st.button("📈 Generate Greeks Charts", type="primary", key='greeks_chart_btn'):
            spot_range = np.linspace(spot_price * 0.7, spot_price * 1.3, 50)
            deltas, gammas, vegas, thetas = [], [], [], []
            
            progress_bar = st.progress(0)
            for i, S in enumerate(spot_range):
                spec = OptionSpec(
                    spot=S,
                    strike=strike_price,
                    rate=risk_free_rate,
                    volatility=volatility,
                    maturity=maturity,
                    option_type=option_type
                )
                res = service.price_option(spec)
                deltas.append(res['delta'])
                gammas.append(res['gamma'])
                vegas.append(res['vega'])
                thetas.append(res['theta'])
                progress_bar.progress((i + 1) / len(spot_range))
            
            progress_bar.empty()
            
            # Delta & Gamma chart
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=spot_range, y=deltas, name='Delta', line=dict(color='#00ff88', width=3)))
            fig.add_trace(go.Scatter(x=spot_range, y=[g*100 for g in gammas], name='Gamma (×100)', yaxis='y2', line=dict(color='#ff6b6b', width=2, dash='dot')))
            
            fig.update_layout(
                title=f"{option_type.upper()} Option Greeks vs Spot Price",
                xaxis_title="Spot Price ($)",
                yaxis_title="Delta",
                yaxis2=dict(title="Gamma (×100)", overlaying='y', side='right'),
                template='plotly_dark',
                height=400
            )
            
            # Theta decay chart
            days_range = list(range(days_to_expiry, 0, -1))
            theta_values = []
            
            for d in days_range:
                spec = OptionSpec(
                    spot=spot_price,
                    strike=strike_price,
                    rate=risk_free_rate,
                    volatility=volatility,
                    maturity=d / 365.0,
                    option_type=option_type
                )
                res = service.price_option(spec)
                theta_values.append(abs(res['theta']))
            
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=days_range, y=theta_values, fill='tozeroy', line=dict(color='#ff9500', width=3)))
            fig2.update_layout(
                title="Theta Decay (Time Value Erosion)",
                xaxis_title="Days to Expiry",
                yaxis_title="Daily Decay (|Theta|)",
                template='plotly_dark',
                height=350
            )
            
            # Store charts in session state for persistence
            st.session_state.options_state['greeks_charts'] = {
                'delta_gamma_fig': fig,
                'theta_fig': fig2
            }
        
        # Display persisted charts if available
        if st.session_state.options_state.get('greeks_charts'):
            charts = st.session_state.options_state['greeks_charts']
            st.plotly_chart(charts['delta_gamma_fig'], width='stretch')
            st.plotly_chart(charts['theta_fig'], width='stretch')
    
    # IV Solver
    with st.expander("🎯 Implied Volatility Solver", expanded=False):
        st.markdown("Calculate implied volatility from a market price")
        
        iv_market_price = st.number_input(
            "Market Price ($)",
            value=5.0,
            min_value=0.01,
            step=0.1,
            key='iv_price',
            help="Enter the observed market price of the option"
        )
        
        if st.button("🔍 Solve for IV", type="primary", key='iv_solve_btn'):
            spec = OptionSpec(
                spot=spot_price,
                strike=strike_price,
                rate=risk_free_rate,
                volatility=0.25,
                maturity=maturity,
                option_type=option_type
            )
            
            with st.spinner("Solving..."):
                implied_vol = service.calculate_iv(iv_market_price, spec)
            
            spec.volatility = implied_vol
            theoretical_price = service.price_option(spec)['price']
            error = abs(iv_market_price - theoretical_price)
            
            # Store IV results in session state for persistence
            st.session_state.options_state['iv_results'] = {
                'implied_vol': implied_vol,
                'market_price': iv_market_price,
                'theoretical_price': theoretical_price,
                'error': error
            }
        
        # Display persisted IV results if available
        if st.session_state.options_state.get('iv_results'):
            iv_res = st.session_state.options_state['iv_results']
            st.success(f"✅ Implied Volatility: **{iv_res['implied_vol']:.2%}** ({iv_res['implied_vol']:.4f})")
            
            col_v1, col_v2, col_v3 = st.columns(3)
            with col_v1:
                st.metric("Market Price", f"${iv_res['market_price']:.4f}")
            with col_v2:
                st.metric("Theoretical Price", f"${iv_res['theoretical_price']:.4f}")
            with col_v3:
                st.metric("Pricing Error", f"${iv_res['error']:.6f}")
    
    # Scenario Analysis
    with st.expander("🌐 Scenario Analysis", expanded=False):
        scenario_type = st.radio(
            "Analysis Type",
            ["Price Surface (Spot × Volatility)", "Time Decay Curve"],
            key='scenario_type',
            horizontal=True
        )
        
        if scenario_type == "Price Surface (Spot × Volatility)":
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                spot_min = st.number_input("Min Spot", value=float(spot_price * 0.7), key='surf_spot_min')
                vol_min = st.slider("Min Volatility", 0.01, 1.0, 0.1, 0.01, key='surf_vol_min')
            with col_s2:
                spot_max = st.number_input("Max Spot", value=float(spot_price * 1.3), key='surf_spot_max')
                vol_max = st.slider("Max Volatility", 0.01, 2.0, 0.5, 0.01, key='surf_vol_max')
            
            if st.button("🌐 Generate Surface", type="primary", key='surf_gen_btn'):
                base_spec = OptionSpec(
                    spot=spot_price,
                    strike=strike_price,
                    rate=risk_free_rate,
                    volatility=volatility,
                    maturity=maturity,
                    option_type=option_type
                )
                
                with st.spinner("Generating price surface..."):
                    df_surface = service.generate_price_surface(
                        spot_range=(spot_min, spot_max),
                        vol_range=(vol_min, vol_max),
                        base_spec=base_spec,
                        num_points=30
                    )
                
                fig = go.Figure(data=[go.Surface(
                    x=df_surface['spot'].values.reshape(30, 30),
                    y=df_surface['volatility'].values.reshape(30, 30),
                    z=df_surface['price'].values.reshape(30, 30),
                    colorscale='Viridis'
                )])
                
                fig.update_layout(
                    title=f"{option_type.upper()} Option Price Surface",
                    scene=dict(
                        xaxis_title="Spot Price ($)",
                        yaxis_title="Volatility (σ)",
                        zaxis_title="Option Price ($)"
                    ),
                    template='plotly_dark',
                    height=600
                )
                
                # Store scenario chart in session state
                st.session_state.options_state['scenario_chart'] = {
                    'type': 'surface',
                    'fig': fig
                }
            
            # Display persisted surface chart if available
            if st.session_state.options_state.get('scenario_chart') and st.session_state.options_state['scenario_chart'].get('type') == 'surface':
                st.plotly_chart(st.session_state.options_state['scenario_chart']['fig'], width='stretch')
        
        else:  # Time Decay Curve
            td_max_days = st.number_input("Max Days to Analyze", value=90, min_value=10, max_value=365, key='td_days')
            
            if st.button("📉 Generate Time Decay", type="primary", key='td_gen_btn'):
                base_spec = OptionSpec(
                    spot=spot_price,
                    strike=strike_price,
                    rate=risk_free_rate,
                    volatility=volatility,
                    maturity=td_max_days / 365.0,
                    option_type=option_type
                )
                
                days_range = list(range(td_max_days, 0, -1))
                
                with st.spinner("Calculating time decay..."):
                    df_decay = service.generate_time_decay(days_range, base_spec)
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df_decay['days'],
                    y=df_decay['price'],
                    name='Option Price',
                    fill='tozeroy',
                    line=dict(color='#00ccff', width=3)
                ))
                
                fig.update_layout(
                    title=f"{option_type.upper()} Option Time Decay",
                    xaxis_title="Days to Expiry",
                    yaxis_title="Option Price ($)",
                    template='plotly_dark',
                    height=450
                )
                
                # Store scenario chart in session state
                st.session_state.options_state['scenario_chart'] = {
                    'type': 'decay',
                    'fig': fig
                }
            
            # Display persisted time decay chart if available
            if st.session_state.options_state.get('scenario_chart') and st.session_state.options_state['scenario_chart'].get('type') == 'decay':
                st.plotly_chart(st.session_state.options_state['scenario_chart']['fig'], width='stretch')
    
    # Strategy Builder (separate section - different workflow)
    with st.expander("📈 Multi-Leg Strategy Builder", expanded=False):
        st.markdown("Build complex option strategies with multiple legs")
        
        col_leg1, col_leg2, col_leg3, col_leg4, col_leg5 = st.columns(5)
        
        with col_leg1:
            leg_type = st.selectbox("Type", ["call", "put"], key='leg_type')
        with col_leg2:
            leg_strike = st.number_input("Strike", value=float(spot_price), key='leg_strike')
        with col_leg3:
            leg_qty = st.number_input("Qty (+buy/-sell)", value=1, step=1, key='leg_qty')
        with col_leg4:
            leg_premium = st.number_input("Premium", value=5.0, min_value=0.0, step=0.1, key='leg_premium')
        with col_leg5:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("➕ Add", width='stretch', key='add_leg_btn'):
                st.session_state.options_state['strategy_legs'].append({
                    'option_type': leg_type,
                    'strike': leg_strike,
                    'quantity': leg_qty,
                    'premium': leg_premium
                })
                st.rerun()
        
        if st.session_state.options_state['strategy_legs']:
            st.markdown("**Current Strategy:**")
            for i, leg in enumerate(st.session_state.options_state['strategy_legs']):
                col_d1, col_d2 = st.columns([5, 1])
                with col_d1:
                    st.info(f"Leg {i+1}: {leg['quantity']:+.0f}x {leg['option_type'].upper()} K=${leg['strike']:.2f} @ ${leg['premium']:.2f}")
                with col_d2:
                    if st.button("❌", key=f'del_leg_{i}'):
                        st.session_state.options_state['strategy_legs'].pop(i)
                        st.rerun()
            
            col_act1, col_act2 = st.columns(2)
            with col_act1:
                if st.button("🗑️ Clear All", key='clear_legs_btn'):
                    st.session_state.options_state['strategy_legs'] = []
                    st.session_state.options_state['strategy_payoff'] = None
                    st.rerun()
            with col_act2:
                if st.button("📊 Generate Payoff", type="primary", key='payoff_btn'):
                    spot_min = min([leg['strike'] for leg in st.session_state.options_state['strategy_legs']]) * 0.7
                    spot_max = max([leg['strike'] for leg in st.session_state.options_state['strategy_legs']]) * 1.3
                    
                    result = service.evaluate_strategy(
                        st.session_state.options_state['strategy_legs'],
                        (spot_min, spot_max),
                        num_points=200
                    )
                    
                    fig = go.Figure()
                    
                    for i, (pnl, label) in enumerate(zip(result['leg_pnls'], result['leg_labels'])):
                        fig.add_trace(go.Scatter(
                            x=result['spot'],
                            y=pnl,
                            name=label,
                            line=dict(width=1, dash='dot'),
                            opacity=0.5
                        ))
                    
                    fig.add_trace(go.Scatter(
                        x=result['spot'],
                        y=result['total_pnl'],
                        name='Total P&L',
                        line=dict(color='#00ff88', width=4)
                    ))
                    
                    fig.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.5)
                    
                    breakevens = []
                    for i in range(len(result['total_pnl']) - 1):
                        if result['total_pnl'][i] * result['total_pnl'][i+1] < 0:
                            breakevens.append(result['spot'][i])
                    
                    for be in breakevens:
                        fig.add_vline(x=be, line_dash="dot", line_color="yellow", opacity=0.7, annotation_text=f"BE: ${be:.2f}")
                    
                    fig.update_layout(
                        title="Strategy Payoff at Expiry",
                        xaxis_title="Spot Price at Expiry ($)",
                        yaxis_title="Profit/Loss ($)",
                        template='plotly_dark',
                        height=500,
                        showlegend=True
                    )
                    
                    max_profit = np.max(result['total_pnl'])
                    max_loss = np.min(result['total_pnl'])
                    
                    # Store strategy payoff in session state
                    st.session_state.options_state['strategy_payoff'] = {
                        'fig': fig,
                        'max_profit': max_profit,
                        'max_loss': max_loss,
                        'breakevens': breakevens
                    }
            
            # Display persisted strategy payoff if available
            if st.session_state.options_state.get('strategy_payoff'):
                payoff = st.session_state.options_state['strategy_payoff']
                st.plotly_chart(payoff['fig'], width='stretch')
                
                col_s1, col_s2, col_s3 = st.columns(3)
                with col_s1:
                    st.metric("Max Profit", f"${payoff['max_profit']:.2f}" if payoff['max_profit'] < 1e6 else "Unlimited")
                with col_s2:
                    st.metric("Max Loss", f"${abs(payoff['max_loss']):.2f}" if abs(payoff['max_loss']) < 1e6 else "Unlimited")
                with col_s3:
                    st.metric("Breakeven Points", len(payoff['breakevens']))
        else:
            st.info("➕ Add strategy legs to build your options strategy (spreads, straddles, etc.)")
    
    st.markdown("---")
    st.info("""
    **💡 How to use:** Enter your option parameters once at the top, then click "Calculate All" to see pricing and Greeks. 
    Expand any analysis section below for deeper insights. All tools use the same shared inputs.
    
    **⚠️ Disclaimer**: This tool is for educational purposes only. Options trading involves significant risk.
    """)
    
    from utils.educational_content import get_options_education, render_education_section
    st.markdown("---")
    render_education_section(get_options_education())

elif st.session_state.active_tab == "🤖 AI Agents":
    st.header("🤖 Multi-Agent Market Analysis")
    st.markdown("""
    **Powered by AI** - Run sophisticated multi-agent trading analysis using advanced language models.
    Get insights from 8 specialized AI agents analyzing your stocks.
    """)
    st.markdown("---")
    
    if 'llm_backend' not in st.session_state:
        st.session_state.llm_backend = {
            'type': 'openai',  # Default to OpenAI for all users
            'connected': False,
            'model': 'gpt-4o-mini'
        }
    
    if 'ollama_config' not in st.session_state:
        from tradingagents_integration.config import RECOMMENDED_DEEP_MODEL, RECOMMENDED_QUICK_MODEL
        st.session_state.ollama_config = {
            'server_url': 'http://localhost:11434',  # Default to localhost, tunnel hidden
            'deep_model': RECOMMENDED_DEEP_MODEL,
            'quick_model': RECOMMENDED_QUICK_MODEL,
            'connected': False,
            'models': []
        }
    
    if 'agent_results' not in st.session_state:
        st.session_state.agent_results = None
    
    agents_options = ["⚡ Run Analysis", "📊 Agent Reports", "🔧 LLM Settings"]
    
    if st.session_state.agents_subtab not in agents_options:
        st.session_state.agents_subtab = "⚡ Run Analysis"
    
    agents_index = agents_options.index(st.session_state.agents_subtab) if st.session_state.agents_subtab in agents_options else 0
    selected_agents = st.radio(
        "Agent Options",
        agents_options,
        index=agents_index,
        horizontal=True,
        label_visibility='collapsed'
    )
    if selected_agents != st.session_state.agents_subtab:
        st.session_state.agents_subtab = selected_agents
        st.rerun()
    st.markdown("---")
    
    if st.session_state.agents_subtab == "⚡ Run Analysis":
        st.subheader("⚡ Multi-Agent Stock Analysis")
        
        col_status, col_info = st.columns([1, 2])
        with col_status:
            backend_type = st.session_state.llm_backend.get('type', 'openai')
            if backend_type == 'openai':
                import os
                has_openai_key = bool(os.environ.get('AI_INTEGRATIONS_OPENAI_API_KEY', ''))
                if has_openai_key:
                    st.success("🟢 OpenAI Connected")
                    st.caption(f"Model: {st.session_state.llm_backend.get('model', 'gpt-4o-mini')}")
                    st.session_state.llm_backend['connected'] = True
                else:
                    st.warning("🔴 OpenAI Not Configured")
                    st.caption("API key not found in environment")
            elif st.session_state.ollama_config['connected']:
                st.success("🟢 Ollama Connected")
                model_count = len(st.session_state.ollama_config.get('models', []))
                if model_count > 0:
                    st.caption(f"🔗 Found {model_count} models")
            else:
                st.warning("🔴 Not Connected")
                st.caption("Click 'Test Connection' below to connect")
        
        with col_info:
            st.info("""
            **How it works:** 8 specialized AI agents analyze your stock:
            1. 📊 **Analyst Team** - Fundamentals, Sentiment, News, Technical (parallel)
            2. 🐂🐻 **Research Debate** - Bull vs Bear researchers argue the case
            3. 💼 **Trader** - Makes the final trading decision
            4. 🛡️ **Risk Manager** - Approves or rejects the trade
            """)
        
        st.markdown("---")
        
        col_sym, col_data = st.columns(2)
        
        with col_sym:
            analysis_symbol = st.text_input(
                "Stock Symbol",
                value=st.session_state.get('ticker', 'AAPL'),
                placeholder="e.g., AAPL, MSFT, NVDA",
                key="agent_analysis_symbol"
            )
        
        with col_data:
            data_source = st.selectbox(
                "Data Source",
                ["Use Session Data", "Manual Entry"],
                key="agent_data_source"
            )
        
        has_session_data = 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None
        
        if data_source == "Use Session Data" and not has_session_data:
            st.warning("📊 **No stock data loaded.** Either load data via **Get Data** tab, or switch to **Manual Entry** mode above.")
        
        available_sources = ContextManager.get_available_sections(analysis_symbol)
        if available_sources:
            source_icons = {
                'model_insights': '🧠 LSTM Predictions',
                'pattern_signals': '👁️ Pattern Detection',
                'options_lab': '📈 Options Greeks',
                'performance_metrics': '📊 Performance',
                'indicator_summary': '📉 Indicators',
                'market_data': '💹 Market Data'
            }
            source_labels = [source_icons.get(s, s) for s in available_sources]
            st.success(f"**🔗 Enriched Data Available:** {' | '.join(source_labels)}")
            st.caption("These insights will be incorporated into the AI agent analysis automatically.")
        else:
            st.info("💡 **Tip:** Run LSTM predictions, pattern detection, or options analysis first to enrich agent insights.")
        
        st.markdown("---")
        
        st.markdown("""
        <div style='background: #1a1a2e; padding: 10px 15px; border-radius: 6px; border-left: 3px solid #00ff41; margin-bottom: 15px;'>
            <span style='color: #00ff41; font-weight: bold;'>🤖 8 AI agents</span>
            <span style='color: #e0e0e0;'> analyze YOUR loaded data — not generic summaries, but insights from your actual numbers.</span>
        </div>
        """, unsafe_allow_html=True)
        
        col_btn1, col_btn2, col_btn3, col_btn4 = st.columns(4)
        
        with col_btn1:
            run_full = st.button("🚀 Run Full Analysis", type="primary", width='stretch')
        with col_btn2:
            run_quick = st.button("⚡ Quick Technical", width='stretch')
        with col_btn3:
            test_connection = st.button("🔌 Test Connection", width='stretch')
        with col_btn4:
            test_models = st.button("🧪 Test Models", width='stretch')
        
        warmup_models = st.checkbox("🔥 Warm up models before test (loads models into GPU memory)", value=True, key="warmup_checkbox")
        
        if test_models and st.session_state.ollama_config.get('connected', False):
            from tradingagents_integration import OllamaClient
            import concurrent.futures
            
            client = OllamaClient(base_url=st.session_state.ollama_config['server_url'])
            
            deep_model = st.session_state.ollama_config['deep_model']
            quick_model = st.session_state.ollama_config['quick_model']
            
            deep_warmup_result = None
            quick_warmup_result = None
            
            if warmup_models:
                with st.spinner("🔥 Loading models into GPU memory..."):
                    warmup_status = st.empty()
                    
                    warmup_status.info(f"Loading {deep_model}...")
                    deep_warmup_result = client.warmup_model(deep_model, timeout=180)
                    
                    if deep_warmup_result['status'] == 'ok':
                        warmup_status.info(f"✅ {deep_model} loaded. Now loading {quick_model}...")
                    else:
                        warmup_status.warning(f"⚠️ {deep_model}: {deep_warmup_result.get('error', 'Failed')}. Trying {quick_model}...")
                    
                    quick_warmup_result = client.warmup_model(quick_model, timeout=180)
                    
                    if deep_warmup_result['status'] == 'ok' and quick_warmup_result['status'] == 'ok':
                        warmup_status.success(f"✅ Both models loaded! Deep: {deep_warmup_result['load_time_ms']/1000:.1f}s, Quick: {quick_warmup_result['load_time_ms']/1000:.1f}s")
                    elif deep_warmup_result['status'] == 'ok':
                        warmup_status.warning(f"⚠️ Deep model loaded, Quick model failed: {quick_warmup_result.get('error', 'Unknown')}")
                    elif quick_warmup_result['status'] == 'ok':
                        warmup_status.warning(f"⚠️ Quick model loaded, Deep model failed: {deep_warmup_result.get('error', 'Unknown')}")
                    else:
                        warmup_status.error(f"❌ Both models failed to load")
            
            def test_with_timeout(model_name, timeout_sec=60):
                try:
                    return client.test_model(model_name)
                except Exception as e:
                    return {"status": "error", "model": model_name, "error": str(e), "latency_ms": 0}
            
            with st.spinner("🧪 Testing both models..."):
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                    deep_future = executor.submit(test_with_timeout, deep_model, 90)
                    quick_future = executor.submit(test_with_timeout, quick_model, 60)
                    
                    try:
                        deep_result = deep_future.result(timeout=120)
                    except concurrent.futures.TimeoutError:
                        deep_result = {"status": "error", "error": "Test timed out after 120s", "latency_ms": 0}
                    except Exception as e:
                        deep_result = {"status": "error", "error": str(e), "latency_ms": 0}
                    
                    try:
                        quick_result = quick_future.result(timeout=90)
                    except concurrent.futures.TimeoutError:
                        quick_result = {"status": "error", "error": "Test timed out after 90s", "latency_ms": 0}
                    except Exception as e:
                        quick_result = {"status": "error", "error": str(e), "latency_ms": 0}
            
            col_t1, col_t2 = st.columns(2)
            
            with col_t1:
                st.markdown(f"**🧠 Deep Model:** `{deep_model}`")
                if deep_result['status'] == 'ok':
                    if deep_result.get('warning'):
                        st.success(f"✅ Working — {deep_result['latency_ms']:.0f}ms")
                        st.caption(f"ℹ️ {deep_result['warning']}")
                    else:
                        st.success(f"✅ Working — {deep_result['latency_ms']:.0f}ms")
                elif deep_result['status'] == 'warning':
                    st.warning(f"⚠️ {deep_result.get('warning', 'Quality issue')} — {deep_result['latency_ms']:.0f}ms")
                else:
                    st.error(f"❌ {deep_result.get('error', 'Failed')}")
            
            with col_t2:
                st.markdown(f"**⚡ Quick Model:** `{quick_model}`")
                if quick_result['status'] == 'ok':
                    if quick_result.get('warning'):
                        st.success(f"✅ Working — {quick_result['latency_ms']:.0f}ms")
                        st.caption(f"ℹ️ {quick_result['warning']}")
                    else:
                        st.success(f"✅ Working — {quick_result['latency_ms']:.0f}ms")
                elif quick_result['status'] == 'warning':
                    st.warning(f"⚠️ {quick_result.get('warning', 'Quality issue')} — {quick_result['latency_ms']:.0f}ms")
                else:
                    st.error(f"❌ {quick_result.get('error', 'Failed')}")
        elif test_models:
            st.warning("Connect to Ollama first using 'Test Connection'")
        
        if test_connection:
            with st.spinner("Connecting to Ollama..."):
                try:
                    from tradingagents_integration import OllamaClient
                    client = OllamaClient(base_url=st.session_state.ollama_config['server_url'])
                    status = client.health_check()
                    
                    if status['status'] == 'connected':
                        st.session_state.ollama_config['connected'] = True
                        st.session_state.ollama_config['models'] = status.get('models', [])
                        st.session_state.ollama_connection_message = f"✅ Connected! Found {len(status.get('models', []))} models"
                        st.rerun()
                    else:
                        st.session_state.ollama_config['connected'] = False
                        st.error(f"❌ Connection failed: {status.get('error', 'Unknown error')}")
                except Exception as e:
                    st.session_state.ollama_config['connected'] = False
                    st.error(f"❌ Error: {str(e)}")
        
        if 'analysis_stop_requested' not in st.session_state:
            st.session_state.analysis_stop_requested = False
        if 'analysis_running' not in st.session_state:
            st.session_state.analysis_running = False
        
        if st.session_state.analysis_running:
            st.warning("🔄 **Analysis in progress...** Click the button below to stop.")
            if st.button("🛑 EMERGENCY STOP", type="primary", width='stretch'):
                st.session_state.analysis_stop_requested = True
                st.warning("⏹️ Stop requested - waiting for current stage to finish...")
                st.rerun()
        
        if run_quick or run_full:
            agent_user = get_current_user()
            if not agent_user:
                st.error("🔐 Please sign in to run AI analysis. Go to Account tab or use the sidebar to sign in.")
            elif not TokenManager.has_sufficient_balance(agent_user["id"], TaskType.AI_AGENT_ANALYSIS):
                ai_cost = TokenManager.get_token_cost(TaskType.AI_AGENT_ANALYSIS)
                ai_balance = TokenManager.get_balance(agent_user["id"])
                st.error(f"🪙 Insufficient tokens! You need {ai_cost} tokens but have {ai_balance}. Go to Account tab to purchase more.")
            elif not st.session_state.ollama_config['connected']:
                st.error("⚠️ Please connect to Ollama first using 'Test Connection'")
            else:
                st.session_state.analysis_running = True
                st.session_state.analysis_stop_requested = False
                
                price_data = None
                if data_source == "Use Session Data" and has_session_data:
                    price_data = st.session_state.cleaned_df
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                stop_button_placeholder = st.empty()
                
                def update_progress(stage: str, progress: float):
                    progress_bar.progress(progress)
                    status_text.text(f"Stage: {stage}")
                
                def check_cancelled():
                    return st.session_state.get('analysis_stop_requested', False)
                
                try:
                    from tradingagents_integration import TradingAgentsOrchestrator, TradingAgentsConfig
                    
                    config = TradingAgentsConfig(
                        ollama_base_url=st.session_state.ollama_config['server_url'],
                        deep_think_model=st.session_state.ollama_config['deep_model'],
                        quick_think_model=st.session_state.ollama_config['quick_model'],
                        max_debate_rounds=2 if run_full else 1
                    )
                    
                    orchestrator = TradingAgentsOrchestrator(
                        config, 
                        progress_callback=update_progress,
                        cancel_check=check_cancelled
                    )
                    
                    if run_quick:
                        status_text.text("Running quick technical analysis...")
                        result = orchestrator.quick_analyze(analysis_symbol, price_data)
                        progress_bar.progress(1.0)
                        
                        if result['status'] == 'success':
                            quick_token_result = TokenManager.deduct_tokens(
                                user_id=agent_user["id"],
                                task_type=TaskType.AI_AGENT_ANALYSIS,
                                stock_symbol=analysis_symbol
                            )
                            if quick_token_result["success"]:
                                st.info(f"🪙 {quick_token_result['tokens_used']} tokens used. Balance: {quick_token_result['new_balance']}")
                            
                            st.success(f"✅ Quick analysis complete for {analysis_symbol}")
                            
                            col_r1, col_r2, col_r3 = st.columns(3)
                            with col_r1:
                                st.metric("Recommendation", result.get('recommendation', 'N/A'))
                            with col_r2:
                                st.metric("Confidence", f"{result.get('confidence', 0):.0%}")
                            with col_r3:
                                st.metric("Signal Strength", "Strong" if result.get('confidence', 0) > 0.7 else "Moderate")
                            
                            if result.get('key_points'):
                                st.markdown("**Key Points:**")
                                for point in result['key_points'][:5]:
                                    st.markdown(f"- {point}")
                        else:
                            st.error(f"Analysis failed: {result.get('error', 'Unknown error')}")
                    
                    else:
                        status_text.text("Running full multi-agent analysis...")
                        result = orchestrator.analyze(analysis_symbol, price_data)
                        
                        progress_bar.progress(1.0)
                        
                        if result.status == "cancelled":
                            st.warning("⏹️ Analysis cancelled by user")
                            status_text.text("Cancelled")
                        elif result.status == "completed":
                            st.session_state.agent_results = result
                            
                            ai_token_result = TokenManager.deduct_tokens(
                                user_id=agent_user["id"],
                                task_type=TaskType.AI_AGENT_ANALYSIS,
                                stock_symbol=analysis_symbol
                            )
                            if ai_token_result["success"]:
                                st.info(f"🪙 {ai_token_result['tokens_used']} tokens used. Balance: {ai_token_result['new_balance']}")
                            
                            st.success(f"✅ Full analysis complete for {analysis_symbol}")
                            status_text.text("Analysis complete!")
                            
                            st.markdown("### 📊 Final Decision")
                            decision = result.final_decision
                            if decision:
                                col_d1, col_d2, col_d3, col_d4 = st.columns(4)
                                with col_d1:
                                    action_color = "green" if decision.action == "BUY" else "red" if decision.action == "SELL" else "gray"
                                    st.markdown(f"**Action**: :{action_color}[{decision.action}]")
                                with col_d2:
                                    st.metric("Confidence", f"{decision.confidence:.0%}")
                                with col_d3:
                                    risk_status = "✅ Approved" if decision.risk_approved else "❌ Rejected"
                                    st.metric("Risk Status", risk_status)
                                with col_d4:
                                    st.metric("Position Size", f"{decision.position_size_pct:.1f}%")
                                
                                if decision.entry_price or decision.stop_loss or decision.take_profit:
                                    st.markdown("**Trade Parameters:**")
                                    param_cols = st.columns(3)
                                    with param_cols[0]:
                                        if decision.entry_price:
                                            st.metric("Entry", f"${decision.entry_price:.2f}")
                                    with param_cols[1]:
                                        if decision.stop_loss:
                                            st.metric("Stop Loss", f"${decision.stop_loss:.2f}")
                                    with param_cols[2]:
                                        if decision.take_profit:
                                            st.metric("Take Profit", f"${decision.take_profit:.2f}")
                            
                            st.info(f"⏱️ Total analysis time: {result.total_latency_ms/1000:.1f} seconds")
                            st.caption("See 'Agent Reports' tab for detailed analysis from each agent.")
                        else:
                            st.error(f"Analysis failed: {result.error}")
                
                except ImportError as e:
                    st.error(f"Module import error: {str(e)}")
                except Exception as e:
                    st.error(f"Analysis error: {str(e)}")
                finally:
                    st.session_state.analysis_running = False
                    st.session_state.analysis_stop_requested = False
    
    elif st.session_state.agents_subtab == "📊 Agent Reports":
        st.subheader("📊 Detailed Agent Reports")
        
        import markdown as md
        
        def render_styled_analysis(analysis_text: str, css_class: str):
            """Render markdown analysis with custom CSS styling"""
            try:
                html_content = md.markdown(analysis_text, extensions=['extra', 'nl2br'])
            except:
                html_content = analysis_text.replace('\n', '<br>')
            return f'<div class="agent-report-container {css_class}">{html_content}</div>'
        
        st.markdown("""
        <style>
        .agent-report-container {
            word-wrap: break-word;
            overflow-wrap: break-word;
            max-width: 100%;
            overflow-x: hidden;
            font-size: 0.85em;
            line-height: 1.6;
            padding: 12px 15px;
            border-radius: 8px;
            margin-bottom: 10px;
        }
        .agent-report-container p {
            margin-bottom: 8px;
        }
        .agent-report-container ul, .agent-report-container ol {
            margin-left: 20px;
            margin-bottom: 8px;
        }
        .agent-report-container li {
            margin-bottom: 4px;
        }
        .agent-report-container strong {
            font-weight: 600;
        }
        .bull-analysis {
            color: #39FF14 !important;
            background-color: rgba(57, 255, 20, 0.1);
            border-left: 4px solid #39FF14;
        }
        .bull-analysis, .bull-analysis * {
            color: #39FF14 !important;
        }
        .bear-analysis {
            color: #FF1493 !important;
            background-color: rgba(255, 20, 147, 0.1);
            border-left: 4px solid #FF1493;
        }
        .bear-analysis, .bear-analysis * {
            color: #FF1493 !important;
        }
        .trader-analysis {
            color: #00BFFF !important;
            background-color: rgba(0, 191, 255, 0.1);
            border-left: 4px solid #00BFFF;
        }
        .trader-analysis, .trader-analysis * {
            color: #00BFFF !important;
        }
        .risk-analysis {
            color: #FFD700 !important;
            background-color: rgba(255, 215, 0, 0.1);
            border-left: 4px solid #FFD700;
        }
        .risk-analysis, .risk-analysis * {
            color: #FFD700 !important;
        }
        .analyst-analysis {
            color: #1a1a1a !important;
            background-color: #f5f5f5;
            border-left: 4px solid #6366f1;
            font-size: 0.9em;
        }
        .analyst-analysis, .analyst-analysis * {
            color: #1a1a1a !important;
        }
        .analyst-analysis strong {
            color: #4338ca !important;
        }
        </style>
        """, unsafe_allow_html=True)
        
        if st.session_state.agent_results is None:
            st.info("No analysis results yet. Run an analysis from the 'Run Analysis' tab.")
        else:
            result = st.session_state.agent_results
            
            st.markdown(f"### Analysis for {result.symbol}")
            st.caption(f"Generated: {result.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
            
            st.markdown("---")
            st.markdown("### 📊 Analyst Team Reports")
            
            for report in result.analyst_reports:
                with st.expander(f"{report.agent_name} (Confidence: {report.confidence:.0%})", expanded=False):
                    st.markdown(f"**Recommendation:** {report.recommendation or 'N/A'}")
                    st.markdown(f"**Latency:** {report.latency_ms:.0f}ms | **Model:** {report.model_used}")
                    st.markdown("---")
                    st.markdown("**Analysis:**")
                    st.markdown(render_styled_analysis(report.analysis, "analyst-analysis"), unsafe_allow_html=True)
                    
                    if report.key_points:
                        st.markdown("**Key Points:**")
                        for point in report.key_points:
                            st.markdown(f"- {point}")
            
            st.markdown("---")
            st.markdown("### 🐂🐻 Research Debate")
            
            debate_col1, debate_col2 = st.columns(2)
            
            with debate_col1:
                st.markdown("#### 🐂 Bull Case")
                for i, report in enumerate(result.bull_reports):
                    with st.expander(f"Round {i+1} (Confidence: {report.confidence:.0%})", expanded=(i == len(result.bull_reports)-1)):
                        model_name = getattr(report, 'model_used', 'N/A')
                        st.markdown(f"**Model:** {model_name}")
                        st.markdown(render_styled_analysis(report.analysis, "bull-analysis"), unsafe_allow_html=True)
            
            with debate_col2:
                st.markdown("#### 🐻 Bear Case")
                for i, report in enumerate(result.bear_reports):
                    with st.expander(f"Round {i+1} (Confidence: {report.confidence:.0%})", expanded=(i == len(result.bear_reports)-1)):
                        model_name = getattr(report, 'model_used', 'N/A')
                        st.markdown(f"**Model:** {model_name}")
                        st.markdown(render_styled_analysis(report.analysis, "bear-analysis"), unsafe_allow_html=True)
            
            st.markdown("---")
            st.markdown("### 💼 Trader Decision")
            if result.trader_report:
                st.markdown(render_styled_analysis(result.trader_report.analysis, "trader-analysis"), unsafe_allow_html=True)
            
            st.markdown("---")
            st.markdown("### 🛡️ Risk Assessment")
            if result.risk_report:
                approved = result.risk_report.metrics.get('approved', False)
                if approved:
                    st.success("✅ Trade Approved by Risk Manager")
                else:
                    st.error("❌ Trade Rejected by Risk Manager")
                st.markdown(render_styled_analysis(result.risk_report.analysis, "risk-analysis"), unsafe_allow_html=True)
            
            st.markdown("---")
            st.markdown("### 📥 Export Report")
            
            from utils.ai_report_exporter import AIReportExporter, PredictionInfluence, create_prediction_influence
            
            context = ContextManager.get(result.symbol)
            predictions_used = context is not None and context.model_insights.is_available()
            
            prediction_influence = PredictionInfluence(predictions_used=predictions_used)
            if predictions_used and context:
                mi_data = context.model_insights.data
                prediction_influence.model_type = mi_data.get('model_type', 'LSTM')
                prediction_influence.predicted_price = mi_data.get('predicted_price')
                prediction_influence.prediction_confidence = mi_data.get('confidence')
                prediction_influence.prediction_horizon = mi_data.get('horizon')
                prediction_influence.prediction_date = mi_data.get('prediction_date')
                prediction_influence.model_name = mi_data.get('model_name')
            
            if predictions_used:
                st.info("🧠 **ML Predictions Influenced This Analysis** - The AI agents had access to LSTM price predictions when generating their reports.")
                with st.expander("View Prediction Details"):
                    st.markdown(prediction_influence.summary())
            else:
                st.caption("ℹ️ No ML predictions were used in this analysis.")
            
            exportable_report = AIReportExporter.from_analysis_result(
                result=result,
                symbol=result.symbol,
                company_name=st.session_state.get('company_name'),
                prediction_influence=prediction_influence
            )
            
            col_exp1, col_exp2 = st.columns(2)
            
            with col_exp1:
                json_file = AIReportExporter.to_json_file(exportable_report)
                json_filename = AIReportExporter.get_filename(exportable_report, 'json')
                st.download_button(
                    label="📄 Download JSON",
                    data=json_file,
                    file_name=json_filename,
                    mime="application/json",
                    width='stretch'
                )
            
            with col_exp2:
                md_file = AIReportExporter.to_markdown_file(exportable_report)
                md_filename = AIReportExporter.get_filename(exportable_report, 'md')
                st.download_button(
                    label="📝 Download Markdown",
                    data=md_file,
                    file_name=md_filename,
                    mime="text/markdown",
                    width='stretch'
                )
            
            st.caption("💡 **Tip:** The exported file includes a 'Prediction Influence' section that documents whether ML predictions were used.")
    
    elif st.session_state.agents_subtab == "🔧 LLM Settings":
        st.subheader("🔧 LLM Backend Configuration")
        st.markdown("""
        **Backend Settings** - Switch between different AI backends for analysis.
        OpenAI is recommended for best reliability.
        """)
        
        st.markdown("---")
        
        st.markdown("### 🔀 Backend Selection")
        
        import os
        has_openai = bool(os.environ.get('AI_INTEGRATIONS_OPENAI_API_KEY', ''))
        tunnel_url = os.environ.get('OLLAMA_TUNNEL_URL', 'https://ollama.croptech.ai')
        
        backend_options = {
            "OpenAI (Recommended)": "openai",
            "Remote Ollama (Cloudflare Tunnel)": "ollama_remote",
            "Local Ollama (localhost)": "ollama_local"
        }
        
        current_backend = st.session_state.llm_backend.get('type', 'openai')
        if current_backend == 'openai':
            default_idx = 0
        elif current_backend == 'ollama_remote':
            default_idx = 1
        else:
            default_idx = 2
        
        backend_choice = st.radio(
            "Select LLM Backend",
            list(backend_options.keys()),
            index=default_idx,
            help="Choose which AI backend to use for analysis"
        )
        
        selected_backend = backend_options[backend_choice]
        
        if selected_backend != current_backend:
            st.session_state.llm_backend['type'] = selected_backend
            st.session_state.llm_backend['connected'] = False
            st.rerun()
        
        st.markdown("---")
        
        if selected_backend == 'openai':
            st.markdown("### 🤖 OpenAI Configuration")
            if has_openai:
                st.success("✅ OpenAI API configured via Replit AI Integrations")
                
                openai_models = ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"]
                current_model = st.session_state.llm_backend.get('model', 'gpt-4o-mini')
                model_idx = openai_models.index(current_model) if current_model in openai_models else 0
                
                selected_model = st.selectbox(
                    "OpenAI Model",
                    openai_models,
                    index=model_idx,
                    help="gpt-4o-mini is most cost-effective for analysis"
                )
                st.session_state.llm_backend['model'] = selected_model
                st.session_state.llm_backend['connected'] = True
            else:
                st.warning("⚠️ OpenAI API key not found. Configure it in Settings > API Keys.")
        
        elif selected_backend == 'ollama_remote':
            st.markdown("### 🌐 Remote Ollama (Cloudflare Tunnel)")
            st.info("🔗 This connects to your private Cloudflare tunnel for GPU-accelerated inference.")
            
            st.info(f"**Tunnel URL:** `{tunnel_url}`")
            st.session_state.ollama_config['server_url'] = tunnel_url
            
            if st.button("🔌 Test Remote Connection", key="test_remote_ollama"):
                with st.spinner("Connecting to remote Ollama..."):
                    try:
                        from tradingagents_integration import OllamaClient
                        client = OllamaClient(base_url=tunnel_url)
                        status = client.health_check()
                        
                        if status['status'] == 'connected':
                            st.session_state.ollama_config['connected'] = True
                            st.session_state.ollama_config['models'] = status.get('models', [])
                            st.session_state.llm_backend['connected'] = True
                            st.success(f"✅ Connected! Found {len(status.get('models', []))} models")
                        else:
                            st.error(f"❌ {status.get('error', 'Connection failed')}")
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
            
            from tradingagents_integration.config import RECOMMENDED_DEEP_MODEL, RECOMMENDED_QUICK_MODEL
            st.caption(f"Using: Deep = `{st.session_state.ollama_config['deep_model']}` | Quick = `{st.session_state.ollama_config['quick_model']}`")
        
        else:  # ollama_local
            st.markdown("### 💻 Local Ollama")
            st.info("Connect to Ollama running on localhost:11434")
            
            local_url = "http://localhost:11434"
            st.session_state.ollama_config['server_url'] = local_url
            
            if st.button("🔌 Test Local Connection", key="test_local_ollama"):
                with st.spinner("Connecting to local Ollama..."):
                    try:
                        from tradingagents_integration import OllamaClient
                        client = OllamaClient(base_url=local_url)
                        status = client.health_check()
                        
                        if status['status'] == 'connected':
                            st.session_state.ollama_config['connected'] = True
                            st.session_state.ollama_config['models'] = status.get('models', [])
                            st.session_state.llm_backend['connected'] = True
                            st.success(f"✅ Connected! Found {len(status.get('models', []))} models")
                        else:
                            st.error(f"❌ Local Ollama not running. Start with: `ollama serve`")
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
        
        st.markdown("---")
        st.markdown("### ℹ️ Backend Comparison")
        st.markdown("""
        | Backend | Pros | Cons |
        |---------|------|------|
        | **OpenAI** | Fast, reliable, no setup | Cost per request |
        | **Remote Ollama** | Private, no API costs | Requires tunnel setup |
        | **Local Ollama** | Fully offline | Requires local GPU |
        """)

elif st.session_state.active_tab == "👤 Account":
    st.header("👤 Account & Tokens")
    
    user = get_current_user()
    
    if not user:
        st.warning("Please sign in to access your account and purchase tokens.")
        
        st.markdown("---")
        st.subheader("🔐 Sign In with Replit")
        
        st.markdown("""
        Sign in with your Replit account to:
        - Purchase tokens for AI predictions
        - Access ML training and pattern detection
        - Use multi-agent AI analysis
        - View your usage history
        """)
        
        render_login_button()
        
        st.markdown("---")
        st.subheader("💎 Token Pricing")
        st.markdown("Tokens are used for AI-powered predictions and analysis. Sign in to purchase.")
        
        packages = TokenManager.get_packages()
        if packages:
            pkg_cols = st.columns(len(packages))
            for i, pkg in enumerate(packages):
                with pkg_cols[i]:
                    st.markdown(f"""
                    <div style='background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); 
                                padding: 20px; border-radius: 12px; border: 2px solid #ff00ff;
                                text-align: center;'>
                        <div style='color: #ff00ff; font-size: 1.4em; font-weight: bold;'>{pkg.name}</div>
                        <div style='color: #00ffff; font-size: 2em; margin: 10px 0;'>{pkg.tokens}</div>
                        <div style='color: #e0e0e0;'>tokens</div>
                        <div style='color: #00ff41; font-size: 1.5em; margin: 15px 0;'>{pkg.price_display}</div>
                        <div style='color: #888;'>{pkg.per_token_cost}/token</div>
                    </div>
                    """, unsafe_allow_html=True)
    
    else:
        wallet = TokenManager.get_wallet_info(user["id"])
        balance = wallet["balance"] if wallet else 0
        total_purchased = wallet["total_purchased"] if wallet else 0
        total_used = wallet["total_used"] if wallet else 0
        
        col_balance, col_stats = st.columns([1, 2])
        
        with col_balance:
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, #0a0a0a 0%, #1a1a2e 100%); 
                        padding: 30px; border-radius: 12px; border: 2px solid #00ff41;
                        text-align: center;'>
                <div style='color: #e0e0e0; font-size: 1.1em;'>Current Balance</div>
                <div style='color: #00ff41; font-size: 3em; font-weight: bold;'>{balance}</div>
                <div style='color: #888;'>tokens</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col_stats:
            stat_cols = st.columns(2)
            with stat_cols[0]:
                st.metric("Total Purchased", f"{total_purchased} tokens")
            with stat_cols[1]:
                st.metric("Total Used", f"{total_used} tokens")
        
        st.markdown("---")
        st.subheader("🛒 Buy More Tokens")
        
        packages = TokenManager.get_packages()
        if packages:
            pkg_cols = st.columns(len(packages))
            for i, pkg in enumerate(packages):
                with pkg_cols[i]:
                    st.markdown(f"""
                    <div style='background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); 
                                padding: 20px; border-radius: 12px; border: 2px solid #ff00ff;
                                text-align: center; margin-bottom: 10px;'>
                        <div style='color: #ff00ff; font-size: 1.4em; font-weight: bold;'>{pkg.name}</div>
                        <div style='color: #00ffff; font-size: 2em; margin: 10px 0;'>{pkg.tokens}</div>
                        <div style='color: #e0e0e0;'>tokens</div>
                        <div style='color: #00ff41; font-size: 1.5em; margin: 15px 0;'>{pkg.price_display}</div>
                        <div style='color: #888;'>{pkg.per_token_cost}/token</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if st.button(f"Buy {pkg.name}", key=f"buy_pkg_{pkg.id}", use_container_width=True):
                        from utils.stripe_service import stripe_service, get_or_create_customer
                        
                        if not stripe_service.is_available():
                            st.error("Payment system not configured. Contact support.")
                        else:
                            customer_id = get_or_create_customer(user["id"], user.get("username", f"user_{user['id']}"))
                            if customer_id:
                                base_url = os.environ.get("REPLIT_DOMAINS", "").split(",")[0]
                                if base_url:
                                    success_url = f"https://{base_url}/?payment=success"
                                    cancel_url = f"https://{base_url}/?payment=cancelled"
                                else:
                                    success_url = "/?payment=success"
                                    cancel_url = "/?payment=cancelled"
                                
                                session = stripe_service.create_checkout_session(
                                    customer_id=customer_id,
                                    package_name=pkg.name,
                                    tokens=pkg.tokens,
                                    price_cents=pkg.price_cents,
                                    user_id=user["id"],
                                    success_url=success_url,
                                    cancel_url=cancel_url
                                )
                                
                                if session and session.get("url"):
                                    st.markdown(f"[Click here to complete payment]({session['url']})")
                                else:
                                    st.error("Failed to create checkout session")
                            else:
                                st.error("Failed to set up payment. Try again.")
        
        st.markdown("---")
        st.subheader("💰 Token Costs")
        
        cost_data = []
        for task_type, cost in TOKEN_COSTS.items():
            cost_data.append({
                "Task": task_type.value.replace("_", " ").title(),
                "Tokens": cost
            })
        
        import pandas as pd
        cost_df = pd.DataFrame(cost_data)
        st.dataframe(cost_df, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        st.subheader("📜 Transaction History")
        
        transactions = TokenManager.get_transaction_history(user["id"], limit=20)
        
        if transactions:
            for tx in transactions:
                delta = tx["delta"]
                icon = "➕" if delta > 0 else "➖"
                color = "#00ff41" if delta > 0 else "#ff4444"
                
                col1, col2, col3 = st.columns([1, 2, 1])
                with col1:
                    st.markdown(f"<span style='color: {color}; font-size: 1.2em;'>{icon} {abs(delta)} tokens</span>", 
                               unsafe_allow_html=True)
                with col2:
                    st.caption(tx.get("description", tx["reason"]))
                with col3:
                    st.caption(tx["created_at"].strftime("%Y-%m-%d %H:%M") if tx["created_at"] else "")
        else:
            st.info("No transactions yet. Purchase tokens to get started!")

elif st.session_state.active_tab == "⚙️ Settings":
    st.header("⚙️ Settings")
    st.markdown("Configure API keys and application settings for your local installation.")
    st.markdown("---")
    
    settings_options = ["🔑 API Keys", "🖥️ Compute Servers", "🖥️ System Status"]
    settings_index = settings_options.index(st.session_state.settings_subtab) if st.session_state.settings_subtab in settings_options else 0
    selected_settings = st.radio(
        "Settings Options",
        settings_options,
        index=settings_index,
        horizontal=True,
        label_visibility='collapsed'
    )
    if selected_settings != st.session_state.settings_subtab:
        st.session_state.settings_subtab = selected_settings
        st.rerun()
    st.markdown("---")
    
    if st.session_state.settings_subtab == "🔑 API Keys":
        from utils.settings_manager import render_settings_ui
        render_settings_ui()
    
    elif st.session_state.settings_subtab == "🖥️ Compute Servers":
        st.subheader("🖥️ Remote Compute Server Management")
        st.markdown("Configure and monitor remote GPU servers for ML training, pattern detection, and LLM inference.")
        st.markdown("---")
        
        from utils.compute_server_registry import (
            get_compute_registry, ComputeServer, ServerCapability, ServerStatus
        )
        
        registry = get_compute_registry()
        
        if st.button("🔄 Refresh All Servers"):
            with st.spinner("Checking server health..."):
                registry.refresh_all_health()
            st.rerun()
        
        with st.expander("➕ Add New Server", expanded=False):
            new_server_name = st.text_input("Server Name", placeholder="My GPU Server", key="new_server_name")
            new_server_url = st.text_input("Server URL", placeholder="https://my-server.example.com", key="new_server_url")
            new_server_token = st.text_input("API Token (optional)", type="password", key="new_server_token")
            new_server_desc = st.text_input("Description", placeholder="i7-14700K + RTX 4500", key="new_server_desc")
            
            cap_options = {
                "ML Training": ServerCapability.ML_TRAINING,
                "ML Prediction": ServerCapability.ML_PREDICTION,
                "YOLOv8 Pattern Detection": ServerCapability.YOLOV8_DETECTION,
                "Ollama LLM": ServerCapability.OLLAMA_LLM
            }
            selected_caps = st.multiselect(
                "Capabilities",
                list(cap_options.keys()),
                default=["ML Training", "ML Prediction"],
                key="new_server_caps"
            )
            
            new_priority = st.slider("Priority (lower = preferred)", 1, 10, 5, key="new_server_priority")
            
            if st.button("💾 Save Server", use_container_width=True):
                if new_server_name and new_server_url:
                    server_id = new_server_name.lower().replace(" ", "_").replace("-", "_")
                    new_server = ComputeServer(
                        id=server_id,
                        name=new_server_name,
                        base_url=new_server_url,
                        api_token=new_server_token,
                        description=new_server_desc,
                        capabilities=[cap_options[c] for c in selected_caps],
                        priority=new_priority
                    )
                    registry.add_server(new_server)
                    st.success(f"✅ Added server: {new_server_name}")
                    st.rerun()
                else:
                    st.error("Name and URL are required")
        
        st.markdown("### 📡 Registered Servers")
        
        servers = registry.get_all_servers()
        if not servers:
            st.info("No compute servers configured. Add a server or configure via environment variables.")
            st.markdown("""
            **Environment Variables:**
            - `OLLAMA_TUNNEL_URL` - Cloudflare tunnel to Ollama server
            - `REMOTE_COMPUTE_URL` + `REMOTE_COMPUTE_TOKEN` - ML training server
            - `COMPUTE_SERVER_1_URL`, `COMPUTE_SERVER_1_TOKEN`, `COMPUTE_SERVER_1_NAME` - Additional servers
            """)
        else:
            for server in servers:
                status_icon = {
                    ServerStatus.ONLINE: "🟢",
                    ServerStatus.OFFLINE: "🔴",
                    ServerStatus.DEGRADED: "🟡",
                    ServerStatus.UNKNOWN: "⚪"
                }.get(server.status, "⚪")
                
                with st.expander(f"{status_icon} **{server.name}** - {server.base_url}", expanded=False):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown("**Status**")
                        if server.status == ServerStatus.ONLINE:
                            st.success("Online")
                            if server.response_time_ms:
                                st.caption(f"Response: {server.response_time_ms:.0f}ms")
                        elif server.status == ServerStatus.OFFLINE:
                            st.error("Offline")
                            if server.last_error:
                                st.caption(f"Error: {server.last_error}")
                        elif server.status == ServerStatus.DEGRADED:
                            st.warning("Degraded")
                        else:
                            st.info("Unknown")
                        
                        if server.last_health_check:
                            st.caption(f"Last check: {server.last_health_check.strftime('%H:%M:%S')}")
                    
                    with col2:
                        st.markdown("**Capabilities**")
                        for cap in server.capabilities:
                            cap_icons = {
                                ServerCapability.ML_TRAINING: "🧠 ML Training",
                                ServerCapability.ML_PREDICTION: "🔮 ML Prediction",
                                ServerCapability.YOLOV8_DETECTION: "📊 Pattern Detection",
                                ServerCapability.OLLAMA_LLM: "🤖 LLM (Ollama)"
                            }
                            st.caption(cap_icons.get(cap, cap.value))
                        
                        st.markdown(f"**Priority:** {server.priority}")
                    
                    with col3:
                        st.markdown("**GPU Info**")
                        if server.gpu_info:
                            st.caption(f"GPU: {server.gpu_info.name}")
                            st.caption(f"Memory: {server.gpu_info.memory_free_gb:.1f}GB free / {server.gpu_info.memory_total_gb:.1f}GB")
                            if server.gpu_info.cuda_version:
                                st.caption(f"CUDA: {server.gpu_info.cuda_version}")
                        elif server.ollama_models:
                            st.caption(f"Ollama Models: {len(server.ollama_models)}")
                            if server.ollama_models[:3]:
                                st.caption(", ".join(server.ollama_models[:3]))
                        else:
                            st.caption("No GPU info available")
                    
                    st.markdown("---")
                    col_test, col_edit, col_delete = st.columns(3)
                    
                    with col_test:
                        if st.button(f"🔌 Test", key=f"test_{server.id}", use_container_width=True):
                            with st.spinner("Testing connection..."):
                                health = registry.check_server_health(server)
                                if health["status"] == ServerStatus.ONLINE:
                                    st.success("✅ Connection successful!")
                                else:
                                    st.error(f"❌ Failed: {health.get('error', 'Unknown error')}")
                    
                    with col_edit:
                        new_priority = st.number_input(
                            "Priority", 
                            min_value=1, 
                            max_value=10, 
                            value=server.priority,
                            key=f"priority_{server.id}"
                        )
                        if new_priority != server.priority:
                            registry.update_server(server.id, priority=new_priority)
                            st.rerun()
                    
                    with col_delete:
                        if st.button(f"🗑️ Remove", key=f"delete_{server.id}", use_container_width=True):
                            registry.remove_server(server.id)
                            st.success(f"Removed {server.name}")
                            st.rerun()
        
        st.markdown("---")
        st.markdown("### 📊 Routing Summary")
        
        from utils.task_router import get_task_router, TaskType
        router = get_task_router()
        
        task_info = [
            ("ML Training (LSTM/GRU)", TaskType.ML_TRAIN_LSTM),
            ("ML Prediction", TaskType.ML_PREDICT),
            ("Pattern Detection", TaskType.PATTERN_DETECT),
            ("LLM Chat", TaskType.LLM_CHAT)
        ]
        
        for task_name, task_type in task_info:
            info = router.get_routing_info(task_type)
            server_name = info.get("selected_server") or "Local (fallback)"
            server_count = len(info.get("available_servers", []))
            
            if server_count > 0:
                st.success(f"**{task_name}:** {server_name} ({server_count} available)")
            else:
                st.warning(f"**{task_name}:** {server_name}")
    
    elif st.session_state.settings_subtab == "🖥️ System Status":
        st.subheader("🖥️ DGX Spark System Status")
        st.markdown("Monitor your system's hardware acceleration and processing capabilities.")
        st.markdown("*Note: This app is optimized for NVIDIA DGX Spark GB10 (ARM Grace CPU + Blackwell GPU)*")
        st.markdown("---")
        
        try:
            from utils.dgx_optimizer import (
                GPU_AVAILABLE, CUPY_AVAILABLE, CUDF_AVAILABLE, CUML_AVAILABLE,
                IS_ARM64, IS_X86_64, ARCH, IS_DGX_SPARK,
                IS_BLACKWELL, IS_HOPPER, IS_AMPERE,
                GPU_NAME, GPU_MEMORY_GB, CUDA_VERSION, COMPUTE_CAPABILITY,
                UNIFIED_MEMORY_AVAILABLE, UNIFIED_MEMORY_GB, get_gpu_info,
                get_optimal_workers, get_nasdaq_processor, DGX_SPARK_SPECS,
                get_uma_allocatable_memory
            )
            
            # DGX Spark banner
            if IS_DGX_SPARK:
                st.success("🚀 Running on DGX Spark compatible hardware (ARM Grace CPU)")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("### 🔧 CPU Processing")
                workers = get_optimal_workers()
                st.metric("Thread Workers", f"{workers}")
                st.caption("Parallel file processing threads")
                
                import os
                cpu_count = os.cpu_count() or 1
                st.metric("CPU Cores", f"{cpu_count}")
                
                # Show architecture info
                if IS_ARM64:
                    st.success("Architecture: ARM64")
                    st.caption("ARM Grace CPU (DGX Spark)")
                else:
                    st.info(f"Architecture: {ARCH.upper()}")
                    st.caption("Standard x86_64 processing")
                
                # Unified memory info (only show if actually detected)
                if UNIFIED_MEMORY_AVAILABLE and UNIFIED_MEMORY_GB > 0:
                    st.metric("Unified Memory", f"{UNIFIED_MEMORY_GB} GB")
                    st.caption("Shared CPU/GPU memory pool")
            
            with col2:
                st.markdown("### 🎮 GPU Acceleration")
                if GPU_AVAILABLE:
                    # Show GPU generation
                    if IS_BLACKWELL:
                        st.success("Blackwell GPU")
                        cc_str = f"CC {COMPUTE_CAPABILITY[0]}.{COMPUTE_CAPABILITY[1]}" if COMPUTE_CAPABILITY else "CC 12.x"
                        st.caption(cc_str)
                    elif IS_HOPPER:
                        st.success("Hopper GPU")
                        st.caption("Compute Capability 9.x")
                    elif IS_AMPERE:
                        st.success("Ampere GPU")
                        st.caption("Compute Capability 8.x")
                    else:
                        st.success("GPU Available")
                    
                    if GPU_NAME:
                        st.info(f"GPU: {GPU_NAME}")
                    if GPU_MEMORY_GB > 0:
                        st.metric("GPU Memory", f"{GPU_MEMORY_GB:.1f} GB")
                    if CUDA_VERSION:
                        st.caption(f"CUDA {CUDA_VERSION}")
                else:
                    st.warning("GPU Not Available")
                    st.caption("Using CPU-optimized processing")
                
                # Show library status
                st.markdown("**RAPIDS Libraries:**")
                if CUPY_AVAILABLE:
                    st.caption("✅ CuPy: Installed")
                else:
                    st.caption("⬜ CuPy: Not installed")
                    
                if CUDF_AVAILABLE:
                    st.caption("✅ cuDF: Installed")
                else:
                    st.caption("⬜ cuDF: Not installed")
                
                if CUML_AVAILABLE:
                    st.caption("✅ cuML: Installed")
                else:
                    st.caption("⬜ cuML: Not installed")
            
            with col3:
                st.markdown("### 📊 Processing Stats")
                processor = get_nasdaq_processor()
                stats = processor.get_stats()
                
                if stats.get('last_process_time_seconds'):
                    st.metric(
                        "Last Process Time", 
                        f"{stats['last_process_time_seconds']:.2f}s"
                    )
                    st.metric(
                        "Files Processed",
                        f"{stats['last_file_count']:,}"
                    )
                    if stats.get('files_per_second'):
                        st.metric(
                            "Processing Speed",
                            f"{stats['files_per_second']:.0f} files/sec"
                        )
                else:
                    st.caption("No processing stats yet")
                    st.caption("Stats appear after NASDAQ data loads")
            
            st.markdown("---")
            
            # GPU generation-specific features table
            gpu_gen = "Blackwell" if IS_BLACKWELL else ("Hopper" if IS_HOPPER else ("Ampere" if IS_AMPERE else "N/A"))
            tf32_status = "Active" if (IS_BLACKWELL or IS_HOPPER or IS_AMPERE) else "N/A"
            bf16_status = "Active" if IS_BLACKWELL else ("Available" if IS_HOPPER else "N/A")
            unified_mem_status = f"Active ({UNIFIED_MEMORY_GB}GB)" if UNIFIED_MEMORY_AVAILABLE else "N/A"
            
            st.markdown("### 🚀 DGX Spark Optimization Features")
            st.markdown(f"""
            This application is optimized for **NVIDIA DGX Spark GB10** with:
            
            | Feature | Description | Status |
            |---------|-------------|--------|
            | **GPU Generation** | {gpu_gen} architecture | {"Active" if GPU_AVAILABLE else "CPU Mode"} |
            | **TensorFloat-32** | Accelerated FP32 matmul | {tf32_status} |
            | **BFloat16** | Enhanced precision format | {bf16_status} |
            | **Unified Memory** | Shared CPU/GPU memory | {unified_mem_status} |
            | **Parallel File I/O** | ThreadPoolExecutor concurrent reads | Active |
            | **CuPy Acceleration** | CUDA-accelerated arrays | {"Active" if GPU_AVAILABLE else "CPU Fallback"} |
            | **cuDF DataFrames** | GPU-accelerated pandas | {"Available" if CUDF_AVAILABLE else "Not Installed"} |
            
            **Documentation:** [NVIDIA DGX Spark Porting Guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/optimization.html)
            """)
            
            with st.expander("📖 About DGX Spark GB10 Hardware"):
                st.markdown(f"""
                **DGX Spark GB10 Hardware Specifications:**
                
                | Component | Specification |
                |-----------|--------------|
                | **CPU** | 20-core ARM Grace (10 P-cores + 10 E-cores) |
                | **P-Cores** | Cortex-X925 @ {DGX_SPARK_SPECS['p_core_freq_ghz']} GHz (2MB L2, 16MB L3) |
                | **E-Cores** | Cortex-A725 @ {DGX_SPARK_SPECS['e_core_freq_ghz']} GHz (512KB L2, 8MB L3) |
                | **GPU** | Blackwell iGPU (CC {DGX_SPARK_SPECS['compute_capability'][0]}.{DGX_SPARK_SPECS['compute_capability'][1]}) |
                | **Memory** | {DGX_SPARK_SPECS['memory_gb']}GB {DGX_SPARK_SPECS['memory_type']} Unified |
                | **Bandwidth** | {DGX_SPARK_SPECS['memory_bandwidth_gbs']} GB/s ({DGX_SPARK_SPECS['memory_interface_bits']}-bit) |
                | **CUDA** | {DGX_SPARK_SPECS['cuda_min_version']}+ with cuDNN {DGX_SPARK_SPECS['cudnn_min_version']}+ |
                | **OS** | {DGX_SPARK_SPECS['os']} ({DGX_SPARK_SPECS['kernel']}) |
                
                **Unified Memory Architecture (UMA):**
                - CPU and GPU share the same 128GB LPDDR5x memory pool
                - Zero-copy data sharing eliminates CPU→GPU transfer overhead
                - Dynamic allocation (no fixed VRAM carve-out)
                
                **RAPIDS Stack (v25.10+):**
                - cuDF - GPU-accelerated DataFrames
                - cuML - GPU machine learning
                - cuGraph - GPU graph analytics
                - XGBoost - GPU gradient boosting
                
                **Documentation:** [NVIDIA DGX Spark Porting Guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/)
                """)
            
        except Exception as e:
            st.error(f"Could not load system status: {e}")
            st.info("DGX optimizer module may not be available")
    
elif st.session_state.active_tab == "📦 Batch Lab":
    st.header("📦 Batch Lab - Portfolio Analysis Queue")
    st.markdown("*Create batches of stocks to analyze overnight. Come back later to see your results.*")
    st.markdown("---")
    
    from utils.batch_jobs_db import BatchJobRepository, init_database
    init_database()
    
    batch_options = ["📝 Create Batch", "📊 Queue Monitor", "📋 View Reports"]
    if 'batch_subtab' not in st.session_state:
        st.session_state.batch_subtab = batch_options[0]
    batch_index = batch_options.index(st.session_state.batch_subtab) if st.session_state.batch_subtab in batch_options else 0
    selected_batch = st.radio(
        "Batch Options",
        batch_options,
        index=batch_index,
        horizontal=True,
        label_visibility='collapsed'
    )
    if selected_batch != st.session_state.batch_subtab:
        st.session_state.batch_subtab = selected_batch
        st.rerun()
    st.markdown("---")
    
    if st.session_state.batch_subtab == "📝 Create Batch":
        st.subheader("Create a New Analysis Batch")
        
        with st.form("batch_creation_form"):
            batch_name = st.text_input(
                "Batch Name",
                placeholder="e.g., Tech Stocks Analysis, Q4 Portfolio Review",
                help="Give your batch a descriptive name"
            )
            
            st.markdown("#### Add Stocks to Analyze")
            
            symbols_input = st.text_area(
                "Enter Stock Symbols (one per line or comma-separated)",
                placeholder="AAPL\nMSFT\nGOOGL\nAMZN\nNVDA",
                height=120,
                help="Enter ticker symbols. You can paste a list from Excel or enter them manually."
            )
            
            st.markdown("#### Analysis Options")
            col_opt1, col_opt2 = st.columns(2)
            
            with col_opt1:
                analysis_types = st.multiselect(
                    "Select Analysis Types",
                    options=[
                        ("lstm_prediction", "🧠 LSTM Price Prediction"),
                        ("technical_analysis", "📊 Technical Analysis"),
                        ("pattern_detection", "👁 Pattern Detection"),
                        ("agent_analysis", "🤖 AI Agent Analysis")
                    ],
                    default=[("lstm_prediction", "🧠 LSTM Price Prediction"), ("technical_analysis", "📊 Technical Analysis")],
                    format_func=lambda x: x[1],
                    help="Choose which analysis to run for each stock"
                )
            
            with col_opt2:
                data_source = st.selectbox(
                    "Data Source",
                    options=["kaggle", "alphavantage", "csv"],
                    format_func=lambda x: {"kaggle": "Kaggle Datasets", "alphavantage": "Alpha Vantage API", "csv": "CSV File Upload"}.get(x, x),
                    help="Where to fetch stock data from"
                )
                
                if data_source == "kaggle":
                    kaggle_dataset = st.selectbox(
                        "Kaggle Dataset",
                        options=["sp500", "nasdaq", "maanng"],
                        format_func=lambda x: {"sp500": "S&P 500", "nasdaq": "NASDAQ", "maanng": "MAANNG"}.get(x, x)
                    )
                else:
                    kaggle_dataset = None
            
            if data_source == "csv":
                st.markdown("#### 📤 Upload CSV File")
                batch_csv_file = st.file_uploader(
                    "Upload a CSV file with stock data",
                    type=["csv"],
                    help="CSV should have columns: symbol/ticker, date, open, high, low, close, volume"
                )
                if batch_csv_file:
                    st.success(f"File uploaded: {batch_csv_file.name}")
                    st.session_state['batch_csv_file'] = batch_csv_file
                else:
                    st.info("Upload a CSV file containing stock data. The file will be cleaned and processed for batch analysis.")
            
            st.markdown("#### ML Model Settings")
            col_ml1, col_ml2 = st.columns(2)
            
            with col_ml1:
                ml_model_type = st.selectbox(
                    "Machine Learning Model",
                    options=[
                        ("lstm", "🧠 LSTM - Long Short-Term Memory"),
                        ("gru", "🔄 GRU - Gated Recurrent Unit"),
                        ("bidirectional_lstm", "↔️ Bidirectional LSTM"),
                        ("xgboost", "🚀 XGBoost - Gradient Boosting"),
                        ("random_forest", "🌲 Random Forest"),
                        ("ensemble", "🎯 Ensemble (LSTM + XGBoost)")
                    ],
                    format_func=lambda x: x[1],
                    help="Select the ML model type for predictions. Neural networks (LSTM, GRU) are better for sequential patterns; XGBoost/Random Forest for feature-based predictions."
                )
            
            with col_ml2:
                if ml_model_type[0] in ['xgboost', 'random_forest', 'ensemble']:
                    n_estimators = st.slider("Number of Trees", 50, 500, 100, help="More trees = better accuracy but slower")
                else:
                    n_estimators = 100
            
            st.markdown("#### Prediction Settings")
            col_set1, col_set2, col_set3 = st.columns(3)
            
            with col_set1:
                lookback_days = st.slider("Lookback Days", 30, 120, 60, help="Historical days for training")
            with col_set2:
                forecast_days = st.slider("Forecast Days", 1, 30, 5, help="Days ahead to predict")
            with col_set3:
                epochs = st.slider("Training Epochs", 10, 100, 50, help="More epochs = better model but slower (neural networks only)")
            
            submitted = st.form_submit_button("📦 Create Batch Job", type="primary", width='stretch')
            
            if submitted:
                if not batch_name:
                    st.error("Please enter a batch name")
                elif not symbols_input.strip() and data_source != "csv":
                    st.error("Please enter at least one stock symbol")
                elif data_source == "csv" and 'batch_csv_file' not in st.session_state:
                    st.error("Please upload a CSV file for batch processing")
                elif not analysis_types:
                    st.error("Please select at least one analysis type")
                else:
                    symbols = []
                    csv_file_path = None
                    
                    if data_source == "csv" and 'batch_csv_file' in st.session_state:
                        import os
                        csv_dir = "batch_uploads"
                        if not os.path.exists(csv_dir):
                            os.makedirs(csv_dir)
                        
                        csv_file = st.session_state['batch_csv_file']
                        csv_file_path = os.path.join(csv_dir, f"batch_{int(time.time())}_{csv_file.name}")
                        with open(csv_file_path, 'wb') as f:
                            f.write(csv_file.getbuffer())
                        
                        try:
                            csv_df = pd.read_csv(csv_file_path)
                            symbol_col = None
                            for col in ['symbol', 'Symbol', 'ticker', 'Ticker', 'SYMBOL', 'TICKER']:
                                if col in csv_df.columns:
                                    symbol_col = col
                                    break
                            
                            if symbol_col:
                                symbols = csv_df[symbol_col].dropna().unique().tolist()
                                symbols = [str(s).strip().upper() for s in symbols if s]
                            else:
                                symbols = symbols_input.replace(',', '\n').split('\n') if symbols_input.strip() else ['CSV_DATA']
                                symbols = [s.strip().upper() for s in symbols if s.strip()]
                        except Exception as e:
                            st.warning(f"Could not parse symbols from CSV: {e}. Using manual input.")
                            symbols = ['CSV_DATA']
                    else:
                        for line in symbols_input.replace(',', '\n').split('\n'):
                            sym = line.strip().upper()
                            if sym and len(sym) <= 10:
                                symbols.append(sym)
                    
                    symbols = list(dict.fromkeys(symbols))
                    
                    if not symbols:
                        st.error("No valid symbols found")
                    else:
                        config = {
                            'data_source': data_source,
                            'kaggle_dataset': kaggle_dataset,
                            'csv_file_path': csv_file_path,
                            'lookback_days': lookback_days,
                            'forecast_days': forecast_days,
                            'epochs': epochs,
                            'model_type': ml_model_type[0],
                            'n_estimators': n_estimators
                        }
                        
                        try:
                            job_priority = 50
                            
                            batch_id = BatchJobRepository.create_batch(
                                name=batch_name,
                                owner=None,
                                config=config
                            )
                            
                            for symbol in symbols:
                                for task_type, _ in analysis_types:
                                    BatchJobRepository.add_job_item(
                                        batch_id=batch_id,
                                        symbol=symbol,
                                        task_type=task_type,
                                        config=config,
                                        priority=job_priority
                                    )
                            
                            BatchJobRepository.queue_batch(batch_id)
                            
                            total_jobs = len(symbols) * len(analysis_types)
                            st.success(f"✅ Created batch '{batch_name}' with {total_jobs} jobs for {len(symbols)} stocks!")
                            st.info("The batch worker will process these jobs in the background. Check the Queue Monitor to track progress.")
                            
                            st.session_state.batch_subtab = "📊 Queue Monitor"
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"Failed to create batch: {e}")
        
        st.markdown("---")
        st.markdown("""
        **How Batch Analysis Works:**
        1. Add your list of stocks and select analysis types
        2. The system queues your jobs for background processing
        3. A worker process runs each analysis (may take minutes to hours depending on size)
        4. Come back anytime to check progress or view completed reports
        
        **Tips:**
        - For fastest results, limit batches to 10-20 stocks
        - LSTM predictions take longer than technical analysis
        - AI Agent analysis requires the Ollama server to be running
        """)
    
    elif st.session_state.batch_subtab == "📊 Queue Monitor":
        st.subheader("Batch Job Queue Monitor")
        
        col_refresh, col_stats = st.columns([1, 3])
        with col_refresh:
            if st.button("🔄 Refresh", width='stretch'):
                st.rerun()
        
        with col_stats:
            stats = BatchJobRepository.get_queue_stats()
            stat_cols = st.columns(5)
            with stat_cols[0]:
                st.metric("Queued", stats.get('queued', 0))
            with stat_cols[1]:
                st.metric("Running", stats.get('running', 0))
            with stat_cols[2]:
                st.metric("Completed", stats.get('completed', 0))
            with stat_cols[3]:
                st.metric("Failed", stats.get('failed', 0))
            with stat_cols[4]:
                st.metric("Active Batches", stats.get('active_batches', 0))
        
        st.markdown("---")
        
        batches = BatchJobRepository.get_all_batches(limit=20)
        
        if not batches:
            st.info("No batch jobs found. Create one in the 'Create Batch' tab!")
        else:
            for batch in batches:
                status = batch['status']
                status_emoji = {
                    'draft': '📝',
                    'queued': '⏳',
                    'running': '🔄',
                    'completed': '✅',
                    'completed_with_errors': '⚠️',
                    'cancelled': '❌',
                    'failed': '💥'
                }.get(status, '❓')
                
                total = batch['total_items'] or 0
                completed = batch['completed_items'] or 0
                failed = batch['failed_items'] or 0
                progress = (completed + failed) / total if total > 0 else 0
                
                with st.expander(f"{status_emoji} **{batch['name']}** - {status.upper()} ({completed}/{total} done)", expanded=(status == 'running')):
                    col_info, col_actions = st.columns([3, 1])
                    
                    with col_info:
                        st.markdown(f"**Batch ID:** `{batch['id']}`")
                        st.markdown(f"**Created:** {batch['created_at']}")
                        if batch['started_at']:
                            st.markdown(f"**Started:** {batch['started_at']}")
                        if batch['completed_at']:
                            st.markdown(f"**Completed:** {batch['completed_at']}")
                        
                        if total > 0:
                            st.progress(progress, text=f"{int(progress*100)}% complete")
                        
                        if failed > 0:
                            st.warning(f"{failed} job(s) failed")
                    
                    with col_actions:
                        if status in ['completed', 'completed_with_errors']:
                            if st.button("📋 View Reports", key=f"view_{batch['id']}", width='stretch'):
                                st.session_state.batch_view_id = batch['id']
                                st.session_state.batch_subtab = "📋 View Reports"
                                st.rerun()
                        
                        if status in ['draft', 'queued']:
                            if st.button("❌ Cancel", key=f"cancel_{batch['id']}", width='stretch'):
                                BatchJobRepository.cancel_batch(batch['id'])
                                st.rerun()
                        
                        if status in ['completed', 'completed_with_errors', 'cancelled', 'failed']:
                            if st.button("🗑️ Delete", key=f"delete_{batch['id']}", width='stretch'):
                                BatchJobRepository.delete_batch(batch['id'])
                                st.rerun()
                    
                    items = BatchJobRepository.get_batch_items(batch['id'])
                    if items:
                        st.markdown("**Job Details:**")
                        item_data = []
                        for item in items:
                            item_status = item['status']
                            item_emoji = {'pending': '⏸️', 'queued': '⏳', 'running': '🔄', 'completed': '✅', 'failed': '❌', 'cancelled': '⏹️'}.get(item_status, '❓')
                            task_display = {'lstm_prediction': '🧠 LSTM', 'technical_analysis': '📊 Tech', 'pattern_detection': '👁 Pattern', 'agent_analysis': '🤖 AI'}.get(item['task_type'], item['task_type'])
                            item_data.append({
                                'Symbol': item['symbol'],
                                'Task': task_display,
                                'Status': f"{item_emoji} {item_status}",
                                'Error': item.get('error_message', '')[:50] if item.get('error_message') else ''
                            })
                        st.dataframe(item_data, width='stretch', hide_index=True)
    
    elif st.session_state.batch_subtab == "📋 View Reports":
        st.subheader("Analysis Reports")
        
        batches = BatchJobRepository.get_all_batches(status='completed', limit=20)
        batches_with_errors = BatchJobRepository.get_all_batches(status='completed_with_errors', limit=10)
        all_completed = batches + batches_with_errors
        
        if not all_completed:
            st.info("No completed batches yet. Check the Queue Monitor for progress.")
        else:
            batch_options_list = [(b['id'], f"{b['name']} ({b['completed_at'][:10] if b['completed_at'] else 'N/A'})") for b in all_completed]
            
            default_idx = 0
            if 'batch_view_id' in st.session_state:
                for i, (bid, _) in enumerate(batch_options_list):
                    if bid == st.session_state.batch_view_id:
                        default_idx = i
                        break
            
            selected_batch_id = st.selectbox(
                "Select Batch",
                options=[b[0] for b in batch_options_list],
                format_func=lambda x: next((b[1] for b in batch_options_list if b[0] == x), x),
                index=default_idx
            )
            
            if selected_batch_id:
                results = BatchJobRepository.get_batch_results(selected_batch_id)
                batch_info = BatchJobRepository.get_batch(selected_batch_id)
                
                if batch_info:
                    st.markdown(f"**Batch:** {batch_info['name']}")
                    st.markdown(f"**Total Results:** {len(results)}")
                
                if not results:
                    st.warning("No results found for this batch.")
                else:
                    symbols_in_results = list(set(r['symbol'] for r in results))
                    
                    for symbol in sorted(symbols_in_results):
                        symbol_results = [r for r in results if r['symbol'] == symbol]
                        
                        with st.expander(f"📊 **{symbol}** - {len(symbol_results)} analysis results", expanded=False):
                            for result in symbol_results:
                                task_type = result['task_type']
                                task_emoji = {'lstm_prediction': '🧠', 'technical_analysis': '📊', 'pattern_detection': '👁', 'agent_analysis': '🤖'}.get(task_type, '📋')
                                task_name = {'lstm_prediction': 'LSTM Prediction', 'technical_analysis': 'Technical Analysis', 'pattern_detection': 'Pattern Detection', 'agent_analysis': 'AI Agent Analysis'}.get(task_type, task_type)
                                
                                st.markdown(f"#### {task_emoji} {task_name}")
                                st.caption(f"Generated: {result['created_at']}")
                                
                                if result.get('summary'):
                                    st.info(result['summary'])
                                
                                try:
                                    report = json.loads(result.get('report_json', '{}'))
                                    
                                    if task_type == 'lstm_prediction':
                                        col1, col2, col3 = st.columns(3)
                                        with col1:
                                            current = report.get('current_price')
                                            st.metric("Current Price", f"${current:.2f}" if current else "N/A")
                                        with col2:
                                            preds = report.get('predictions', [])
                                            if preds:
                                                st.metric("Predicted (Last Day)", f"${preds[-1]:.2f}")
                                        with col3:
                                            change = report.get('price_change_pct')
                                            direction = report.get('direction', 'neutral')
                                            st.metric("Predicted Change", f"{change:+.2f}%" if change else "N/A", delta=direction.upper())
                                        
                                        if preds:
                                            import plotly.graph_objects as go
                                            fig = go.Figure()
                                            fig.add_trace(go.Scatter(y=preds, mode='lines+markers', name='Prediction'))
                                            fig.update_layout(title=f"{symbol} - {report.get('forecast_days', len(preds))} Day Forecast", xaxis_title="Days Ahead", yaxis_title="Price ($)", height=300)
                                            st.plotly_chart(fig, width='stretch')
                                    
                                    elif task_type == 'technical_analysis':
                                        indicators = report.get('indicators', {})
                                        col1, col2, col3, col4 = st.columns(4)
                                        with col1:
                                            rsi = indicators.get('rsi')
                                            rsi_label = "RSI"
                                            if rsi:
                                                if rsi > 70: rsi_label = "RSI (Overbought)"
                                                elif rsi < 30: rsi_label = "RSI (Oversold)"
                                            st.metric(rsi_label, f"{rsi:.1f}" if rsi else "N/A")
                                        with col2:
                                            macd = indicators.get('macd')
                                            st.metric("MACD", f"{macd:.4f}" if macd else "N/A")
                                        with col3:
                                            sma20 = indicators.get('sma_20')
                                            st.metric("SMA 20", f"${sma20:.2f}" if sma20 else "N/A")
                                        with col4:
                                            sma50 = indicators.get('sma_50')
                                            st.metric("SMA 50", f"${sma50:.2f}" if sma50 else "N/A")
                                    
                                    elif task_type == 'pattern_detection':
                                        patterns = report.get('patterns', [])
                                        count = report.get('patterns_found', 0)
                                        st.markdown(f"**Patterns Found:** {count}")
                                        if patterns:
                                            for p in patterns[:5]:
                                                st.markdown(f"- {p}")
                                        if report.get('note'):
                                            st.caption(report['note'])
                                    
                                    elif task_type == 'agent_analysis':
                                        if report.get('error'):
                                            st.error(report['error'])
                                        else:
                                            agent_result = report.get('result', {})
                                            if isinstance(agent_result, dict):
                                                st.json(agent_result)
                                            else:
                                                st.markdown(str(agent_result))
                                    
                                    with st.expander("📄 Raw JSON"):
                                        st.json(report)
                                        
                                except Exception as e:
                                    st.error(f"Error parsing report: {e}")
                                
                                st.markdown("---")

elif st.session_state.active_tab == "📄 Full Report":
    st.header("📄 Full Report - Stock Analysis Summary")
    show_data_indicator()
    st.markdown("---")
    
    st.markdown("""
    Generate a comprehensive, investor-friendly report summarizing all your stock analysis.
    This report combines data from all sources into a clear, jargon-free document.
    """)
    
    if 'cleaned_df' not in st.session_state or st.session_state.cleaned_df is None:
        st.info("📊 Please load stock data in the **Get Data** tab first to generate a report.")
    else:
        df = st.session_state.cleaned_df
        alpha_data = st.session_state.get('alpha_data', {})
        symbol = alpha_data.get('symbol', 'STOCK')
        
        st.subheader(f"📊 Report for {symbol}")
        
        st.markdown("### Select Report Sections")
        
        col1, col2 = st.columns(2)
        
        with col1:
            include_overview = st.checkbox("Stock Overview & Price Data", value=True, key="report_overview")
            include_performance = st.checkbox("Performance Metrics", value=True, key="report_performance")
            include_models = st.checkbox("AI Models Used", value=True, key="report_models")
        
        with col2:
            include_predictions = st.checkbox("Price Predictions", value=True, key="report_predictions")
            include_patterns = st.checkbox("Chart Pattern Analysis", value=True, key="report_patterns")
            include_ai = st.checkbox("AI Agent Insights", value=True, key="report_ai")
        
        st.markdown("---")
        
        if st.button("📄 Generate Report", type="primary", key="generate_report_btn"):
            from utils.report_builder import ReportBuilder
            
            with st.spinner("Building your report..."):
                builder = ReportBuilder()
                
                model_data = []
                if include_models:
                    try:
                        from utils.model_registry import ModelRegistry
                        model_data = ModelRegistry.get_models_for_symbol(symbol, limit=5)
                    except Exception:
                        pass
                
                pattern_data = None
                if include_patterns:
                    try:
                        if 'pattern_signals' in st.session_state:
                            pattern_data = st.session_state['pattern_signals']
                    except Exception:
                        pass
                
                agent_data = None
                if include_ai:
                    try:
                        if 'agent_analyses' in st.session_state:
                            agent_data = st.session_state['agent_analyses']
                    except Exception:
                        pass
                
                predictions_data = None
                if include_predictions:
                    try:
                        if 'monte_carlo_predictions' in st.session_state:
                            mc = st.session_state.monte_carlo_predictions
                            predictions_data = [{
                                'direction': 'bullish' if mc.get('final_prediction', 0) > mc.get('starting_price', 0) else 'bearish',
                                'price_change_pct': ((mc.get('final_prediction', 0) - mc.get('starting_price', 0)) / mc.get('starting_price', 1)) * 100 if mc.get('starting_price') else 0,
                                'confidence': mc.get('confidence', 0)
                            }]
                    except Exception:
                        pass
                
                report = builder.build_report(
                    symbol=symbol,
                    df=df,
                    alpha_data=alpha_data,
                    model_data=model_data if include_models else None,
                    predictions=predictions_data if include_predictions else None,
                    pattern_data=pattern_data if include_patterns else None,
                    agent_data=agent_data if include_ai else None
                )
                
                st.session_state['generated_report'] = report
                st.session_state['report_builder'] = builder
                st.success("✅ Report generated successfully!")
        
        if 'generated_report' in st.session_state and 'report_builder' in st.session_state:
            builder = st.session_state['report_builder']
            report = st.session_state['generated_report']
            
            st.markdown("---")
            st.subheader("📋 Report Preview")
            
            summary = builder.generate_plain_language_summary()
            st.markdown(summary)
            
            st.markdown("---")
            st.subheader("📥 Download Report")
            
            col_dl1, col_dl2, col_dl3 = st.columns(3)
            
            with col_dl1:
                st.download_button(
                    label="📝 Download as Markdown",
                    data=summary,
                    file_name=f"{report['meta']['symbol']}_report_{datetime.now().strftime('%Y%m%d')}.md",
                    mime="text/markdown",
                    key="download_md_report"
                )
            
            with col_dl2:
                html_content = builder.to_html()
                st.download_button(
                    label="🌐 Download as HTML",
                    data=html_content,
                    file_name=f"{report['meta']['symbol']}_report_{datetime.now().strftime('%Y%m%d')}.html",
                    mime="text/html",
                    key="download_html_report"
                )
            
            with col_dl3:
                pdf_bytes = builder.to_pdf_bytes()
                if pdf_bytes:
                    st.download_button(
                        label="📄 Download as PDF",
                        data=pdf_bytes,
                        file_name=f"{report['meta']['symbol']}_report_{datetime.now().strftime('%Y%m%d')}.pdf",
                        mime="application/pdf",
                        key="download_pdf_report"
                    )
                else:
                    st.info("PDF export requires weasyprint library")
            
            with st.expander("📊 Raw Report Data (JSON)"):
                st.json(report)

elif st.session_state.active_tab == "💡 Support":
    st.header("💡 Support & Community")
    
    st.info(f"📧 **Need Help?** Contact us at: **{SUPPORT_EMAIL}**")
    
    st.markdown("---")
    
    support_options = ["💝 Support Project", "👥 Community"]
    if 'support_subtab' not in st.session_state:
        st.session_state.support_subtab = support_options[0]
    support_index = support_options.index(st.session_state.support_subtab) if st.session_state.support_subtab in support_options else 0
    selected_support = st.radio(
        "Support Options",
        support_options,
        index=support_index,
        horizontal=True,
        label_visibility='collapsed'
    )
    if selected_support != st.session_state.support_subtab:
        st.session_state.support_subtab = selected_support
        st.rerun()
    st.markdown("---")
    
    if st.session_state.support_subtab == "💝 Support Project":
        col_bio, col_spacer = st.columns([2, 1])
        
        with col_bio:
            st.markdown("""
            ### 👨‍💻 About the Developer
            
            **Daniel Cuevas** - Solo Developer & Creator
            
            #### 🎓 Education & Credentials
            - **Bachelor of Science** in Plant and Soil Science
            - **Associate of Computer Science** in Information Technology *(Graduating December 2025)*
            - Currently pursuing **NVIDIA AI Operations** and **Data Center Certificates**
            
            #### 🌱 My Journey
            
            After earning my degree in agriculture, I spent years working in physical agricultural science. 
            However, becoming physically disabled forced me to pivot my career path. What started as a 
            necessity has become a profound passion.
            
            I discovered a new world in:
            - 💻 Programming (Hardware & Software)
            - 🤖 Machine Learning & AI
            - 🧠 Large Language Model (LLM) Interface and Interaction Systems
            
            This stock market prediction dashboard represents countless hours of learning, coding, and 
            innovation. As a solo developer, every feature you see—from the LSTM neural networks to the 
            AI-powered CSV cleaning—is a labor of love and dedication to my new craft.
            
            #### 🎯 Why Support This Project?
            
            Your donations help me:
            - Continue developing free, open-source AI tools
            - Invest in better computing resources for ML research
            - Dedicate more time to creating educational content
            - Support my transition into the tech industry
            
            Thank you for considering supporting this journey! 🙏
            """)
        
        st.markdown("---")
        
        st.markdown("### 💰 Donation Options")
        st.markdown("Choose your preferred method to support the development of this project:")
        
        donate_tab1, donate_tab2, donate_tab3, donate_tab4, donate_tab5 = st.tabs([
            "💵 USD (Stripe)", 
            "₿ Bitcoin", 
            "🔷 Cardano", 
            "Ł Litecoin",
            "ℹ️ Setup Guide"
        ])
        
        with donate_tab1:
            st.markdown("#### 💳 Donate via Stripe (USD)")
            st.markdown("Accept credit cards, debit cards, and other payment methods")
            
            stripe_payment_link = "https://donate.stripe.com/6oU9AT1eu1WxgU70E9fw400"
            
            if "PLACEHOLDER" in stripe_payment_link:
                st.info("""
                **🔧 Stripe Setup Required**
                
                To enable USD donations, you need to:
                1. Create a free Stripe account at [stripe.com](https://stripe.com)
                2. Create a Payment Link in your Stripe Dashboard
                3. Copy your payment link and replace the placeholder in the code
                
                See the 'ℹ️ Setup Guide' tab for detailed instructions!
                """)
            else:
                st.markdown(f"""
                <a href="{stripe_payment_link}" target="_blank">
                    <button style="background-color: #635BFF; color: white; padding: 15px 32px; 
                                   text-align: center; font-size: 16px; border: none; 
                                   border-radius: 8px; cursor: pointer; width: 100%;">
                        💳 Donate via Stripe
                    </button>
                </a>
                """, unsafe_allow_html=True)
                
                st.caption("Secure payment processing by Stripe • All major cards accepted")
        
        with donate_tab2:
            st.markdown("#### ₿ Bitcoin Donation")
            
            btc_address = "PLACEHOLDER_BTC_ADDRESS"
            
            if "PLACEHOLDER" in btc_address:
                st.warning("⚠️ Bitcoin wallet address not configured yet")
                st.info("Add your Bitcoin wallet address to enable BTC donations")
            else:
                try:
                    import qrcode
                    from io import BytesIO
                    
                    qr = qrcode.QRCode(version=1, box_size=10, border=4)
                    qr.add_data(btc_address)
                    qr.make(fit=True)
                    qr_img = qr.make_image(fill_color="#F7931A", back_color="white")
                    
                    buf = BytesIO()
                    qr_img.save(buf, format='PNG')
                    buf.seek(0)
                    
                    col1, col2 = st.columns([1, 1])
                    with col1:
                        st.image(buf, width=250, caption="Scan with your Bitcoin wallet")
                    with col2:
                        st.markdown("**Bitcoin Address:**")
                        st.code(btc_address, language=None)
                        st.caption("Copy and paste this address into your Bitcoin wallet")
                except ImportError:
                    st.code(btc_address, language=None)
                    st.caption("Copy this address to your Bitcoin wallet")
        
        with donate_tab3:
            st.markdown("#### 🔷 Cardano (ADA) Donation")
            
            ada_address = "PLACEHOLDER_ADA_ADDRESS"
            
            if "PLACEHOLDER" in ada_address:
                st.warning("⚠️ Cardano wallet address not configured yet")
                st.info("Add your Cardano wallet address to enable ADA donations")
            else:
                try:
                    import qrcode
                    from io import BytesIO
                    
                    qr = qrcode.QRCode(version=1, box_size=10, border=4)
                    qr.add_data(ada_address)
                    qr.make(fit=True)
                    qr_img = qr.make_image(fill_color="#0033AD", back_color="white")
                    
                    buf = BytesIO()
                    qr_img.save(buf, format='PNG')
                    buf.seek(0)
                    
                    col1, col2 = st.columns([1, 1])
                    with col1:
                        st.image(buf, width=250, caption="Scan with your Cardano wallet")
                    with col2:
                        st.markdown("**Cardano Address:**")
                        st.code(ada_address, language=None)
                        st.caption("Copy and paste this address into your Cardano wallet")
                except ImportError:
                    st.code(ada_address, language=None)
                    st.caption("Copy this address to your Cardano wallet")
        
        with donate_tab4:
            st.markdown("#### Ł Litecoin Donation")
            
            ltc_address = "PLACEHOLDER_LTC_ADDRESS"
            
            if "PLACEHOLDER" in ltc_address:
                st.warning("⚠️ Litecoin wallet address not configured yet")
                st.info("Add your Litecoin wallet address to enable LTC donations")
            else:
                try:
                    import qrcode
                    from io import BytesIO
                    
                    qr = qrcode.QRCode(version=1, box_size=10, border=4)
                    qr.add_data(ltc_address)
                    qr.make(fit=True)
                    qr_img = qr.make_image(fill_color="#345D9D", back_color="white")
                    
                    buf = BytesIO()
                    qr_img.save(buf, format='PNG')
                    buf.seek(0)
                    
                    col1, col2 = st.columns([1, 1])
                    with col1:
                        st.image(buf, width=250, caption="Scan with your Litecoin wallet")
                    with col2:
                        st.markdown("**Litecoin Address:**")
                        st.code(ltc_address, language=None)
                        st.caption("Copy and paste this address into your Litecoin wallet")
                except ImportError:
                    st.code(ltc_address, language=None)
                    st.caption("Copy this address to your Litecoin wallet")
        
        with donate_tab5:
            st.markdown("### 📋 Complete Setup Guide")
            
            st.markdown("#### 🔧 How to Configure Donation Methods")
            
            with st.expander("💳 Setting Up Stripe (USD Donations)", expanded=True):
                st.markdown("""
                **Step 1: Create a Stripe Account**
                1. Go to [stripe.com](https://stripe.com) and click "Start now"
                2. Fill in your business information (you can use your name as a sole proprietor)
                3. Verify your email address
                
                **Step 2: Create a Payment Link**
                1. Log into your Stripe Dashboard
                2. Click on "Payment Links" in the left sidebar (under "Payments")
                3. Click "New" or "+ New payment link"
                4. Configure your payment link:
                   - **Product**: "Donation to Stock Market AI Predictor"
                   - **Price**: Select "Customer chooses price" (allows any amount)
                   - **Currency**: USD
                5. Click "Create link"
                6. Copy the payment link URL (looks like: `https://buy.stripe.com/...`)
                
                **Step 3: Add the Link to Your App**
                1. Open `app.py` in your code editor
                2. Find the line: `stripe_payment_link = "PLACEHOLDER_FOR_STRIPE_LINK"`
                3. Replace it with: `stripe_payment_link = "YOUR_ACTUAL_STRIPE_LINK"`
                4. Save the file and restart the app
                
                **Fees:** Stripe charges 2.9% + $0.30 per transaction
                
                **Payout:** Funds are deposited to your bank account within 2-7 business days
                """)
            
            with st.expander("₿ Adding Bitcoin Address"):
                st.markdown("""
                **Step 1: Get a Bitcoin Wallet**
                - Popular options: Coinbase, Blockchain.com, Exodus, Electrum
                - Download and set up your preferred wallet
                
                **Step 2: Find Your Receive Address**
                1. Open your Bitcoin wallet
                2. Look for "Receive" or "Receive Bitcoin"
                3. Copy your Bitcoin address (starts with `1`, `3`, or `bc1`)
                
                **Step 3: Add to Your App**
                1. Open `app.py`
                2. Find: `btc_address = "PLACEHOLDER_BTC_ADDRESS"`
                3. Replace with: `btc_address = "your_actual_bitcoin_address"`
                4. Save and restart the app
                
                **Security Tip:** Never share your private keys, only your public receiving address!
                """)
            
            with st.expander("🔷 Adding Cardano Address"):
                st.markdown("""
                **Step 1: Get a Cardano Wallet**
                - Recommended: Daedalus (full node), Yoroi (light wallet), or Eternl
                - Download and set up your wallet
                
                **Step 2: Find Your Receive Address**
                1. Open your Cardano wallet
                2. Navigate to "Receive" section
                3. Copy your ADA address (starts with `addr1`)
                
                **Step 3: Add to Your App**
                1. Open `app.py`
                2. Find: `ada_address = "PLACEHOLDER_ADA_ADDRESS"`
                3. Replace with: `ada_address = "your_actual_cardano_address"`
                4. Save and restart the app
                """)
            
            with st.expander("Ł Adding Litecoin Address"):
                st.markdown("""
                **Step 1: Get a Litecoin Wallet**
                - Options: Litecoin Core, Exodus, Coinbase, Electrum-LTC
                - Install and configure your wallet
                
                **Step 2: Find Your Receive Address**
                1. Open your Litecoin wallet
                2. Click on "Receive" or "Receive Litecoin"
                3. Copy your LTC address (starts with `L`, `M`, or `ltc1`)
                
                **Step 3: Add to Your App**
                1. Open `app.py`
                2. Find: `ltc_address = "PLACEHOLDER_LTC_ADDRESS"`
                3. Replace with: `ltc_address = "your_actual_litecoin_address"`
                4. Save and restart the app
                """)
            
            st.markdown("---")
            st.info("""
            **💡 Quick Tip:** You can configure any combination of these methods. 
            Start with just Stripe for USD donations, then add crypto addresses as you set up wallets.
            
            **Need Help?** All wallet addresses are public and safe to share. Only keep your private keys/seed phrases secret!
            """)
        
        st.markdown("---")
        st.success("Thank you for considering supporting this project! Every contribution helps keep this tool free and open-source. 🙏")
    
    elif st.session_state.support_subtab == "👥 Community":
        st.markdown("""
        Connect with other users, share insights, get help, and stay updated on new features!
        """)
        
        st.markdown("---")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("💬 Discord Community")
            st.markdown("""
            Join our Discord server to:
            - 🤝 Connect with other traders and data enthusiasts
            - 💡 Share trading strategies and insights
            - 🐛 Report bugs and request features
            - 📈 Discuss market predictions and ML models
            - 🎓 Learn from the community
            - 🔔 Get announcements about updates and new features
            
            Whether you're just starting out or you're an experienced trader, everyone is welcome!
            """)
            
            discord_link = "https://discord.gg/gswqZbWW"
            
            st.markdown(f"""
            <a href="{discord_link}" target="_blank">
                <button style="
                    background: linear-gradient(90deg, #5865F2 0%, #7289DA 100%);
                    color: white;
                    padding: 15px 40px;
                    border: none;
                    border-radius: 8px;
                    font-size: 18px;
                    font-weight: bold;
                    cursor: pointer;
                    width: 100%;
                    margin: 20px 0;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.2);
                ">
                    🎮 Join Discord Server
                </button>
            </a>
            """, unsafe_allow_html=True)
            
            st.caption("Click the button above to join our Discord community • Free to join!")
        
        with col2:
            st.markdown("### 📊 Community Stats")
            st.markdown("""
            Join a growing community of:
            - Stock market enthusiasts
            - ML/AI developers
            - Data scientists
            - Trading algorithm builders
            
            **Active discussions on:**
            - LSTM model optimization
            - Technical indicator strategies
            - Data preprocessing tips
            - Prediction accuracy improvements
            """)
        
        st.markdown("---")
        
        st.subheader("🌟 Community Guidelines")
        st.markdown("""
        To keep our community welcoming and productive:
        
        ✅ **Do:**
        - Be respectful and supportive
        - Share knowledge and help others
        - Provide constructive feedback
        - Discuss trading ideas and ML techniques
        - Report technical issues
        
        ❌ **Don't:**
        - Share financial advice as fact (disclaimer: not financial advice!)
        - Spam or advertise unrelated products
        - Share harmful or offensive content
        - Guarantee specific returns or outcomes
        
        **Remember:** All predictions and discussions are for educational purposes only. 
        Always do your own research and consult with qualified financial advisors.
        """)
        
        st.markdown("---")
        
        st.info("👋 **New to Discord?** Discord is a free chat platform where communities gather. You can use it in your browser or download the app!")

st.markdown("---")
st.markdown("*Built with Streamlit • Powered by TensorFlow & OpenAI*")
