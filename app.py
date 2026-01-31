import os
import time
import json
from dotenv import load_dotenv
load_dotenv()

# Blackwell (GB10) TF32 optimization - enable before any PyTorch operations
# Only runs in Docker container where PyTorch is available
try:
    import torch
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
except ImportError:
    pass  # PyTorch not available (e.g., Replit dev environment)

from utils.dgx_config import is_dgx_only
DGX_ONLY = is_dgx_only()

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
from zoneinfo import ZoneInfo

def utc_to_local_display(utc_dt):
    """Convert UTC datetime to local display string (America/Los_Angeles)."""
    if utc_dt is None:
        return "N/A"
    try:
        if isinstance(utc_dt, str):
            utc_dt = datetime.fromisoformat(utc_dt.replace('Z', '+00:00').replace('+00:00', ''))
        return (
            utc_dt.replace(tzinfo=ZoneInfo("UTC"))
            .astimezone(ZoneInfo("America/Los_Angeles"))
            .strftime("%Y-%m-%d %H:%M")
        )
    except Exception:
        return str(utc_dt)

from utils.csv_cleaner import CSVCleaner
from utils.data_viz import StockVisualizer
from utils.prediction_history_db import get_prediction_db
from tradingagents_integration.analysis_context import ContextManager
from utils.auth import (
    init_session_state, render_login_page, render_user_menu, 
    get_current_user, require_login, is_premium_user,
    render_upgrade_prompt
)
from utils.cache_manager import startup_cache_check
from utils.freshness import get_file_staleness
from utils.dividend_fetcher import has_dividends, get_dividend_data
from pathlib import Path

SUPPORT_EMAIL = "cavemanlabs@outlook.com"


def render_freshness_badge(status: str, age_hours: float = None) -> str:
    """Return a colored badge indicating data freshness."""
    if status == "ok":
        color = "#00ff88"
        label = "Fresh"
        icon = "🟢"
    elif status == "stale":
        color = "#ff6b6b"
        label = "Stale"
        icon = "🔴"
    elif status == "missing":
        color = "#888888"
        label = "Missing"
        icon = "⚫"
    else:
        color = "#ffaa00"
        label = "Unknown"
        icon = "🟡"
    
    age_text = f" ({age_hours:.1f}h)" if age_hours is not None else ""
    return f'<span style="background:{color}20; color:{color}; padding:2px 8px; border-radius:4px; font-size:0.85em;">{icon} {label}{age_text}</span>'


def render_dividend_panel(ticker_dir: Path, symbol: str):
    """Render dividend information panel if dividend data exists."""
    if not has_dividends(ticker_dir):
        return
    
    dividend_data = get_dividend_data(ticker_dir)
    if not dividend_data:
        return
    
    data = dividend_data.get("data", {})
    
    st.markdown("#### 💰 Dividend Information")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        div_yield = data.get("ttm_yield")
        if div_yield is not None:
            st.metric("Dividend Yield", f"{div_yield:.2%}")
        else:
            st.metric("Dividend Yield", "N/A")
    
    with col2:
        payout = data.get("payout_ratio")
        if payout is not None:
            st.metric("Payout Ratio", f"{payout:.1%}")
        else:
            st.metric("Payout Ratio", "N/A")
    
    with col3:
        annual_div = data.get("ttm_dividend_per_share")
        if annual_div is not None:
            st.metric("Annual Dividend", f"${annual_div:.2f}")
        else:
            st.metric("Annual Dividend", "N/A")
    
    with col4:
        frequency = data.get("frequency", "N/A")
        st.metric("Frequency", frequency.title() if frequency else "N/A")
    
    history = data.get("history", [])
    if history:
        with st.expander("📜 Recent Dividend History", expanded=False):
            recent = history[:8]
            hist_data = []
            for div in recent:
                hist_data.append({
                    "Date": div.get("ex_date", "N/A"),
                    "Amount": f"${div.get('amount', 0):.4f}"
                })
            st.dataframe(hist_data, hide_index=True, use_container_width=True)

if 'cache_checked' not in st.session_state:
    cache_result = startup_cache_check()
    st.session_state.cache_checked = True
    if cache_result.get('cleanup_performed'):
        st.session_state.cache_cleanup_result = cache_result


def parse_maybe_result_string(v):
    """Parse potentially malformed JSON that may start with 'result{' prefix."""
    if not v:
        return None
    if isinstance(v, dict):
        return v
    if not isinstance(v, str):
        return None
    
    s = v.strip()
    
    if s.startswith("result{"):
        try:
            return json.loads(s[6:])
        except:
            return None
    
    if s.startswith("{") or s.startswith("["):
        try:
            return json.loads(s)
        except:
            return None
    
    return None


def render_agent_debate_structured(agent_result: dict, symbol: str = ""):
    """Render agent debate results in a structured, readable format instead of raw JSON."""
    import markdown as md
    
    def render_md(text: str, css_class: str = ""):
        """Convert markdown to styled HTML."""
        if not text:
            return ""
        try:
            html = md.markdown(str(text), extensions=['extra', 'nl2br'])
        except:
            html = str(text).replace('\n', '<br>')
        if css_class:
            return f'<div class="{css_class}">{html}</div>'
        return html
    
    final_decision = agent_result.get('final_decision', {})
    risk_report = agent_result.get('risk_report', {})
    bull_reports = agent_result.get('bull_reports', [])
    bear_reports = agent_result.get('bear_reports', [])
    trader_report = agent_result.get('trader_report', {})
    
    st.markdown("""
    <style>
    .debate-section { padding: 12px; border-radius: 8px; margin: 8px 0; }
    .decision-box { background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); border-left: 4px solid #00ff88; }
    .risk-box { background: linear-gradient(135deg, #1a1a2e 0%, #0f3460 100%); border-left: 4px solid #ff6b6b; }
    .bull-box { background: rgba(57, 255, 20, 0.05); border-left: 4px solid #39FF14; color: #39FF14; }
    .bear-box { background: rgba(255, 20, 147, 0.05); border-left: 4px solid #FF1493; color: #FF1493; }
    .debate-section h4 { margin: 0 0 10px 0; }
    .debate-section p { margin: 5px 0; }
    </style>
    """, unsafe_allow_html=True)
    
    if final_decision:
        action = final_decision.get('action', 'N/A')
        confidence = final_decision.get('confidence', 0)
        entry = final_decision.get('entry_price')
        stop_loss = final_decision.get('stop_loss')
        take_profit = final_decision.get('take_profit')
        position_size = final_decision.get('position_size_pct', 0)
        risk_approved = final_decision.get('risk_approved', False)
        
        action_emoji = {'BUY': '🟢', 'SELL': '🔴', 'HOLD': '🟡'}.get(action.upper() if action else '', '⚪')
        risk_icon = '✅' if risk_approved else '⚠️'
        
        st.markdown("#### 📊 Final Decision")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Action", f"{action_emoji} {action}")
        with col2:
            st.metric("Confidence", f"{confidence:.0%}" if isinstance(confidence, (int, float)) else str(confidence))
        with col3:
            st.metric("Position Size", f"{position_size}%")
        with col4:
            st.metric("Risk Status", f"{risk_icon} {'Approved' if risk_approved else 'Not Approved'}")
        
        if entry or stop_loss or take_profit:
            st.markdown("**Trade Parameters:**")
            param_cols = st.columns(3)
            with param_cols[0]:
                st.metric("Entry", f"${entry:.2f}" if entry else "N/A")
            with param_cols[1]:
                st.metric("Stop Loss", f"${stop_loss:.2f}" if stop_loss else "N/A")
            with param_cols[2]:
                st.metric("Take Profit", f"${take_profit:.2f}" if take_profit else "N/A")
        
        st.markdown("---")
    
    if risk_report:
        st.markdown("#### ⚠️ Risk Manager Assessment")
        risk_metrics = risk_report.get('metrics', {})
        risk_approved = risk_metrics.get('approved', False)
        risk_analysis = risk_report.get('analysis', '')
        risk_recommendation = risk_report.get('recommendation', '')
        
        status_col, rec_col = st.columns([1, 3])
        with status_col:
            if risk_approved:
                st.success("✅ APPROVED")
            else:
                st.error("❌ REJECTED")
        with rec_col:
            st.caption(f"Recommendation: {risk_recommendation}")
        
        if risk_analysis:
            with st.expander("📋 Risk Analysis Details", expanded=False):
                st.markdown(render_md(risk_analysis), unsafe_allow_html=True)
        
        st.markdown("---")
    
    if bull_reports or bear_reports:
        st.markdown("#### 🐂🐻 Research Debate")
        bull_col, bear_col = st.columns(2)
        
        with bull_col:
            st.markdown("**🐂 Bull Case**")
            for i, report in enumerate(bull_reports):
                analysis = report.get('analysis', '')
                confidence = report.get('confidence', 0)
                model = report.get('model_used', 'N/A')
                with st.expander(f"Round {i+1} ({confidence:.0%})" if isinstance(confidence, (int, float)) else f"Round {i+1}", expanded=(i == 0)):
                    st.caption(f"Model: {model}")
                    st.markdown(render_md(analysis, "bull-analysis"), unsafe_allow_html=True)
        
        with bear_col:
            st.markdown("**🐻 Bear Case**")
            for i, report in enumerate(bear_reports):
                analysis = report.get('analysis', '')
                confidence = report.get('confidence', 0)
                model = report.get('model_used', 'N/A')
                with st.expander(f"Round {i+1} ({confidence:.0%})" if isinstance(confidence, (int, float)) else f"Round {i+1}", expanded=(i == 0)):
                    st.caption(f"Model: {model}")
                    st.markdown(render_md(analysis, "bear-analysis"), unsafe_allow_html=True)
        
        st.markdown("---")
    
    if trader_report:
        st.markdown("#### 💼 Trader Decision")
        trader_analysis = trader_report.get('analysis', '')
        trader_rec = trader_report.get('recommendation', '')
        trader_conf = trader_report.get('confidence', 0)
        
        st.caption(f"Recommendation: {trader_rec} | Confidence: {trader_conf:.0%}" if isinstance(trader_conf, (int, float)) else f"Recommendation: {trader_rec}")
        with st.expander("📋 Trader Analysis", expanded=False):
            st.markdown(render_md(trader_analysis), unsafe_allow_html=True)
    
    with st.expander("🔧 Advanced / Raw JSON", expanded=False):
        st.json(agent_result)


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

# App is completely open - no authentication required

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

if 'backend_lock_enabled' not in st.session_state:
    st.session_state.backend_lock_enabled = False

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
                    'beats_baseline': future_data.get('beats_baseline', True),
                    'baseline_warning': future_data.get('baseline_warning'),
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
            if st.button("🗑️ Clear", type="secondary", use_container_width=True, key='clear_data_banner', help="Clear loaded data"):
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

init_session_state()

if not require_login():
    render_login_page()
    st.stop()

current_user = get_current_user()


with st.sidebar:
    st.image("attached_assets/THE-premarketml-thumbnail_1767200383649.png", use_container_width=True)
    st.title("📈 Stock AI Predictor")
    st.markdown("---")
    
    render_user_menu()
    st.markdown("---")
    
    theme_toggle = st.toggle("Dark Mode", value=st.session_state.theme == 'dark', key='theme_toggle')
    if theme_toggle != (st.session_state.theme == 'dark'):
        st.session_state.theme = 'dark' if theme_toggle else 'light'
    
    st.markdown("---")
    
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
    
    if IS_DGX_SPARK:
        status_icon = "🚀"
        status_text = "DGX Spark Active"
    elif GPU_AVAILABLE:
        status_icon = "🎮"
        status_text = "GPU Mode"
    else:
        status_icon = "💻"
        status_text = "CPU Mode"
    
    st.markdown(f"### {status_icon} {status_text}")
    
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
        
        st.markdown("**Processing**")
        st.caption("🔒 100% Local • Zero Latency")
    
    try:
        from utils.remote_compute_client import render_remote_compute_status, get_remote_compute_client
        render_remote_compute_status()
    except ImportError:
        pass
    
    with st.expander("🖥️ Compute Backends", expanded=False):
        from utils.compute_orchestrator import get_orchestrator, ComputeBackend
        orch = get_orchestrator()
        
        st.caption(f"**Environment:** {orch.environment.replace('_', ' ').title()}")
        
        # Check DGX Spark / Local GPU status
        dgx_health = orch.check_backend_health(ComputeBackend.DGX_LOCAL)
        dgx_available = dgx_health.get('available', False)
        if dgx_available:
            dgx_icon = "🟢"
            dgx_text = "Active"
        else:
            dgx_icon = "⚪"
            dgx_text = "Not detected"
        st.caption(f"**Local GPU:** {dgx_icon} DGX Spark: {dgx_text}")
        
        st.markdown("**Remote Servers:**")
        
        # Check GPU Server health
        gpu_health = orch.check_backend_health(ComputeBackend.GPU_SERVER)
        gpu_available = gpu_health.get('available', False)
        gpu_status = gpu_health.get('status', 'unknown')
        if gpu_available:
            gpu_icon = "🟢"
            gpu_text = "Online"
        elif gpu_status == 'not_configured':
            gpu_icon = "⚪"
            gpu_text = "Not configured"
        else:
            gpu_icon = "🔴"
            gpu_text = "Offline"
        st.caption(f"{gpu_icon} **RTX A4500** (20GB VRAM): {gpu_text}")
        st.caption("  └ 7168 CUDA cores • Ampere")
        
        # RTX 5090 (coming soon)
        st.caption("🟢 **RTX 5090** (32GB VRAM): Connected")
        st.caption("  └ 21760 CUDA cores • Blackwell")
        
        # RTX 5060 Ti
        st.caption("🟢 **RTX 5060 Ti** (16GB VRAM): Connected")
        st.caption("  └ 4608 CUDA cores • Blackwell")
        
        # Check Thor Jetson (Vision) health
        thor_health = orch.check_backend_health(ComputeBackend.THOR_JETSON)
        thor_available = thor_health.get('available', False)
        thor_status = thor_health.get('status', 'unknown')
        if thor_available:
            thor_icon = "🟢"
            thor_text = "Online"
        elif thor_status == 'not_configured':
            thor_icon = "⚪"
            thor_text = "Not configured"
        else:
            thor_icon = "🔴"
            thor_text = "Offline"
        st.caption(f"{thor_icon} Thor Jetson: {thor_text}")
        
        st.markdown("---")
        st.caption("Go to **Settings → Compute Backends** for details.")
    
    st.markdown("---")
    
    from utils.prediction_jobs_db import PredictionJobRepository
    active_jobs = PredictionJobRepository.get_active_jobs()
    job_stats = PredictionJobRepository.get_queue_stats()
    
    running_count = job_stats.get('running', 0) or 0
    queued_count = job_stats.get('queued', 0) or 0
    
    job_label = "📋 Jobs"
    if running_count > 0 or queued_count > 0:
        job_label = f"📋 Jobs ({running_count} running, {queued_count} queued)"
    
    with st.expander(job_label, expanded=(running_count > 0 or queued_count > 0)):
        if not active_jobs:
            st.caption("No active training jobs.")
            st.caption("Use 'Run in background' in the Predictions tab to queue jobs.")
        else:
            for job in active_jobs:
                job_id = job['id']
                symbol = job['symbol']
                status = job['status']
                progress = job.get('progress_pct', 0) or 0
                epoch = job.get('current_epoch', 0) or 0
                total_epochs = job.get('total_epochs', 0) or 0
                model_type = job.get('model_type') or 'unknown'
                
                status_icon = "🟡" if status == 'queued' else "🔵" if status == 'running' else "⏸️"
                st.markdown(f"**{status_icon} {symbol}** ({model_type})")
                
                if status == 'running':
                    st.progress(progress / 100)
                    st.caption(f"Epoch {epoch}/{total_epochs} • {progress:.0f}%")
                else:
                    st.caption(f"Status: {status}")
                
                if st.button("🛑 Cancel", key=f"cancel_job_{job_id}", use_container_width=True):
                    PredictionJobRepository.set_cancel_flag(job_id)
                    st.success(f"Cancel requested for job {job_id[:8]}...")
                    import time as time_mod
                    time_mod.sleep(0.1)
                    st.rerun()
                
                st.markdown("---")
        
        if st.button("🔄 Refresh", key="refresh_jobs_sidebar", use_container_width=True):
            st.rerun()
    
    st.markdown("---")
    
    with st.expander("About & Features", expanded=False):
        st.markdown("""
        **AI Stock Predictor** helps you:
        - Fetch & clean market data
        - Visualize trends & indicators
        - Train LSTM neural networks
        - Generate multi-day forecasts
        - Monte Carlo uncertainty
        """)
    
    with st.expander("⚠️ Disclaimer", expanded=False):
        st.markdown("""
        **For Testing & Educational Purposes Only**
        
        Not financial advice. The creator is NOT responsible 
        for any decisions based on this tool. Consult qualified 
        professionals before trading.
        """)

header_col1, header_col2 = st.columns([2, 1])
with header_col1:
    st.title("🤖 AI Stock Market Prediction Dashboard")
    st.markdown("*Powered by LSTM Neural Networks with Monte Carlo Dropout*")
with header_col2:
    st.image("attached_assets/THE-premarketml-cover_photo_1767200824805.png", use_container_width=True)

if DGX_ONLY:
    st.info("⚡ **DGX-Only Mode** — All compute runs locally on DGX Spark. Remote backends are disabled.")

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
    "⚙️ Settings"
]

tab_subtabs_info = {
    "📚 Quick Start": [],
    "🌍 Market Overview": ["Trending Stocks", "Winners & Losers", "Market Metrics"],
    "📥 Get Data": ["Fetch Live Data", "Upload CSV", "Kaggle Datasets"],
    "📊 Technical Charts": ["Data Explorer"],
    "🎯 Predictions": ["Train Model", "Make Predictions", "History", "Saved Models", "Tracker"],
    "📈 Market Insights": ["AI Analysis", "Performance"],
    "💹 Options Lab": ["Pricing Calculator", "Greeks Analysis", "Strategy Builder"],
    "🤖 AI Agents": ["Run Analysis", "Agent Reports", "LLM Settings"],
    "📦 Batch Lab": ["Create Batch", "Quick Export", "Queue Monitor", "View Reports", "Scheduled", "Data Sources"],
    "📄 Full Report": ["Generate Report", "Report History"],
    "⚙️ Settings": ["API Keys", "System Status"],
    "🔐 Admin": ["User Management", "System Logs"]
}

current_user = get_current_user()
if current_user and current_user.get('email', '').lower() == 'danquevas@gmail.com':
    tab_options.append("🔐 Admin")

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
    "💝 Support the Project": "⚙️ Settings",
    "👥 Community": "⚙️ Settings",
    "💝 Support": "⚙️ Settings",
    "💡 Support": "⚙️ Settings"
}

if st.session_state.active_tab not in tab_options:
    st.session_state.active_tab = old_to_new_tab_mapping.get(st.session_state.active_tab, "📚 Quick Start")

previous_tab = st.session_state.get('_previous_tab', None)

nav_col, info_col = st.columns([20, 1])

with nav_col:
    st.session_state.active_tab = st.radio(
        "Navigation",
        tab_options,
        index=tab_options.index(st.session_state.active_tab) if st.session_state.active_tab in tab_options else 0,
        key='main_navigation',
        horizontal=True,
        label_visibility='collapsed'
    )

with info_col:
    with st.popover("ℹ️", help="View all workspaces and their sections"):
        st.markdown("##### 📋 Navigation Guide")
        for tab, subtabs in tab_subtabs_info.items():
            if subtabs:
                st.markdown(f"**{tab}**")
                st.caption(" • ".join(subtabs))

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
    
    st.subheader("📸 Feature Gallery")
    st.markdown("*See what PreMarketML can do - click images to expand*")
    
    gallery_images = [
        ("gallery/Screenshot_from_2025-12-08_23-53-09_1765529438221.png", "Quick Start Dashboard"),
        ("gallery/Screenshot_from_2025-12-08_23-53-45_1765529438221.png", "Market Overview - Trending Stocks"),
        ("gallery/Screenshot_from_2025-12-08_23-54-32_1765529438221.png", "Get Data - Alpha Vantage API"),
        ("gallery/Screenshot_from_2025-12-08_23-55-35_1765529438221.png", "Kaggle Datasets Integration"),
        ("gallery/Screenshot_from_2025-12-08_23-56-49_1765529438221.png", "Technical Charts Dashboard"),
        ("gallery/Screenshot_from_2025-12-08_23-58-04_1765529438221.png", "Neural Network Architecture Preview"),
        ("gallery/Screenshot_from_2025-12-08_23-58-33_1765529438221.png", "LSTM Training in Progress"),
        ("gallery/Screenshot_from_2025-12-08_23-59-44_1765529438221.png", "Training Results & Metrics"),
        ("gallery/Screenshot_from_2025-12-09_00-01-10_1765529438221.png", "Generating Predictions"),
        ("gallery/Screenshot_from_2025-12-09_00-06-53_1765529438221.png", "Price Predictions Results"),
        ("gallery/Screenshot_from_2025-12-09_00-07-28_1765529438221.png", "Historical Predictions vs Actual"),
        ("gallery/Screenshot_from_2025-12-09_00-08-23_1765529585191.png", "Market Insights & Analysis"),
        ("gallery/Screenshot_from_2025-12-09_00-08-55_1765529585191.png", "Options Trading Dashboard"),
        ("gallery/Screenshot_from_2025-12-09_00-09-48_1765529585191.png", "Options Strategy Builder"),
        ("gallery/Screenshot_from_2025-12-09_00-18-01_1765529585191.png", "AI Agents - Multi-Agent Analysis"),
        ("gallery/Screenshot_from_2025-12-09_00-18-58_1765529585191.png", "AI Agent Reports"),
        ("gallery/Screenshot_from_2025-12-09_00-19-22_1765529585191.png", "Research Debate - Bull vs Bear"),
        ("gallery/Screenshot_from_2025-12-09_00-19-54_1765529585191.png", "Risk Assessment"),
        ("gallery/Screenshot_from_2025-12-09_00-20-22_1765529585191.png", "Batch Lab - Portfolio Analysis"),
        ("gallery/Screenshot_from_2025-12-09_15-12-57_1765529585191.png", "AI Agents Interface"),
    ]
    
    valid_images = [(img, cap) for img, cap in gallery_images if os.path.exists(img)]
    
    if valid_images:
        cols_per_row = 3
        for i in range(0, len(valid_images), cols_per_row):
            row_images = valid_images[i:i+cols_per_row]
            cols = st.columns(cols_per_row)
            for j, (img_path, caption) in enumerate(row_images):
                with cols[j]:
                    st.image(img_path, caption=caption, use_container_width=True)
    else:
        st.info("No gallery images found. Add screenshots to the `gallery/` folder.")
    
    st.markdown("---")
    
    st.subheader("🖥️ Compute Backend Architecture")
    st.markdown("""
    This app uses a **hierarchical compute system** to offload heavy machine learning tasks from Replit to your personal GPU servers. This keeps costs low while enabling powerful AI predictions.
    """)
    
    col_backends, col_routing = st.columns(2)
    
    with col_backends:
        st.markdown("#### Available Backends")
        
        from utils.compute_orchestrator import get_orchestrator
        orch = get_orchestrator()
        
        gpu_url = os.environ.get('REMOTE_COMPUTE_URL', '')
        gpu_token = os.environ.get('REMOTE_COMPUTE_TOKEN', '')
        thor_url = os.environ.get('OLLAMA_THOR_URL', '')
        gpuserv_ollama = os.environ.get('OLLAMA_GPU_SERV_URL', '')
        
        st.markdown(f"""
| Backend | Status | Purpose |
|---------|--------|---------|
| **DGX Spark** | {'🟢 Active' if orch.environment == 'dgx_local' else '⚪ Not detected'} | Local GPU (when running locally) |
| **GPU Server** | {'🟢 Connected' if gpu_url and gpu_token else '🟡 Not configured'} | Remote ML training & predictions |
| **Vision Server** | {'🟢 Connected' if thor_url else '🟡 Not configured'} | Vision models & chart analysis |
| **LLM Server** | {'🟢 Connected' if gpuserv_ollama else '🟡 Not configured'} | AI agent analysis |
        """)
        
        st.caption(f"**Current Environment:** {orch.environment.replace('_', ' ').title()}")
    
    with col_routing:
        st.markdown("#### Task Routing")
        st.markdown("""
        **How tasks are offloaded:**
        
        | Task Type | Primary Backend |
        |-----------|-----------------|
        | Model Training | GPU Server |
        | Price Predictions | GPU Server |
        | AI Agent Analysis | Thor Jetson |
        | Vision/Chart Analysis | GPU Server |
        | XGBoost/Random Forest | Local (fast) |
        """)
        
        st.info("💡 **Tip:** Go to **Settings → Compute Backends** to view health status and customize routing.")
    
    st.markdown("---")
    
    with st.expander("🔧 How to Set Up Remote Compute", expanded=False):
        st.markdown("""
        **Remote GPU Acceleration:**
        
        Premium subscribers can offload heavy ML tasks to dedicated GPU servers for faster training and predictions.
        
        **Benefits:**
        - 🚀 Faster training with real GPU acceleration
        - 💰 Lower costs (heavy compute offloaded)
        - 🔒 Data privacy (your servers, your control)
        - 📈 Scalable architecture
        
        Contact support for setup assistance.
        """)
    
    st.markdown("---")
    st.subheader("📧 Need Help?")
    st.info(f"**Contact Support:** {SUPPORT_EMAIL}")
    st.markdown("[🌐 Visit DGXApps.com](https://dgxapps.com) for more AI-powered tools and resources.")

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
                
                st.dataframe(display_df, use_container_width=True, hide_index=True)
                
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
            
            st.plotly_chart(fig, use_container_width=True)
            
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
                
                    search_button = st.button("🔍 Search", type="secondary", use_container_width=True, key='search_btn')
                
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
                                    if st.button("Select", key=f"select_{match['symbol']}", use_container_width=True):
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
                
                    if st.button("📥 Fetch Data", type="primary", use_container_width=True, key='fetch_data_btn'):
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
                                    st.dataframe(df.tail(20), use_container_width=True)
                                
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
                                        use_container_width=True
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
            
                if st.button("📊 Get Quote", type="primary", use_container_width=True, key='get_quote_btn'):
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
            
                if st.button("🔍 Get Company Info", type="primary", use_container_width=True, key='get_overview_btn'):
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
                    st.dataframe(df_raw.head(10), use_container_width=True)
                    
                    st.subheader("Column Information")
                    col_info = pd.DataFrame({
                        'Column': df_raw.columns,
                        'Type': df_raw.dtypes.values,
                        'Non-Null': df_raw.count().values,
                        'Sample': [str(df_raw[col].iloc[0])[:50] if len(df_raw) > 0 else '' for col in df_raw.columns]
                    })
                    st.dataframe(col_info, use_container_width=True)
                    
                    if st.button("🤖 Clean with AI Agent", type="primary", use_container_width=True, key='clean_data_btn'):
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
                        st.dataframe(st.session_state.cleaned_df.head(20), use_container_width=True)
                        
                        st.subheader("📋 Cleaning Report")
                        if 'cleaning_report' in st.session_state:
                            st.info(st.session_state.cleaning_report)
                        
                        st.subheader("📊 Data Statistics")
                        st.dataframe(st.session_state.cleaned_df.describe(), use_container_width=True)
                        
                        csv = st.session_state.cleaned_df.to_csv(index=False)
                        st.download_button(
                            label="💾 Download Cleaned CSV",
                            data=csv,
                            file_name=f"cleaned_stock_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                            use_container_width=True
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
                if st.button("🔄 Force Refresh", key="kaggle_refresh_btn", use_container_width=True, help="Re-download latest data from Kaggle"):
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
                    load_sp500_btn = st.button("📥 Load Stock Data", type="primary", use_container_width=True, key="kaggle_load_sp500")
                with col_browse:
                    browse_sp500_btn = st.button("📋 Browse All S&P 500", use_container_width=True, key="kaggle_browse_sp500", help="Load the full list of S&P 500 stocks (may take a moment)")
                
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
                                st.dataframe(stock_df.tail(10), use_container_width=True)
                                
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
                    
                    if st.button("📥 Load Stock Data", type="primary", use_container_width=True, key="kaggle_load_maanng"):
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
                                    st.dataframe(stock_df.tail(10), use_container_width=True)
                                    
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
                    load_nasdaq_btn = st.button("📥 Load Stock Data", type="primary", use_container_width=True, key="kaggle_load_nasdaq")
                with col_browse:
                    browse_nasdaq_btn = st.button("📋 Browse All NASDAQ", use_container_width=True, key="kaggle_browse_nasdaq", help="Load the full list of 3,300+ NASDAQ stocks (may take a moment)")
                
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
                                st.dataframe(stock_df.tail(10), use_container_width=True)
                                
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
    
    charts_options = ["📊 Data Explorer"]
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
                    st.plotly_chart(advanced_fig, use_container_width=True, key="explorer_advanced_chart")
                
                st.markdown("---")
                
                col_perf1, col_perf2 = st.columns(2)
                
                cumulative_fig, drawdown_fig, volatility_fig = create_performance_charts(df_display, symbol)
                
                with col_perf1:
                    if cumulative_fig:
                        st.plotly_chart(cumulative_fig, use_container_width=True, key="explorer_cumulative_chart")
                
                with col_perf2:
                    if drawdown_fig:
                        st.plotly_chart(drawdown_fig, use_container_width=True, key="explorer_drawdown_chart")
                
                st.markdown("---")
                
                col_vol, col_heat = st.columns(2)
                
                with col_vol:
                    if volatility_fig:
                        st.plotly_chart(volatility_fig, use_container_width=True, key="explorer_volatility_chart")
                
                with col_heat:
                    heatmap_fig = create_returns_heatmap(df)
                    if heatmap_fig:
                        st.plotly_chart(heatmap_fig, use_container_width=True, key="explorer_heatmap_chart")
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
                
                st.plotly_chart(fig, use_container_width=True)
                
                show_volume = st.checkbox("Show Volume Chart", key='show_volume_chart')
                
                if show_volume:
                    volume_fig = viz.create_volume_chart(df)
                    st.plotly_chart(volume_fig, use_container_width=True)
            
            else:
                st.subheader("📋 Data Table")
                
                df_with_ind = analyzer.calculate_technical_indicators(df)
                
                show_indicators = st.checkbox("Include Technical Indicators", value=True, key="show_table_indicators")
                
                if show_indicators:
                    st.dataframe(df_with_ind.tail(100), use_container_width=True)
                else:
                    st.dataframe(df.tail(100), use_container_width=True)
                
                csv_data = df_with_ind.to_csv() if show_indicators else df.to_csv()
                st.download_button(
                    label="💾 Download Data",
                    data=csv_data,
                    file_name=f"{symbol}_data.csv",
                    mime="text/csv"
                )
        else:
            st.info("👆 Please upload and clean a CSV file in the 'Data Upload & Cleaning' tab first.")
    
    st.markdown("---")
    from utils.educational_content import get_technical_charts_education, render_education_section
    render_education_section(get_technical_charts_education())

elif st.session_state.active_tab == "🎯 Predictions":
    st.header("🎯 Predictions & ML Models")
    show_data_indicator()
    st.markdown("---")
    
    pred_options = ["🧠 Train Model", "🔮 Make Predictions", "📜 History", "💾 Saved Models", "📊 Tracker"]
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
        if not is_premium_user(current_user):
            render_upgrade_prompt("Model Training")
            st.markdown("---")
            st.info("💡 **Free users** can view charts, market data, and basic analysis. Upgrade to train AI models on our GPU servers.")
        elif 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
            df = st.session_state.cleaned_df
            
            from utils.compute_orchestrator import (
                get_orchestrator, ComputeBackend, TaskType, BACKEND_REGISTRY
            )
            orchestrator = get_orchestrator()
            
            compute_col1, compute_col2 = st.columns([3, 1])
            with compute_col1:
                status = orchestrator.get_all_backend_status()
                
                simplified_options = [
                    ("GPU Server (Remote)", ComputeBackend.GPU_SERVER),
                    ("Local (DGX Spark)", ComputeBackend.DGX_LOCAL),
                    ("Thor Jetson (128GB)", ComputeBackend.THOR_JETSON),
                ]
                
                options = [name for name, _ in simplified_options]
                backend_map = {name: backend for name, backend in simplified_options}
                
                current = orchestrator.get_task_overrides().get(TaskType.TRAINING)
                default_idx = 0
                if current == ComputeBackend.GPU_SERVER or current in (ComputeBackend.GPU_5060TI, ComputeBackend.GPU_A4500):
                    default_idx = 0
                elif current == ComputeBackend.DGX_LOCAL:
                    default_idx = 1
                elif current == ComputeBackend.THOR_JETSON:
                    default_idx = 2
                
                selected_compute = st.selectbox(
                    "🖥️ Compute Backend",
                    options=options,
                    index=default_idx,
                    key="training_compute_backend",
                    help="Choose where to run model training"
                )
                
                selected_backend = backend_map.get(selected_compute, ComputeBackend.GPU_SERVER)
            
            with compute_col2:
                health = status.get(selected_backend, {})
                if health.get("available"):
                    if health.get("gpu_available"):
                        st.success("✅ GPU Ready")
                    else:
                        st.info("💻 CPU Mode")
                else:
                    st.warning("⚠️ Offline")
            
            st.markdown("---")
            st.markdown("### Model Configuration")
            
            ml_method = st.selectbox(
                "🔬 Select ML Method",
                [
                    "LSTM (Long Short-Term Memory)",
                    "GRU (Gated Recurrent Unit)",
                    "Bidirectional LSTM",
                    "Transformer",
                    "Ensemble (LSTM + XGBoost)",
                    "XGBoost"
                ],
                index=0,
                help="Choose the machine learning algorithm for stock prediction.",
                key='ml_method_selector'
            )
            
            model_type_mapping = {
                "LSTM (Long Short-Term Memory)": "lstm",
                "GRU (Gated Recurrent Unit)": "gru",
                "Bidirectional LSTM": "bidirectional_lstm",
                "Transformer": "transformer",
                "Ensemble (LSTM + XGBoost)": "ensemble",
                "XGBoost": "xgboost"
            }
            
            selected_model_type = model_type_mapping[ml_method]
            
            model_descriptions = {
                "LSTM (Long Short-Term Memory)": "📘 LSTM excels at learning long-term dependencies in time series data. Uses memory cells to remember important patterns over time.",
                "GRU (Gated Recurrent Unit)": "⚡ GRU is similar to LSTM but simpler and faster to train. Great for when you need quick results with good accuracy.",
                "Bidirectional LSTM": "🔄 Bi-LSTM processes data in both forward and backward directions, capturing context from past and future. Best for complex patterns.",
                "Transformer": "🤖 Transformer uses multi-head self-attention to learn complex temporal patterns. Excellent for capturing long-range dependencies in market data.",
                "Ensemble (LSTM + XGBoost)": "🎯 Ensemble combines LSTM neural networks with XGBoost gradient boosting for robust predictions. Averages both models to reduce individual model bias.",
                "XGBoost": "🌳 XGBoost is a powerful gradient boosting algorithm that excels at tabular data. Fast training, handles missing values well, and provides feature importance."
            }
            if ml_method in model_descriptions:
                st.info(model_descriptions[ml_method])
            
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if selected_model_type in ['lstm', 'gru', 'bidirectional_lstm', 'ensemble']:
                    layer_name = "LSTM" if selected_model_type in ['lstm', 'ensemble'] else "GRU" if selected_model_type == 'gru' else "Bi-LSTM"
                    st.subheader(f"{layer_name} Architecture")
                    lstm_units_1 = st.slider(
                        f"{layer_name} Layer 1 Units", 32, 256, 128, 32, key='lstm_units_1',
                        help="Number of neurons in the first layer. More units = more capacity to learn complex patterns, but slower training. 128 is a good starting point."
                    )
                    lstm_units_2 = st.slider(
                        f"{layer_name} Layer 2 Units", 32, 128, 64, 32, key='lstm_units_2',
                        help="Number of neurons in the second layer. Usually smaller than the first layer. Helps the model refine learned patterns."
                    )
                    dropout_rate = st.slider(
                        "Dropout Rate", 0.1, 0.5, 0.2, 0.05, key='dropout_rate',
                        help="Percentage of neurons randomly disabled during training (0.2 = 20%). Prevents overfitting by forcing the model to not rely too heavily on any single neuron."
                    )
                elif selected_model_type == 'transformer':
                    st.subheader("Transformer Architecture")
                    d_model = st.slider(
                        "Model Dimension (d_model)", 32, 128, 64, 16, key='transformer_d_model',
                        help="Internal dimension of the transformer. Higher = more capacity but slower training."
                    )
                    n_heads = st.selectbox(
                        "Attention Heads", [2, 4, 8], index=1, key='transformer_n_heads',
                        help="Number of parallel attention heads. More heads = better pattern detection."
                    )
                    n_layers = st.slider(
                        "Transformer Layers", 1, 4, 2, 1, key='transformer_n_layers',
                        help="Number of stacked transformer encoder layers."
                    )
                    dropout_rate = st.slider(
                        "Dropout Rate", 0.05, 0.3, 0.1, 0.05, key='transformer_dropout_rate',
                        help="Dropout for regularization (0.1 = 10%)."
                    )
                    lstm_units_1 = 128
                    lstm_units_2 = 64
                elif selected_model_type == 'xgboost':
                    st.subheader("XGBoost Hyperparameters")
                    n_estimators = st.slider(
                        "Number of Trees", 50, 500, 100, 50, key='xgb_n_estimators_solo',
                        help="Number of boosting trees to build. More trees = better accuracy but slower training."
                    )
                    max_depth = st.slider(
                        "Max Depth", 3, 15, 6, 1, key='xgb_max_depth_solo',
                        help="Maximum depth of each tree. Deeper = more complex patterns but risk of overfitting."
                    )
                    learning_rate = st.slider(
                        "Learning Rate", 0.01, 0.3, 0.1, 0.01, key='xgb_learning_rate_solo',
                        help="How much each tree contributes. Lower = slower learning but more robust."
                    )
                    lstm_units_1 = 128
                    lstm_units_2 = 64
                    dropout_rate = 0.2
                else:
                    lstm_units_1 = 128
                    lstm_units_2 = 64
                    dropout_rate = 0.2
                
                if selected_model_type == 'ensemble':
                    st.markdown("---")
                    st.subheader("🌲 XGBoost Hyperparameters")
                    n_estimators = st.slider(
                        "Number of Trees", 50, 500, 100, 50, key='xgb_n_estimators',
                        help="Number of boosting trees to build. More trees = better accuracy but slower training."
                    )
                    max_depth = st.slider(
                        "Max Depth", 3, 15, 6, 1, key='xgb_max_depth',
                        help="Maximum depth of each tree. Deeper = more complex patterns but risk of overfitting."
                    )
                    learning_rate = st.slider(
                        "Learning Rate", 0.01, 0.3, 0.1, 0.01, key='xgb_learning_rate',
                        help="How much each tree contributes. Lower = slower learning but more robust."
                    )
                else:
                    n_estimators = 100
                    max_depth = 6
                    learning_rate = 0.1
                
            with col2:
                st.subheader("Training Parameters")
                
                try:
                    from utils.training_config_schema import HYPERPARAMETER_HELP, get_lookback_limit
                    hp_help = HYPERPARAMETER_HELP
                    max_lookback = get_lookback_limit(selected_model_type)
                except ImportError:
                    hp_help = {}
                    max_lookback = 365
                
                epochs_help = hp_help.get('epochs', {}).get('help', "Number of times the model sees the entire dataset. More epochs = better learning, but too many can cause overfitting.")
                epochs = st.slider(
                    "Epochs", 10, 200, 50, 10, key='epochs_slider',
                    help=epochs_help
                )
                
                batch_size_help = hp_help.get('batch_size', {}).get('help', "Number of samples per batch. Smaller = more updates, larger = faster.")
                batch_size = st.selectbox(
                    "Batch Size", [16, 32, 64, 128, 256], index=2, key='batch_size_selector',
                    help=batch_size_help
                )
                
                lookback_help = hp_help.get('lookback', {}).get('help', "How many past days the model uses to predict.")
                lookback = st.slider(
                    "Lookback Period (days)", 10, max_lookback, 60, 10, key='lookback_slider',
                    help=lookback_help
                )
                if lookback > 180:
                    st.caption("⚠️ Long lookback may dilute recent signals")
                
                # Advanced Hyperparameters Toggle (v1.1.0)
                with st.expander("⚙️ Advanced Options", expanded=False):
                    st.caption("Fine-tune model behavior for experienced users")
                    
                    adv_col1, adv_col2 = st.columns(2)
                    
                    with adv_col1:
                        # Common training params
                        seed = st.number_input(
                            "Random Seed", value=42, min_value=1, max_value=99999, key='adv_seed',
                            help=hp_help.get('seed', {}).get('help', "Random seed for reproducibility")
                        )
                        
                        loss_function = st.selectbox(
                            "Loss Function", ['mse', 'mae', 'huber'], index=0, key='adv_loss_function',
                            help=hp_help.get('loss_function', {}).get('help', "Loss function for training")
                        )
                        
                        # Model-specific advanced params
                        if selected_model_type in ['lstm', 'gru', 'bidirectional_lstm']:
                            st.markdown("**RNN Advanced**")
                            rnn_gradient_clipnorm = st.slider(
                                "Gradient Clip Norm", 0.0, 5.0, 1.0, 0.1, key='adv_rnn_gradient_clipnorm',
                                help=hp_help.get('rnn_gradient_clipnorm', {}).get('help', "Maximum gradient norm")
                            )
                            rnn_weight_decay = st.slider(
                                "Weight Decay", 0.0, 0.1, 0.0, 0.001, key='adv_rnn_weight_decay',
                                help=hp_help.get('rnn_weight_decay', {}).get('help', "L2 regularization strength")
                            )
                            rnn_dense_activation = st.selectbox(
                                "Dense Activation", ['relu', 'leaky_relu', 'swish', 'gelu'], index=0, key='adv_rnn_dense_activation',
                                help=hp_help.get('rnn_dense_activation', {}).get('help', "Activation function for dense layers")
                            )
                    
                    with adv_col2:
                        # Early stopping config
                        early_stopping_enabled = st.checkbox(
                            "Enable Early Stopping", value=True, key='adv_early_stopping_enabled',
                            help="Stop training early if validation loss stops improving"
                        )
                        early_stopping_patience = st.slider(
                            "Early Stop Patience", 3, 30, 10, 1, key='adv_early_stopping_patience',
                            help=hp_help.get('early_stopping_config', {}).get('help', "Epochs without improvement before stopping")
                        ) if early_stopping_enabled else 10
                        
                        # LR scheduler config
                        lr_scheduler_enabled = st.checkbox(
                            "Enable LR Scheduler", value=True, key='adv_lr_scheduler_enabled',
                            help="Reduce learning rate when validation loss plateaus"
                        )
                        lr_scheduler_factor = st.slider(
                            "LR Reduce Factor", 0.1, 0.9, 0.5, 0.1, key='adv_lr_scheduler_factor',
                            help="Factor to reduce learning rate by"
                        ) if lr_scheduler_enabled else 0.5
                        
                        # XGBoost-specific
                        if selected_model_type in ['xgboost', 'ensemble']:
                            st.markdown("**XGBoost Advanced**")
                            xgboost_subsample = st.slider(
                                "Row Subsample", 0.5, 1.0, 0.8, 0.05, key='adv_xgboost_subsample',
                                help=hp_help.get('xgboost_subsample', {}).get('help', "Fraction of samples per tree")
                            )
                            xgboost_colsample = st.slider(
                                "Column Subsample", 0.5, 1.0, 0.8, 0.05, key='adv_xgboost_colsample_bytree',
                                help=hp_help.get('xgboost_colsample_bytree', {}).get('help', "Fraction of features per tree")
                            )
                            xgboost_reg_lambda = st.slider(
                                "L2 Regularization", 0.0, 10.0, 1.0, 0.5, key='adv_xgboost_reg_lambda',
                                help=hp_help.get('xgboost_reg_lambda', {}).get('help', "L2 regularization term")
                            )
            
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
            if selected_model_type == 'transformer':
                preview_config['d_model'] = d_model
                preview_config['n_heads'] = n_heads
                preview_config['n_layers'] = n_layers
            architecture = nn_viz.get_architecture_from_config(preview_config)
            preview_fig = nn_viz.create_network_diagram(architecture, title="🔮 Your Neural Network Architecture")
            st.plotly_chart(preview_fig, use_container_width=True)
            
            st.markdown("---")
            
            st.markdown("""
            <div style='background: #1a1a2e; padding: 10px 15px; border-radius: 6px; border-left: 3px solid #00ffff; margin-bottom: 15px;'>
                <span style='color: #00ffff; font-weight: bold;'>💡 Why train here?</span>
                <span style='color: #e0e0e0;'> You choose the data. You see every metric. Pure ML, zero fluff.</span>
            </div>
            """, unsafe_allow_html=True)
            
            run_background = st.checkbox(
                "🔄 Run in background",
                value=False,
                key="run_training_background",
                help="Queue the training job to run in the background. You can switch tabs without losing progress."
            )
            
            if st.button("🚀 Start Training", type="primary", use_container_width=True, key='start_training_btn'):
                    config = {
                        'model_type': selected_model_type,
                        'lstm_units_1': lstm_units_1,
                        'lstm_units_2': lstm_units_2,
                        'dropout_rate': dropout_rate,
                        'epochs': epochs,
                        'batch_size': batch_size,
                        'lookback': lookback
                    }
                    if selected_model_type == 'transformer':
                        config['d_model'] = d_model
                        config['n_heads'] = n_heads
                        config['n_layers'] = n_layers
                        config['ff_dim'] = d_model * 2
                    if selected_model_type == 'ensemble':
                        config['n_estimators'] = n_estimators
                        config['max_depth'] = max_depth
                        config['learning_rate'] = learning_rate
                    
                    # Add advanced options from UI (v1.1.0)
                    config['seed'] = st.session_state.get('adv_seed', 42)
                    config['loss_function'] = st.session_state.get('adv_loss_function', 'mse')
                    
                    # Early stopping config
                    config['early_stopping_config'] = {
                        'enabled': st.session_state.get('adv_early_stopping_enabled', True),
                        'patience': st.session_state.get('adv_early_stopping_patience', 10),
                        'min_delta': 0.0001,
                        'monitor': 'val_loss'
                    }
                    
                    # LR scheduler config
                    config['lr_scheduler_config'] = {
                        'enabled': st.session_state.get('adv_lr_scheduler_enabled', True),
                        'factor': st.session_state.get('adv_lr_scheduler_factor', 0.5),
                        'patience': 5,
                        'min_lr': 1e-5
                    }
                    
                    # RNN advanced params
                    if selected_model_type in ['lstm', 'gru', 'bidirectional_lstm']:
                        config['rnn_gradient_clipnorm'] = st.session_state.get('adv_rnn_gradient_clipnorm', 1.0)
                        config['rnn_weight_decay'] = st.session_state.get('adv_rnn_weight_decay', 0.0)
                        config['rnn_dense_activation'] = st.session_state.get('adv_rnn_dense_activation', 'relu')
                    
                    # XGBoost advanced params
                    if selected_model_type in ['xgboost', 'ensemble']:
                        config['xgboost_subsample'] = st.session_state.get('adv_xgboost_subsample', 0.8)
                        config['xgboost_colsample_bytree'] = st.session_state.get('adv_xgboost_colsample_bytree', 0.8)
                        config['xgboost_reg_lambda'] = st.session_state.get('adv_xgboost_reg_lambda', 1.0)
                    
                    if run_background:
                        from utils.prediction_jobs_db import PredictionJobRepository
                        from utils.dgx_config import enforce_backend_policy
                        
                        ticker = st.session_state.get('ticker', 'UNKNOWN')
                        backend_name = "dgx_local" if selected_backend == ComputeBackend.DGX_LOCAL else "gpu_server" if selected_backend == ComputeBackend.GPU_SERVER else "jetson_thor"
                        enforced_backend = enforce_backend_policy(backend_name)
                        
                        job_id = PredictionJobRepository.create_job(
                            symbol=ticker,
                            model_type=selected_model_type,
                            config=config,
                            owner=current_user.get('email') if current_user else None,
                            backend=enforced_backend
                        )
                        
                        st.success(f"✅ Training job queued! Job ID: **{job_id}**")
                        st.info("📋 The batch worker will process this job in the background. Check the Jobs panel in the sidebar for status.")
                        st.stop()
                    
                    else:
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        nn_animation_placeholder = st.empty()
                        
                        use_remote = selected_backend == ComputeBackend.GPU_SERVER
                        backend_name = "DGX Spark" if selected_backend == ComputeBackend.DGX_LOCAL else "Thor Jetson" if selected_backend == ComputeBackend.THOR_JETSON else "Remote GPU" if use_remote else "Local"
                        
                        import time as time_module
                        training_start_time = time_module.time()
                        
                        if use_remote:
                            with st.spinner("Training model on remote GPU server..."):
                                status_text.text("🌐 Sending training job to remote GPU server...")
                                
                                architecture = nn_viz.get_architecture_from_config(config)
                                training_html = nn_viz.create_animated_training_html(architecture)
                                
                                try:
                                    with nn_animation_placeholder.container():
                                        components.html(training_html, height=600, scrolling=False)
                                    
                                    from utils.remote_compute_client import RemoteComputeClient
                                    remote_client = RemoteComputeClient()
                                    
                                    data_records = df.to_dict(orient='records')
                                    
                                    model_type_for_remote = config.get('model_type')
                                    if not model_type_for_remote:
                                        st.error("Model type is required. Please select a model type.")
                                        st.stop()
                                    
                                    result = remote_client.train_model(
                                        data=data_records,
                                        target_column='Close',
                                        sequence_length=config.get('lookback', 60),
                                        epochs=config.get('epochs', 50),
                                        batch_size=config.get('batch_size', 32),
                                        model_type=model_type_for_remote.upper(),
                                        hidden_units=config.get('lstm_units_1', 128),
                                        dropout=config.get('dropout_rate', 0.2)
                                    )
                                    
                                    if result.get('success'):
                                        st.session_state.trained_model = result.get('model')
                                        st.session_state.training_history = result.get('history', {'loss': [], 'val_loss': []})
                                        st.session_state.model_config = config
                                        st.session_state.training_backend = 'remote'
                                finally:
                                    nn_animation_placeholder.empty()
                        else:
                            with st.spinner("Training model locally... This may take a few minutes."):
                                status_text.text(f"🔧 Training model on {backend_name}...")
                                trainer = get_cached_trainer()
                                
                                architecture = nn_viz.get_architecture_from_config(config)
                                training_html = nn_viz.create_animated_training_html(architecture)
                                
                                try:
                                    with nn_animation_placeholder.container():
                                        components.html(training_html, height=600, scrolling=False)
                                    
                                    model_type = (config.get('model_type') or '').strip().lower()
                                    if model_type == 'xgboost':
                                        result = trainer.train_xgboost_model(df, config, progress_bar, status_text)
                                    else:
                                        result = trainer.train_model(df, config, progress_bar, status_text)
                                finally:
                                    nn_animation_placeholder.empty()
                                
                                if result.get('success', False):
                                    st.session_state.trained_model = result['model']
                                    hist = result.get('history') or {}
                                    if not isinstance(hist, dict):
                                        hist = {}
                                    hist.setdefault('loss', [])
                                    hist.setdefault('val_loss', [])
                                    st.session_state.training_history = hist
                                    st.session_state.model_config = config
                                    st.session_state.scaler = trainer.scaler
                                    st.session_state.training_backend = 'local'
                        
                        training_end_time = time_module.time()
                        training_elapsed = training_end_time - training_start_time
                        
                        if result.get('success', False):
                            st.success("✓ Model trained successfully!")
                            
                            if training_elapsed < 60:
                                training_time_str = f"{training_elapsed:.1f} seconds"
                            elif training_elapsed < 3600:
                                training_time_str = f"{training_elapsed/60:.1f} minutes"
                            else:
                                hours = int(training_elapsed // 3600)
                                mins = int((training_elapsed % 3600) // 60)
                                training_time_str = f"{hours}h {mins}m"
                            
                            backend_label = "Remote GPU" if use_remote else backend_name
                            st.info(f"⏱️ Training time: {training_time_str} on {backend_label}")
                            
                            if result.get('model_type') == 'ensemble' and result.get('weights'):
                                st.markdown("### 🎯 Ensemble Model Breakdown")
                                weights = result.get('weights', {})
                                maes = result.get('maes', {})
                                
                                ens_cols = st.columns(len(weights))
                                for idx, (model_name, weight) in enumerate(weights.items()):
                                    with ens_cols[idx]:
                                        mae_val = maes.get(model_name, 0)
                                        weight_pct = weight * 100
                                        st.metric(
                                            model_name.upper(),
                                            f"{weight_pct:.1f}%",
                                            f"MAE: {mae_val:.4f}",
                                            help=f"Weight in ensemble: {weight_pct:.1f}% (based on inverse MAE)"
                                        )
                                
                                st.info("💡 **Consensus Mode**: Models with lower error get higher voting weight. When all 4 models agree on direction, confidence is highest.")
                            
                            if not use_remote:
                                hist = result.get('history') or {}
                                if isinstance(hist, dict) and hist.get('loss'):
                                    trainer = get_cached_trainer()
                                    col1, col2 = st.columns(2)
                                    with col1:
                                        st.subheader("Training Loss")
                                        fig_loss = trainer.plot_training_history(hist, 'loss')
                                        st.plotly_chart(fig_loss, use_container_width=True)
                                    
                                    with col2:
                                        st.subheader("Validation Loss")
                                        fig_val = trainer.plot_training_history(hist, 'val_loss')
                                        st.plotly_chart(fig_val, use_container_width=True)
                                else:
                                    st.info("No epoch/loss curve for this model type (e.g., XGBoost).")
                                
                                symbol = st.session_state.get('ticker', 'UNKNOWN')
                                
                                if not result or not result.get('success', True):
                                    st.error(result.get('error', 'Training failed'))
                                    st.stop()
                                
                                model_type_check = (config.get('model_type') or '').strip().lower()
                                if model_type_check == 'xgboost' and not hasattr(result.get('model'), 'save_model'):
                                    st.error(f"XGBoost selected but result model is {type(result.get('model')).__name__}")
                                    st.stop()
                                
                                config['model_type'] = result.get('model_type', config.get('model_type'))
                                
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
                                
                                if model_type_check not in ('xgboost', 'random_forest', 'ensemble'):
                                    model_file_name = f"{model_type_check}_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                                    try:
                                        trainer.save_model(result['model'], model_file_name, config)
                                        st.caption(f"Legacy backup: {model_file_name}")
                                    except Exception as e:
                                        st.caption(f"Legacy backup skipped: {e}")
                        else:
                            st.error(f"Training failed: {result.get('error', 'Unknown error')}")
            
            if 'training_history' in st.session_state:
                st.markdown("---")
                st.subheader("📈 Training Metrics")
                
                history = st.session_state.training_history or {}
                loss = history.get('loss', [])
                val_loss = history.get('val_loss', [])
                
                if not loss:
                    st.info("No epoch/loss history available for this model type.")
                else:
                    metrics_df = pd.DataFrame({
                        'Epoch': range(1, len(loss) + 1),
                        'Training Loss': loss,
                        'Validation Loss': val_loss if val_loss else [0] * len(loss)
                    })
                    st.dataframe(metrics_df, use_container_width=True)
            
            st.markdown("---")
            
            try:
                from utils.prediction_jobs_db import PredictionJobRepository, init_database as init_prediction_db
                init_prediction_db()
                
                owner_id = current_user.get('email') if current_user else None
                active_jobs = PredictionJobRepository.get_active_jobs(owner=owner_id)
                recent_jobs = PredictionJobRepository.get_jobs_by_owner(owner_id, limit=5) if owner_id else []
                jobs_available = True
            except Exception as e:
                active_jobs = []
                recent_jobs = []
                jobs_available = False
            
            with st.expander(f"📋 Training Jobs ({len(active_jobs)} active)", expanded=len(active_jobs) > 0):
                if not jobs_available:
                    st.caption("Job tracking is initializing...")
                elif not active_jobs and not recent_jobs:
                    st.info("No training jobs yet. Start training to see job progress here.")
                else:
                    if active_jobs:
                        st.markdown("#### Active Jobs")
                        for job in active_jobs:
                            job_col1, job_col2, job_col3 = st.columns([3, 1, 1])
                            with job_col1:
                                status_emoji = {
                                    'queued': '⏳',
                                    'running': '🔄',
                                    'paused': '⏸️'
                                }.get(job['status'], '❓')
                                
                                st.markdown(f"**{status_emoji} {job['symbol']}** - {job['model_type'].upper()}")
                                
                                progress_pct = job.get('progress_pct', 0) or 0
                                current_epoch = job.get('current_epoch', 0) or 0
                                total_epochs = job.get('total_epochs', 0) or 1
                                
                                st.progress(progress_pct / 100, text=f"Epoch {current_epoch}/{total_epochs}")
                                
                                if job.get('current_loss'):
                                    loss_val = job['current_loss']
                                    val_loss = job.get('current_val_loss', 'N/A')
                                    st.caption(f"Loss: {loss_val:.6f} | Val Loss: {val_loss if val_loss == 'N/A' else f'{val_loss:.6f}'}")
                            
                            with job_col2:
                                try:
                                    if job['status'] == 'running':
                                        if st.button("⏸️ Pause", key=f"pause_{job['id']}", use_container_width=True):
                                            PredictionJobRepository.set_pause_flag(job['id'])
                                            st.rerun()
                                    elif job['status'] == 'paused':
                                        if st.button("▶️ Resume", key=f"resume_{job['id']}", use_container_width=True):
                                            PredictionJobRepository.clear_pause_flag(job['id'])
                                            st.rerun()
                                    else:
                                        st.caption("Queued")
                                except Exception:
                                    st.caption("Error")
                            
                            with job_col3:
                                try:
                                    if st.button("🛑 Cancel", key=f"cancel_{job['id']}", use_container_width=True):
                                        PredictionJobRepository.set_cancel_flag(job['id'])
                                        st.rerun()
                                except Exception:
                                    st.caption("Error")
                            
                            with st.expander(f"View Logs ({job['id']})", expanded=False):
                                try:
                                    logs = PredictionJobRepository.get_logs(job['id'], limit=10)
                                    if logs:
                                        for log in logs:
                                            level_color = {'error': 'red', 'warning': 'orange', 'info': 'blue'}.get(log.get('level', 'info'), 'gray')
                                            st.markdown(f"<span style='color:{level_color};'>[{log.get('timestamp', '')}] {log.get('message', '')}</span>", unsafe_allow_html=True)
                                    else:
                                        st.caption("No logs yet")
                                except Exception:
                                    st.caption("Unable to load logs")
                            
                            st.markdown("---")
                    
                    completed_jobs = [j for j in recent_jobs if j['status'] in ('completed', 'failed', 'cancelled')]
                    if completed_jobs:
                        st.markdown("#### Recent Completed Jobs")
                        for job in completed_jobs[:3]:
                            status_emoji = {
                                'completed': '✅',
                                'failed': '❌',
                                'cancelled': '🚫'
                            }.get(job['status'], '❓')
                            
                            col1, col2 = st.columns([4, 1])
                            with col1:
                                st.markdown(f"{status_emoji} **{job['symbol']}** - {job['model_type'].upper()} ({job['status']})")
                                if job.get('completed_at'):
                                    st.caption(f"Completed: {job['completed_at']}")
                            with col2:
                                if job['status'] == 'completed' and job.get('model_path'):
                                    st.caption("Model saved")
                
                if st.button("🔄 Refresh Jobs", key="refresh_prediction_jobs"):
                    st.rerun()
        
        else:
            st.info("📊 **Ready to train!** Load stock data first using the **Get Data** tab (Alpha Vantage, Kaggle, or CSV upload).")

    elif st.session_state.predictions_subtab == "🔮 Make Predictions":
        if not is_premium_user(current_user):
            render_upgrade_prompt("Price Predictions")
            st.markdown("---")
            st.info("💡 **Free users** can view charts, market data, and basic analysis. Upgrade to generate AI predictions.")
        
        if is_premium_user(current_user):
            st.caption("⚠️ **Disclaimer:** Not financial advice - predictions are for educational purposes only. Do your own research.")
        
        if is_premium_user(current_user) and 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
            df = st.session_state.cleaned_df
            
            from utils.compute_orchestrator import get_orchestrator, ComputeBackend, TaskType
            orchestrator = get_orchestrator()
            
            st.markdown("### ⚙️ Prediction Settings")
            
            if DGX_ONLY:
                pred_backend_options = {
                    'auto': '🔄 Auto (Local DGX)',
                    'dgx_local': '⚡ DGX Spark (Local)'
                }
            else:
                pred_backend_options = {
                    'auto': '🔄 Auto (Best Available)',
                    'dgx_local': '⚡ DGX Spark (Local)',
                    'thor_jetson': '🤖 Thor Jetson',
                    'gpu_server': '🖥️ Remote GPU Server'
                }
            
            backend_col1, backend_col2 = st.columns([1, 2])
            with backend_col1:
                selected_pred_backend = st.selectbox(
                    "Compute Backend",
                    options=list(pred_backend_options.keys()),
                    format_func=lambda x: pred_backend_options.get(x, x),
                    help="Select where to run predictions: Local DGX, Thor Jetson, or Remote GPU Server",
                    key="prediction_compute_backend"
                )
            
            with backend_col2:
                backend_status_map = {
                    'auto': 'System will auto-select the best available backend',
                    'dgx_local': 'Running on local DGX Spark GPU',
                    'thor_jetson': 'Running on Thor Jetson device',
                    'gpu_server': 'Running on remote GPU server'
                }
                st.caption(f"💡 {backend_status_map.get(selected_pred_backend, '')}")
            
            st.markdown("")
            
            col1, col2 = st.columns(2)
            
            valid_data_ranges = [
                "Last Week",
                "Last 2 Weeks",
                "Last 30 Days",
                "Last 60 Days",
                "Last 100 Days",
                "Last 200 Days",
                "Custom..."
            ]
            if 'prediction_data_range' in st.session_state and st.session_state.prediction_data_range not in valid_data_ranges:
                st.session_state.prediction_data_range = "Last 200 Days"
            
            with col1:
                data_range = st.selectbox(
                    "📅 Data Range",
                    valid_data_ranges,
                    index=5,
                    help="Select how much historical data to use. Use 'Custom...' for ranges beyond 200 days.",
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
                
                custom_days_insufficient = False
                if data_range == "Custom...":
                    custom_days = st.number_input(
                        "Enter custom number of days",
                        min_value=30,
                        max_value=5000,
                        value=st.session_state.get('custom_prediction_days', 365),
                        step=30,
                        help="Enter the number of historical days to use for prediction",
                        key='custom_prediction_days'
                    )
                    num_days = custom_days
                    
                    available_days = len(df)
                    if num_days > available_days:
                        st.error(f"⚠️ **Insufficient Data:** Your dataset only has {available_days} days. You selected {num_days} days.")
                        st.info(f"📋 **Note:** To use {num_days} days, your dataset must have at least {num_days} days of historical data. Either reduce the custom days or load a larger dataset.")
                        custom_days_insufficient = True
                else:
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
                multi_run_enabled = st.checkbox(
                    "🔁 Multi-run (K seeds)",
                    value=False,
                    help="Run training K times with different random seeds to measure training instability. Multiplies compute time by K.",
                    key='multi_run_enabled_checkbox'
                )
            
            if multi_run_enabled:
                mr_col1, mr_col2 = st.columns(2)
                with mr_col1:
                    multi_run_k = st.slider(
                        "K (number of runs)",
                        min_value=2,
                        max_value=5,
                        value=3,
                        step=1,
                        help="Number of training runs with different seeds. 3-5 recommended.",
                        key='multi_run_k_slider'
                    )
                with mr_col2:
                    seed_base = st.number_input(
                        "Seed Base",
                        min_value=0,
                        max_value=9999,
                        value=42,
                        step=1,
                        help="Base seed for reproducibility. Each run uses seed_base + i.",
                        key='seed_base_input'
                    )
                st.warning(f"⚠️ Multi-run will train {multi_run_k}x locally, multiplying compute time by {multi_run_k}. Remote backends not supported for multi-run.")
            else:
                multi_run_k = 1
                seed_base = 42
            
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
            
            current_model_type = (st.session_state.get('model_config', {}) or {}).get('model_type', '').lower()
            xgboost_blocked = current_model_type == 'xgboost'
            
            if xgboost_blocked:
                st.warning("XGBoost is currently supported for Ensemble and Batch Lab only. The Monte Carlo uncertainty pipeline is optimized for neural models (LSTM/GRU/BiLSTM).")
            
            if st.button("🔮 Generate Predictions", type="primary", use_container_width=True, key='generate_predictions_btn', disabled=custom_days_insufficient or xgboost_blocked):
                if custom_days_insufficient:
                    st.error("❌ Cannot generate predictions - insufficient data for the selected custom range.")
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
                        
                        from utils.nn_visualizer import NeuralNetworkVisualizer
                        import streamlit.components.v1 as components
                        import time as time_module
                        
                        nn_viz = NeuralNetworkVisualizer()
                        model_config = st.session_state.get('model_config', {})
                        architecture = nn_viz.get_architecture_from_config(model_config)
                        prediction_html = nn_viz.create_animated_prediction_html(architecture, days_ahead=prediction_horizon)
                        
                        with nn_prediction_placeholder:
                            components.html(prediction_html, height=600, scrolling=False)
                        
                        predictor = get_cached_predictor()
                        prediction_start_time = time_module.time()
                        
                        try:
                            scaler = st.session_state.get('scaler', None)
                            
                            if multi_run_enabled and multi_run_k > 1:
                                from utils.seed import set_global_seed, aggregate_runs
                                
                                status_text.text(f"🔁 Multi-run: Training {multi_run_k} times with different seeds...")
                                run_outputs = []
                                trainer = get_cached_trainer()
                                
                                for run_i in range(multi_run_k):
                                    seed = seed_base + run_i
                                    set_global_seed(seed)
                                    
                                    status_text.text(f"🔁 Multi-run {run_i+1}/{multi_run_k}: Training with seed {seed}...")
                                    progress_bar.progress((run_i / multi_run_k) * 0.5)
                                    
                                    run_result = trainer.train_model(df_filtered, model_config, None, None)
                                    
                                    if run_result.get('success', False):
                                        run_model = run_result['model']
                                        run_scaler = trainer.scaler
                                        
                                        status_text.text(f"🔁 Multi-run {run_i+1}/{multi_run_k}: Generating predictions...")
                                        progress_bar.progress(((run_i + 0.5) / multi_run_k) * 0.5 + 0.5)
                                        
                                        run_predictions = predictor.predict(
                                            run_model,
                                            df_filtered,
                                            model_config,
                                            scaler=run_scaler,
                                            days_ahead=prediction_horizon,
                                            mc_samples=mc_samples,
                                            progress_callback=None
                                        )
                                        
                                        if isinstance(run_predictions, dict) and 'predictions_df' in run_predictions:
                                            run_predictions = run_predictions['predictions_df']
                                        
                                        if hasattr(run_predictions, 'columns') and 'predicted_price' in run_predictions.columns:
                                            run_outputs.append({'df': run_predictions, 'seed': seed})
                                
                                if run_outputs:
                                    aggregated = aggregate_runs(run_outputs)
                                    predictions = aggregated['predictions_df']
                                    st.session_state.multi_run_metadata = {
                                        'multi_run_k': multi_run_k,
                                        'seed_base': seed_base,
                                        'seeds_used': aggregated['seeds_used'],
                                        'within_run_std': aggregated['within_run_std'],
                                        'between_run_std': aggregated['between_run_std'],
                                        'total_std': aggregated['total_std']
                                    }
                                else:
                                    predictions = None
                            else:
                                status_text.text(f"🔄 Generating predictions with {mc_samples} Monte Carlo samples...")
                                predictions = predictor.predict(
                                    st.session_state.trained_model,
                                    df_filtered,
                                    st.session_state.get('model_config', {}),
                                    scaler=scaler,
                                    days_ahead=prediction_horizon,
                                    mc_samples=mc_samples,
                                    progress_callback=lambda p: progress_bar.progress(p / 100)
                                )
                                st.session_state.multi_run_metadata = None
                        finally:
                            nn_prediction_placeholder.empty()
                        
                        prediction_end_time = time_module.time()
                        prediction_elapsed = prediction_end_time - prediction_start_time
                        
                        progress_bar.progress(1.0)
                        status_text.text("✅ Predictions complete!")
                        
                        # Handle both dict and DataFrame returns from predictor
                        # Remote prediction returns dict with 'predictions_df' key
                        if isinstance(predictions, dict) and 'predictions_df' in predictions:
                            predictions = predictions['predictions_df']
                        
                        # Validate the predictions DataFrame
                        predictions_valid = False
                        if hasattr(predictions, 'columns') and len(predictions) > 0:
                            if 'predicted_price' in predictions.columns:
                                predictions_valid = True
                        
                        if not predictions_valid:
                            st.error("⚠️ Prediction generation failed. The model encountered an error. Please try with fewer Monte Carlo samples or a shorter prediction horizon.")
                        else:
                            st.session_state.predictions = predictions
                            
                            st.success("✓ Predictions generated!")
                            
                            try:
                                from utils.prediction_tracker_db import log_prediction_run
                                
                                alpha = st.session_state.get('alpha_data', {})
                                symbol = alpha.get('symbol', '') or st.session_state.get('ticker_symbol', 'Unknown')
                                model_config = st.session_state.get('model_config', {})
                                model_type = model_config.get('model_type', 'lstm')
                                
                                if 'predicted_price' in predictions.columns:
                                    pred_prices = predictions['predicted_price'].tolist()
                                    pred_dates = predictions.index.strftime('%Y-%m-%d').tolist() if hasattr(predictions.index, 'strftime') else [str(d) for d in predictions.index]
                                    
                                    current_close = df_filtered['close'].iloc[-1] if 'close' in df_filtered.columns else None
                                    
                                    quantiles = None
                                    if 'uncertainty' in predictions.columns:
                                        uncertainties = predictions['uncertainty'].tolist()
                                        quantiles = {
                                            'p10': [p - u for p, u in zip(pred_prices, uncertainties)],
                                            'p50': pred_prices,
                                            'p90': [p + u for p, u in zip(pred_prices, uncertainties)]
                                        }
                                    
                                    forecast_days = len(pred_prices)
                                    horizons = ['1D']
                                    if forecast_days >= 5:
                                        horizons.append('5D')
                                    if forecast_days >= 10:
                                        horizons.append('10D')
                                    if forecast_days >= 20:
                                        horizons.append('20D')
                                    
                                    log_prediction_run(
                                        symbol=symbol,
                                        model_type=model_type,
                                        config=model_config,
                                        predictions=pred_prices,
                                        prediction_dates=pred_dates,
                                        y0=current_close,
                                        current_price=current_close,
                                        horizons=horizons,
                                        quantiles=quantiles,
                                        tags=['single', model_type],
                                        source='single'
                                    )
                            except Exception as e:
                                pass
                            
                            if prediction_elapsed < 60:
                                prediction_time_str = f"{prediction_elapsed:.1f} seconds"
                            elif prediction_elapsed < 3600:
                                prediction_time_str = f"{prediction_elapsed/60:.1f} minutes"
                            else:
                                hours = int(prediction_elapsed // 3600)
                                mins = int((prediction_elapsed % 3600) // 60)
                                prediction_time_str = f"{hours}h {mins}m"
                            
                            st.info(f"⏱️ Prediction time: {prediction_time_str}")
                            
                            latest = predictions.iloc[-1]
                            price_min = latest['predicted_price'] - latest['uncertainty']
                            price_max = latest['predicted_price'] + latest['uncertainty']
                            
                            # Get current close price from original data (predictions may not have 'close' column for remote/ensemble)
                            current_close = df_filtered['close'].iloc[-1] if 'close' in df_filtered.columns else latest.get('close', latest['predicted_price'])
                            
                            st.markdown("### 🎯 Main Price Target")
                            col1, col2 = st.columns([1, 1])
                            with col1:
                                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                st.metric("Target Price", f"${latest['predicted_price']:.2f}", 
                                         f"{((latest['predicted_price'] - current_close) / current_close * 100):+.2f}%")
                                st.markdown('</div>', unsafe_allow_html=True)
                            
                            with col2:
                                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                st.markdown(f"**Price Range:** ${price_min:.2f} - ${price_max:.2f}")
                                st.markdown(f"**Confidence:** ±${latest['uncertainty']:.2f}")
                                st.markdown('</div>', unsafe_allow_html=True)
                            
                            # Display consensus score for ensemble models
                            if 'consensus_score' in predictions.columns:
                                latest_consensus = latest.get('consensus_score', 1.0)
                                avg_consensus = predictions['consensus_score'].mean()
                                
                                st.markdown("### 🤝 Model Consensus")
                                cons_col1, cons_col2, cons_col3 = st.columns(3)
                                
                                with cons_col1:
                                    # Convert consensus to interpretable format
                                    if latest_consensus >= 0.75:
                                        consensus_label = "Strong Agreement"
                                        consensus_color = "🟢"
                                    elif latest_consensus >= 0.5:
                                        consensus_label = "Moderate Agreement"
                                        consensus_color = "🟡"
                                    else:
                                        consensus_label = "Mixed Signals"
                                        consensus_color = "🔴"
                                    
                                    st.metric(
                                        "Latest Consensus",
                                        f"{latest_consensus*100:.0f}%",
                                        consensus_label
                                    )
                                
                                with cons_col2:
                                    st.metric(
                                        "Average Consensus",
                                        f"{avg_consensus*100:.0f}%",
                                        help="How often models agreed on direction throughout the prediction period"
                                    )
                                
                                with cons_col3:
                                    # Show individual predictions if available
                                    if 'individual_predictions' in predictions.columns:
                                        latest_individual = latest.get('individual_predictions', {})
                                        if isinstance(latest_individual, dict) and latest_individual:
                                            st.markdown("**Model Predictions:**")
                                            for m_name, m_pred in latest_individual.items():
                                                st.caption(f"{m_name.upper()}: ${m_pred:.2f}")
                                
                                st.info(f"{consensus_color} **Interpretation**: {consensus_label} - " + 
                                       ("All models agree on price direction, high confidence signal." if latest_consensus >= 0.75 else
                                        "Models show some disagreement, consider additional analysis." if latest_consensus >= 0.5 else
                                        "Models disagree significantly, treat prediction with caution."))
                            
                            st.markdown("---")
                            st.markdown("### 📊 Detailed Metrics")
                            
                            metrics = predictor.calculate_metrics(predictions, actual_data=df_filtered)
                            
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
                            
                            # Use current_close defined earlier (from df_filtered, not predictions)
                            predicted_price = latest['predicted_price']
                            price_change_pct_calc = ((predicted_price - current_close) / current_close) * 100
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
                                st.metric("Current Price", f"${current_close:.2f}")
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
                                    if not future_data.get('beats_baseline', True):
                                        st.warning(f"⚠️ {future_data.get('baseline_warning', 'Forecast shows minimal deviation from baseline')}")
                                    
                                    last_date = predictions['date'].iloc[-1] if 'date' in predictions.columns else None
                                    forecast_fig = predictor.plot_future_forecast(predictions, last_date)
                                    
                                    if forecast_fig:
                                        st.plotly_chart(forecast_fig, use_container_width=True)
                                        
                                        st.markdown("### 📈 Future Price Targets")
                                        forecast_df = pd.DataFrame({
                                            'Day': range(1, len(future_data['predictions']) + 1),
                                            'Predicted Price': [f"${p:.2f}" for p in future_data['predictions']],
                                            'Uncertainty': [f"±${u:.2f}" for u in future_data['uncertainties']]
                                        })
                                        st.dataframe(forecast_df, use_container_width=True)
                                        
                                        final_forecast = future_data['predictions'][-1]
                                        current_price = predictions['close'].iloc[-1]
                                        price_change_pct = ((final_forecast - current_price) / current_price) * 100
                                        
                                        st.info(f"📊 **{prediction_horizon}-Day Forecast Summary:** "
                                               f"Starting at ${current_price:.2f}, "
                                               f"predicted to reach ${final_forecast:.2f} "
                                               f"({price_change_pct:+.2f}%) in {prediction_horizon} days.")
                                
                                st.markdown("---")
                            
                            st.subheader("📊 Historical Predictions vs Actual")
                            
                            fig = predictor.plot_predictions(predictions, actual_data=df_filtered)
                            st.plotly_chart(fig, use_container_width=True)
                            
                            st.markdown("---")
                            st.subheader("📋 Prediction Details")
                            st.dataframe(predictions.tail(20), use_container_width=True)
                            
                            csv = predictions.to_csv(index=False)
                            st.download_button(
                                label="💾 Download Predictions",
                                data=csv,
                                file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                mime="text/csv"
                            )
            
            st.markdown("---")
            display_backend_name = pred_backend_options.get(st.session_state.get('prediction_compute_backend', 'auto'), '🔄 Auto')
            st.caption(f"🖥️ Compute: **{display_backend_name}** | ⚠️ Not financial advice - for educational purposes only")
        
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
                        use_container_width=True,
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
                            
                            st.plotly_chart(forecast_fig, use_container_width=True)
                        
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
                        use_container_width=True
                    )
                
                with col2:
                    import json
                    json_data = json.dumps(filtered_history, indent=2, default=str)
                    st.download_button(
                        label="📋 Download as JSON",
                        data=json_data,
                        file_name=f"prediction_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json",
                        use_container_width=True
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
                    st.dataframe(compare_df[available_cols], use_container_width=True)
                    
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
    
    elif st.session_state.predictions_subtab == "📊 Tracker":
        st.subheader("📊 Prediction Tracker")
        st.caption("Track model predictions over time and measure accuracy against actual prices")
        
        from utils.prediction_tracker_db import PredictionTrackerRepository, init_database as init_tracker_db
        
        try:
            init_tracker_db()
        except Exception:
            pass
        
        tracker_col_filters, tracker_col_stats = st.columns([3, 1])
        
        with tracker_col_filters:
            filter_col1, filter_col2, filter_col3 = st.columns([1, 1, 1])
            with filter_col1:
                tracker_symbol_filter = st.text_input(
                    "Filter by Symbol",
                    value="",
                    placeholder="e.g., AAPL",
                    key="tracker_symbol_filter"
                )
            with filter_col2:
                tracker_model_filter = st.selectbox(
                    "Filter by Model",
                    ["All Models", "lstm", "gru", "bidirectional_lstm", "xgboost", "random_forest", "ensemble", "transformer"],
                    key="tracker_model_filter"
                )
            with filter_col3:
                tracker_source_filter = st.selectbox(
                    "Source",
                    ["All Sources", "batch", "single"],
                    format_func=lambda x: "📦 Batch" if x == "batch" else "🎯 Single" if x == "single" else "All Sources",
                    key="tracker_source_filter"
                )
            
            filter_col4, _ = st.columns([1, 2])
            with filter_col4:
                tracker_status_filter = st.selectbox(
                    "Settlement Status",
                    ["All", "Pending", "Partially Settled", "Fully Settled"],
                    key="tracker_status_filter"
                )
        
        with tracker_col_stats:
            st.metric("Total Runs", "0", help="Total prediction runs tracked")
        
        symbol_filter = tracker_symbol_filter.upper().strip() if tracker_symbol_filter else None
        model_filter = tracker_model_filter if tracker_model_filter != "All Models" else None
        source_filter = tracker_source_filter if tracker_source_filter != "All Sources" else None
        
        runs = PredictionTrackerRepository.get_recent_runs(
            limit=100,
            symbol=symbol_filter,
            model_type=model_filter,
            source=source_filter
        )
        
        if tracker_status_filter == "Pending":
            runs = [r for r in runs if not r.get('settlements') or len([s for s in r.get('settlements', []) if s.get('status') == 'settled']) == 0]
        elif tracker_status_filter == "Partially Settled":
            runs = [r for r in runs if r.get('settlements') and 0 < len([s for s in r.get('settlements', []) if s.get('status') == 'settled']) < len(r.get('settlements', []))]
        elif tracker_status_filter == "Fully Settled":
            runs = [r for r in runs if r.get('settlements') and len([s for s in r.get('settlements', []) if s.get('status') == 'settled']) == len(r.get('settlements', []))]
        
        with tracker_col_stats:
            st.metric("Total Runs", len(runs), help="Filtered prediction runs")
        
        tracker_left, tracker_center, tracker_right = st.columns([1, 2, 1])
        
        with tracker_left:
            st.markdown("### 📋 Prediction Runs")
            st.markdown("""
            <style>
            .tracker-run-card {
                background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
                border: 1px solid #0f3460;
                border-radius: 8px;
                padding: 12px;
                margin-bottom: 8px;
                cursor: pointer;
                transition: all 0.2s ease;
            }
            .tracker-run-card:hover {
                border-color: #00d9ff;
                box-shadow: 0 0 10px rgba(0, 217, 255, 0.3);
            }
            .tracker-run-card.selected {
                border-color: #00d9ff;
                background: linear-gradient(135deg, #0f3460 0%, #1a1a2e 100%);
            }
            .run-symbol {
                font-size: 1.2em;
                font-weight: bold;
                color: #00d9ff;
            }
            .run-model {
                color: #888;
                font-size: 0.85em;
            }
            .run-date {
                color: #666;
                font-size: 0.75em;
            }
            .settlement-badge {
                display: inline-block;
                padding: 2px 6px;
                border-radius: 4px;
                font-size: 0.7em;
                margin-left: 4px;
            }
            .badge-pending { background: #ff9800; color: #000; }
            .badge-partial { background: #2196f3; color: #fff; }
            .badge-settled { background: #4caf50; color: #fff; }
            .source-badge { display: inline-block; padding: 1px 5px; border-radius: 3px; font-size: 0.65em; margin-left: 4px; }
            .source-batch { background: #9c27b0; color: #fff; }
            .source-single { background: #ff5722; color: #fff; }
            </style>
            """, unsafe_allow_html=True)
            
            if 'selected_tracker_run' not in st.session_state:
                st.session_state.selected_tracker_run = None
            
            if not runs:
                st.info("No prediction runs found. Train models in the 'Train Model' tab to start tracking predictions.")
            else:
                for run in runs[:20]:
                    run_id = run.get('run_id', 'unknown')
                    symbol = run.get('symbol', 'N/A')
                    model_type = run.get('model_type', 'unknown')
                    created_at = run.get('created_at', '')
                    source = run.get('source', 'batch')
                    settlements = run.get('settlements', [])
                    settled_count = len([s for s in settlements if s.get('status') == 'settled'])
                    total_horizons = len(settlements)
                    
                    if total_horizons == 0:
                        badge_class = "badge-pending"
                        badge_text = "Pending"
                    elif settled_count == total_horizons:
                        badge_class = "badge-settled"
                        badge_text = f"Settled ({settled_count}/{total_horizons})"
                    else:
                        badge_class = "badge-partial"
                        badge_text = f"Partial ({settled_count}/{total_horizons})"
                    
                    direction = run.get('direction', 'neutral')
                    direction_icon = "🟢" if direction == 'bullish' else "🔴" if direction == 'bearish' else "⚪"
                    
                    date_display = ""
                    if created_at:
                        try:
                            from datetime import datetime as dt
                            parsed = dt.fromisoformat(created_at.replace('Z', '+00:00'))
                            date_display = parsed.strftime("%b %d, %H:%M")
                        except:
                            date_display = created_at[:16]
                    
                    is_selected = st.session_state.selected_tracker_run == run_id
                    
                    source_icon = "📦" if source == 'batch' else "🎯"
                    btn_label = f"{direction_icon} {symbol} | {model_type.upper()}"
                    if st.button(btn_label, key=f"tracker_run_{run_id}", use_container_width=True):
                        st.session_state.selected_tracker_run = run_id
                        st.rerun()
                    
                    source_label = "Batch" if source == 'batch' else "Single"
                    st.caption(f"{source_icon} {source_label} | {date_display} | {badge_text}")
        
        with tracker_center:
            st.markdown("### 📈 Prediction vs Actual")
            
            selected_run_id = st.session_state.get('selected_tracker_run')
            
            if selected_run_id:
                selected_run = next((r for r in runs if r.get('run_id') == selected_run_id), None)
                
                if selected_run:
                    import plotly.graph_objects as go
                    from plotly.subplots import make_subplots
                    
                    predictions = selected_run.get('predictions', [])
                    prediction_dates = selected_run.get('prediction_dates', [])
                    y0 = selected_run.get('y0', 0)
                    settlements = selected_run.get('settlements', [])
                    
                    fig = go.Figure()
                    
                    if predictions and prediction_dates:
                        p10_values = selected_run.get('p10', [])
                        p90_values = selected_run.get('p90', [])
                        has_uncertainty = p10_values and p90_values and any(v is not None for v in p10_values)
                        
                        if has_uncertainty:
                            p10_clean = [v if v is not None else predictions[i] for i, v in enumerate(p10_values)]
                            p90_clean = [v if v is not None else predictions[i] for i, v in enumerate(p90_values)]
                            
                            fig.add_trace(go.Scatter(
                                x=prediction_dates + prediction_dates[::-1],
                                y=p90_clean + p10_clean[::-1],
                                fill='toself',
                                fillcolor='rgba(0, 217, 255, 0.15)',
                                line=dict(color='rgba(0, 217, 255, 0.3)', width=1),
                                name='90% Confidence',
                                hoverinfo='skip',
                                showlegend=True
                            ))
                        
                        fig.add_trace(go.Scatter(
                            x=prediction_dates,
                            y=predictions,
                            mode='lines+markers',
                            name='Predicted',
                            line=dict(color='#00d9ff', width=2),
                            marker=dict(size=8, symbol='circle')
                        ))
                        
                        if y0:
                            from datetime import datetime as dt, timedelta
                            try:
                                first_pred_date = dt.fromisoformat(prediction_dates[0].replace('Z', '+00:00'))
                                base_date = (first_pred_date - timedelta(days=1)).isoformat()
                                
                                fig.add_trace(go.Scatter(
                                    x=[base_date] + prediction_dates,
                                    y=[y0] + predictions,
                                    mode='lines',
                                    name='Prediction Path',
                                    line=dict(color='#00d9ff', width=1, dash='dot'),
                                    showlegend=False
                                ))
                            except:
                                pass
                        
                        actual_dates = []
                        actual_prices = []
                        for s in settlements:
                            if s.get('status') == 'settled' and s.get('actual_price'):
                                actual_dates.append(s.get('target_date'))
                                actual_prices.append(s.get('actual_price'))
                        
                        if actual_dates and actual_prices:
                            fig.add_trace(go.Scatter(
                                x=actual_dates,
                                y=actual_prices,
                                mode='lines+markers',
                                name='Actual',
                                line=dict(color='#ff6b6b', width=2),
                                marker=dict(size=8, symbol='diamond')
                            ))
                        
                        for s in settlements:
                            target_date = s.get('target_date')
                            horizon = s.get('horizon', '')
                            status = s.get('status', 'pending')
                            actual_price = s.get('actual_price')
                            pct_err = s.get('pct_err')
                            direction_ok = s.get('direction_ok')
                            
                            if status == 'settled':
                                if direction_ok:
                                    marker_color = '#4caf50'
                                else:
                                    marker_color = '#f44336'
                            else:
                                marker_color = '#ff9800'
                            marker_symbol = 'star' if status == 'settled' else 'circle-open'
                            
                            pred_idx = None
                            horizon_days = int(horizon.replace('D', '')) if horizon.endswith('D') else 1
                            if horizon_days <= len(predictions):
                                pred_idx = horizon_days - 1
                            
                            if pred_idx is not None and pred_idx < len(predictions):
                                predicted_price = predictions[pred_idx]
                                
                                if status == 'settled' and actual_price:
                                    fig.add_trace(go.Scatter(
                                        x=[prediction_dates[pred_idx], prediction_dates[pred_idx]],
                                        y=[predicted_price, actual_price],
                                        mode='lines',
                                        line=dict(color='rgba(255, 107, 107, 0.5)', width=2, dash='dash'),
                                        showlegend=False,
                                        hoverinfo='skip'
                                    ))
                                    
                                    error_label = f"{horizon}: {pct_err:+.1f}%" if pct_err else f"{horizon}"
                                    fig.add_trace(go.Scatter(
                                        x=[prediction_dates[pred_idx]],
                                        y=[actual_price],
                                        mode='markers+text',
                                        name=f'{horizon} Actual',
                                        marker=dict(size=10, color='#ff6b6b', symbol='diamond'),
                                        text=[error_label],
                                        textposition='top right',
                                        textfont=dict(size=10, color='#ff6b6b'),
                                        showlegend=False,
                                        hovertemplate=f'{horizon} Actual: %{{y:.2f}}<br>Error: {pct_err:+.1f}%<extra></extra>' if pct_err else f'{horizon} Actual: %{{y:.2f}}<extra></extra>'
                                    ))
                                
                                fig.add_trace(go.Scatter(
                                    x=[prediction_dates[pred_idx]],
                                    y=[predicted_price],
                                    mode='markers',
                                    name=f'{horizon} Target',
                                    marker=dict(size=12, color=marker_color, symbol=marker_symbol, line=dict(width=2, color='white')),
                                    showlegend=False,
                                    hovertemplate=f'{horizon} Predicted: %{{y:.2f}}<extra></extra>'
                                ))
                    
                    fig.update_layout(
                        template='plotly_dark',
                        paper_bgcolor='rgba(26, 26, 46, 0.9)',
                        plot_bgcolor='rgba(15, 52, 96, 0.5)',
                        margin=dict(l=50, r=50, t=50, b=50),
                        height=400,
                        legend=dict(
                            orientation='h',
                            yanchor='bottom',
                            y=1.02,
                            xanchor='right',
                            x=1
                        ),
                        xaxis=dict(
                            title='Date',
                            gridcolor='rgba(255,255,255,0.1)',
                            showgrid=True
                        ),
                        yaxis=dict(
                            title='Price ($)',
                            gridcolor='rgba(255,255,255,0.1)',
                            showgrid=True
                        ),
                        title=dict(
                            text=f"{selected_run.get('symbol', 'N/A')} - {selected_run.get('model_type', '').upper()} Prediction",
                            font=dict(size=16)
                        )
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Select a prediction run from the left panel to view the chart")
            else:
                st.info("Select a prediction run from the left panel to view the chart")
                
                st.markdown("""
                #### How Prediction Tracking Works
                
                1. **Train a model** in the Train Model tab
                2. **Predictions are logged** automatically with settlement horizons (1D, 5D, 10D, 20D)
                3. **Settlement worker** runs every 5 minutes to check if target dates have passed
                4. **Actual prices** are fetched and compared against predictions
                5. **Metrics** (absolute error, percentage error, direction accuracy) are calculated
                """)
        
        with tracker_right:
            st.markdown("### 📋 Run Details")
            
            selected_run_id = st.session_state.get('selected_tracker_run')
            
            if selected_run_id:
                selected_run = next((r for r in runs if r.get('run_id') == selected_run_id), None)
                
                if selected_run:
                    st.markdown(f"**Symbol:** {selected_run.get('symbol', 'N/A')}")
                    st.markdown(f"**Model:** {selected_run.get('model_type', 'N/A').upper()}")
                    st.markdown(f"**Created:** {selected_run.get('created_at', 'N/A')[:16]}")
                    st.markdown(f"**Y0 (Base Price):** ${selected_run.get('y0', 0):.2f}")
                    
                    predictions = selected_run.get('predictions', [])
                    if predictions:
                        st.markdown(f"**Forecast Days:** {len(predictions)}")
                        st.markdown(f"**Final Prediction:** ${predictions[-1]:.2f}")
                        
                        y0 = selected_run.get('y0', predictions[0])
                        if y0 > 0:
                            change_pct = ((predictions[-1] - y0) / y0) * 100
                            change_color = "green" if change_pct > 0 else "red"
                            st.markdown(f"**Predicted Change:** <span style='color:{change_color}'>{change_pct:+.2f}%</span>", unsafe_allow_html=True)
                    
                    st.markdown("---")
                    st.markdown("#### Settlement Status")
                    
                    settlements = selected_run.get('settlements', [])
                    if settlements:
                        for s in settlements:
                            horizon = s.get('horizon', 'N/A')
                            status = s.get('status', 'pending')
                            target_date = s.get('target_date', 'N/A')
                            
                            if status == 'settled':
                                actual = s.get('actual_price', 0)
                                pct_err = s.get('pct_err', 0)
                                direction_ok = s.get('direction_ok', False)
                                
                                dir_icon = "✅" if direction_ok else "❌"
                                err_color = "green" if abs(pct_err) < 2 else "orange" if abs(pct_err) < 5 else "red"
                                
                                st.markdown(f"""
                                **{horizon}** {dir_icon}  
                                Target: {target_date[:10]}  
                                Actual: ${actual:.2f}  
                                Error: <span style='color:{err_color}'>{pct_err:+.2f}%</span>
                                """, unsafe_allow_html=True)
                            else:
                                st.markdown(f"""
                                **{horizon}** ⏳  
                                Target: {target_date[:10]}  
                                Status: Pending
                                """)
                    else:
                        st.info("No settlement horizons configured")
                    
                    st.markdown("---")
                    st.markdown("#### Configuration")
                    
                    config = selected_run.get('config', {})
                    if config:
                        with st.expander("View Parameters", expanded=False):
                            import json
                            st.json(config)
            else:
                st.info("Select a run to view details")
        
        st.markdown("---")
        
        st.subheader("📊 Performance Scoreboard")
        
        stats = PredictionTrackerRepository.get_stats()
        
        perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)
        
        with perf_col1:
            st.metric(
                "Total Runs",
                stats.get('total_runs', 0),
                help="Total prediction runs tracked"
            )
        
        with perf_col2:
            settled = stats.get('settled_count', 0)
            pending = stats.get('pending_settlement', 0)
            st.metric(
                "Settled / Pending",
                f"{settled} / {pending}",
                help="Settled settlement points vs pending"
            )
        
        with perf_col3:
            direction_acc = stats.get('overall_direction_accuracy')
            if direction_acc is not None:
                acc_pct = direction_acc * 100
                acc_color = "normal" if acc_pct >= 50 else "inverse"
                st.metric(
                    "Direction Accuracy",
                    f"{acc_pct:.1f}%",
                    help="Percentage of predictions that correctly predicted price direction"
                )
            else:
                st.metric("Direction Accuracy", "N/A", help="No settled predictions yet")
        
        with perf_col4:
            st.metric(
                "Tracked Symbols",
                stats.get('unique_symbols', 0),
                help="Number of unique symbols with predictions"
            )
        
        model_perf_col1, model_perf_col2 = st.columns([1, 1])
        
        with model_perf_col1:
            st.markdown("#### Model Comparison")
            
            from utils.prediction_tracker_db import get_connection as get_tracker_connection
            
            try:
                with get_tracker_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute("""
                        SELECT 
                            r.model_type,
                            COUNT(DISTINCT r.id) as run_count,
                            COUNT(s.id) as total_settlements,
                            SUM(CASE WHEN s.y_actual IS NOT NULL THEN 1 ELSE 0 END) as settled_count,
                            AVG(CASE WHEN s.direction_ok = 1 THEN 1.0 WHEN s.direction_ok = 0 THEN 0.0 ELSE NULL END) as direction_accuracy,
                            AVG(ABS(s.pct_err)) as avg_abs_pct_err
                        FROM prediction_runs r
                        LEFT JOIN prediction_settlements s ON r.id = s.run_id
                        GROUP BY r.model_type
                        ORDER BY run_count DESC
                    """)
                    
                    model_stats = cursor.fetchall()
                    
                    if model_stats:
                        import pandas as pd
                        model_df = pd.DataFrame([dict(row) for row in model_stats])
                        
                        model_df['direction_accuracy'] = model_df['direction_accuracy'].apply(
                            lambda x: f"{x*100:.1f}%" if x is not None else "N/A"
                        )
                        model_df['avg_abs_pct_err'] = model_df['avg_abs_pct_err'].apply(
                            lambda x: f"{x:.2f}%" if x is not None else "N/A"
                        )
                        
                        model_df.columns = ['Model', 'Runs', 'Settlements', 'Settled', 'Dir. Accuracy', 'Avg. Error']
                        
                        st.dataframe(model_df, use_container_width=True, hide_index=True)
                    else:
                        st.info("No model performance data available yet")
            except Exception as e:
                st.info("Model comparison data not available")
        
        with model_perf_col2:
            st.markdown("#### Top Performers by Direction Accuracy")
            
            try:
                with get_tracker_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute("""
                        SELECT 
                            r.symbol,
                            r.model_type,
                            COUNT(s.id) as settlements,
                            AVG(CASE WHEN s.direction_ok = 1 THEN 1.0 ELSE 0.0 END) as direction_accuracy,
                            AVG(ABS(s.pct_err)) as avg_abs_pct_err
                        FROM prediction_runs r
                        JOIN prediction_settlements s ON r.id = s.run_id
                        WHERE s.y_actual IS NOT NULL
                        GROUP BY r.symbol, r.model_type
                        HAVING COUNT(s.id) >= 2
                        ORDER BY direction_accuracy DESC, avg_abs_pct_err ASC
                        LIMIT 10
                    """)
                    
                    top_performers = cursor.fetchall()
                    
                    if top_performers:
                        import pandas as pd
                        perf_df = pd.DataFrame([dict(row) for row in top_performers])
                        
                        perf_df['direction_accuracy'] = perf_df['direction_accuracy'].apply(
                            lambda x: f"{x*100:.1f}%" if x is not None else "N/A"
                        )
                        perf_df['avg_abs_pct_err'] = perf_df['avg_abs_pct_err'].apply(
                            lambda x: f"{x:.2f}%" if x is not None else "N/A"
                        )
                        
                        perf_df.columns = ['Symbol', 'Model', 'Settlements', 'Dir. Accuracy', 'Avg. Error']
                        
                        st.dataframe(perf_df, use_container_width=True, hide_index=True)
                    else:
                        st.info("Need at least 2 settled predictions per symbol/model combo to show top performers")
            except Exception as e:
                st.info("Top performers data not available")
    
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
                    st.dataframe(pd.DataFrame(ma_data), hide_index=True, use_container_width=True)
            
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
                    st.dataframe(pd.DataFrame(momentum_data), hide_index=True, use_container_width=True)
            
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
                    st.plotly_chart(cumulative_fig, use_container_width=True, key="insights_cumulative_chart")
                
                col_charts1, col_charts2 = st.columns(2)
                
                with col_charts1:
                    st.subheader("📉 Drawdown Analysis")
                    if drawdown_fig:
                        st.plotly_chart(drawdown_fig, use_container_width=True, key="insights_drawdown_chart")
                
                with col_charts2:
                    st.subheader("📊 Volatility & Distribution")
                    if volatility_fig:
                        st.plotly_chart(volatility_fig, use_container_width=True, key="insights_volatility_chart")
                
                st.markdown("---")
                
                st.subheader("📅 Monthly Returns Heatmap")
                heatmap_fig = create_returns_heatmap(df)
                if heatmap_fig:
                    st.plotly_chart(heatmap_fig, use_container_width=True, key="insights_heatmap_chart")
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
                st.dataframe(metrics_df, hide_index=True, use_container_width=True)
                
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
    if st.button("🔄 Calculate All", type="primary", use_container_width=True, key='unified_calc_btn'):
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
            st.plotly_chart(charts['delta_gamma_fig'], use_container_width=True)
            st.plotly_chart(charts['theta_fig'], use_container_width=True)
    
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
                st.plotly_chart(st.session_state.options_state['scenario_chart']['fig'], use_container_width=True)
        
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
                st.plotly_chart(st.session_state.options_state['scenario_chart']['fig'], use_container_width=True)
    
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
            if st.button("➕ Add", use_container_width=True, key='add_leg_btn'):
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
                st.plotly_chart(payoff['fig'], use_container_width=True)
                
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
    
    if not is_premium_user(current_user):
        render_upgrade_prompt("AI Agent Analysis")
        st.markdown("---")
        st.info("💡 **Free users** can view charts, market data, and basic analysis. Upgrade to unlock multi-agent AI analysis on our GPU servers.")
        st.stop()
    
    if 'llm_backend' not in st.session_state:
        st.session_state.llm_backend = {
            'type': 'ollama_local',
            'connected': False,
            'model': 'llama3.2:latest'
        }
    
    if 'ollama_config' not in st.session_state:
        import os
        local_url = os.environ.get('OLLAMA_LOCAL_URL', 'http://127.0.0.1:11434')
        st.session_state.ollama_config = {
            'server_url': local_url,
            'deep_model': 'llama3.2:latest',
            'quick_model': 'llama3.2:latest',
            'local_deep_model': 'llama3.2:latest',
            'local_quick_model': 'llama3.2:latest',
            'connected': False,
            'models': [],
            'local_models': []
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
            backend_type = st.session_state.llm_backend.get('type', 'ollama_local')
            backend_names = {
                'ollama_local': 'Local DGX Spark',
                'ollama_thor': 'Thor Jetson',
                'ollama_gpu_serv': 'GPU Server'
            }
            if st.session_state.ollama_config.get('connected') or st.session_state.llm_backend.get('connected'):
                st.success(f"🟢 {backend_names.get(backend_type, 'Ollama')} Connected")
                model_count = len(st.session_state.ollama_config.get('models', []))
                if model_count > 0:
                    st.caption(f"🔗 Found {model_count} models")
            else:
                st.warning(f"🔴 {backend_names.get(backend_type, 'Backend')} Not Connected")
                st.caption("Go to 'LLM Settings' tab to connect")
        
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
                'options_lab': '📈 Options Greeks',
                'performance_metrics': '📊 Performance',
                'indicator_summary': '📉 Indicators',
                'market_data': '💹 Market Data'
            }
            source_labels = [source_icons.get(s, s) for s in available_sources]
            st.success(f"**🔗 Enriched Data Available:** {' | '.join(source_labels)}")
            st.caption("These insights will be incorporated into the AI agent analysis automatically.")
        else:
            st.info("💡 **Tip:** Run LSTM predictions or options analysis first to enrich agent insights.")
        
        st.markdown("---")
        
        st.markdown("""
        <div style='background: #1a1a2e; padding: 10px 15px; border-radius: 6px; border-left: 3px solid #00ff41; margin-bottom: 15px;'>
            <span style='color: #00ff41; font-weight: bold;'>🤖 8 AI agents</span>
            <span style='color: #e0e0e0;'> analyze YOUR loaded data — not generic summaries, but insights from your actual numbers.</span>
        </div>
        """, unsafe_allow_html=True)
        
        col_btn1, col_btn2, col_btn3, col_btn4 = st.columns(4)
        
        with col_btn1:
            run_full = st.button("🚀 Run Full Analysis", type="primary", use_container_width=True)
        with col_btn2:
            run_quick = st.button("⚡ Quick Technical", use_container_width=True)
        with col_btn3:
            test_connection = st.button("🔌 Test Connection", use_container_width=True)
        with col_btn4:
            test_models = st.button("🧪 Test Models", use_container_width=True)
        
        warmup_models = st.checkbox("🔥 Warm up models before test (loads models into GPU memory)", value=True, key="warmup_checkbox")
        allow_model_fallback = st.checkbox(
            "🔄 Allow model fallback (if selected model fails, try smaller models)",
            value=True,
            help="When enabled, if the selected model fails or times out, the system will automatically try smaller backup models. Disable this to force using only your selected model.",
            key="agents_allow_fallback"
        )
        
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
                        warmup_status.error("❌ Both models failed to load")
            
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
            backend_type = st.session_state.llm_backend.get('type', 'ollama_local')
            
            if backend_type in ('ollama_thor', 'ollama_gpu_serv'):
                from tradingagents_integration.llm_backend_manager import OLLAMA_BACKENDS, check_ollama_health
                backend_key = "thor" if backend_type == 'ollama_thor' else "gpu_serv"
                backend_url = OLLAMA_BACKENDS[backend_key]["base_url"]
                backend_name = OLLAMA_BACKENDS[backend_key]["name"]
                
                with st.spinner(f"Connecting to {backend_name}..."):
                    status = check_ollama_health(backend_url)
                    if status['status'] == 'connected':
                        st.session_state.llm_backend['connected'] = True
                        st.success(f"✅ {backend_name} connected! {status['model_count']} models available")
                        st.rerun()
                    else:
                        st.session_state.llm_backend['connected'] = False
                        st.error(f"❌ {backend_name}: {status.get('error', 'Connection failed')}")
            else:
                import os
                local_url = os.environ.get('OLLAMA_LOCAL_URL', 'http://127.0.0.1:11434')
                with st.spinner("Connecting to Local DGX Spark Ollama..."):
                    try:
                        import httpx
                        resp = httpx.get(f"{local_url}/api/tags", timeout=10)
                        if resp.status_code == 200:
                            models = resp.json().get('models', [])
                            model_names = [m.get('name', 'unknown') for m in models]
                            st.session_state.ollama_config['connected'] = True
                            st.session_state.ollama_config['models'] = model_names
                            st.session_state.ollama_config['local_models'] = model_names
                            st.session_state.llm_backend['connected'] = True
                            st.success(f"✅ Local Ollama connected! Found {len(models)} models")
                            st.rerun()
                        else:
                            st.session_state.ollama_config['connected'] = False
                            st.session_state.llm_backend['connected'] = False
                            st.error(f"❌ Local Ollama returned {resp.status_code}")
                    except Exception:
                        st.session_state.ollama_config['connected'] = False
                        st.session_state.llm_backend['connected'] = False
                        st.error("❌ Local Ollama not running. Start with: `ollama serve`")
        
        if 'analysis_stop_requested' not in st.session_state:
            st.session_state.analysis_stop_requested = False
        if 'analysis_running' not in st.session_state:
            st.session_state.analysis_running = False
        
        if st.session_state.analysis_running:
            st.warning("🔄 **Analysis in progress...** Click the button below to stop.")
            if st.button("🛑 EMERGENCY STOP", type="primary", use_container_width=True):
                st.session_state.analysis_stop_requested = True
                st.warning("⏹️ Stop requested - waiting for current stage to finish...")
                st.rerun()
        
        if run_quick or run_full:
            backend_type = st.session_state.llm_backend.get('type', 'ollama_local')
            is_connected = st.session_state.llm_backend.get('connected', False) or st.session_state.ollama_config.get('connected', False)
            
            if not is_connected:
                st.error("⚠️ Please configure and test your LLM backend in the 'LLM Settings' tab first.")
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
                    from tradingagents_integration.llm_backend_manager import OLLAMA_BACKENDS, check_ollama_health
                    
                    actual_backend = backend_type
                    
                    if backend_type in ('ollama_thor', 'ollama_gpu_serv'):
                        backend_key = "thor" if backend_type == 'ollama_thor' else "gpu_serv"
                        backend_url = OLLAMA_BACKENDS[backend_key]["base_url"]
                        backend_name = OLLAMA_BACKENDS[backend_key]["name"]
                        
                        status_text.text(f"Checking {backend_name} availability...")
                        health = check_ollama_health(backend_url, timeout=10)
                        
                        if health['status'] != 'connected':
                            st.error(f"❌ {backend_name} unavailable ({health.get('error', 'connection failed')}). Please check connection in LLM Settings.")
                            st.session_state.analysis_running = False
                            st.stop()
                    
                    if actual_backend == 'ollama_thor':
                        server_url = OLLAMA_BACKENDS["thor"]["base_url"]
                        deep_model = st.session_state.ollama_config.get('deep_model', 'qwen3:8b')
                        quick_model = st.session_state.ollama_config.get('quick_model', 'phi4-mini-reasoning:3.8b')
                    elif actual_backend == 'ollama_gpu_serv':
                        server_url = OLLAMA_BACKENDS["gpu_serv"]["base_url"]
                        deep_model = st.session_state.ollama_config.get('gpu_serv_deep_model', 'qwen3:8b')
                        quick_model = st.session_state.ollama_config.get('gpu_serv_quick_model', 'phi4-mini-reasoning:3.8b')
                    else:
                        import os
                        server_url = os.environ.get('OLLAMA_LOCAL_URL', 'http://127.0.0.1:11434')
                        deep_model = st.session_state.ollama_config.get('local_deep_model', 'llama3.2:latest')
                        quick_model = st.session_state.ollama_config.get('local_quick_model', 'llama3.2:latest')
                    
                    config = TradingAgentsConfig(
                        ollama_base_url=server_url,
                        deep_think_model=deep_model,
                        quick_think_model=quick_model,
                        max_debate_rounds=2 if run_full else 1,
                        enable_fallback=allow_model_fallback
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
            
            from utils.ai_report_exporter import AIReportExporter, PredictionInfluence
            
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
                    use_container_width=True
                )
            
            with col_exp2:
                md_file = AIReportExporter.to_markdown_file(exportable_report)
                md_filename = AIReportExporter.get_filename(exportable_report, 'md')
                st.download_button(
                    label="📝 Download Markdown",
                    data=md_file,
                    file_name=md_filename,
                    mime="text/markdown",
                    use_container_width=True
                )
            
            st.caption("💡 **Tip:** The exported file includes a 'Prediction Influence' section that documents whether ML predictions were used.")
            
            st.markdown("---")
            st.markdown("### 📦 Bundle Export (Alpha Insight Compatible)")
            st.caption("Create a ZIP bundle with full analysis report for Alpha Insight import")
            
            import zipfile
            from pathlib import Path
            from datetime import datetime as dt_bundle
            from utils.bundle_summary_generator import generate_ticker_summary
            
            bundle_col1, bundle_col2 = st.columns([2, 1])
            
            with bundle_col1:
                bundle_name = st.text_input(
                    "Bundle Name",
                    value=f"ai_analysis_{result.symbol}",
                    help="Name for the exported bundle file",
                    key="ai_agents_bundle_name"
                )
            
            with bundle_col2:
                include_predictions = st.checkbox(
                    "Include Prediction Data",
                    value=predictions_used,
                    disabled=not predictions_used,
                    help="Include LSTM prediction data if available for this ticker",
                    key="ai_agents_include_predictions"
                )
            
            if st.button("📦 Create Bundle ZIP", type="secondary", use_container_width=True, key="ai_agents_bundle_btn"):
                with st.spinner("Generating bundle..."):
                    try:
                        bundle_dir = Path("bundles")
                        bundle_dir.mkdir(parents=True, exist_ok=True)
                        run_key = dt_bundle.now().strftime("%Y%m%d_%H%M%S")
                        bundle_filename = f"{bundle_name.strip().replace(' ', '_')}_{run_key}.zip"
                        bundle_path = bundle_dir / bundle_filename
                        
                        analyses = {}
                        
                        agent_data = {
                            "symbol": result.symbol,
                            "timestamp": result.timestamp.isoformat() if hasattr(result.timestamp, 'isoformat') else str(result.timestamp),
                            "final_decision": result.final_decision.to_dict() if hasattr(result.final_decision, 'to_dict') else None,
                            "analyst_reports": [
                                {
                                    "agent_name": r.agent_name,
                                    "recommendation": r.recommendation,
                                    "confidence": r.confidence,
                                    "analysis": r.analysis,
                                    "key_points": r.key_points
                                } for r in result.analyst_reports
                            ],
                            "bull_reports": [
                                {"round": i+1, "confidence": r.confidence, "analysis": r.analysis}
                                for i, r in enumerate(result.bull_reports)
                            ],
                            "bear_reports": [
                                {"round": i+1, "confidence": r.confidence, "analysis": r.analysis}
                                for i, r in enumerate(result.bear_reports)
                            ],
                            "trader_analysis": result.trader_report.analysis if result.trader_report else None,
                            "risk_approved": result.risk_report.metrics.get('approved', False) if result.risk_report else None,
                            "risk_analysis": result.risk_report.analysis if result.risk_report else None,
                            "total_latency_ms": result.total_latency_ms if hasattr(result, 'total_latency_ms') else None
                        }
                        
                        summary_text = []
                        if result.final_decision:
                            fd = result.final_decision
                            action = fd.action if hasattr(fd, 'action') else 'UNKNOWN'
                            conf = fd.confidence if hasattr(fd, 'confidence') else 0
                            summary_text.append(f"Recommendation: {action} (Confidence: {conf:.0%})")
                            if hasattr(fd, 'rationale') and fd.rationale:
                                summary_text.append(f"Rationale: {fd.rationale}")
                        agent_data["summary"] = " | ".join(summary_text) if summary_text else "Analysis complete"
                        
                        analyses["agent_analysis"] = agent_data
                        
                        if include_predictions and predictions_used and context:
                            mi_data = context.model_insights.data
                            analyses["lstm_prediction"] = {
                                "current_price": mi_data.get('current_price'),
                                "predictions": mi_data.get('predictions', []),
                                "direction": "bullish" if mi_data.get('predicted_price', 0) > mi_data.get('current_price', 0) else "bearish",
                                "price_change_pct": mi_data.get('price_change_pct'),
                                "model_type": mi_data.get('model_type', 'LSTM'),
                                "confidence": mi_data.get('confidence')
                            }
                        
                        summary_data = generate_ticker_summary(result.symbol, analyses)
                        
                        with zipfile.ZipFile(bundle_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                            manifest = {
                                "bundle_version": "1.0",
                                "schema_version": 1,
                                "schedule_name": bundle_name.strip().replace(' ', '_'),
                                "run_key": run_key,
                                "source": "ai_agents_tab",
                                "generated_at": dt_bundle.now().isoformat() + "Z",
                                "generator": "PreMarketML AI Agents Export",
                                "tickers": [result.symbol],
                                "task_types": list(analyses.keys()),
                                "contents": {
                                    "ticker_count": 1,
                                    "includes_predictions": include_predictions and predictions_used
                                }
                            }
                            zf.writestr("manifest.json", json.dumps(manifest, indent=2, default=str))
                            
                            run_summary = {
                                "schedule_name": bundle_name.strip().replace(' ', '_'),
                                "run_key": run_key,
                                "source": "ai_agents_tab",
                                "total_tickers": 1,
                                "task_types": list(analyses.keys()),
                                "generated_at": dt_bundle.now().isoformat() + "Z"
                            }
                            zf.writestr("run_summary.json", json.dumps(run_summary, indent=2, default=str))
                            
                            report_data = {
                                "ticker": result.symbol,
                                "status": "completed",
                                "generated_at": dt_bundle.now().isoformat(),
                                "summary": summary_data.get("summary", f"Analysis complete for {result.symbol}"),
                                "overall_stance": summary_data.get("overall_stance", "neutral"),
                                "confidence": summary_data.get("confidence", 0.5),
                                "key_factors": summary_data.get("key_factors", []),
                                "risk_level": summary_data.get("risk_level", "medium"),
                                "analyses": analyses
                            }
                            
                            if result.final_decision:
                                fd = result.final_decision
                                action = str(fd.action if hasattr(fd, 'action') else 'HOLD').upper()
                                bias_map = {'BUY': 'BULLISH', 'SELL': 'BEARISH', 'HOLD': 'NEUTRAL'}
                                rationale = fd.rationale if hasattr(fd, 'rationale') else ''
                                key_takeaway = (rationale[:300].strip() if rationale else summary_data.get("summary", "Analysis complete"))
                                
                                report_data["ai_summary"] = {
                                    "key_takeaway": key_takeaway,
                                    "overall_bias": bias_map.get(action, 'NEUTRAL'),
                                    "confidence": fd.confidence if hasattr(fd, 'confidence') else 0.5,
                                    "action": action,
                                    "risk_approved": result.risk_report.metrics.get('approved', False) if result.risk_report and hasattr(result.risk_report, 'metrics') else False,
                                    "risk_notes": result.risk_report.analysis[:200] if result.risk_report and hasattr(result.risk_report, 'analysis') else ''
                                }
                            
                            zf.writestr(f"{result.symbol}/report.json", json.dumps(report_data, indent=2, default=str))
                            
                            chart_data = {"ticker": result.symbol}
                            
                            lstm_analysis = analyses.get("lstm_prediction", {})
                            if lstm_analysis:
                                forecast_prices = lstm_analysis.get("predictions", [])
                                if forecast_prices:
                                    from datetime import timedelta
                                    forecast_arr = []
                                    base_date = dt_bundle.now()
                                    for i, pred in enumerate(forecast_prices):
                                        forecast_date = base_date + timedelta(days=i+1)
                                        while forecast_date.weekday() >= 5:
                                            forecast_date += timedelta(days=1)
                                        forecast_arr.append({
                                            "date": forecast_date.strftime('%Y-%m-%d'),
                                            "predicted": round(float(pred), 2)
                                        })
                                    if forecast_arr:
                                        chart_data["forecast"] = forecast_arr
                                
                                current_price = lstm_analysis.get("current_price")
                                if current_price and forecast_prices:
                                    chart_data["metrics"] = {
                                        "current_price": round(float(current_price), 2),
                                        "predicted_price": round(float(forecast_prices[-1]), 2) if forecast_prices else None,
                                        "price_change_pct": lstm_analysis.get("price_change_pct")
                                    }
                            
                            if chart_data.get("forecast") or chart_data.get("metrics"):
                                zf.writestr(f"{result.symbol}/chart_data.json", json.dumps(chart_data, indent=2, default=str))
                        
                        from utils.batch_jobs_db import BundleHistoryRepository
                        BundleHistoryRepository.save_bundle(
                            name=bundle_name.strip().replace(' ', '_'),
                            tickers=[result.symbol],
                            source="ai_agents",
                            file_path=str(bundle_path),
                            config={
                                "include_predictions": include_predictions and predictions_used,
                                "analyses": list(analyses.keys())
                            }
                        )
                        
                        st.session_state['ai_agents_bundle_path'] = str(bundle_path)
                        st.success(f"Bundle created: {bundle_filename}")
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"Error creating bundle: {e}")
            
            if 'ai_agents_bundle_path' in st.session_state:
                bundle_path = st.session_state['ai_agents_bundle_path']
                if os.path.exists(bundle_path):
                    with open(bundle_path, 'rb') as f:
                        bundle_data = f.read()
                    
                    st.download_button(
                        label="📥 Download Bundle ZIP",
                        data=bundle_data,
                        file_name=os.path.basename(bundle_path),
                        mime="application/zip",
                        use_container_width=True,
                        key="ai_agents_bundle_download"
                    )
                    
                    st.caption(f"Bundle size: {len(bundle_data) / 1024:.1f} KB")
                    
                    if st.button("🗑️ Clear Bundle", key="ai_agents_bundle_clear"):
                        del st.session_state['ai_agents_bundle_path']
                        st.rerun()
    
    elif st.session_state.agents_subtab == "🔧 LLM Settings":
        st.subheader("🔧 LLM Backend Configuration")
        st.markdown("""
        **Backend Settings** - Switch between different Ollama backends for analysis.
        Choose Local DGX Spark for on-device processing, Thor Jetson for vision models, or GPU Server for heavy LLMs.
        """)
        
        st.markdown("---")
        
        st.markdown("### 🔀 Backend Selection")
        
        backend_options = {
            "Local DGX Spark": "ollama_local",
            "Thor Jetson - AI Analysis": "ollama_thor",
            "GPU Server - Heavy LLMs": "ollama_gpu_serv",
            "Custom Backend": "ollama_custom",
        }
        
        current_backend = st.session_state.llm_backend.get('type', 'ollama_local')
        
        backend_keys = list(backend_options.keys())
        backend_values = list(backend_options.values())
        
        if current_backend in backend_values:
            default_idx = backend_values.index(current_backend)
        else:
            default_idx = 0
            st.session_state.llm_backend['type'] = 'ollama_local'
        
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
            for key in ['local_models_fetched', 'thor_models_fetched', 'gpu_serv_models_fetched', 'custom_models_fetched']:
                st.session_state.ollama_config[key] = False
            st.rerun()
        
        st.markdown("---")
        
        def fetch_ollama_models(url: str, timeout: float = 5.0) -> list:
            """Fetch available models from an Ollama server."""
            try:
                import httpx
                resp = httpx.get(f"{url}/api/tags", timeout=timeout)
                if resp.status_code == 200:
                    models = resp.json().get('models', [])
                    return [m.get('name', 'unknown') for m in models]
            except:
                pass
            return []
        
        if selected_backend == 'ollama_local':
            st.markdown("### 💻 Local DGX Spark")
            st.info("Connect to Ollama running locally on your DGX Spark or workstation.")
            
            import os
            local_url = os.environ.get('OLLAMA_LOCAL_URL', 'http://127.0.0.1:11434')
            st.session_state.ollama_config['server_url'] = local_url
            
            st.text_input("Local Ollama URL", value=local_url, disabled=True, key="local_url_display")
            
            if not st.session_state.ollama_config.get('local_models_fetched'):
                with st.spinner("Fetching available models..."):
                    fetched = fetch_ollama_models(local_url)
                    st.session_state.ollama_config['local_models_fetched'] = True
                    if fetched:
                        st.session_state.ollama_config['local_models'] = fetched
                        st.session_state.llm_backend['connected'] = True
                    else:
                        st.caption("⚠️ Could not auto-fetch models. Use 'Test Connection' to refresh.")
            
            st.markdown("#### Model Selection")
            st.caption("Choose different models for quick vs deep analysis")
            
            default_local_models = ["llama3.2:latest", "qwen3:8b", "phi4-mini-reasoning:3.8b", "gemma2:latest", "mistral:latest"]
            stored_local_models = st.session_state.ollama_config.get('local_models', [])
            local_models = list(stored_local_models) if stored_local_models else list(default_local_models)
            
            col_deep_local, col_quick_local = st.columns(2)
            
            with col_deep_local:
                current_deep = st.session_state.ollama_config.get('local_deep_model', local_models[0])
                deep_options = list(local_models)
                if current_deep and current_deep not in deep_options:
                    deep_options.insert(0, current_deep)
                deep_idx = deep_options.index(current_deep) if current_deep in deep_options else 0
                selected_deep = st.selectbox(
                    "Deep Analysis Model",
                    deep_options,
                    index=deep_idx,
                    key="local_deep_model",
                    help="Used for comprehensive multi-agent analysis"
                )
                st.session_state.ollama_config['local_deep_model'] = selected_deep
            
            with col_quick_local:
                current_quick = st.session_state.ollama_config.get('local_quick_model', local_models[0])
                quick_options = list(local_models)
                if current_quick and current_quick not in quick_options:
                    quick_options.insert(0, current_quick)
                quick_idx = quick_options.index(current_quick) if current_quick in quick_options else 0
                selected_quick = st.selectbox(
                    "Quick Analysis Model",
                    quick_options,
                    index=quick_idx,
                    key="local_quick_model",
                    help="Used for fast technical summaries"
                )
                st.session_state.ollama_config['local_quick_model'] = selected_quick
            
            st.caption(f"**Current Setup:** Deep: `{selected_deep}` | Quick: `{selected_quick}`")
            
            if st.button("Test Local Connection", key="test_local_ollama"):
                with st.spinner("Connecting to Local Ollama..."):
                    try:
                        import httpx
                        resp = httpx.get(f"{local_url}/api/tags", timeout=10)
                        if resp.status_code == 200:
                            models = resp.json().get('models', [])
                            model_names = [m.get('name', 'unknown') for m in models]
                            st.session_state.ollama_config['local_models'] = model_names
                            st.session_state.llm_backend['connected'] = True
                            st.success(f"Local Ollama connected! {len(models)} models available")
                            if model_names:
                                with st.expander("Available models on Local Ollama"):
                                    st.write(model_names)
                        else:
                            st.error(f"Local Ollama returned {resp.status_code}")
                    except Exception:
                        st.error("Local Ollama not running. Start with: `ollama serve`")
        
        elif selected_backend == 'ollama_thor':
            st.markdown("### 🦾 Thor Jetson - AI Analysis Server")
            st.info("🔗 Thor Jetson server for AI market analysis with multi-model support.")
            
            from tradingagents_integration.llm_backend_manager import OLLAMA_BACKENDS, check_ollama_health
            thor_url = OLLAMA_BACKENDS["thor"]["base_url"]
            st.text_input("Thor Server URL", value=thor_url, disabled=True, key="thor_url_display")
            st.caption(f"Purpose: {OLLAMA_BACKENDS['thor']['purpose']}")
            
            if not st.session_state.ollama_config.get('thor_models_fetched'):
                with st.spinner("Fetching available models..."):
                    fetched = fetch_ollama_models(thor_url)
                    st.session_state.ollama_config['thor_models_fetched'] = True
                    if fetched:
                        st.session_state.ollama_config['thor_models'] = fetched
                        st.session_state.llm_backend['connected'] = True
                    else:
                        st.caption("⚠️ Could not auto-fetch models. Use 'Test Connection' to refresh.")
            
            st.markdown("#### Model Selection")
            st.caption("Choose different models for quick vs deep analysis")
            
            default_thor_models = ["phi4-mini-reasoning:3.8b", "qwen3:8b", "llama3.2:latest", "gemma2:latest"]
            stored_thor_models = st.session_state.ollama_config.get('thor_models', [])
            thor_models = list(stored_thor_models) if stored_thor_models else list(default_thor_models)
            
            col_deep, col_quick = st.columns(2)
            
            with col_deep:
                current_deep = st.session_state.ollama_config.get('deep_model', 'qwen3:8b')
                deep_idx = thor_models.index(current_deep) if current_deep in thor_models else 1
                selected_deep = st.selectbox(
                    "🧠 Deep Analysis Model",
                    thor_models,
                    index=deep_idx,
                    key="thor_deep_model",
                    help="Used for comprehensive multi-agent analysis"
                )
                st.session_state.ollama_config['deep_model'] = selected_deep
            
            with col_quick:
                current_quick = st.session_state.ollama_config.get('quick_model', 'phi4-mini-reasoning:3.8b')
                quick_idx = thor_models.index(current_quick) if current_quick in thor_models else 0
                selected_quick = st.selectbox(
                    "⚡ Quick Analysis Model",
                    thor_models,
                    index=quick_idx,
                    key="thor_quick_model",
                    help="Used for fast technical summaries"
                )
                st.session_state.ollama_config['quick_model'] = selected_quick
            
            st.caption(f"**Current Setup:** Deep: `{selected_deep}` | Quick: `{selected_quick}`")
            
            if st.button("🔌 Test Thor Connection", key="test_thor_ollama"):
                with st.spinner("Connecting to Thor..."):
                    status = check_ollama_health(thor_url)
                    if status['status'] == 'connected':
                        st.session_state.llm_backend['connected'] = True
                        st.session_state.ollama_config['connected'] = True
                        st.success(f"✅ Thor connected! {status['model_count']} models available")
                        # Show available models
                        if status.get('models'):
                            with st.expander("Available models on Thor"):
                                st.write(status['models'])
                    else:
                        st.error(f"❌ Thor: {status.get('error', 'Connection failed')}")
        
        elif selected_backend == 'ollama_gpu_serv':
            st.markdown("### 🖥️ GPU Server - Heavy LLM Workloads")
            st.info("🔗 x86 GPU Server (RTX A4500) for large text models and multi-agent analysis.")
            
            from tradingagents_integration.llm_backend_manager import OLLAMA_BACKENDS, check_ollama_health
            gpu_url = OLLAMA_BACKENDS["gpu_serv"]["base_url"]
            st.text_input("GPU Server URL", value=gpu_url, disabled=True, key="gpu_serv_url_display")
            st.caption(f"Purpose: {OLLAMA_BACKENDS['gpu_serv']['purpose']}")
            
            if not st.session_state.ollama_config.get('gpu_serv_models_fetched'):
                with st.spinner("Fetching available models..."):
                    fetched = fetch_ollama_models(gpu_url)
                    st.session_state.ollama_config['gpu_serv_models_fetched'] = True
                    if fetched:
                        st.session_state.ollama_config['gpu_serv_models'] = fetched
                        st.session_state.llm_backend['connected'] = True
                    else:
                        st.caption("⚠️ Could not auto-fetch models. Use 'Test Connection' to refresh.")
            
            st.markdown("#### Model Selection")
            st.caption("Choose different models for quick vs deep analysis")
            
            default_gpu_models = ["qwen3:14b", "qwen3:8b", "llama3.1:8b", "mistral:latest", "gemma2:latest"]
            stored_gpu_models = st.session_state.ollama_config.get('gpu_serv_models', [])
            gpu_models = list(stored_gpu_models) if stored_gpu_models else list(default_gpu_models)
            
            col_deep_gpu, col_quick_gpu = st.columns(2)
            
            with col_deep_gpu:
                current_deep = st.session_state.ollama_config.get('gpu_serv_deep_model', gpu_models[0])
                deep_options = list(gpu_models)
                if current_deep and current_deep not in deep_options:
                    deep_options.insert(0, current_deep)
                deep_idx = deep_options.index(current_deep) if current_deep in deep_options else 0
                selected_deep = st.selectbox(
                    "🧠 Deep Analysis Model",
                    deep_options,
                    index=deep_idx,
                    key="gpu_serv_deep_model",
                    help="Used for comprehensive multi-agent analysis"
                )
                st.session_state.ollama_config['gpu_serv_deep_model'] = selected_deep
            
            with col_quick_gpu:
                current_quick = st.session_state.ollama_config.get('gpu_serv_quick_model', gpu_models[0])
                quick_options = list(gpu_models)
                if current_quick and current_quick not in quick_options:
                    quick_options.insert(0, current_quick)
                quick_idx = quick_options.index(current_quick) if current_quick in quick_options else 0
                selected_quick = st.selectbox(
                    "⚡ Quick Analysis Model",
                    quick_options,
                    index=quick_idx,
                    key="gpu_serv_quick_model",
                    help="Used for fast technical summaries"
                )
                st.session_state.ollama_config['gpu_serv_quick_model'] = selected_quick
            
            st.caption(f"**Current Setup:** Deep: `{selected_deep}` | Quick: `{selected_quick}`")
            
            if st.button("🔌 Test GPU Server Connection", key="test_gpu_serv_ollama"):
                with st.spinner("Connecting to GPU Server..."):
                    status = check_ollama_health(gpu_url)
                    if status['status'] == 'connected':
                        st.session_state.llm_backend['connected'] = True
                        fetched_models = status.get('models', [])
                        st.session_state.ollama_config['gpu_serv_models'] = fetched_models
                        st.success(f"✅ GPU Server connected! {status['model_count']} models available")
                        if fetched_models:
                            with st.expander("Available models on GPU Server"):
                                st.write(fetched_models)
                    else:
                        st.error(f"❌ GPU Server: {status.get('error', 'Connection failed')}")
        
        elif selected_backend == 'ollama_custom':
            st.markdown("### 🔧 Custom Backend")
            st.info("Connect to any Ollama-compatible server using a custom IP or URL.")
            
            import os
            
            default_custom_url = st.session_state.ollama_config.get('custom_url', 'http://127.0.0.1:11434')
            
            custom_url = st.text_input(
                "Custom Ollama URL",
                value=default_custom_url,
                placeholder="http://192.168.1.100:11434",
                help="Enter the full URL including protocol and port (e.g., http://192.168.1.100:11434)",
                key="custom_url_input"
            )
            
            url_changed = custom_url != default_custom_url
            if url_changed:
                st.session_state.ollama_config['custom_url'] = custom_url
                st.session_state.ollama_config['server_url'] = custom_url
                st.session_state.ollama_config['custom_models_fetched'] = False
            
            st.session_state.ollama_config['server_url'] = custom_url
            
            if custom_url and not st.session_state.ollama_config.get('custom_models_fetched'):
                with st.spinner("Fetching available models..."):
                    fetched = fetch_ollama_models(custom_url)
                    st.session_state.ollama_config['custom_models_fetched'] = True
                    if fetched:
                        st.session_state.ollama_config['custom_models'] = fetched
                        st.session_state.llm_backend['connected'] = True
                    else:
                        st.caption("⚠️ Could not auto-fetch models. Use 'Test Connection' to refresh.")
            
            st.markdown("#### Model Selection")
            st.caption("Choose different models for quick vs deep analysis")
            
            default_custom_models = ["llama3.2:latest", "qwen3:8b", "phi4-mini-reasoning:3.8b", "gemma2:latest", "mistral:latest"]
            stored_custom_models = st.session_state.ollama_config.get('custom_models', [])
            custom_models = list(stored_custom_models) if stored_custom_models else list(default_custom_models)
            
            col_deep_custom, col_quick_custom = st.columns(2)
            
            with col_deep_custom:
                current_deep = st.session_state.ollama_config.get('custom_deep_model', custom_models[0])
                deep_options = list(custom_models)
                if current_deep and current_deep not in deep_options:
                    deep_options.insert(0, current_deep)
                deep_idx = deep_options.index(current_deep) if current_deep in deep_options else 0
                selected_deep = st.selectbox(
                    "🧠 Deep Analysis Model",
                    deep_options,
                    index=deep_idx,
                    key="custom_deep_model",
                    help="Used for comprehensive multi-agent analysis"
                )
                st.session_state.ollama_config['custom_deep_model'] = selected_deep
            
            with col_quick_custom:
                current_quick = st.session_state.ollama_config.get('custom_quick_model', custom_models[0])
                quick_options = list(custom_models)
                if current_quick and current_quick not in quick_options:
                    quick_options.insert(0, current_quick)
                quick_idx = quick_options.index(current_quick) if current_quick in quick_options else 0
                selected_quick = st.selectbox(
                    "⚡ Quick Analysis Model",
                    quick_options,
                    index=quick_idx,
                    key="custom_quick_model",
                    help="Used for fast technical summaries"
                )
                st.session_state.ollama_config['custom_quick_model'] = selected_quick
            
            st.caption(f"**Current Setup:** Deep: `{selected_deep}` | Quick: `{selected_quick}`")
            
            if st.button("🔌 Test Custom Connection", key="test_custom_ollama"):
                with st.spinner(f"Connecting to {custom_url}..."):
                    try:
                        import httpx
                        resp = httpx.get(f"{custom_url}/api/tags", timeout=10)
                        if resp.status_code == 200:
                            models = resp.json().get('models', [])
                            model_names = [m.get('name', 'unknown') for m in models]
                            st.session_state.ollama_config['custom_models'] = model_names
                            st.session_state.llm_backend['connected'] = True
                            st.session_state.ollama_config['connected'] = True
                            st.success(f"✅ Custom backend connected! {len(models)} models available")
                            if model_names:
                                with st.expander("Available models"):
                                    st.write(model_names)
                        else:
                            st.error(f"❌ Failed to connect (Status: {resp.status_code})")
                    except Exception as e:
                        st.error(f"❌ Connection failed: {e}")
        
        st.markdown("---")
        st.markdown("### Backend Comparison")
        st.markdown("""
        | Backend | Best For | Pros |
        |---------|----------|------|
        | **Local DGX Spark** | Offline use | 100% private, no latency |
        | **Thor Jetson** | AI Analysis | Edge device, private |
        | **GPU Server** | Heavy LLMs | RTX A4500, long-context |
        | **Custom** | Any Ollama server | Flexible IP/URL configuration |
        """)

elif st.session_state.active_tab == "⚙️ Settings":
    st.header("⚙️ Settings")
    st.markdown("Configure API keys and application settings for your local installation.")
    st.markdown("---")
    
    settings_options = ["🔑 API Keys", "🖥️ System Status"]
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
    
    elif st.session_state.settings_subtab == "🖥️ System Status":
        st.subheader("🖥️ DGX Spark System Status")
        st.markdown("Monitor your system's hardware acceleration and processing capabilities.")
        st.markdown("*Note: This app is optimized for NVIDIA DGX Spark GB10 (ARM Grace CPU + Blackwell GPU)*")
        st.markdown("---")
        
        try:
            from utils.dgx_optimizer import (
                GPU_AVAILABLE, CUPY_AVAILABLE, CUDF_AVAILABLE, CUML_AVAILABLE,
                IS_ARM64, ARCH, IS_DGX_SPARK,
                IS_BLACKWELL, IS_HOPPER, IS_AMPERE,
                GPU_NAME, GPU_MEMORY_GB, CUDA_VERSION, COMPUTE_CAPABILITY,
                UNIFIED_MEMORY_AVAILABLE, UNIFIED_MEMORY_GB, get_optimal_workers, get_nasdaq_processor, DGX_SPARK_SPECS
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
    
    st.markdown("---")
    with st.expander("🔑 Beta Tester Access"):
        st.caption("Internal testers only")
        tester_code = st.text_input("Enter tester code", type="password", key="tester_code_input")
        if st.button("Activate", key="activate_tester"):
            TESTER_SECRET = os.environ.get('TESTER_SECRET', 'premarketml2025')
            if tester_code == TESTER_SECRET:
                user = get_current_user()
                if user and user.get('email'):
                    try:
                        import psycopg2
                        conn = psycopg2.connect(os.environ.get('DATABASE_URL'))
                        with conn.cursor() as cur:
                            cur.execute("UPDATE users SET tier = 'premium', is_paid = true WHERE email = %s", (user['email'],))
                            conn.commit()
                        conn.close()
                        st.success("Beta tester access activated! Refreshing...")
                        st.session_state.user['tier'] = 'premium'
                        st.session_state.user['is_paid'] = True
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error: {e}")
                else:
                    st.error("Please log in first")
            else:
                st.error("Invalid code")

elif st.session_state.active_tab == "📦 Batch Lab":
    st.header("📦 Batch Lab - Portfolio Analysis Queue")
    st.markdown("*Create batches of stocks to analyze overnight. Come back later to see your results.*")
    st.markdown("---")
    
    is_admin = current_user and current_user.get('tier') == 'admin'
    
    if not is_admin:
        st.error("🔒 **Admin Access Required**")
        st.markdown("""
        Batch Lab is restricted to admin users only. This helps prevent unauthorized large batch jobs 
        that could consume significant GPU resources.
        
        **If you need batch processing access:**
        - Contact the administrator at **cavemanlabs@outlook.com**
        - Explain your use case and batch processing needs
        - Admin access will be granted on a case-by-case basis
        """)
        st.info("💡 **Premium users** can still access all other features including Model Training, Predictions, AI Agents, and Options Lab.")
        st.stop()
    
    from utils.batch_jobs_db import BatchJobRepository, init_database
    init_database()
    
    batch_options = ["📝 Create Batch", "⚡ Quick Export", "📊 Queue Monitor", "📋 View Reports", "🗓️ Scheduled Batches", "📂 Data Sources"]
    if 'batch_subtab' not in st.session_state:
        st.session_state.batch_subtab = batch_options[0]
    if st.session_state.batch_subtab == "🗓️ Scheduler":
        st.session_state.batch_subtab = "📝 Create Batch"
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
        st.caption("Follow the steps below to configure and submit your batch analysis job")
        
        from api.db import ScheduleTemplateRepository
        from datetime import datetime as dt, date as dt_date, time as dt_time_cls
        import re
        
        st.markdown("---")
        
        # ===== STEP 1: Batch Overview =====
        st.markdown("### Step 1: Batch Overview")
        
        step1_col1, step1_col2 = st.columns([2, 1])
        
        with step1_col1:
            batch_name = st.text_input(
                "Batch Name *",
                placeholder="e.g., Tech Stocks Weekly Analysis",
                help="Give your batch a descriptive name",
                key="batch_name_input"
            )
            
            batch_description = st.text_input(
                "Description (optional)",
                placeholder="Brief notes about this analysis run",
                help="Add any notes or context for this batch",
                key="batch_description_input"
            )
        
        with step1_col2:
            st.markdown("**Load Preset**")
            templates = ScheduleTemplateRepository.get_all()
            preset_options = [("none", "-- Start Fresh --")] + [(t['id'], f"📋 {t['name']}") for t in templates]
            
            selected_preset = st.selectbox(
                "Load from preset",
                options=[p[0] for p in preset_options],
                format_func=lambda x: next((p[1] for p in preset_options if p[0] == x), x),
                help="Load settings from a saved preset, or start with a blank slate",
                key="preset_selector",
                label_visibility="collapsed"
            )
            
            # Initialize preset values - model_type left as None to require explicit selection
            preset_tickers = ""
            preset_tasks = []
            preset_lookback = 60
            preset_forecast = 5
            preset_epochs = 50
            preset_model = None
            preset_retention = 90
            
            if selected_preset != "none":
                selected_template = next((t for t in templates if t['id'] == selected_preset), None)
                if selected_template:
                    preset_tickers = "\n".join(selected_template.get('tickers', []))
                    preset_tasks = selected_template.get('task_types', [])
                    preset_lookback = selected_template.get('lookback_days', 60)
                    preset_forecast = selected_template.get('forecast_days', 5)
                    preset_epochs = selected_template.get('epochs', 50)
                    preset_model = selected_template.get('model_type')
                    preset_retention = selected_template.get('retention_days', 90)
                    st.success(f"Loaded: {selected_template['name']}")
        
        st.markdown("---")
        
        # ===== STEP 2: Stock Symbols & Data Source =====
        st.markdown("### Step 2: Stock Symbols & Data Source")
        
        step2_col1, step2_col2 = st.columns([2, 1])
        
        with step2_col1:
            symbols_input = st.text_area(
                "Stock Symbols *",
                value=preset_tickers,
                placeholder="Enter symbols (one per line or comma-separated):\nAAPL\nMSFT\nGOOGL\nNVDA",
                height=150,
                help="Enter ticker symbols. You can paste from Excel or type manually.",
                key="symbols_input_area"
            )
            
            # Parse and show count
            if symbols_input.strip():
                parsed_symbols = []
                for line in symbols_input.replace(',', '\n').split('\n'):
                    sym = line.strip().upper()
                    if sym and len(sym) <= 10:
                        parsed_symbols.append(sym)
                parsed_symbols = list(dict.fromkeys(parsed_symbols))
                st.caption(f"📊 {len(parsed_symbols)} valid symbols detected")
        
        with step2_col2:
            data_source = st.selectbox(
                "Data Source",
                options=["kaggle", "alphavantage", "csv"],
                format_func=lambda x: {
                    "kaggle": "📁 Kaggle Datasets",
                    "alphavantage": "🌐 Alpha Vantage API",
                    "csv": "📤 CSV File Upload"
                }.get(x, x),
                help="Where to fetch stock data from",
                key="data_source_select"
            )
            
            kaggle_dataset = None
            if data_source == "kaggle":
                from utils.dataset_manager import DatasetManager
                if 'batch_ds_manager' not in st.session_state:
                    st.session_state.batch_ds_manager = DatasetManager()
                batch_ds_mgr = st.session_state.batch_ds_manager
                try:
                    ohlcv_datasets = batch_ds_mgr.get_enabled_datasets("ohlcv")
                except Exception:
                    ohlcv_datasets = []
                
                if ohlcv_datasets:
                    dataset_options = [(ds.id, ds.name) for ds in ohlcv_datasets]
                    kaggle_dataset = st.selectbox(
                        "Dataset",
                        options=[opt[0] for opt in dataset_options],
                        format_func=lambda x: next((opt[1] for opt in dataset_options if opt[0] == x), x),
                        key="kaggle_dataset_select"
                    )
                else:
                    st.warning("No OHLCV datasets configured. Add datasets in the Data Sources tab.")
                    kaggle_dataset = None
            
            if data_source == "csv":
                batch_csv_file = st.file_uploader(
                    "Upload CSV",
                    type=["csv"],
                    help="CSV with columns: symbol, date, open, high, low, close, volume",
                    key="batch_csv_uploader"
                )
                if batch_csv_file:
                    st.success(f"✓ {batch_csv_file.name}")
                    st.session_state['batch_csv_file'] = batch_csv_file
        
        st.markdown("---")
        
        # ===== STEP 3: Analysis Types =====
        st.markdown("### Step 3: Analysis Types")
        
        task_type_options = [
            ("lstm_prediction", "🧠 Price Prediction", "Neural network forecasting with uncertainty quantification"),
            ("technical_analysis", "📊 Technical Analysis", "RSI, MACD, Bollinger Bands, and trend indicators"),
            ("agent_quick", "⚡ Quick AI Analysis", "Fast AI-powered market sentiment summary"),
            ("agent_debate", "🎭 Multi-Agent Debate", "Multiple AI agents debate bullish/bearish positions")
        ]
        
        # Build default selection from preset
        default_tasks = []
        for task_id, label, desc in task_type_options:
            if task_id in preset_tasks:
                default_tasks.append((task_id, label))
        if not default_tasks:
            default_tasks = [("lstm_prediction", "🧠 Price Prediction"), ("technical_analysis", "📊 Technical Analysis")]
        
        analysis_types = st.multiselect(
            "Select Analysis Types *",
            options=[(t[0], t[1]) for t in task_type_options],
            default=default_tasks,
            format_func=lambda x: x[1],
            help="Choose which analysis to run for each stock",
            key="analysis_types_multi"
        )
        
        # Show descriptions
        step3_desc_col1, step3_desc_col2 = st.columns(2)
        with step3_desc_col1:
            for task_id, label, desc in task_type_options[:2]:
                if any(t[0] == task_id for t in analysis_types):
                    st.caption(f"{label}: {desc}")
        with step3_desc_col2:
            for task_id, label, desc in task_type_options[2:]:
                if any(t[0] == task_id for t in analysis_types):
                    st.caption(f"{label}: {desc}")
        
        # Validation
        has_quick = any(t[0] == 'agent_quick' for t in analysis_types)
        has_debate = any(t[0] == 'agent_debate' for t in analysis_types)
        if has_quick and has_debate:
            st.warning("⚠️ Select only one AI analysis type (Quick AI or Multi-Agent Debate)")
        
        st.markdown("---")
        
        # ===== STEP 4: Model & Compute Settings =====
        st.markdown("### Step 4: Model & Compute Settings")
        
        step4_row1_col1, step4_row1_col2, step4_row1_col3 = st.columns(3)
        
        with step4_row1_col1:
            ml_model_options = [
                ("lstm", "🧠 LSTM"),
                ("gru", "🔄 GRU"),
                ("bidirectional_lstm", "↔️ Bi-LSTM"),
                ("xgboost", "🚀 XGBoost"),
                ("random_forest", "🌲 Random Forest"),
                ("ensemble", "🎯 Ensemble")
            ]
            model_index = next((i for i, m in enumerate(ml_model_options) if m[0] == preset_model), 0)
            
            ml_model_type = st.selectbox(
                "ML Model",
                options=ml_model_options,
                index=model_index,
                format_func=lambda x: x[1],
                help="Neural networks for sequential patterns; tree models for feature-based predictions",
                key="ml_model_select"
            )
        
        with step4_row1_col2:
            ml_compute_backends = {
                'dgx_spark': '🚀 DGX Spark (Local)',
                'gpu_server': '🖥️ Remote GPU Server (Dual-GPU)',
                'thor_jetson': '🤖 Thor Jetson',
                'auto': '🔄 Auto (Best Available)'
            }
            selected_ml_compute = st.selectbox(
                "ML Training Backend",
                options=list(ml_compute_backends.keys()),
                format_func=lambda x: ml_compute_backends.get(x, x),
                help="Where to run ML training and predictions (LSTM, XGBoost, Ensemble)",
                key="ml_compute_backend_select"
            )
        
        with step4_row1_col3:
            ai_compute_backends = {
                'dgx_spark': '🚀 DGX Spark (Local)',
                'gpu_server': '🖥️ Remote GPU Server (Dual-GPU)',
                'thor_jetson': '🤖 Thor Jetson',
                'auto': '🔄 Auto (Best Available)'
            }
            selected_ai_compute = st.selectbox(
                "AI Agent Backend",
                options=list(ai_compute_backends.keys()),
                format_func=lambda x: ai_compute_backends.get(x, x),
                help="Where to run AI agent analysis (Multi-Agent Debate, Quick AI)",
                key="ai_compute_backend_select"
            )
        
        st.markdown("---")
        st.markdown("**Backend Connection Test**")
        
        test_col1, test_col2 = st.columns(2)
        with test_col1:
            if st.button("🔌 Test AI Backend", key="batch_test_ai_backend_btn"):
                import httpx
                test_url = None
                if selected_ai_compute == 'gpu_server':
                    test_url = os.environ.get('OLLAMA_GPU_SERV_URL', 'http://localhost:11434')
                elif selected_ai_compute == 'thor_jetson':
                    test_url = os.environ.get('OLLAMA_THOR_URL', 'http://localhost:11434')
                elif selected_ai_compute == 'dgx_spark':
                    test_url = 'http://127.0.0.1:11434'
                elif selected_ai_compute == 'auto':
                    test_url = os.environ.get('OLLAMA_GPU_SERV_URL', 'http://127.0.0.1:11434')
                
                if test_url:
                    with st.spinner(f"Testing connection to {test_url}..."):
                        try:
                            resp = httpx.get(f"{test_url}/api/tags", timeout=10.0)
                            if resp.status_code == 200:
                                data = resp.json()
                                models = data.get('models', [])
                                model_names = [m.get('name', m.get('model', str(m))) for m in models]
                                st.session_state.batch_ai_available_models = model_names
                                st.session_state.batch_ai_backend_connected = True
                                st.session_state.batch_ai_last_backend = selected_ai_compute
                                for key in ['deep_llm_model_select', 'quick_llm_model_select']:
                                    if key in st.session_state:
                                        del st.session_state[key]
                                st.success(f"✅ Connected! {len(model_names)} model(s) loaded")
                            else:
                                st.session_state.batch_ai_backend_connected = False
                                st.error(f"❌ Connection failed: HTTP {resp.status_code}")
                        except Exception as e:
                            st.session_state.batch_ai_backend_connected = False
                            st.error(f"❌ Connection failed: {e}")
        
        with test_col2:
            if st.button("🔌 Test ML Backend", key="batch_test_ml_backend_btn"):
                import httpx
                test_url = None
                if selected_ml_compute == 'gpu_server':
                    test_url = os.environ.get('REMOTE_COMPUTE_URL', 'http://localhost:8001')
                elif selected_ml_compute == 'dgx_spark':
                    st.session_state.batch_ml_backend_connected = True
                    st.success("✅ DGX Spark uses local compute (no remote connection needed)")
                    test_url = None
                elif selected_ml_compute == 'thor_jetson':
                    st.session_state.batch_ml_backend_connected = True
                    st.success("✅ Thor Jetson uses local compute (no remote connection needed)")
                    test_url = None
                elif selected_ml_compute == 'auto':
                    test_url = os.environ.get('REMOTE_COMPUTE_URL', None)
                
                if test_url:
                    with st.spinner(f"Testing connection to {test_url}..."):
                        try:
                            resp = httpx.get(f"{test_url.rstrip('/')}/health", timeout=10.0)
                            if resp.status_code == 200:
                                st.session_state.batch_ml_backend_connected = True
                                st.success("✅ Remote ML server connected!")
                            else:
                                st.session_state.batch_ml_backend_connected = False
                                st.error(f"❌ Connection failed: HTTP {resp.status_code}")
                        except Exception as e:
                            st.session_state.batch_ml_backend_connected = False
                            st.error(f"❌ Connection failed: {e}")
        
        if st.session_state.get('batch_ai_last_backend') and st.session_state.get('batch_ai_last_backend') != selected_ai_compute:
            st.session_state.batch_ai_backend_connected = False
            st.session_state.batch_ai_available_models = []
            for key in ['deep_llm_model_select', 'quick_llm_model_select']:
                if key in st.session_state:
                    del st.session_state[key]
        
        st.markdown("---")
        st.markdown("**AI Agent Models**")
        
        default_deep_model = 'qwen3:8b'
        default_quick_model = 'phi4-mini-reasoning:3.8b'
        fallback_deep_models = ['qwen3:8b', 'deepseek-r1:32b', 'qwen2.5:14b', 'llama3.1:70b']
        fallback_quick_models = ['phi4-mini-reasoning:3.8b', 'qwen3:8b', 'llama3.2:latest', 'mistral:latest', 'qwen2.5:7b']
        
        if st.session_state.get('batch_ai_backend_connected') and st.session_state.get('batch_ai_available_models'):
            available_models = st.session_state.batch_ai_available_models
            deep_thinking_models = available_models if available_models else fallback_deep_models
            quick_thinking_models = available_models if available_models else fallback_quick_models
            st.caption(f"📡 {len(available_models)} models loaded from AI backend")
        else:
            deep_thinking_models = fallback_deep_models
            quick_thinking_models = fallback_quick_models
            st.caption("⚠️ Test AI Backend connection to load models")
        
        deep_index = 0
        if default_deep_model in deep_thinking_models:
            deep_index = deep_thinking_models.index(default_deep_model)
        
        quick_index = 0
        if default_quick_model in quick_thinking_models:
            quick_index = quick_thinking_models.index(default_quick_model)
        
        model_col1, model_col2 = st.columns(2)
        with model_col1:
            selected_deep_llm = st.selectbox(
                "🧠 Deep Thinking Model",
                options=deep_thinking_models,
                index=deep_index,
                help="Slow, thorough reasoning for complex analysis",
                key="deep_llm_model_select"
            )
        with model_col2:
            selected_quick_llm = st.selectbox(
                "⚡ Quick Thinking Model",
                options=quick_thinking_models,
                index=quick_index,
                help="Fast responses for quick summaries",
                key="quick_llm_model_select"
            )
        
        batch_allow_fallback = st.checkbox(
            "🔄 Allow model fallback (if selected model fails, try smaller models)",
            value=True,
            help="When enabled, if the selected model fails or times out, the system will automatically try smaller backup models. Disable this to force using only your selected model.",
            key="batch_allow_fallback"
        )
        
        try:
            from utils.training_config_schema import HYPERPARAMETER_HELP, get_lookback_limit
            hp_help = HYPERPARAMETER_HELP
        except ImportError:
            hp_help = {}
            def get_lookback_limit(m): return 365
        
        is_lstm_type = ml_model_type[0] in ['lstm', 'gru', 'bidirectional_lstm']
        max_lookback = get_lookback_limit(ml_model_type[0])
        
        st.markdown("**Training Hyperparameters**")
        
        step4_row2_col1, step4_row2_col2, step4_row2_col3, step4_row2_col4 = st.columns(4)
        
        with step4_row2_col1:
            lookback_help = hp_help.get('lookback', {}).get('help', 'Historical days for training')
            lookback_days = st.slider(
                "Lookback Days", 
                10, max_lookback, 
                min(preset_lookback, max_lookback), 
                10,
                help=lookback_help, 
                key="lookback_slider"
            )
            if lookback_days > 365:
                st.warning("⚠️ Lookback >365 days may include outdated market regimes. Old data could hurt predictions.")
            elif lookback_days > 180:
                st.caption("⚠️ Long lookback - monitor for signal dilution")
        
        with step4_row2_col2:
            forecast_help = hp_help.get('forecast_days', {}).get('help', 'Days ahead to predict')
            forecast_days = st.slider(
                "Forecast Days", 
                1, 30, 
                preset_forecast, 
                help=forecast_help, 
                key="forecast_slider"
            )
        
        with step4_row2_col3:
            epochs_help = hp_help.get('epochs', {}).get('help', 'Training iterations')
            epochs = st.slider(
                "Training Epochs", 
                10, 200, 
                preset_epochs, 
                10,
                help=epochs_help, 
                key="epochs_slider"
            )
        
        with step4_row2_col4:
            retention_days = st.slider(
                "Retention Days", 
                7, 365, 
                preset_retention, 
                help="How long to keep reports before cleanup", 
                key="retention_slider"
            )
        
        step4_row3_col1, step4_row3_col2, step4_row3_col3, step4_row3_col4 = st.columns(4)
        
        with step4_row3_col1:
            batch_size_help = hp_help.get('batch_size', {}).get('help', 'Samples per batch')
            batch_size_options = [16, 32, 64, 128, 256]
            default_batch_idx = 2
            if lookback_days > 240:
                default_batch_idx = 1
                st.caption("📉 Auto-reduced batch for long lookback")
            batch_size = st.selectbox(
                "Batch Size",
                options=batch_size_options,
                index=default_batch_idx,
                help=batch_size_help,
                key="batch_size_select"
            )
        
        with step4_row3_col2:
            batch_autotune = st.checkbox(
                "🔄 Batch Autotune",
                value=False,
                help="Automatically find optimal batch size (probes 256→512→1024→2048). Best for DGX Spark.",
                key="batch_autotune_check"
            )
        
        with step4_row3_col3:
            data_days_options = [30, 60, 90, 180, 365, 730, 1000]
            data_days = st.selectbox(
                "Days of Data",
                options=data_days_options,
                index=3,
                help="How many days of historical data to include in analysis",
                key="data_days_select"
            )
        
        with step4_row3_col4:
            st.caption(f"📊 Batch: {batch_size} | Data: {data_days}d")
            if batch_autotune:
                st.caption("🔄 Autotune enabled")
        
        n_estimators = 100
        xgb_max_depth = 6
        rf_max_depth = 15
        
        if ml_model_type[0] in ['xgboost', 'random_forest', 'ensemble']:
            with st.expander("🌲 Tree Model Settings", expanded=False):
                tree_col1, tree_col2 = st.columns(2)
                with tree_col1:
                    n_est_help = hp_help.get('xgboost_n_estimators', {}).get('help', 'Number of trees')
                    n_estimators = st.slider(
                        "Number of Trees", 
                        50, 500, 100, 50,
                        help=n_est_help, 
                        key="n_estimators_slider"
                    )
                with tree_col2:
                    depth_help = hp_help.get('xgboost_max_depth', {}).get('help', 'Tree depth')
                    if ml_model_type[0] == 'xgboost':
                        xgb_max_depth = st.slider("Max Depth", 2, 15, 6, help=depth_help, key="xgb_depth_slider")
                    else:
                        rf_max_depth = st.slider("Max Depth", 5, 50, 15, 5, help=depth_help, key="rf_depth_slider")
        
        mc_samples = 50
        if is_lstm_type:
            with st.expander("🎲 LSTM Prediction Settings", expanded=False):
                mc_col1, mc_col2 = st.columns(2)
                with mc_col1:
                    mc_samples = st.slider(
                        "Monte Carlo Samples",
                        min_value=10,
                        max_value=200,
                        value=50,
                        step=10,
                        help="Number of stochastic forward passes for uncertainty estimation. More samples = more accurate confidence intervals but slower predictions. 10-30: Fast, 50: Balanced, 100+: High precision.",
                        key="batch_mc_samples_slider"
                    )
                with mc_col2:
                    mc_speed = "⚡ Very Fast" if mc_samples <= 20 else "🚀 Fast" if mc_samples <= 40 else "⏱️ Moderate" if mc_samples <= 80 else "🐌 Slower"
                    st.markdown(f"**Speed:** {mc_speed}")
                    st.caption(f"Each prediction runs {mc_samples} forward passes with dropout enabled to estimate uncertainty bounds.")
        
        with st.expander("🔁 Multi-run (K Seeds)", expanded=False):
            mr_batch_col1, mr_batch_col2, mr_batch_col3 = st.columns(3)
            with mr_batch_col1:
                batch_multi_run_enabled = st.checkbox(
                    "Enable Multi-run",
                    value=False,
                    help="Run training K times with different random seeds to measure training instability.",
                    key='batch_multi_run_enabled_checkbox'
                )
            with mr_batch_col2:
                batch_multi_run_k = st.slider(
                    "K (runs)",
                    min_value=2,
                    max_value=5,
                    value=3,
                    step=1,
                    disabled=not batch_multi_run_enabled,
                    help="Number of training runs with different seeds.",
                    key='batch_multi_run_k_slider'
                )
            with mr_batch_col3:
                batch_seed_base = st.number_input(
                    "Seed Base",
                    min_value=0,
                    max_value=9999,
                    value=42,
                    step=1,
                    disabled=not batch_multi_run_enabled,
                    help="Base seed for reproducibility.",
                    key='batch_seed_base_input'
                )
            if batch_multi_run_enabled:
                st.warning(f"⚠️ Multi-run multiplies compute time by {batch_multi_run_k}x per ticker. Uses local training only.")
        
        # Advanced Hyperparameters Toggle (v1.1.0)
        batch_seed = 42
        batch_loss_function = 'mse'
        batch_early_stopping_enabled = True
        batch_early_stopping_patience = 10
        batch_lr_scheduler_enabled = True
        batch_lr_scheduler_factor = 0.5
        batch_rnn_gradient_clipnorm = 1.0
        batch_rnn_weight_decay = 0.0
        batch_rnn_dense_activation = 'relu'
        batch_xgboost_subsample = 0.8
        batch_xgboost_colsample = 0.8
        batch_xgboost_reg_lambda = 1.0
        batch_xgboost_gamma = 0.0
        batch_xgboost_min_child_weight = 1
        batch_xgboost_reg_alpha = 0.0
        batch_xgboost_early_stopping_rounds = 10
        batch_rf_max_features = 'sqrt'
        batch_rf_min_samples_leaf = 1
        batch_rf_bootstrap = True
        
        with st.expander("⚙️ Advanced Training Options", expanded=False):
            st.caption("Fine-tune model behavior for experienced users")
            
            adv_batch_col1, adv_batch_col2 = st.columns(2)
            
            with adv_batch_col1:
                batch_seed = st.number_input(
                    "Random Seed", value=42, min_value=1, max_value=99999, key='batch_adv_seed',
                    help=hp_help.get('seed', {}).get('help', "Random seed for reproducibility")
                )
                
                batch_loss_function = st.selectbox(
                    "Loss Function", ['mse', 'mae', 'huber'], index=0, key='batch_adv_loss_function',
                    help=hp_help.get('loss_function', {}).get('help', "Loss function for training")
                )
                
                if is_lstm_type:
                    st.markdown("**RNN Advanced**")
                    batch_rnn_gradient_clipnorm = st.slider(
                        "Gradient Clip Norm", 0.0, 5.0, 1.0, 0.1, key='batch_adv_rnn_gradient_clipnorm',
                        help=hp_help.get('rnn_gradient_clipnorm', {}).get('help', "Maximum gradient norm")
                    )
                    batch_rnn_weight_decay = st.slider(
                        "Weight Decay", 0.0, 0.1, 0.0, 0.001, key='batch_adv_rnn_weight_decay',
                        help=hp_help.get('rnn_weight_decay', {}).get('help', "L2 regularization strength")
                    )
                    batch_rnn_dense_activation = st.selectbox(
                        "Dense Activation", ['relu', 'leaky_relu', 'swish', 'gelu'], index=0, key='batch_adv_rnn_dense_activation',
                        help=hp_help.get('rnn_dense_activation', {}).get('help', "Activation function for dense layers")
                    )
            
            with adv_batch_col2:
                batch_early_stopping_enabled = st.checkbox(
                    "Enable Early Stopping", value=True, key='batch_adv_early_stopping_enabled',
                    help="Stop training early if validation loss stops improving"
                )
                batch_early_stopping_patience = st.slider(
                    "Early Stop Patience", 3, 30, 10, 1, key='batch_adv_early_stopping_patience',
                    help=hp_help.get('early_stopping_config', {}).get('help', "Epochs without improvement before stopping")
                ) if batch_early_stopping_enabled else 10
                
                batch_lr_scheduler_enabled = st.checkbox(
                    "Enable LR Scheduler", value=True, key='batch_adv_lr_scheduler_enabled',
                    help="Reduce learning rate when validation loss plateaus"
                )
                batch_lr_scheduler_factor = st.slider(
                    "LR Reduce Factor", 0.1, 0.9, 0.5, 0.1, key='batch_adv_lr_scheduler_factor',
                    help="Factor to reduce learning rate by"
                ) if batch_lr_scheduler_enabled else 0.5
                
                if ml_model_type[0] in ['xgboost', 'ensemble']:
                    st.markdown("**XGBoost Advanced**")
                    batch_xgboost_subsample = st.slider(
                        "Row Subsample", 0.5, 1.0, 0.8, 0.05, key='batch_adv_xgboost_subsample',
                        help=hp_help.get('xgboost_subsample', {}).get('help', "Fraction of samples per tree")
                    )
                    batch_xgboost_colsample = st.slider(
                        "Column Subsample", 0.5, 1.0, 0.8, 0.05, key='batch_adv_xgboost_colsample_bytree',
                        help=hp_help.get('xgboost_colsample_bytree', {}).get('help', "Fraction of features per tree")
                    )
                    batch_xgboost_gamma = st.slider(
                        "Gamma (Min Split Loss)", 0.0, 5.0, 0.0, 0.1, key='batch_adv_xgboost_gamma',
                        help=hp_help.get('xgboost_gamma', {}).get('help', "Minimum loss reduction for split")
                    )
                    batch_xgboost_min_child_weight = st.slider(
                        "Min Child Weight", 1, 10, 1, 1, key='batch_adv_xgboost_min_child_weight',
                        help=hp_help.get('xgboost_min_child_weight', {}).get('help', "Minimum sum of instance weight in child")
                    )
                    batch_xgboost_reg_lambda = st.slider(
                        "L2 Regularization", 0.0, 10.0, 1.0, 0.5, key='batch_adv_xgboost_reg_lambda',
                        help=hp_help.get('xgboost_reg_lambda', {}).get('help', "L2 regularization term")
                    )
                    batch_xgboost_reg_alpha = st.slider(
                        "L1 Regularization", 0.0, 10.0, 0.0, 0.5, key='batch_adv_xgboost_reg_alpha',
                        help=hp_help.get('xgboost_reg_alpha', {}).get('help', "L1 regularization term")
                    )
                    batch_xgboost_early_stopping_rounds = st.slider(
                        "Early Stopping Rounds", 0, 50, 10, 5, key='batch_adv_xgboost_early_stopping_rounds',
                        help=hp_help.get('xgboost_early_stopping_rounds', {}).get('help', "Rounds without improvement before stopping (0=disabled)")
                    )
                
                if ml_model_type[0] in ['random_forest', 'ensemble']:
                    st.markdown("**Random Forest Advanced**")
                    batch_rf_max_features = st.selectbox(
                        "Max Features", ['sqrt', 'log2', 'auto', '0.5', '0.75', '1.0'], index=0, key='batch_adv_rf_max_features',
                        help=hp_help.get('rf_max_features', {}).get('help', "Number of features to consider for best split")
                    )
                    batch_rf_min_samples_leaf = st.slider(
                        "Min Samples per Leaf", 1, 20, 1, 1, key='batch_adv_rf_min_samples_leaf',
                        help=hp_help.get('rf_min_samples_leaf', {}).get('help', "Minimum samples required at leaf node")
                    )
                    batch_rf_bootstrap = st.checkbox(
                        "Bootstrap Sampling", value=True, key='batch_adv_rf_bootstrap',
                        help=hp_help.get('rf_bootstrap', {}).get('help', "Sample with replacement when building trees")
                    )
        
        ensemble_type = 'voting'
        ensemble_voting_weights = 'lstm:0.4,xgboost:0.35,rf:0.25'
        ensemble_vote_type = 'soft'
        
        if ml_model_type[0] == 'ensemble':
            with st.expander("🎯 Ensemble Configuration", expanded=True):
                ens_help = hp_help.get('ensemble_type', {}).get('help', 'How to combine models')
                ensemble_type = st.selectbox(
                    "Ensemble Method",
                    options=['voting', 'bagging', 'stacking', 'blend'],
                    format_func=lambda x: {'voting': '🗳️ Voting', 'bagging': '🎒 Bagging', 'stacking': '📚 Stacking', 'blend': '🎨 Blend'}.get(x, x),
                    help=ens_help,
                    key="ensemble_type_select"
                )
                
                if ensemble_type == 'voting':
                    vote_col1, vote_col2 = st.columns(2)
                    with vote_col1:
                        ensemble_vote_type = st.radio(
                            "Vote Type",
                            options=['soft', 'hard'],
                            horizontal=True,
                            help="Soft: average probabilities. Hard: majority vote.",
                            key="vote_type_radio"
                        )
                    with vote_col2:
                        ensemble_voting_weights = st.text_input(
                            "Model Weights",
                            value='lstm:0.4,xgboost:0.35,rf:0.25',
                            help="Relative importance of each model",
                            key="voting_weights_input"
                        )
                elif ensemble_type == 'stacking':
                    stack_col1, stack_col2 = st.columns(2)
                    with stack_col1:
                        stacking_cv_folds = st.slider("CV Folds", 3, 10, 5, key="stacking_cv_slider")
                    with stack_col2:
                        stacking_meta = st.selectbox(
                            "Meta Model",
                            options=['linear', 'ridge', 'xgboost'],
                            index=1,
                            help="Final model combining base predictions",
                            key="stacking_meta_select"
                        )
        
        if any(t[0] in ['agent_quick', 'agent_debate'] for t in analysis_types):
            st.markdown("---")
            st.markdown("**🎭 AI Debate Settings**")
            with st.expander("Debate Configuration", expanded=False):
                debate_col1, debate_col2, debate_col3 = st.columns(3)
                with debate_col1:
                    debate_fast_mode = st.checkbox(
                        "⚡ Fast Mode",
                        value=False,
                        help="Skip critique phase for faster results (thesis + judge only). Recommended during batch processing or when GPU is busy.",
                        key="debate_fast_mode_check"
                    )
                with debate_col2:
                    debate_parallel = st.checkbox(
                        "🔀 Parallel Agents",
                        value=True,
                        help="Run Bull and Bear researchers simultaneously. Requires OLLAMA_NUM_PARALLEL=2.",
                        key="debate_parallel_check"
                    )
                with debate_col3:
                    debate_cache = st.checkbox(
                        "💾 Cache Results",
                        value=True,
                        help="Cache debate outputs to avoid recomputing for same inputs.",
                        key="debate_cache_check"
                    )
                
                token_col1, token_col2, token_col3 = st.columns(3)
                with token_col1:
                    st.caption("Thesis: 450 tokens")
                with token_col2:
                    st.caption("Critique: 350 tokens")
                with token_col3:
                    st.caption("Judge: 280 tokens")
        
        st.markdown("---")
        
        # ===== STEP 5: Scheduling =====
        st.markdown("### Step 5: Scheduling")
        
        step5_col1, step5_col2, step5_col3 = st.columns([2, 2, 2])
        
        with step5_col1:
            run_timing = st.radio(
                "When to run",
                options=["now", "scheduled"],
                format_func=lambda x: "▶️ Run Immediately" if x == "now" else "🗓️ Schedule for Later",
                horizontal=True,
                help="Run now or schedule for a specific date/time",
                key="run_timing_radio"
            )
        
        schedule_date = None
        schedule_time = None
        
        if run_timing == "scheduled":
            with step5_col2:
                schedule_date = st.date_input(
                    "Date",
                    value=dt_date.today(),
                    min_value=dt_date.today(),
                    help="Select the run date (today or later)",
                    key="schedule_date_input"
                )
            
            with step5_col3:
                time_options = []
                for hour in range(24):
                    for minute in [0, 15, 30, 45]:
                        time_options.append(dt_time_cls(hour, minute))
                
                schedule_time = st.selectbox(
                    "Time",
                    options=time_options,
                    format_func=lambda t: t.strftime("%I:%M %p"),
                    index=36,
                    help="15-minute increments",
                    key="schedule_time_select"
                )
        
        st.markdown("---")
        
        # ===== STEP 6: Review & Submit =====
        st.markdown("### Step 6: Review & Submit")
        
        # Build summary
        parsed_symbols_final = []
        if symbols_input.strip():
            for line in symbols_input.replace(',', '\n').split('\n'):
                sym = line.strip().upper()
                if sym and len(sym) <= 10:
                    parsed_symbols_final.append(sym)
            parsed_symbols_final = list(dict.fromkeys(parsed_symbols_final))
        
        total_jobs = len(parsed_symbols_final) * len(analysis_types)
        
        summary_col1, summary_col2 = st.columns(2)
        
        with summary_col1:
            st.markdown("**Batch Summary**")
            st.markdown(f"- **Name:** {batch_name or '(not set)'}")
            st.markdown(f"- **Symbols:** {len(parsed_symbols_final)} stocks")
            st.markdown(f"- **Analysis Types:** {len(analysis_types)}")
            st.markdown(f"- **Total Jobs:** {total_jobs}")
        
        with summary_col2:
            st.markdown("**Settings**")
            st.markdown(f"- **Model:** {ml_model_type[1]}")
            st.markdown(f"- **Lookback:** {lookback_days}d | Forecast: {forecast_days}d")
            st.markdown(f"- **ML Backend:** {ml_compute_backends.get(selected_ml_compute, selected_ml_compute)}")
            st.markdown(f"- **AI Backend:** {ai_compute_backends.get(selected_ai_compute, selected_ai_compute)}")
            if run_timing == "scheduled" and schedule_date and schedule_time:
                st.markdown(f"- **Scheduled:** {schedule_date.strftime('%b %d, %Y')} at {schedule_time.strftime('%I:%M %p')}")
            else:
                st.markdown("- **Execution:** Immediate")
        
        # Save as Preset option
        st.markdown("---")
        save_preset_col1, save_preset_col2 = st.columns([1, 2])
        with save_preset_col1:
            save_as_preset = st.checkbox("Save as new preset", key="save_as_preset_check")
        with save_preset_col2:
            preset_name = ""
            if save_as_preset:
                preset_name = st.text_input("Preset name", placeholder="e.g., Weekly Tech Analysis", key="new_preset_name")
        
        # Validation
        validation_errors = []
        if not batch_name:
            validation_errors.append("Batch name is required")
        if not parsed_symbols_final and data_source != "csv":
            validation_errors.append("At least one stock symbol is required")
        if data_source == "csv" and 'batch_csv_file' not in st.session_state:
            validation_errors.append("Please upload a CSV file")
        if not analysis_types:
            validation_errors.append("Select at least one analysis type")
        if has_quick and has_debate:
            validation_errors.append("Select only one AI analysis type")
        if save_as_preset and not preset_name:
            validation_errors.append("Preset name is required to save as preset")
        
        if validation_errors:
            st.warning("Please fix the following: " + ", ".join(validation_errors))
        
        # Submit button
        submit_col1, submit_col2, submit_col3 = st.columns([1, 2, 1])
        with submit_col2:
            submitted = st.button(
                "📦 Create Batch Job" if run_timing == "now" else "🗓️ Schedule Batch Job",
                type="primary",
                use_container_width=True,
                disabled=len(validation_errors) > 0,
                key="submit_batch_btn"
            )
        
        # Handle form submission
        if submitted and len(validation_errors) == 0:
            try:
                symbols = parsed_symbols_final
                csv_file_path = None
                
                # Handle CSV file upload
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
                            symbols = ['CSV_DATA'] if not symbols else symbols
                    except Exception as e:
                        st.warning(f"Could not parse symbols from CSV: {e}")
                        symbols = ['CSV_DATA'] if not symbols else symbols
                
                if not symbols:
                    st.error("No valid symbols found")
                else:
                    # Build config
                    config = {
                        'data_source': data_source,
                        'kaggle_dataset': kaggle_dataset,
                        'csv_file_path': csv_file_path,
                        'lookback_days': lookback_days,
                        'forecast_days': forecast_days,
                        'epochs': epochs,
                        'model_type': ml_model_type[0],
                        'n_estimators': n_estimators,
                        'ml_compute_backend': selected_ml_compute,
                        'ai_compute_backend': selected_ai_compute,
                        'llm_model_deep': selected_deep_llm,
                        'llm_model_quick': selected_quick_llm,
                        'retention_days': retention_days,
                        'description': batch_description,
                        'allow_fallback': batch_allow_fallback,
                        'mc_samples': mc_samples,
                        'batch_size': batch_size,
                        'batch_autotune': batch_autotune,
                        'data_days': data_days,
                        'multi_run_enabled': batch_multi_run_enabled,
                        'multi_run_k': batch_multi_run_k if batch_multi_run_enabled else 1,
                        'seed_base': batch_seed_base,
                        # Advanced options (v1.1.0)
                        'seed': batch_seed,
                        'loss_function': batch_loss_function,
                        'early_stopping_config': {
                            'enabled': batch_early_stopping_enabled,
                            'patience': batch_early_stopping_patience,
                            'min_delta': 0.0001,
                            'monitor': 'val_loss'
                        },
                        'lr_scheduler_config': {
                            'enabled': batch_lr_scheduler_enabled,
                            'factor': batch_lr_scheduler_factor,
                            'patience': 5,
                            'min_lr': 1e-5
                        },
                        'rnn_gradient_clipnorm': batch_rnn_gradient_clipnorm,
                        'rnn_weight_decay': batch_rnn_weight_decay,
                        'rnn_dense_activation': batch_rnn_dense_activation,
                        'xgboost_subsample': batch_xgboost_subsample,
                        'xgboost_colsample_bytree': batch_xgboost_colsample,
                        'xgboost_gamma': batch_xgboost_gamma,
                        'xgboost_min_child_weight': batch_xgboost_min_child_weight,
                        'xgboost_reg_lambda': batch_xgboost_reg_lambda,
                        'xgboost_reg_alpha': batch_xgboost_reg_alpha,
                        'xgboost_early_stopping_rounds': batch_xgboost_early_stopping_rounds,
                        'rf_max_features': batch_rf_max_features,
                        'rf_min_samples_leaf': batch_rf_min_samples_leaf,
                        'rf_bootstrap': batch_rf_bootstrap
                    }
                    
                    # Calculate scheduled datetime (convert local to UTC for storage)
                    scheduled_datetime = None
                    if run_timing == "scheduled" and schedule_date and schedule_time:
                        from datetime import datetime as datetime_mod
                        from zoneinfo import ZoneInfo
                        
                        local_dt = datetime_mod.combine(schedule_date, schedule_time).replace(
                            tzinfo=ZoneInfo("America/Los_Angeles")
                        )
                        
                        now_local = datetime_mod.now(ZoneInfo("America/Los_Angeles"))
                        if local_dt <= now_local:
                            st.error("Scheduled time must be in the future (local time).")
                            st.stop()
                        
                        scheduled_datetime = (
                            local_dt.astimezone(ZoneInfo("UTC"))
                            .replace(tzinfo=None)
                        )
                    
                    # Create the batch
                    batch_id = BatchJobRepository.create_batch(
                        name=batch_name,
                        owner=None,
                        config=config,
                        scheduled_at=scheduled_datetime
                    )
                    
                    # Add job items
                    for symbol in symbols:
                        for task_type, _ in analysis_types:
                            mode = 'quick' if task_type == 'agent_quick' else ('debate' if task_type == 'agent_debate' else None)
                            BatchJobRepository.add_job_item(
                                batch_id=batch_id,
                                symbol=symbol,
                                task_type=task_type,
                                config={**config, 'mode': mode},
                                priority=50
                            )
                    
                    # Queue the batch
                    BatchJobRepository.queue_batch(batch_id)
                    
                    # Save as preset if requested
                    if save_as_preset and preset_name:
                        preset_id = re.sub(r'[^a-z0-9_]', '_', preset_name.lower().strip())
                        preset_id = re.sub(r'_+', '_', preset_id).strip('_')
                        
                        task_types_list = [t[0] for t in analysis_types]
                        
                        try:
                            ScheduleTemplateRepository.create(
                                template_id=preset_id,
                                name=preset_name.strip(),
                                description=batch_description or f"Created from batch: {batch_name}",
                                tickers=symbols,
                                tickers_source="manual",
                                task_types=task_types_list,
                                lookback_days=lookback_days,
                                forecast_days=forecast_days,
                                epochs=epochs,
                                model_type=ml_model_type[0],
                                is_enabled=True,
                                retention_days=retention_days
                            )
                            st.info(f"Saved as preset: {preset_name}")
                        except Exception as e:
                            st.warning(f"Could not save preset: {e}")
                    
                    # Show success message
                    total_jobs = len(symbols) * len(analysis_types)
                    if scheduled_datetime:
                        st.success(f"🗓️ Scheduled batch '{batch_name}' with {total_jobs} jobs for {scheduled_datetime.strftime('%b %d, %Y at %I:%M %p')}")
                        st.info("The batch will run automatically at the scheduled time.")
                    else:
                        st.success(f"✅ Created batch '{batch_name}' with {total_jobs} jobs for {len(symbols)} stocks!")
                        st.info("The batch worker will process these jobs in the background.")
                    
                    st.session_state.batch_subtab = "📊 Queue Monitor"
                    st.rerun()
                    
            except Exception as e:
                st.error(f"Failed to create batch: {e}")
        
        # Tips section
        st.markdown("---")
        st.markdown("""
        **How Batch Analysis Works:**
        1. Configure your batch using the steps above
        2. The system queues your jobs for background processing
        3. A worker process runs each analysis (may take minutes to hours)
        4. Check the Queue Monitor tab to track progress
        
        **Tips:**
        - For fastest results, limit batches to 10-20 stocks
        - LSTM predictions take longer than technical analysis
        - AI Agent analysis requires the Ollama server running
        - Use presets to save and reuse your favorite configurations
        """)
    
    elif st.session_state.batch_subtab == "⚡ Quick Export":
        st.subheader("📦 Bundle Export - Package Reports for Alpha Insight")
        st.caption("Select completed batches and create a bundle.zip ready for transfer to Alpha Insight")
        
        from datetime import datetime as dt_now
        from utils.export_bundle import BUNDLES_BASE_DIR
        from utils.bundle_summary_generator import generate_ticker_summary
        from utils.batch_jobs_db import BundleHistoryRepository
        import zipfile
        import json
        from pathlib import Path
        
        st.markdown("---")
        
        # ===== Get Completed Batches =====
        try:
            all_batches = BatchJobRepository.get_all_batches()
            finished_statuses = ('completed', 'completed_with_errors', 'completed_early')
            completed_batches = [b for b in all_batches if b.get('status') in finished_statuses]
        except Exception as e:
            completed_batches = []
            st.warning(f"Could not load batches: {e}")
        
        if not completed_batches:
            st.info("📭 No finished batches available. Create and run a batch first using the Create Batch tab.")
        else:
            st.markdown("### Step 1: Select Batch")
            
            batch_details_cache = {}
            for b in completed_batches:
                batch_id = b['id']
                total_items = b.get('total_items', 0) or 0
                completed_items = b.get('completed_items', 0) or 0
                failed_items = b.get('failed_items', 0) or 0
                batch_cfg = b.get('config', {})
                if isinstance(batch_cfg, str):
                    try:
                        batch_cfg = json.loads(batch_cfg)
                    except:
                        batch_cfg = {}
                model_type = batch_cfg.get('model_type', 'N/A').upper() if batch_cfg.get('model_type') else ''
                created_date = str(b.get('created_at', ''))[:10] if b.get('created_at') else 'Unknown'
                label = f"{b.get('name', 'Unnamed')} | {total_items} analyses | {model_type} | {created_date}"
                batch_details_cache[batch_id] = {
                    'label': label,
                    'total': total_items,
                    'completed': completed_items,
                    'failed': failed_items,
                    'config': batch_cfg
                }
            
            selected_batch_id = st.selectbox(
                "Choose a completed batch to export",
                options=list(batch_details_cache.keys()),
                format_func=lambda x: batch_details_cache.get(x, {}).get('label', str(x)),
                key="bundle_batch_select"
            )
            
            selected_batch = next((b for b in completed_batches if b['id'] == selected_batch_id), None)
            
            if selected_batch:
                batch_config = batch_details_cache.get(selected_batch_id, {}).get('config', {})
                
                try:
                    batch_items = BatchJobRepository.get_batch_items(selected_batch_id)
                except Exception:
                    batch_items = []
                symbols_in_batch = list(set(item.get('symbol', '') for item in batch_items if item.get('symbol')))
                task_types_in_batch = list(set(item.get('task_type', '') for item in batch_items if item.get('task_type')))
                task_type_labels = {
                    'lstm_prediction': '🧠 LSTM',
                    'technical_analysis': '📊 Technical',
                    'agent_quick': '⚡ Quick AI',
                    'agent_debate': '🎭 Debate',
                    'agent_analysis': '🤖 AI Analysis'
                }
                task_display = [task_type_labels.get(t, t) for t in task_types_in_batch]
                
                with st.expander("📋 Batch Details", expanded=True):
                    det_col1, det_col2, det_col3, det_col4 = st.columns(4)
                    with det_col1:
                        st.metric("Total Analyses", batch_details_cache[selected_batch_id]['total'])
                        st.caption(f"✅ {batch_details_cache[selected_batch_id]['completed']} completed")
                        if batch_details_cache[selected_batch_id]['failed'] > 0:
                            st.caption(f"❌ {batch_details_cache[selected_batch_id]['failed']} failed")
                    with det_col2:
                        st.metric("Symbols", len(symbols_in_batch))
                        symbols_preview = ', '.join(symbols_in_batch[:5])
                        if len(symbols_in_batch) > 5:
                            symbols_preview += f" +{len(symbols_in_batch) - 5} more"
                        st.caption(symbols_preview)
                    with det_col3:
                        st.metric("Analysis Types", len(task_types_in_batch))
                        st.caption(', '.join(task_display))
                    with det_col4:
                        model_display = batch_config.get('model_type', 'N/A').upper() if batch_config.get('model_type') else 'N/A'
                        st.metric("Model", model_display)
                        st.caption(f"Source: {batch_config.get('data_source', 'N/A')}")
                    
                    st.markdown("---")
                    st.markdown("**Batch Timing**")
                    info_cols = st.columns(4)
                    with info_cols[0]:
                        st.caption(f"**Created:** {selected_batch.get('created_at', 'Unknown')}")
                    with info_cols[1]:
                        st.caption(f"**Completed:** {selected_batch.get('completed_at', 'N/A')}")
                    with info_cols[2]:
                        lookback = batch_config.get('lookback_days', 'N/A')
                        forecast = batch_config.get('forecast_days', 'N/A')
                        st.caption(f"**Lookback/Forecast:** {lookback}/{forecast} days")
                    with info_cols[3]:
                        epochs = batch_config.get('epochs', 'N/A')
                        st.caption(f"**Epochs:** {epochs}")
                    
                    st.markdown("---")
                    st.markdown("**All Hyperparameters**")
                    from utils.training_config_schema import format_hyperparameters_for_display
                    hp_display = format_hyperparameters_for_display(batch_config)
                    
                    hp_col1, hp_col2, hp_col3 = st.columns(3)
                    with hp_col1:
                        st.markdown("**Core Settings**")
                        for key, val in hp_display.get('core', {}).items():
                            st.caption(f"{key}: **{val}**")
                    
                    with hp_col2:
                        model_type_lower = batch_config.get('model_type', 'lstm').lower() if batch_config.get('model_type') else 'lstm'
                        if model_type_lower in ['lstm', 'gru', 'bidirectional_lstm', 'conv1d_lstm', 'transformer']:
                            st.markdown("**Neural Network**")
                            for key, val in hp_display.get('neural_network', {}).items():
                                st.caption(f"{key}: **{val}**")
                        elif hp_display.get('tree_models'):
                            st.markdown("**Tree Models**")
                            for key, val in hp_display.get('tree_models', {}).items():
                                st.caption(f"{key}: **{val}**")
                    
                    with hp_col3:
                        if hp_display.get('ensemble'):
                            st.markdown("**Ensemble**")
                            for key, val in hp_display.get('ensemble', {}).items():
                                st.caption(f"{key}: **{val}**")
                        elif hp_display.get('compute'):
                            st.markdown("**Compute**")
                            for key, val in hp_display.get('compute', {}).items():
                                if val and val != 'N/A':
                                    st.caption(f"{key}: **{val}**")
                
                st.markdown("---")
                st.markdown("### Step 2: Bundle Options")
                
                bundle_col1, bundle_col2 = st.columns(2)
                
                with bundle_col1:
                    bundle_name = st.text_input(
                        "Bundle Name",
                        value=f"export_{selected_batch.get('name', 'batch')}",
                        help="Name for the exported bundle file",
                        key="bundle_export_name"
                    )
                
                with bundle_col2:
                    st.markdown("**Include in Bundle:**")
                    inc_technical = st.checkbox("📊 Technical Analysis", value=True, key="bundle_inc_technical")
                    inc_prediction = st.checkbox("🧠 Predictions", value=True, key="bundle_inc_prediction")
                    inc_ai = st.checkbox("🤖 AI Analysis", value=True, key="bundle_inc_ai")
                    inc_pred_history = st.checkbox(
                        "📈 Prediction History", 
                        value=False, 
                        key="bundle_inc_pred_history",
                        help="Include past model runs from the Prediction Tracker (adds predictions/ folder)"
                    )
                
                st.markdown("---")
                st.markdown("### Step 3: Generate Bundle")
                
                if st.button("📦 Create Bundle", type="primary", use_container_width=True, key="bundle_create_btn"):
                    with st.spinner("Generating bundle..."):
                        try:
                            batch_results = BatchJobRepository.get_batch_results(selected_batch_id)
                            
                            if not batch_results:
                                st.warning("No completed results found in this batch.")
                            else:
                                run_key = dt_now.now().strftime("%Y%m%d_%H%M%S")
                                schedule_name = bundle_name.strip().replace(' ', '_') or "bundle_export"
                                
                                bundle_dir = Path(BUNDLES_BASE_DIR)
                                bundle_dir.mkdir(parents=True, exist_ok=True)
                                bundle_filename = f"{schedule_name}_{run_key}.zip"
                                bundle_path = bundle_dir / bundle_filename
                                
                                tickers = list(set(r.get('symbol', 'UNKNOWN') for r in batch_results))
                                task_types = list(set(r.get('task_type', 'unknown') for r in batch_results))
                                
                                with zipfile.ZipFile(bundle_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                                    from utils.training_config_schema import get_all_hyperparameters_dict
                                    all_hyperparams = get_all_hyperparameters_dict(batch_config)
                                    
                                    manifest = {
                                        "bundle_version": "1.1",
                                        "bundle_kind": "report",
                                        "schema_version": 2,
                                        "schedule_name": schedule_name,
                                        "run_key": run_key,
                                        "source_batch_id": selected_batch_id,
                                        "source_batch_name": selected_batch.get('name', 'Unknown'),
                                        "generated_at": dt_now.now().isoformat() + "Z",
                                        "generator": "PreMarketML Bundle Export",
                                        "tickers": tickers,
                                        "task_types": task_types,
                                        "includes": {
                                            "predictions": inc_pred_history
                                        },
                                        "contents": {
                                            "ticker_count": len(tickers),
                                            "job_count": len(batch_results)
                                        },
                                        "hyperparameters": all_hyperparams,
                                        "training_config": {
                                            "model_type": batch_config.get('model_type', 'lstm'),
                                            "epochs": batch_config.get('epochs', 50),
                                            "batch_size": batch_config.get('batch_size', 64),
                                            "lookback_days": batch_config.get('lookback_days', batch_config.get('lookback', 60)),
                                            "forecast_days": batch_config.get('forecast_days', 5),
                                            "lstm_units": batch_config.get('lstm_units', 128),
                                            "dropout_rate": batch_config.get('dropout_rate', 0.2),
                                            "learning_rate": batch_config.get('learning_rate', 0.001),
                                            "xgboost_n_estimators": batch_config.get('xgboost_n_estimators', 200),
                                            "xgboost_max_depth": batch_config.get('xgboost_max_depth', 6),
                                            "xgboost_learning_rate": batch_config.get('xgboost_learning_rate', 0.1),
                                            "rf_n_estimators": batch_config.get('rf_n_estimators', 200),
                                            "rf_max_depth": batch_config.get('rf_max_depth', 15),
                                            "ensemble_config": batch_config.get('ensemble_config'),
                                        },
                                        "data_source": {
                                            "source": batch_config.get('data_source'),
                                            "dataset": batch_config.get('kaggle_dataset', batch_config.get('dataset_name')),
                                        },
                                        "compute_config": {
                                            "ml_backend": batch_config.get('ml_compute_backend', batch_config.get('compute_backend', 'auto')),
                                            "ai_backend": batch_config.get('ai_compute_backend', 'auto'),
                                            "llm_model": batch_config.get('llm_model', batch_config.get('deep_llm_model')),
                                            "engine": batch_config.get('engine'),
                                            "provider": batch_config.get('provider', 'ollama'),
                                        }
                                    }
                                    
                                    run_summary = {
                                        "schedule_name": schedule_name,
                                        "run_key": run_key,
                                        "source_batch": {
                                            "id": selected_batch_id,
                                            "name": selected_batch.get('name'),
                                            "created_at": str(selected_batch.get('created_at')),
                                            "config": batch_config
                                        },
                                        "total_tickers": len(tickers),
                                        "total_jobs": len(batch_results),
                                        "task_types": task_types,
                                        "generated_at": dt_now.now().isoformat() + "Z",
                                        "hyperparameters": all_hyperparams,
                                        "training_config": {
                                            "model_type": batch_config.get('model_type', 'lstm'),
                                            "epochs": batch_config.get('epochs', 50),
                                            "batch_size": batch_config.get('batch_size', 64),
                                            "lookback_days": batch_config.get('lookback_days', batch_config.get('lookback', 60)),
                                            "forecast_days": batch_config.get('forecast_days', 5),
                                            "lstm_units": batch_config.get('lstm_units', 128),
                                            "dropout_rate": batch_config.get('dropout_rate', 0.2),
                                            "learning_rate": batch_config.get('learning_rate', 0.001),
                                            "xgboost_n_estimators": batch_config.get('xgboost_n_estimators', 200),
                                            "xgboost_max_depth": batch_config.get('xgboost_max_depth', 6),
                                            "xgboost_learning_rate": batch_config.get('xgboost_learning_rate', 0.1),
                                            "rf_n_estimators": batch_config.get('rf_n_estimators', 200),
                                            "rf_max_depth": batch_config.get('rf_max_depth', 15),
                                            "ensemble_config": batch_config.get('ensemble_config'),
                                        }
                                    }
                                    zf.writestr("run_summary.json", json.dumps(run_summary, indent=2, default=str))
                                    
                                    ticker_results = {}
                                    for result_row in batch_results:
                                        ticker = result_row.get('symbol', 'UNKNOWN')
                                        task_type = result_row.get('task_type', 'unknown')
                                        
                                        report_json_str = result_row.get('report_json', '{}')
                                        try:
                                            result = json.loads(report_json_str) if report_json_str else {}
                                        except:
                                            result = {"raw": report_json_str}
                                        
                                        if task_type == 'technical_analysis' and not inc_technical:
                                            continue
                                        if task_type == 'lstm_prediction' and not inc_prediction:
                                            continue
                                        if task_type in ['agent_quick', 'agent_debate', 'agent_analysis'] and not inc_ai:
                                            continue
                                        
                                        if ticker not in ticker_results:
                                            ticker_results[ticker] = {
                                                "ticker": ticker,
                                                "status": "completed",
                                                "generated_at": str(result_row.get('created_at', dt_now.now().isoformat())),
                                                "source_batch_id": selected_batch_id,
                                                "analyses": {}
                                            }
                                        
                                        item_summary = result_row.get('summary')
                                        if item_summary and task_type in ['agent_quick', 'agent_debate', 'agent_analysis']:
                                            if isinstance(result, dict):
                                                result['summary'] = item_summary
                                            else:
                                                result = {"result": result, "summary": item_summary}
                                        
                                        ticker_results[ticker]["analyses"][task_type] = result
                                    
                                    empty_analyses = []
                                    for t, data in ticker_results.items():
                                        for atype, aval in data.get("analyses", {}).items():
                                            if atype in ['agent_quick', 'agent_debate', 'agent_analysis']:
                                                if not aval or (isinstance(aval, dict) and not aval.get('result') and not aval.get('summary') and not aval.get('analysis')):
                                                    empty_analyses.append(f"{t}/{atype}")
                                    
                                    if empty_analyses:
                                        st.error(f"❌ Bundle export failed: Empty analysis data for: {', '.join(empty_analyses[:5])}{'...' if len(empty_analyses) > 5 else ''}")
                                        st.info("The batch job completed but analysis results were not saved properly. Please re-run the batch.")
                                        raise ValueError(f"Empty analysis data detected for {len(empty_analyses)} items")
                                    
                                    progress_bar = st.progress(0, text="Generating summaries...")
                                    total_tickers = len(ticker_results)
                                    
                                    for idx, (ticker, report_data) in enumerate(ticker_results.items()):
                                        progress_bar.progress((idx + 1) / total_tickers, text=f"Generating summary for {ticker}...")
                                        
                                        summary_data = generate_ticker_summary(ticker, report_data.get("analyses", {}))
                                        report_data["summary"] = summary_data.get("summary", f"Analysis complete for {ticker}")
                                        report_data["overall_stance"] = summary_data.get("overall_stance", "neutral")
                                        report_data["confidence"] = summary_data.get("confidence", 0.5)
                                        report_data["key_factors"] = summary_data.get("key_factors", [])
                                        report_data["risk_level"] = summary_data.get("risk_level", "medium")
                                        
                                        for atype in ['agent_debate', 'agent_quick', 'agent_analysis']:
                                            agent_data = report_data.get("analyses", {}).get(atype, {})
                                            if agent_data:
                                                agent_result = agent_data.get('result', agent_data)
                                                final_decision = agent_result.get('final_decision', {}) if isinstance(agent_result, dict) else {}
                                                if final_decision:
                                                    action = str(final_decision.get('action', 'HOLD')).upper()
                                                    bias_map = {'BUY': 'BULLISH', 'SELL': 'BEARISH', 'HOLD': 'NEUTRAL'}
                                                    rationale = final_decision.get('rationale', '') or ''
                                                    key_takeaway = rationale[:300].strip() if rationale else report_data.get("summary", "Analysis complete")
                                                    
                                                    report_data["ai_summary"] = {
                                                        "key_takeaway": key_takeaway,
                                                        "overall_bias": bias_map.get(action, 'NEUTRAL'),
                                                        "confidence": final_decision.get('confidence', 0.5),
                                                        "action": action,
                                                        "risk_approved": final_decision.get('risk_approved', False),
                                                        "risk_notes": final_decision.get('risk_notes', '')
                                                    }
                                                    break
                                        
                                        zf.writestr(f"{ticker}/report.json", json.dumps(report_data, indent=2, default=str))
                                        
                                        # Generate chart_data.json for backtest visualization
                                        lstm_analysis = report_data.get("analyses", {}).get("lstm_prediction", {})
                                        if lstm_analysis:
                                            chart_data = {"ticker": ticker}
                                            
                                            # Add company name from ticker database
                                            try:
                                                ticker_db_path = os.path.join(os.path.dirname(__file__), 'utils', 'ticker_database.json')
                                                with open(ticker_db_path, 'r') as f:
                                                    ticker_db = json.load(f)
                                                company_name = ticker_db.get(ticker.upper())
                                                if company_name:
                                                    chart_data["name"] = company_name
                                            except Exception:
                                                pass
                                            
                                            # Extract backtest data (local training only)
                                            backtest_raw = lstm_analysis.get("backtest", {})
                                            if backtest_raw and isinstance(backtest_raw, dict):
                                                predictions = backtest_raw.get("predictions", [])
                                                actuals = backtest_raw.get("actuals", [])
                                                dates = backtest_raw.get("dates", [])
                                                backtest_arr = []
                                                for i in range(min(len(predictions), len(actuals))):
                                                    entry = {
                                                        "predicted": round(float(predictions[i]), 2) if predictions[i] else 0,
                                                        "actual": round(float(actuals[i]), 2) if actuals[i] else 0
                                                    }
                                                    if dates and i < len(dates):
                                                        entry["date"] = dates[i]
                                                    backtest_arr.append(entry)
                                                if backtest_arr:
                                                    chart_data["backtest"] = backtest_arr
                                            
                                            # Extract forecast (future predictions)
                                            forecast_prices = lstm_analysis.get("predictions", [])
                                            if forecast_prices:
                                                from datetime import datetime as dt, timedelta
                                                forecast_arr = []
                                                # Start from the day after the last data point
                                                price_history = lstm_analysis.get("price_history", [])
                                                if price_history:
                                                    last_date_str = price_history[-1].get('t', '')
                                                    try:
                                                        last_date = dt.strptime(last_date_str[:10], '%Y-%m-%d')
                                                    except Exception:
                                                        last_date = dt.now()
                                                else:
                                                    last_date = dt.now()
                                                
                                                for i, pred in enumerate(forecast_prices):
                                                    forecast_date = last_date + timedelta(days=i+1)
                                                    # Skip weekends
                                                    while forecast_date.weekday() >= 5:
                                                        forecast_date += timedelta(days=1)
                                                    forecast_arr.append({
                                                        "date": forecast_date.strftime('%Y-%m-%d'),
                                                        "predicted": round(float(pred), 2)
                                                    })
                                                if forecast_arr:
                                                    chart_data["forecast"] = forecast_arr
                                            
                                            # Extract metrics (check both local and remote training formats)
                                            metrics_raw = lstm_analysis.get("metrics", {})
                                            if not metrics_raw:
                                                # Remote training stores metrics under remote_metrics
                                                metrics_raw = lstm_analysis.get("remote_metrics", {})
                                            if metrics_raw and isinstance(metrics_raw, dict):
                                                mae_val = metrics_raw.get("mae", 0) or 0
                                                mse_val = metrics_raw.get("mse", 0) or 0
                                                rmse_val = metrics_raw.get("rmse") or (float(mse_val ** 0.5) if mse_val else 0)
                                                chart_data["metrics"] = {
                                                    "mae": round(float(mae_val), 4),
                                                    "mse": round(float(mse_val), 6),
                                                    "rmse": round(float(rmse_val), 4)
                                                }
                                            
                                            # Extract price history and calculate Bollinger bands + candles
                                            price_history = lstm_analysis.get("price_history", [])
                                            if price_history:
                                                # Generate candles array for candlestick charts
                                                candles_arr = []
                                                for ph in price_history:
                                                    candle = {
                                                        "date": ph.get('t', ''),
                                                        "open": round(float(ph.get('o', ph.get('open', 0))), 2),
                                                        "high": round(float(ph.get('h', ph.get('high', 0))), 2),
                                                        "low": round(float(ph.get('l', ph.get('low', 0))), 2),
                                                        "close": round(float(ph.get('c', ph.get('close', 0))), 2),
                                                    }
                                                    vol = ph.get('v', ph.get('volume', 0))
                                                    if vol:
                                                        candle["volume"] = int(vol)
                                                    candles_arr.append(candle)
                                                if candles_arr:
                                                    chart_data["candles"] = candles_arr
                                                
                                                # Calculate Bollinger bands
                                                if len(price_history) >= 20:
                                                    try:
                                                        import numpy as np
                                                        closes = [c.get('c', c.get('close', 0)) for c in price_history]
                                                        closes = np.array(closes, dtype=float)
                                                        
                                                        window = 20
                                                        sma = np.convolve(closes, np.ones(window)/window, mode='valid')
                                                        rolling_std = []
                                                        for i in range(len(sma)):
                                                            window_data = closes[i:i+window]
                                                            rolling_std.append(np.std(window_data))
                                                        rolling_std = np.array(rolling_std)
                                                        
                                                        upper = sma + 2 * rolling_std
                                                        lower = sma - 2 * rolling_std
                                                        
                                                        bollinger_arr = []
                                                        for i in range(len(sma)):
                                                            idx = window - 1 + i
                                                            if idx < len(price_history):
                                                                t = price_history[idx].get('t', '')
                                                                bollinger_arr.append({
                                                                    "date": t,
                                                                    "upper": round(float(upper[i]), 2),
                                                                    "middle": round(float(sma[i]), 2),
                                                                    "lower": round(float(lower[i]), 2)
                                                                })
                                                        if bollinger_arr:
                                                            chart_data["bollinger"] = bollinger_arr
                                                    except Exception:
                                                        pass
                                            
                                            # Only write if we have meaningful data
                                            if chart_data.get("backtest") or chart_data.get("metrics") or chart_data.get("forecast"):
                                                zf.writestr(f"{ticker}/chart_data.json", json.dumps(chart_data, indent=2, default=str))
                                    
                                    if inc_pred_history:
                                        progress_bar.progress(0.95, text="Adding prediction history...")
                                        from utils.export_bundle import write_prediction_history_to_zip
                                        pred_runs_count = write_prediction_history_to_zip(
                                            zf=zf,
                                            symbols=tickers,
                                            max_runs_per_symbol=50
                                        )
                                        if pred_runs_count > 0:
                                            manifest["contents"]["prediction_runs"] = pred_runs_count
                                    
                                    zf.writestr("manifest.json", json.dumps(manifest, indent=2, default=str))
                                    
                                    progress_bar.empty()
                                
                                BundleHistoryRepository.save_bundle(
                                    name=schedule_name,
                                    tickers=tickers,
                                    source="batch_lab",
                                    file_path=str(bundle_path),
                                    config={
                                        "source_batch_id": selected_batch_id,
                                        "source_batch_name": selected_batch.get('name'),
                                        "include_technical": inc_technical,
                                        "include_prediction": inc_prediction,
                                        "include_ai": inc_ai,
                                        "include_prediction_history": inc_pred_history
                                    }
                                )
                                
                                st.session_state['bundle_export_path'] = str(bundle_path)
                                st.success(f"✅ Bundle created: {bundle_filename}")
                                st.rerun()
                                
                        except Exception as e:
                            st.error(f"❌ Error creating bundle: {e}")
            
            if 'bundle_export_path' in st.session_state:
                bundle_path = st.session_state['bundle_export_path']
                if os.path.exists(bundle_path):
                    st.markdown("---")
                    st.markdown("### 📥 Download Your Bundle")
                    
                    with open(bundle_path, 'rb') as f:
                        bundle_data = f.read()
                    
                    st.download_button(
                        label="📥 Download bundle.zip",
                        data=bundle_data,
                        file_name=os.path.basename(bundle_path),
                        mime="application/zip",
                        use_container_width=True,
                        key="bundle_download_btn"
                    )
                    
                    st.caption(f"Bundle size: {len(bundle_data) / 1024:.1f} KB")
                    
                    if st.button("🗑️ Clear", key="bundle_clear_btn"):
                        del st.session_state['bundle_export_path']
                        st.rerun()
    
    elif st.session_state.batch_subtab == "📊 Queue Monitor":
        st.subheader("Batch Job Queue Monitor")
        
        col_refresh, col_auto, col_stop, col_stats = st.columns([1, 1, 1, 2])
        with col_refresh:
            if st.button("🔄 Refresh", use_container_width=True):
                st.rerun()
        
        with col_auto:
            auto_refresh = st.checkbox("Auto-refresh (10s)", value=st.session_state.get('batch_auto_refresh', False), key='batch_auto_refresh_toggle')
            st.session_state.batch_auto_refresh = auto_refresh
        
        with col_stop:
            if st.button("🛑 Emergency Stop", use_container_width=True, type="primary"):
                cancelled_count = BatchJobRepository.cancel_all_active_jobs()
                st.session_state.batch_auto_refresh = False
                if 'batch_auto_refresh_toggle' in st.session_state:
                    del st.session_state['batch_auto_refresh_toggle']
                st.success(f"Stopped {cancelled_count} active jobs")
                st.rerun()
        
        with col_stats:
            stats = BatchJobRepository.get_queue_stats()
            stat_cols = st.columns(6)
            with stat_cols[0]:
                st.metric("Scheduled", stats.get('scheduled_batches', 0))
            with stat_cols[1]:
                st.metric("Queued", stats.get('queued', 0))
            with stat_cols[2]:
                st.metric("Running", stats.get('running', 0))
            with stat_cols[3]:
                st.metric("Completed", stats.get('completed', 0))
            with stat_cols[4]:
                st.metric("Failed", stats.get('failed', 0))
            with stat_cols[5]:
                st.metric("Active", stats.get('active_batches', 0))
        
        st.markdown("---")
        
        batches = BatchJobRepository.get_all_batches(limit=20)
        batches = [b for b in batches if b['status'] != 'scheduled']
        
        if not batches:
            st.info("No batch jobs found. Create one in the 'Create Batch' tab!")
        else:
            for batch in batches:
                status = batch['status']
                status_emoji = {
                    'draft': '📝',
                    'queued': '⏳',
                    'scheduled': '📅',
                    'running': '🔄',
                    'paused': '⏸️',
                    'completed': '✅',
                    'completed_with_errors': '⚠️',
                    'completed_early': '⏩',
                    'cancelled': '❌',
                    'failed': '💥'
                }.get(status, '❓')
                
                total = batch['total_items'] or 0
                completed = batch['completed_items'] or 0
                failed = batch['failed_items'] or 0
                
                terminal = completed + failed
                if total > 0:
                    # never allow terminal > total
                    terminal = min(total, terminal)
                    progress = terminal / total
                else:
                    progress = 0.0
                
                # Clamp as a last line of defense (Streamlit requirement)
                progress = max(0.0, min(1.0, progress))
                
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
                        
                        # Debug signal if counters drift
                        if total > 0 and (completed + failed) > total:
                            st.warning(f"Progress overflow: completed={completed}, failed={failed}, total={total} (clamped)")
                        
                        if failed > 0:
                            st.warning(f"{failed} job(s) failed")
                            if st.button("🔄 Retry Failed", key=f"retry_{batch['id']}", use_container_width=True):
                                retried = BatchJobRepository.retry_failed_items(batch['id'])
                                st.success(f"Re-queued {retried} failed job(s)")
                                st.rerun()
                    
                    with col_actions:
                        if status in ['completed', 'completed_with_errors', 'completed_early']:
                            if st.button("📋 View Reports", key=f"view_{batch['id']}", use_container_width=True):
                                st.session_state.batch_view_id = batch['id']
                                st.session_state.batch_subtab = "📋 View Reports"
                                st.rerun()
                        
                        if status in ['queued', 'running']:
                            if st.button("⏸️ Pause", key=f"pause_{batch['id']}", use_container_width=True):
                                BatchJobRepository.pause_batch(batch['id'])
                                st.rerun()
                            
                            end_early_key = f"end_early_{batch['id']}"
                            confirm_key = f"confirm_end_early_{batch['id']}"
                            
                            if st.session_state.get(confirm_key):
                                st.warning("End batch early? Completed items will be preserved for bundling.")
                                col_yes, col_no = st.columns(2)
                                with col_yes:
                                    if st.button("✅ Yes, End Now", key=f"confirm_yes_{batch['id']}", use_container_width=True):
                                        result = BatchJobRepository.end_batch_early(batch['id'])
                                        if result['success']:
                                            st.success(f"Ended early: {result['completed_items']} completed, {result['cancelled_items']} cancelled")
                                            st.session_state[confirm_key] = False
                                            st.rerun()
                                        else:
                                            st.error(result.get('error', 'Failed to end batch'))
                                with col_no:
                                    if st.button("❌ Cancel", key=f"confirm_no_{batch['id']}", use_container_width=True):
                                        st.session_state[confirm_key] = False
                                        st.rerun()
                            else:
                                if st.button("⏩ End Early", key=end_early_key, use_container_width=True, help="Stop batch and bundle completed results"):
                                    st.session_state[confirm_key] = True
                                    st.rerun()
                        
                        if status == 'paused':
                            if st.button("▶️ Resume", key=f"resume_{batch['id']}", use_container_width=True):
                                BatchJobRepository.resume_batch(batch['id'])
                                st.rerun()
                        
                        if status in ['draft', 'queued', 'scheduled', 'paused']:
                            if st.button("❌ Cancel", key=f"cancel_{batch['id']}", use_container_width=True):
                                BatchJobRepository.cancel_batch(batch['id'])
                                st.rerun()
                        
                        if status in ['completed', 'completed_with_errors', 'completed_early', 'cancelled', 'failed']:
                            if st.button("🗑️ Delete", key=f"delete_{batch['id']}", use_container_width=True):
                                BatchJobRepository.delete_batch(batch['id'])
                                st.rerun()
                    
                    items = BatchJobRepository.get_batch_items(batch['id'])
                    if items:
                        first_item = items[0] if items else {}
                        item_config = first_item.get('config_json', '{}')
                        if isinstance(item_config, str):
                            try:
                                item_config = json.loads(item_config)
                            except:
                                item_config = {}
                        
                        if item_config:
                            st.markdown("**Batch Parameters:**")
                            param_cols = st.columns(4)
                            with param_cols[0]:
                                model_type = item_config.get('model_type', 'N/A')
                                st.markdown(f"**Model:** {model_type.upper() if model_type != 'N/A' else 'N/A'}")
                            with param_cols[1]:
                                epochs = item_config.get('epochs', 'N/A')
                                st.markdown(f"**Epochs:** {epochs}")
                            with param_cols[2]:
                                lookback = item_config.get('lookback_days', 'N/A')
                                st.markdown(f"**Lookback:** {lookback} days")
                            with param_cols[3]:
                                forecast = item_config.get('forecast_days', 'N/A')
                                st.markdown(f"**Forecast:** {forecast} days")
                            
                            param_cols2 = st.columns(5)
                            with param_cols2[0]:
                                data_source = item_config.get('data_source', 'N/A')
                                st.markdown(f"**Source:** {data_source}")
                            with param_cols2[1]:
                                dataset = item_config.get('kaggle_dataset', item_config.get('dataset_name', 'N/A'))
                                st.markdown(f"**Dataset:** {dataset}")
                            with param_cols2[2]:
                                engine = item_config.get('engine', 'N/A')
                                if engine != 'N/A':
                                    engine_display = engine.replace('_', ' ').title()[:20]
                                    st.markdown(f"**Engine:** {engine_display}")
                            with param_cols2[3]:
                                prompt_v = item_config.get('prompt_version', 'N/A')
                                st.markdown(f"**Prompt:** {prompt_v}")
                            with param_cols2[4]:
                                compute_backend = item_config.get('compute_backend', 'auto')
                                backend_labels = {
                                    'auto': '🔄 Auto',
                                    'gpu_server': '🖥️ GPU Server',
                                    'thor_jetson': '🤖 Thor',
                                    'dgx_local': '⚡ DGX'
                                }
                                backend_display = backend_labels.get(compute_backend, compute_backend)
                                st.markdown(f"**Backend:** {backend_display}")
                            st.markdown("")
                        
                        st.markdown("**Job Details:**")
                        for item in items:
                            item_id = item['id']
                            item_status = item['status']
                            item_emoji = {'pending': '⏸️', 'queued': '⏳', 'running': '🔄', 'completed': '✅', 'failed': '❌', 'cancelled': '⏹️'}.get(item_status, '❓')
                            task_display = {'lstm_prediction': '🧠 LSTM', 'technical_analysis': '📊 Tech', 'agent_analysis': '🤖 AI', 'agent_quick': '⚡ Quick AI', 'agent_debate': '🎭 Debate'}.get(item['task_type'], item['task_type'])
                            error_msg = item.get('error_message', '')[:50] if item.get('error_message') else ''
                            
                            duration_str = ""
                            if item.get('started_at') and item.get('completed_at'):
                                try:
                                    from datetime import datetime
                                    start_ts = item['started_at']
                                    end_ts = item['completed_at']
                                    start = datetime.fromisoformat(start_ts.replace('Z', '+00:00')) if isinstance(start_ts, str) else start_ts
                                    end = datetime.fromisoformat(end_ts.replace('Z', '+00:00')) if isinstance(end_ts, str) else end_ts
                                    duration_secs = (end - start).total_seconds()
                                    if duration_secs < 60:
                                        duration_str = f"⏱️ {duration_secs:.1f}s"
                                    elif duration_secs < 3600:
                                        duration_str = f"⏱️ {duration_secs/60:.1f}m"
                                    else:
                                        duration_str = f"⏱️ {duration_secs/3600:.1f}h"
                                except:
                                    duration_str = ""
                            
                            item_col1, item_col2, item_col3, item_col4, item_col5, item_col6 = st.columns([2, 2, 1.5, 1.5, 0.7, 0.7])
                            with item_col1:
                                st.markdown(f"**{item['symbol']}** - {task_display}")
                            with item_col2:
                                st.markdown(f"{item_emoji} {item_status}")
                            with item_col3:
                                if duration_str:
                                    st.markdown(duration_str)
                            with item_col4:
                                if error_msg:
                                    st.caption(error_msg)
                            with item_col5:
                                if item_status in ['failed', 'running', 'cancelled']:
                                    if st.button("🔄", key=f"retry_item_{item_id}", help="Retry this item"):
                                        if BatchJobRepository.requeue_for_retry(item_id):
                                            st.success("Requeued!")
                                            st.rerun()
                            with item_col6:
                                if st.button("🗑️", key=f"del_item_{item_id}", help="Delete this item"):
                                    st.session_state[f"confirm_del_item_{item_id}"] = True
                            
                            if st.session_state.get(f"confirm_del_item_{item_id}", False):
                                st.warning(f"Delete {item['symbol']} - {task_display}?")
                                cdel1, cdel2 = st.columns(2)
                                with cdel1:
                                    if st.button("✅ Yes", key=f"cdel_yes_{item_id}"):
                                        if BatchJobRepository.delete_batch_item(item_id):
                                            st.success("Deleted")
                                            del st.session_state[f"confirm_del_item_{item_id}"]
                                            st.rerun()
                                with cdel2:
                                    if st.button("❌ No", key=f"cdel_no_{item_id}"):
                                        del st.session_state[f"confirm_del_item_{item_id}"]
                                        st.rerun()
        
        if st.session_state.get('batch_auto_refresh', False):
            stats = BatchJobRepository.get_queue_stats()
            has_active_jobs = stats.get('running', 0) > 0 or stats.get('queued', 0) > 0
            was_monitoring_active = st.session_state.get('batch_was_monitoring_active', False)
            
            if has_active_jobs:
                st.session_state.batch_was_monitoring_active = True
                import time as time_module
                placeholder = st.empty()
                placeholder.info("🔄 Auto-refreshing in 10 seconds...")
                time_module.sleep(10)
                st.rerun()
            elif was_monitoring_active:
                st.session_state.batch_was_monitoring_active = False
                st.session_state.batch_auto_refresh = False
                if 'batch_auto_refresh_toggle' in st.session_state:
                    del st.session_state['batch_auto_refresh_toggle']
                st.toast("✅ All jobs completed!")
                st.rerun()
    
    elif st.session_state.batch_subtab == "📋 View Reports":
        st.subheader("Analysis Reports")
        
        with st.expander("🗑️ Manage Batches", expanded=False):
            st.markdown("**Delete incomplete or problematic batches**")
            
            manage_status_filter = st.selectbox(
                "Filter by Status",
                options=["all", "running", "queued", "failed", "completed", "completed_with_errors", "cancelled", "draft"],
                index=0,
                key="manage_batch_status_filter"
            )
            
            if manage_status_filter == "all":
                all_batches_manage = BatchJobRepository.get_all_batches(limit=50)
            else:
                all_batches_manage = BatchJobRepository.get_all_batches(status=manage_status_filter, limit=50)
            
            if not all_batches_manage:
                st.info("No batches found with the selected filter.")
            else:
                for batch in all_batches_manage:
                    batch_id = batch['id']
                    batch_name = batch['name']
                    batch_status = batch.get('status', 'unknown')
                    created_at = batch.get('created_at', '')[:16] if batch.get('created_at') else 'N/A'
                    
                    status_emoji = {
                        'completed': '✅', 'completed_with_errors': '⚠️', 'running': '🔄',
                        'queued': '⏳', 'failed': '❌', 'cancelled': '🚫', 'draft': '📝'
                    }.get(batch_status, '❓')
                    
                    col1, col2, col3 = st.columns([3, 1, 1])
                    with col1:
                        st.markdown(f"**{batch_name}** ({batch_id})")
                        st.caption(f"{status_emoji} {batch_status} | Created: {created_at}")
                    with col2:
                        st.markdown(f"Items: {batch.get('total_items', 0)}")
                    with col3:
                        if st.button("🗑️ Delete", key=f"delete_batch_{batch_id}", type="secondary"):
                            st.session_state[f"confirm_delete_{batch_id}"] = True
                    
                    if st.session_state.get(f"confirm_delete_{batch_id}", False):
                        st.warning(f"⚠️ Are you sure you want to delete '{batch_name}'? This cannot be undone.")
                        confirm_col1, confirm_col2 = st.columns(2)
                        with confirm_col1:
                            if st.button("✅ Yes, Delete", key=f"confirm_yes_{batch_id}", type="primary"):
                                deleted = BatchJobRepository.delete_batch(batch_id)
                                if deleted:
                                    st.success(f"Deleted batch '{batch_name}'")
                                    del st.session_state[f"confirm_delete_{batch_id}"]
                                    st.rerun()
                                else:
                                    st.error("Failed to delete batch")
                        with confirm_col2:
                            if st.button("❌ Cancel", key=f"confirm_no_{batch_id}"):
                                del st.session_state[f"confirm_delete_{batch_id}"]
                                st.rerun()
                    
                    st.divider()
        
        st.markdown("---")
        
        batches = BatchJobRepository.get_all_batches(status='completed', limit=20)
        batches_with_errors = BatchJobRepository.get_all_batches(status='completed_with_errors', limit=10)
        batches_early = BatchJobRepository.get_all_batches(status='completed_early', limit=10)
        all_completed = batches + batches_with_errors + batches_early
        
        if not all_completed:
            st.info("No finished batches yet. Check the Queue Monitor for progress.")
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
                    
                    if batch_info.get('started_at') and batch_info.get('completed_at'):
                        try:
                            from datetime import datetime
                            batch_start = batch_info['started_at']
                            batch_end = batch_info['completed_at']
                            start_dt = datetime.fromisoformat(batch_start.replace('Z', '+00:00')) if isinstance(batch_start, str) else batch_start
                            end_dt = datetime.fromisoformat(batch_end.replace('Z', '+00:00')) if isinstance(batch_end, str) else batch_end
                            batch_duration_secs = (end_dt - start_dt).total_seconds()
                            if batch_duration_secs < 60:
                                batch_duration_str = f"{batch_duration_secs:.1f} seconds"
                            elif batch_duration_secs < 3600:
                                batch_duration_str = f"{batch_duration_secs/60:.1f} minutes"
                            else:
                                hours = int(batch_duration_secs // 3600)
                                mins = int((batch_duration_secs % 3600) // 60)
                                batch_duration_str = f"{hours}h {mins}m"
                            st.markdown(f"**Total Batch Time:** ⏱️ {batch_duration_str}")
                        except:
                            pass
                
                batch_items = BatchJobRepository.get_batch_items(selected_batch_id)
                if batch_items:
                    first_item = batch_items[0]
                    item_config = first_item.get('config_json', '{}')
                    if isinstance(item_config, str):
                        try:
                            item_config = json.loads(item_config)
                        except:
                            item_config = {}
                    
                    if item_config:
                        with st.expander("📊 Batch Parameters & Hyperparameters", expanded=False):
                            from utils.training_config_schema import format_hyperparameters_for_display, get_all_hyperparameters_dict
                            hp_display = format_hyperparameters_for_display(item_config)
                            
                            st.markdown("**Core Training Parameters**")
                            param_cols = st.columns(5)
                            with param_cols[0]:
                                model_type = item_config.get('model_type', 'N/A')
                                st.markdown(f"**Model:** {model_type.upper() if model_type != 'N/A' else 'N/A'}")
                            with param_cols[1]:
                                epochs = item_config.get('epochs', 'N/A')
                                st.markdown(f"**Epochs:** {epochs}")
                            with param_cols[2]:
                                batch_size = item_config.get('batch_size', 'N/A')
                                st.markdown(f"**Batch Size:** {batch_size}")
                            with param_cols[3]:
                                lookback = item_config.get('lookback_days', 'N/A')
                                st.markdown(f"**Lookback:** {lookback} days")
                            with param_cols[4]:
                                forecast = item_config.get('forecast_days', 'N/A')
                                st.markdown(f"**Forecast:** {forecast} days")
                            
                            model_type_lower = item_config.get('model_type', 'lstm').lower() if item_config.get('model_type') else 'lstm'
                            
                            if model_type_lower in ['lstm', 'gru', 'bidirectional_lstm', 'conv1d_lstm', 'transformer']:
                                st.markdown("---")
                                st.markdown("**Neural Network Hyperparameters**")
                                nn_cols = st.columns(3)
                                with nn_cols[0]:
                                    st.markdown(f"**LSTM Units:** {item_config.get('lstm_units', 128)}")
                                with nn_cols[1]:
                                    st.markdown(f"**Dropout Rate:** {item_config.get('dropout_rate', 0.2)}")
                                with nn_cols[2]:
                                    st.markdown(f"**Learning Rate:** {item_config.get('learning_rate', 0.001)}")
                            
                            if model_type_lower in ['xgboost', 'random_forest', 'ensemble']:
                                st.markdown("---")
                                st.markdown("**Tree Model Hyperparameters**")
                                tree_cols = st.columns(5)
                                with tree_cols[0]:
                                    st.markdown(f"**XGB Estimators:** {item_config.get('xgboost_n_estimators', 200)}")
                                with tree_cols[1]:
                                    st.markdown(f"**XGB Max Depth:** {item_config.get('xgboost_max_depth', 6)}")
                                with tree_cols[2]:
                                    st.markdown(f"**XGB LR:** {item_config.get('xgboost_learning_rate', 0.1)}")
                                with tree_cols[3]:
                                    st.markdown(f"**RF Estimators:** {item_config.get('rf_n_estimators', 200)}")
                                with tree_cols[4]:
                                    st.markdown(f"**RF Max Depth:** {item_config.get('rf_max_depth', 15)}")
                            
                            if model_type_lower == 'ensemble':
                                st.markdown("---")
                                st.markdown("**Ensemble Configuration**")
                                ensemble_cfg = item_config.get('ensemble_config', {})
                                if isinstance(ensemble_cfg, str):
                                    try:
                                        ensemble_cfg = json.loads(ensemble_cfg)
                                    except:
                                        ensemble_cfg = {}
                                ens_cols = st.columns(4)
                                with ens_cols[0]:
                                    st.markdown(f"**Ensemble Type:** {ensemble_cfg.get('ensemble_type', 'voting').title()}")
                                with ens_cols[1]:
                                    st.markdown(f"**Vote Type:** {ensemble_cfg.get('vote_type', 'soft').title()}")
                                with ens_cols[2]:
                                    st.markdown(f"**Voting Weights:** {ensemble_cfg.get('voting_weights', 'N/A')}")
                                with ens_cols[3]:
                                    if ensemble_cfg.get('ensemble_type') == 'stacking':
                                        st.markdown(f"**Meta Model:** {ensemble_cfg.get('stacking_meta_model', 'ridge')}")
                            
                            st.markdown("---")
                            st.markdown("**Data & Compute**")
                            param_cols2 = st.columns(5)
                            with param_cols2[0]:
                                data_source = item_config.get('data_source', 'N/A')
                                st.markdown(f"**Source:** {data_source}")
                            with param_cols2[1]:
                                dataset = item_config.get('kaggle_dataset', item_config.get('dataset_name', 'N/A'))
                                st.markdown(f"**Dataset:** {dataset}")
                            with param_cols2[2]:
                                engine = item_config.get('engine', 'N/A')
                                if engine != 'N/A':
                                    engine_display = engine.replace('_', ' ').title()[:20]
                                    st.markdown(f"**Engine:** {engine_display}")
                            with param_cols2[3]:
                                prompt_v = item_config.get('prompt_version', 'N/A')
                                st.markdown(f"**Prompt:** {prompt_v}")
                            with param_cols2[4]:
                                compute_backend = item_config.get('compute_backend', 'auto')
                                backend_labels = {
                                    'auto': '🔄 Auto',
                                    'gpu_server': '🖥️ GPU Server',
                                    'thor_jetson': '🤖 Thor',
                                    'dgx_local': '⚡ DGX'
                                }
                                backend_display = backend_labels.get(compute_backend, compute_backend)
                                st.markdown(f"**Backend:** {backend_display}")
                            
                            st.markdown("---")
                            with st.expander("📄 Raw Config JSON", expanded=False):
                                st.json(get_all_hyperparameters_dict(item_config))
                
                if not results:
                    st.warning("No results found for this batch.")
                else:
                    symbols_in_results = list(set(r['symbol'] for r in results))
                    
                    for symbol in sorted(symbols_in_results):
                        symbol_results = [r for r in results if r['symbol'] == symbol]
                        
                        freshness_html = ""
                        ticker_data_dir = None
                        
                        try:
                            first_result = symbol_results[0] if symbol_results else None
                            if first_result:
                                result_json = json.loads(first_result.get('report_json', '{}')) if first_result.get('report_json') else {}
                                run_key = result_json.get('run_key')
                                schedule_name = result_json.get('schedule_name')
                                
                                if not run_key or not schedule_name:
                                    report_path = result_json.get('report_path', '')
                                    if report_path and '/' in report_path:
                                        parts = report_path.replace('reports/', '').split('/')
                                        if len(parts) >= 2:
                                            schedule_name = parts[0]
                                            run_key = parts[1]
                                
                                if schedule_name and run_key:
                                    ticker_data_dir = Path("reports") / schedule_name / run_key / "tickers" / symbol.upper()
                                    
                                    if ticker_data_dir.exists():
                                        price_staleness = get_file_staleness(ticker_data_dir / "price_history.json", "price_history")
                                        freshness_html = render_freshness_badge(price_staleness['status'], price_staleness.get('age_hours'))
                        except Exception:
                            pass
                        
                        expander_label = f"📊 **{symbol}** - {len(symbol_results)} analysis results"
                        
                        with st.expander(expander_label, expanded=False):
                            if freshness_html:
                                st.markdown(f"**Data Freshness:** {freshness_html}", unsafe_allow_html=True)
                                st.markdown("")
                            
                            if ticker_data_dir and ticker_data_dir.exists():
                                render_dividend_panel(ticker_data_dir, symbol)
                            
                            for result in symbol_results:
                                task_type = result['task_type']
                                task_emoji = {'lstm_prediction': '🧠', 'technical_analysis': '📊', 'agent_analysis': '🤖', 'agent_quick': '⚡', 'agent_debate': '🎭'}.get(task_type, '📋')
                                task_name = {'lstm_prediction': 'LSTM Prediction', 'technical_analysis': 'Technical Analysis', 'agent_analysis': 'AI Agent Analysis', 'agent_quick': 'Quick AI Analysis', 'agent_debate': 'Multi-Agent Debate'}.get(task_type, task_type)
                                
                                st.markdown(f"#### {task_emoji} {task_name}")
                                
                                result_duration_str = ""
                                if result.get('started_at') and result.get('completed_at'):
                                    try:
                                        from datetime import datetime
                                        r_start = result['started_at']
                                        r_end = result['completed_at']
                                        r_start_dt = datetime.fromisoformat(r_start.replace('Z', '+00:00')) if isinstance(r_start, str) else r_start
                                        r_end_dt = datetime.fromisoformat(r_end.replace('Z', '+00:00')) if isinstance(r_end, str) else r_end
                                        r_duration_secs = (r_end_dt - r_start_dt).total_seconds()
                                        if r_duration_secs < 60:
                                            result_duration_str = f" | ⏱️ {r_duration_secs:.1f}s"
                                        elif r_duration_secs < 3600:
                                            result_duration_str = f" | ⏱️ {r_duration_secs/60:.1f}m"
                                        else:
                                            result_duration_str = f" | ⏱️ {r_duration_secs/3600:.1f}h"
                                    except:
                                        pass
                                
                                st.caption(f"Generated: {result['created_at']}{result_duration_str}")
                                
                                if result.get('summary'):
                                    st.info(result['summary'])
                                
                                try:
                                    import json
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
                                            st.plotly_chart(fig, use_container_width=True)
                                    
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
                                    
                                    elif task_type in ['agent_analysis', 'agent_debate', 'agent_quick']:
                                        if report.get('error'):
                                            st.error(report['error'])
                                        else:
                                            agent_result = report.get('result', {})
                                            parsed_result = parse_maybe_result_string(agent_result) if not isinstance(agent_result, dict) else agent_result
                                            if parsed_result and isinstance(parsed_result, dict):
                                                render_agent_debate_structured(parsed_result, symbol)
                                            elif agent_result:
                                                st.markdown(str(agent_result))
                                    
                                    with st.expander("📄 Raw JSON"):
                                        st.json(report)
                                        
                                except Exception as e:
                                    st.error(f"Error parsing report: {e}")
                                
                                st.markdown("---")
    
    elif st.session_state.batch_subtab == "🗓️ Scheduled Batches":
        st.subheader("🗓️ Scheduled Batches Calendar")
        st.caption("View and manage all scheduled batch jobs in a calendar format.")
        
        from datetime import datetime as dt, timedelta
        import plotly.express as px
        import pandas as pd
        
        with st.expander("⚙️ Template Settings", expanded=False):
            st.markdown("**Configure default ticker lists and automation settings for scheduled batches.**")
            
            scheduler_config_path = "data_cache/scheduler_config.json"
            try:
                with open(scheduler_config_path, 'r') as f:
                    scheduler_config = json.load(f)
            except:
                scheduler_config = {
                    "automation_enabled": False,
                    "templates": {
                        "daily_top25": {"enabled": False, "tickers": [], "description": "Daily analysis of top 25 stocks"},
                        "daily_debate": {"enabled": False, "tickers": [], "description": "Daily multi-agent debate on key stocks"},
                        "hourly_hotlist": {"enabled": False, "tickers": [], "description": "Hourly updates on hot stocks"}
                    }
                }
            
            col_auto, col_save = st.columns([3, 1])
            with col_auto:
                new_automation = st.toggle(
                    "Enable Automatic Scheduling",
                    value=scheduler_config.get("automation_enabled", False),
                    help="When enabled, scheduled templates will run automatically at their designated times",
                    key="sched_automation_toggle"
                )
            
            st.markdown("---")
            st.markdown("### Edit Default Ticker Lists")
            
            templates = scheduler_config.get("templates", {})
            updated_templates = {}
            
            if 'template_times' not in st.session_state:
                st.session_state.template_times = {}
                for tkey in templates:
                    st.session_state.template_times[tkey] = templates[tkey].get("times", ["09:30"])
            
            try:
                from batch_scheduler import build_batch_config
                batch_config = build_batch_config()
            except:
                batch_config = {"lookback_days": 365, "forecast_days": 5, "epochs": 10, "model_type": "xgboost"}
            
            task_type_labels = {
                "technical_analysis": "Technical Analysis",
                "model_prediction": "ML Prediction",
                "lstm_prediction": "LSTM Prediction",
                "agent_quick": "AI Quick Analysis",
                "agent_debate": "Multi-Agent Debate",
                "agent_analysis": "AI Deep Analysis"
            }
            
            template_task_types = {
                "daily_top25": ["technical_analysis", "model_prediction", "agent_quick"],
                "daily_debate": ["agent_debate"],
                "hourly_hotlist": ["agent_quick"]
            }
            
            template_params = {}
            for tkey in ["daily_top25", "daily_debate", "hourly_hotlist"]:
                task_list = template_task_types.get(tkey, [])
                has_ml = any(t in ["lstm_prediction", "model_prediction", "technical_analysis"] for t in task_list)
                model_type_display = batch_config.get("model_type", "").upper() or "ML Model" if has_ml else "AI-driven"
                template_params[tkey] = {
                    "task_types": [task_type_labels.get(t, t) for t in task_list],
                    "model_type": model_type_display,
                    "lookback_days": batch_config.get("lookback_days", 365),
                    "forecast_days": batch_config.get("forecast_days", 5),
                    "epochs": batch_config.get("epochs", 10) if has_ml else "N/A"
                }
            
            for template_key, template_data in templates.items():
                template_name = template_key.replace("_", " ").title()
                st.markdown(f"**{template_name}**")
                st.caption(template_data.get("description", ""))
                
                col_enabled, col_tickers = st.columns([1, 4])
                with col_enabled:
                    template_enabled = st.checkbox(
                        "Enabled",
                        value=template_data.get("enabled", False),
                        key=f"template_enabled_{template_key}"
                    )
                with col_tickers:
                    current_tickers = template_data.get("tickers", [])
                    tickers_str = st.text_area(
                        "Tickers (comma-separated)",
                        value=", ".join(current_tickers),
                        height=68,
                        key=f"template_tickers_{template_key}"
                    )
                    new_tickers = [t.strip().upper() for t in tickers_str.split(",") if t.strip()]
                
                with st.container():
                    st.markdown("**Analysis Settings:**")
                    
                    all_task_options = [
                        ("technical_analysis", "📊 Technical Analysis"),
                        ("lstm_prediction", "🧠 LSTM Prediction"),
                        ("agent_quick", "⚡ Quick AI"),
                        ("agent_debate", "🎭 Multi-Agent Debate")
                    ]
                    saved_tasks = template_data.get("task_types", template_task_types.get(template_key, []))
                    default_tasks = [(t, l) for t, l in all_task_options if t in saved_tasks]
                    if not default_tasks:
                        default_tasks = [(t, l) for t, l in all_task_options if t in template_task_types.get(template_key, [])]
                    
                    selected_tasks = st.multiselect(
                        "Analysis Types",
                        options=all_task_options,
                        default=default_tasks,
                        format_func=lambda x: x[1],
                        key=f"template_tasks_{template_key}",
                        help="Select which analyses to run for this template"
                    )
                    selected_task_ids = [t[0] for t in selected_tasks]
                    
                    has_ai_tasks = any(t in selected_task_ids for t in ['agent_quick', 'agent_debate'])
                    has_ml_tasks = any(t in selected_task_ids for t in ['lstm_prediction', 'technical_analysis'])
                    
                    backend_row_top = st.columns([2, 2, 1])
                    with backend_row_top[0]:
                        ml_backend_options = [
                            ("dgx_local", "⚡ DGX Spark (Local)"),
                            ("gpu_server", "🖥️ GPU Server"),
                            ("thor_jetson", "🤖 Thor Jetson"),
                            ("auto", "🔄 Auto")
                        ]
                        saved_ml_backend = template_data.get("ml_compute_backend", template_data.get("compute_backend", "dgx_local"))
                        ml_backend_idx = next((i for i, b in enumerate(ml_backend_options) if b[0] == saved_ml_backend), 0)
                        ml_compute_backend = st.selectbox(
                            "ML Backend" if has_ml_tasks else "ML Backend (N/A)",
                            options=ml_backend_options,
                            index=ml_backend_idx,
                            format_func=lambda x: x[1],
                            key=f"template_ml_backend_{template_key}",
                            help="Where to run ML training (LSTM, XGBoost)",
                            disabled=not has_ml_tasks
                        )
                        selected_ml_backend = ml_compute_backend[0]
                    with backend_row_top[1]:
                        ai_backend_options = [
                            ("dgx_local", "⚡ DGX Spark (Local)"),
                            ("gpu_server", "🖥️ GPU Server"),
                            ("thor_jetson", "🤖 Thor Jetson"),
                            ("auto", "🔄 Auto")
                        ]
                        saved_ai_backend = template_data.get("ai_compute_backend", template_data.get("compute_backend", "dgx_local"))
                        ai_backend_idx = next((i for i, b in enumerate(ai_backend_options) if b[0] == saved_ai_backend), 0)
                        ai_compute_backend = st.selectbox(
                            "AI/Debate Backend" if has_ai_tasks else "AI Backend (N/A)",
                            options=ai_backend_options,
                            index=ai_backend_idx,
                            format_func=lambda x: x[1],
                            key=f"template_ai_backend_{template_key}",
                            help="Where to run AI agents and debates (GPU Server recommended for debates)",
                            disabled=not has_ai_tasks
                        )
                        selected_ai_backend = ai_compute_backend[0]
                    with backend_row_top[2]:
                        saved_locked = template_data.get("backend_locked", True)
                        backend_locked = st.checkbox(
                            "🔒 Lock",
                            value=saved_locked,
                            key=f"template_backend_lock_{template_key}",
                            help="When locked, uses ONLY selected backends (no fallback)"
                        )
                    
                    backend_row2 = st.columns([2, 2, 1])
                    with backend_row2[0]:
                        if has_ai_tasks:
                            saved_agent_type = template_data.get("agent_type", "quick")
                            agent_type = st.selectbox(
                                "Agent Type",
                                options=["quick", "debate"],
                                index=0 if saved_agent_type == "quick" else 1,
                                format_func=lambda x: "⚡ Quick" if x == "quick" else "🎭 Debate",
                                key=f"template_agent_type_{template_key}",
                                help="Quick = single agent, Debate = multi-agent discussion"
                            )
                        else:
                            agent_type = template_data.get("agent_type", "quick")
                            st.caption("Agent Type: N/A")
                    
                    if has_ai_tasks:
                        fallback_deep = ["qwen3:8b", "llama3.1:8b", "mistral:7b", "gemma2:9b", "deepseek-r1:8b"]
                        fallback_quick = ["phi4-mini-reasoning:3.8b", "llama3.2:latest", "qwen3:1.7b", "gemma2:2b"]
                        if selected_ai_backend == "thor_jetson":
                            backend_models = st.session_state.get('ollama_config', {}).get('thor_models', [])
                        elif selected_ai_backend == "gpu_server":
                            backend_models = st.session_state.get('ollama_config', {}).get('gpu_serv_models', [])
                        else:
                            backend_models = st.session_state.get('ollama_config', {}).get('local_models', [])
                        
                        deep_options = backend_models if backend_models else fallback_deep
                        quick_options = backend_models if backend_models else fallback_quick
                        using_fallback = not backend_models
                        
                        llm_row = st.columns(2)
                        with llm_row[0]:
                            saved_deep_llm = template_data.get("deep_llm_model", template_data.get("llm_model", "qwen3:8b"))
                            deep_idx = deep_options.index(saved_deep_llm) if saved_deep_llm in deep_options else 0
                            deep_llm_model = st.selectbox(
                                "Deep LLM (Reasoning)",
                                options=deep_options,
                                index=deep_idx,
                                key=f"template_deep_llm_{template_key}",
                                help="Model for deep thinking/reasoning tasks"
                            )
                            if using_fallback:
                                st.caption("Using defaults - configure backend in Settings")
                        with llm_row[1]:
                            saved_quick_llm = template_data.get("quick_llm_model", "phi4-mini-reasoning:3.8b")
                            quick_idx = quick_options.index(saved_quick_llm) if saved_quick_llm in quick_options else 0
                            quick_llm_model = st.selectbox(
                                "Quick LLM (Fast)",
                                options=quick_options,
                                index=quick_idx,
                                key=f"template_quick_llm_{template_key}",
                                help="Model for quick/fast responses"
                            )
                            if using_fallback:
                                st.caption("Using defaults - configure backend in Settings")
                    else:
                        deep_llm_model = template_data.get("deep_llm_model", "qwen3:8b")
                        quick_llm_model = template_data.get("quick_llm_model", "phi4-mini-reasoning:3.8b")
                    
                    settings_row1 = st.columns(4)
                    with settings_row1[0]:
                        saved_lookback = template_data.get("lookback_days", 365)
                        lookback_days = st.slider(
                            "Lookback Days",
                            min_value=30,
                            max_value=730,
                            value=saved_lookback,
                            step=30,
                            key=f"template_lookback_{template_key}",
                            help="Historical data period"
                        )
                    with settings_row1[1]:
                        saved_forecast = template_data.get("forecast_days", 5)
                        forecast_idx = 0 if saved_forecast == 1 else 1
                        forecast_days = st.selectbox(
                            "Forecast Days",
                            options=[1, 5],
                            index=forecast_idx,
                            format_func=lambda x: f"{x} day{'s' if x > 1 else ''}",
                            key=f"template_forecast_{template_key}",
                            help="1 or 5 days only for faster analysis"
                        )
                    
                    settings_row2 = st.columns(4)
                    with settings_row2[0]:
                        if has_ml_tasks:
                            saved_mc = template_data.get("monte_carlo_samples", 100)
                            monte_carlo = st.slider(
                                "Monte Carlo Samples",
                                min_value=10,
                                max_value=500,
                                value=saved_mc,
                                step=10,
                                key=f"template_mc_{template_key}",
                                help="More samples = better uncertainty estimates but slower"
                            )
                        else:
                            monte_carlo = template_data.get("monte_carlo_samples", 100)
                            st.caption("Monte Carlo: N/A")
                    
                    with settings_row2[1]:
                        if has_ml_tasks:
                            ml_models = ["lstm", "gru", "bidirectional_lstm", "xgboost", "random_forest", "ensemble"]
                            saved_model = template_data.get("model_type", "lstm")
                            model_idx = ml_models.index(saved_model) if saved_model in ml_models else 0
                            ml_model_type = st.selectbox(
                                "ML Model",
                                options=ml_models,
                                index=model_idx,
                                format_func=lambda x: x.upper().replace("_", " "),
                                key=f"template_ml_model_{template_key}"
                            )
                        else:
                            ml_model_type = template_data.get("model_type", "lstm")
                            st.caption("ML Model: N/A")
                    
                    with settings_row2[2]:
                        if template_key == "hourly_hotlist":
                            saved_hour_pos = template_data.get("hour_position", "top")
                            hour_position = st.radio(
                                "Hour Position",
                                options=["top", "bottom"],
                                index=0 if saved_hour_pos == "top" else 1,
                                format_func=lambda x: "🔼 Top of Hour (XX:00)" if x == "top" else "🔽 Bottom (XX:30)",
                                horizontal=True,
                                key=f"template_hour_pos_{template_key}",
                                help="Run at start or middle of each hour"
                            )
                        else:
                            hour_position = template_data.get("hour_position", "top")
                    
                    with settings_row2[3]:
                        if has_ml_tasks:
                            saved_epochs = template_data.get("epochs", 10)
                            epochs_val = st.number_input(
                                "Epochs",
                                min_value=5,
                                max_value=100,
                                value=saved_epochs,
                                step=5,
                                key=f"template_epochs_{template_key}"
                            )
                        else:
                            epochs_val = template_data.get("epochs", 10)
                            st.caption("Epochs: N/A")
                    
                template_times = []
                if template_key in ["daily_top25", "daily_debate"]:
                    st.markdown("**Scheduled Run Times:**")
                    current_times = st.session_state.template_times.get(template_key, template_data.get("times", ["09:30"]))
                    
                    times_to_remove = []
                    for idx, time_val in enumerate(current_times):
                        col_time, col_remove = st.columns([3, 1])
                        with col_time:
                            new_time = st.text_input(
                                f"Time {idx + 1} (HH:MM, 24hr)",
                                value=time_val,
                                key=f"time_{template_key}_{idx}",
                                max_chars=5
                            )
                            if len(new_time) == 5 and ":" in new_time:
                                template_times.append(new_time)
                            elif new_time:
                                template_times.append(time_val)
                        with col_remove:
                            if len(current_times) > 1:
                                if st.button("🗑️", key=f"remove_time_{template_key}_{idx}", help="Remove this time slot"):
                                    times_to_remove.append(idx)
                    
                    for idx in sorted(times_to_remove, reverse=True):
                        st.session_state.template_times[template_key].pop(idx)
                        st.rerun()
                    
                    if st.button("➕ Add Time Slot", key=f"add_time_{template_key}"):
                        st.session_state.template_times[template_key].append("12:00")
                        st.rerun()
                    
                    if not template_times:
                        template_times = current_times
                
                primary_backend = selected_ml_backend if has_ml_tasks else selected_ai_backend
                updated_templates[template_key] = {
                    "enabled": template_enabled,
                    "tickers": new_tickers,
                    "description": template_data.get("description", ""),
                    "task_types": selected_task_ids,
                    "agent_type": agent_type,
                    "deep_llm_model": deep_llm_model,
                    "quick_llm_model": quick_llm_model,
                    "lookback_days": lookback_days,
                    "forecast_days": forecast_days,
                    "monte_carlo_samples": monte_carlo,
                    "model_type": ml_model_type,
                    "epochs": epochs_val,
                    "hour_position": hour_position,
                    "compute_backend": primary_backend,
                    "ml_compute_backend": selected_ml_backend,
                    "ai_compute_backend": selected_ai_backend,
                    "backend_locked": backend_locked
                }
                if template_key in ["daily_top25", "daily_debate"]:
                    updated_templates[template_key]["times"] = template_times
                
                st.markdown("")
            
            if st.button("💾 Save Template Settings", key="save_scheduler_config", type="primary"):
                try:
                    updated_config = {
                        "automation_enabled": new_automation,
                        "templates": updated_templates,
                        "timezone": scheduler_config.get("timezone", "America/New_York"),
                        "last_updated": dt.now().isoformat(),
                        "updated_by": st.session_state.get("user_email", "unknown")
                    }
                    with open(scheduler_config_path, 'w') as f:
                        json.dump(updated_config, f, indent=2)
                    if 'template_times' in st.session_state:
                        del st.session_state['template_times']
                    st.success("Template settings saved successfully!")
                    
                    if new_automation:
                        try:
                            from batch_scheduler import run_auto
                            run_auto()
                            st.success("Scheduled batches created from enabled templates!")
                        except Exception as auto_err:
                            st.warning(f"Settings saved but could not create schedules: {auto_err}")
                except Exception as e:
                    st.error(f"Failed to save settings: {e}")
        
        st.markdown("---")
        
        try:
            with open(scheduler_config_path, 'r') as f:
                status_config = json.load(f)
        except:
            status_config = {"automation_enabled": False, "templates": {}}
        
        if status_config.get("automation_enabled", False):
            st.success("🟢 **Automation is ENABLED**")
            enabled_templates = []
            for tkey, tdata in status_config.get("templates", {}).items():
                if tdata.get("enabled", False):
                    times = tdata.get("times", [])
                    if times:
                        enabled_templates.append(f"**{tkey.replace('_', ' ').title()}**: {', '.join(times)}")
                    elif tkey == "hourly_hotlist":
                        enabled_templates.append("**Hourly Hotlist**: Every hour")
            if enabled_templates:
                st.markdown("**Active Templates:** " + " | ".join(enabled_templates))
            else:
                st.info("No templates are enabled. Enable templates in Template Settings above.")
        else:
            st.warning("🔴 **Automation is DISABLED** - Enable it in Template Settings above to schedule automatic runs.")
        
        st.markdown("---")
        
        col_refresh, col_info = st.columns([1, 3])
        with col_refresh:
            if st.button("🔄 Refresh", key="refresh_scheduled", use_container_width=True):
                st.rerun()
        with col_info:
            scheduled_count = len(BatchJobRepository.get_all_batches(status='scheduled', limit=100))
            st.metric("Total Scheduled", scheduled_count)
        
        st.markdown("---")
        
        scheduled_batches = BatchJobRepository.get_all_batches(status='scheduled', limit=50)
        
        if not scheduled_batches:
            st.info("📅 No scheduled batches found. Create a batch with a scheduled time in the 'Create Batch' tab!")
        else:
            timeline_data = []
            for batch in scheduled_batches:
                scheduled_time = batch.get('scheduled_at')
                if scheduled_time:
                    try:
                        if isinstance(scheduled_time, str):
                            sched_dt_utc = dt.fromisoformat(scheduled_time.replace('Z', '+00:00').replace('+00:00', ''))
                        else:
                            sched_dt_utc = scheduled_time
                        
                        sched_dt_local = sched_dt_utc.replace(tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo("America/Los_Angeles"))
                        
                        items = BatchJobRepository.get_batch_items(batch['id'])
                        tickers = [item['symbol'] for item in items] if items else []
                        task_types = list(set(item['task_type'] for item in items)) if items else []
                        
                        timeline_data.append({
                            'Batch': batch['name'],
                            'Start': sched_dt_local,
                            'End': sched_dt_local + timedelta(hours=2),
                            'ID': batch['id'],
                            'Tickers': len(tickers),
                            'Tasks': len(task_types),
                            'Details': f"{len(tickers)} tickers, {len(items)} jobs"
                        })
                    except Exception:
                        pass
            
            if timeline_data:
                st.markdown("### 📊 Timeline View")
                df_timeline = pd.DataFrame(timeline_data)
                
                fig = px.timeline(
                    df_timeline, 
                    x_start="Start", 
                    x_end="End", 
                    y="Batch",
                    color="Tickers",
                    hover_data=["ID", "Details"],
                    title="Scheduled Batches Timeline"
                )
                fig.update_layout(
                    height=max(300, len(timeline_data) * 50),
                    xaxis_title="Scheduled Time",
                    yaxis_title="Batch Name",
                    showlegend=True
                )
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            st.markdown("### 📋 Scheduled Batch Details")
            
            batches_by_date = {}
            for batch in scheduled_batches:
                scheduled_time = batch.get('scheduled_at')
                if scheduled_time:
                    try:
                        if isinstance(scheduled_time, str):
                            sched_dt_utc = dt.fromisoformat(scheduled_time.replace('Z', '+00:00').replace('+00:00', ''))
                        else:
                            sched_dt_utc = scheduled_time
                        sched_dt_local = sched_dt_utc.replace(tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo("America/Los_Angeles"))
                        date_key = sched_dt_local.strftime("%Y-%m-%d")
                        if date_key not in batches_by_date:
                            batches_by_date[date_key] = []
                        batches_by_date[date_key].append((batch, sched_dt_local))
                    except:
                        pass
            
            for date_key in sorted(batches_by_date.keys()):
                try:
                    display_date = dt.strptime(date_key, "%Y-%m-%d").strftime("%A, %B %d, %Y")
                except:
                    display_date = date_key
                
                st.markdown(f"#### 📅 {display_date}")
                
                for batch, sched_dt in sorted(batches_by_date[date_key], key=lambda x: x[1]):
                    time_display = sched_dt.strftime("%H:%M")
                    
                    with st.expander(f"⏰ **{time_display}** - {batch['name']}", expanded=False):
                        col_details, col_edit, col_actions = st.columns([2, 1, 1])
                        
                        with col_details:
                            st.markdown(f"**Batch ID:** `{batch['id']}`")
                            st.markdown(f"**Created:** {batch['created_at']}")
                            st.markdown(f"**Scheduled:** {sched_dt.strftime('%Y-%m-%d %H:%M')}")
                            
                            items = BatchJobRepository.get_batch_items(batch['id'])
                            if items:
                                tickers = [item['symbol'] for item in items]
                                task_types = list(set(item['task_type'] for item in items))
                                task_display_map = {
                                    'lstm_prediction': '🧠 LSTM', 
                                    'technical_analysis': '📊 Tech', 
                                    'agent_analysis': '🤖 AI', 
                                    'agent_quick': '⚡ Quick AI', 
                                    'agent_debate': '🎭 Debate'
                                }
                                task_displays = [task_display_map.get(t, t) for t in task_types]
                                
                                st.markdown(f"**Tickers ({len(tickers)}):** {', '.join(tickers[:15])}" + ("..." if len(tickers) > 15 else ""))
                                st.markdown(f"**Analysis Types:** {', '.join(task_displays)}")
                                st.markdown(f"**Total Jobs:** {len(items)}")
                        
                        with col_edit:
                            st.markdown("**Reschedule:**")
                            new_date = st.date_input(
                                "Date",
                                value=sched_dt.date(),
                                key=f"resched_date_{batch['id']}",
                                label_visibility="collapsed"
                            )
                            new_time = st.time_input(
                                "Time",
                                value=sched_dt.time(),
                                key=f"resched_time_{batch['id']}",
                                label_visibility="collapsed"
                            )
                            
                            if st.button("💾 Save", key=f"save_resched_{batch['id']}", use_container_width=True):
                                new_datetime = dt.combine(new_date, new_time)
                                if BatchJobRepository.update_scheduled_time(batch['id'], new_datetime):
                                    st.success("Rescheduled!")
                                    st.rerun()
                                else:
                                    st.error("Failed to reschedule")
                        
                        with col_actions:
                            st.markdown("**Actions:**")
                            if st.button("❌ Cancel", key=f"cancel_sched_{batch['id']}", use_container_width=True):
                                BatchJobRepository.cancel_batch(batch['id'])
                                st.success(f"Cancelled: {batch['name']}")
                                st.rerun()
                            
                            if st.button("🗑️ Delete", key=f"delete_sched_{batch['id']}", use_container_width=True, type="secondary"):
                                BatchJobRepository.delete_batch(batch['id'])
                                st.success(f"Deleted: {batch['name']}")
                                st.rerun()
                            
                            if st.button("▶️ Run Now", key=f"run_now_{batch['id']}", use_container_width=True, type="primary"):
                                BatchJobRepository.activate_scheduled_batch(batch['id'])
                                st.success("Queued for immediate processing!")
                                st.rerun()

    elif st.session_state.batch_subtab == "📂 Data Sources":
        st.subheader("📂 Dataset Manager")
        st.caption("Add custom Kaggle or HuggingFace datasets for batch analysis. Configure which datasets are used for fetching OHLCV price data.")
        
        from utils.dataset_manager import DatasetManager
        
        if 'ds_manager' not in st.session_state:
            st.session_state.ds_manager = DatasetManager()
        ds_manager = st.session_state.ds_manager
        
        try:
            datasets = ds_manager.load_datasets()
        except Exception as e:
            st.error(f"Failed to load datasets: {e}")
            datasets = []
        
        st.markdown("---")
        
        col_add, col_info = st.columns([2, 1])
        
        with col_add:
            st.markdown("### ➕ Add New Dataset")
            
            url_input = st.text_input(
                "Dataset URL or ID",
                placeholder="e.g., kaggle:username/dataset-name or https://kaggle.com/datasets/...",
                help="Paste a Kaggle or HuggingFace dataset URL, or enter an ID like 'kaggle:username/dataset'",
                key="dataset_url_input"
            )
            
            add_col1, add_col2, add_col3 = st.columns([2, 1, 1])
            
            with add_col1:
                dataset_name = st.text_input(
                    "Display Name (optional)",
                    placeholder="Leave blank to auto-generate",
                    key="dataset_name_input"
                )
            
            with add_col2:
                dataset_type = st.selectbox(
                    "Dataset Type",
                    options=["ohlcv", "trending"],
                    format_func=lambda x: {"ohlcv": "📈 OHLCV Price Data", "trending": "🔥 Trending Stocks"}.get(x, x),
                    key="dataset_type_select"
                )
            
            with add_col3:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("➕ Add Dataset", type="primary", use_container_width=True, key="add_dataset_btn"):
                    if url_input.strip():
                        parsed = ds_manager.parse_dataset_url(url_input.strip())
                        if parsed:
                            try:
                                success = ds_manager.add_dataset(
                                    dataset_id=parsed["id"],
                                    dataset_type=dataset_type,
                                    name=dataset_name.strip() if dataset_name.strip() else "",
                                    enabled=True
                                )
                                if success:
                                    st.success(f"Added dataset: {parsed['id']}")
                                    st.rerun()
                                else:
                                    st.error("Dataset already exists or could not be added")
                            except Exception as e:
                                st.error(f"Failed to add dataset: {e}")
                        else:
                            st.error("Could not parse dataset URL/ID. Use format: 'kaggle:username/dataset' or paste a Kaggle/HuggingFace URL")
                    else:
                        st.warning("Please enter a dataset URL or ID")
        
        with col_info:
            st.markdown("### 📊 Stats")
            ohlcv_count = len([d for d in datasets if d.type == "ohlcv"])
            trending_count = len([d for d in datasets if d.type == "trending"])
            enabled_count = len([d for d in datasets if d.enabled])
            
            st.metric("Total Datasets", len(datasets))
            st.metric("OHLCV Sources", ohlcv_count)
            st.metric("Trending Sources", trending_count)
            st.metric("Enabled", enabled_count)
        
        st.markdown("---")
        st.markdown("### 📋 Configured Datasets")
        
        if not datasets:
            st.info("No datasets configured. Add your first dataset above!")
        else:
            for i, ds in enumerate(datasets):
                type_emoji = "📈" if ds.type == "ohlcv" else "🔥"
                status_emoji = "✅" if ds.enabled else "⏸️"
                source = ds.id.split(":")[0].upper() if ":" in ds.id else "UNKNOWN"
                
                with st.expander(f"{status_emoji} {type_emoji} **{ds.name}** ({source})", expanded=False):
                    info_col, actions_col = st.columns([3, 1])
                    
                    with info_col:
                        st.markdown(f"**ID:** `{ds.id}`")
                        st.markdown(f"**Type:** {ds.type.upper()}")
                        st.markdown(f"**Status:** {'Enabled' if ds.enabled else 'Disabled'}")
                        if ds.added_at:
                            st.markdown(f"**Added:** {ds.added_at[:10]}")
                        if ds.file_pattern:
                            st.markdown(f"**File Pattern:** {ds.file_pattern}")
                    
                    with actions_col:
                        if st.button(
                            "⏸️ Disable" if ds.enabled else "✅ Enable",
                            key=f"toggle_ds_{i}",
                            use_container_width=True
                        ):
                            try:
                                ds_manager.toggle_dataset(ds.id)
                                st.rerun()
                            except Exception as e:
                                st.error(f"Failed to toggle: {e}")
                        
                        if st.button("🗑️ Remove", key=f"remove_ds_{i}", use_container_width=True):
                            try:
                                ds_manager.remove_dataset(ds.id)
                                st.success(f"Removed: {ds.name}")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Failed to remove: {e}")
        
        st.markdown("---")
        
        with st.expander("🔧 Advanced Options"):
            st.markdown("#### Reset to Defaults")
            st.caption("This will restore the original built-in datasets and remove any custom ones.")
            
            if st.button("🔄 Reset to Default Datasets", key="reset_datasets_btn"):
                try:
                    ds_manager.reset_to_defaults()
                    st.success("Datasets reset to defaults!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to reset: {e}")
            
            st.markdown("---")
            st.markdown("#### Supported Dataset Formats")
            st.markdown("""
            **Kaggle:**
            - URL: `https://www.kaggle.com/datasets/username/dataset-name`
            - ID: `kaggle:username/dataset-name`
            
            **HuggingFace:**
            - URL: `https://huggingface.co/datasets/org/dataset-name`
            - ID: `hf:org/dataset-name`
            
            **Dataset Requirements:**
            - OHLCV datasets must contain: Date, Open, High, Low, Close, Volume columns
            - Trending datasets should contain: Symbol/Ticker column
            """)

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
                    pattern_data=None,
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
            
            st.markdown("---")
            st.subheader("💾 Save to Reports Library")
            st.caption("Save this report to the reports library for later bundling and export")
            
            if st.button("💾 Save Report to Library", key="save_to_reports_btn"):
                from pathlib import Path
                
                date_key = datetime.now().strftime('%Y%m%d_%H%M%S')
                report_dir = Path("reports") / "oneoff" / date_key / report['meta']['symbol']
                report_dir.mkdir(parents=True, exist_ok=True)
                
                with open(report_dir / "report.json", 'w') as f:
                    json.dump(report, f, indent=2, default=str)
                
                html_content_save = builder.to_html()
                with open(report_dir / "report.html", 'w') as f:
                    f.write(html_content_save)
                
                pdf_bytes_save = builder.to_pdf_bytes()
                if pdf_bytes_save:
                    with open(report_dir / "report.pdf", 'wb') as f:
                        f.write(pdf_bytes_save)
                
                st.success(f"Report saved to reports/oneoff/{date_key}/{report['meta']['symbol']}/")
                st.info("You can now bundle this report from the Bundle History section below")
    
    st.markdown("---")
    st.markdown("---")
    
    st.subheader("📦 Bundle History")
    st.caption("View and manage previously created export bundles from Batch Lab and AI Agents")
    
    from utils.batch_jobs_db import BundleHistoryRepository
    
    bundles = BundleHistoryRepository.get_all_bundles(limit=20)
    
    if not bundles:
        st.info("📭 No bundle history found. Create bundles using Quick Export in Batch Lab or the AI Agents tab.")
    else:
        for bundle in bundles:
            source_emoji = "🤖" if bundle['source'] == "ai_agents" else "📊"
            source_label = "AI Agents" if bundle['source'] == "ai_agents" else "Batch Lab"
            ticker_count = len(bundle['tickers'])
            ticker_preview = ", ".join(bundle['tickers'][:5])
            if ticker_count > 5:
                ticker_preview += f" (+{ticker_count - 5} more)"
            
            with st.expander(f"{source_emoji} {bundle['name']} - {ticker_count} ticker(s) | {bundle['created_at'][:10] if bundle['created_at'] else 'Unknown'}"):
                col_info, col_actions = st.columns([3, 1])
                
                with col_info:
                    st.markdown(f"**Source:** {source_label}")
                    st.markdown(f"**Tickers:** {ticker_preview}")
                    
                    bundle_config = bundle.get('config', {})
                    if isinstance(bundle_config, str):
                        try:
                            bundle_config = json.loads(bundle_config)
                        except:
                            bundle_config = {}
                    
                    schedule_name = bundle_config.get('schedule_name')
                    run_key = bundle_config.get('run_key')
                    
                    if schedule_name and run_key:
                        freshness_badges = []
                        for t in bundle['tickers'][:3]:
                            t_dir = Path("reports") / schedule_name / run_key / "tickers" / t.upper()
                            if t_dir.exists():
                                staleness = get_file_staleness(t_dir / "price_history.json", "price_history")
                                badge = render_freshness_badge(staleness['status'], staleness.get('age_hours'))
                                freshness_badges.append(f"{t}: {badge}")
                        
                        if freshness_badges:
                            st.markdown("**Data Freshness:** " + " | ".join(freshness_badges), unsafe_allow_html=True)
                    st.markdown(f"**Created:** {bundle['created_at']}")
                    
                    if bundle_config:
                        from utils.training_config_schema import format_hyperparameters_for_display
                        hp_display = format_hyperparameters_for_display(bundle_config)
                        
                        with st.expander("📊 Hyperparameters", expanded=False):
                            hp_cols = st.columns(3)
                            with hp_cols[0]:
                                st.markdown("**Core Settings**")
                                for key, val in hp_display.get('core', {}).items():
                                    st.caption(f"{key}: **{val}**")
                            with hp_cols[1]:
                                if hp_display.get('neural_network'):
                                    st.markdown("**Neural Network**")
                                    for key, val in hp_display.get('neural_network', {}).items():
                                        st.caption(f"{key}: **{val}**")
                                elif hp_display.get('tree_models'):
                                    st.markdown("**Tree Models**")
                                    for key, val in hp_display.get('tree_models', {}).items():
                                        st.caption(f"{key}: **{val}**")
                            with hp_cols[2]:
                                if hp_display.get('ensemble'):
                                    st.markdown("**Ensemble**")
                                    for key, val in hp_display.get('ensemble', {}).items():
                                        st.caption(f"{key}: **{val}**")
                                elif hp_display.get('compute'):
                                    st.markdown("**Compute**")
                                    for key, val in hp_display.get('compute', {}).items():
                                        if val and val != 'N/A':
                                            st.caption(f"{key}: **{val}**")
                        
                        with st.expander("📄 Full Config JSON", expanded=False):
                            st.json(bundle_config)
                
                with col_actions:
                    if bundle['file_path'] and os.path.exists(bundle['file_path']):
                        with open(bundle['file_path'], 'rb') as f:
                            bundle_data = f.read()
                        st.download_button(
                            label="📥 Download",
                            data=bundle_data,
                            file_name=os.path.basename(bundle['file_path']),
                            mime="application/zip",
                            key=f"dl_bundle_{bundle['id']}",
                            use_container_width=True
                        )
                        st.caption(f"Size: {len(bundle_data) / 1024:.1f} KB")
                    else:
                        st.warning("File not found")
                    
                    if st.button("🔄 Regenerate", key=f"regen_{bundle['id']}", use_container_width=True):
                        st.session_state['regenerate_bundle'] = bundle
                        if bundle['source'] == "ai_agents":
                            st.session_state.active_tab = "🤖 AI Agents"
                            st.info(f"Navigate to AI Agents and analyze: {', '.join(bundle['tickers'])}")
                        else:
                            st.session_state.active_tab = "📊 Batch Lab"
                            st.session_state.batch_subtab = "⚡ Quick Export"
                            st.info("Navigate to Batch Lab Quick Export to regenerate")
                        st.rerun()
                    
                    if st.button("🗑️ Delete", key=f"del_bundle_{bundle['id']}", use_container_width=True):
                        BundleHistoryRepository.delete_bundle(bundle['id'])
                        st.success("Bundle deleted from history")
                        st.rerun()
    
    st.markdown("---")
    st.subheader("📝 Saved One-Off Reports")
    st.caption("Reports saved from the Full Report tab above")
    
    oneoff_base = Path("reports") / "oneoff"
    oneoff_reports = []
    
    if oneoff_base.exists():
        for date_dir in sorted(oneoff_base.iterdir(), reverse=True):
            if date_dir.is_dir():
                for ticker_dir in date_dir.iterdir():
                    if ticker_dir.is_dir() and (ticker_dir / "report.json").exists():
                        try:
                            with open(ticker_dir / "report.json", 'r') as f:
                                report_data = json.load(f)
                            oneoff_reports.append({
                                'date_key': date_dir.name,
                                'ticker': ticker_dir.name,
                                'path': ticker_dir,
                                'report': report_data
                            })
                        except:
                            pass
    
    if not oneoff_reports:
        st.info("📭 No saved one-off reports found. Generate a report above and click 'Save Report to Library' to save it here.")
    else:
        for idx, oneoff in enumerate(oneoff_reports[:20]):
            ticker = oneoff['ticker']
            date_key = oneoff['date_key']
            report_path = oneoff['path']
            
            created_str = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:8]} {date_key[9:11]}:{date_key[11:13]}:{date_key[13:15]}" if len(date_key) >= 15 else date_key
            
            with st.expander(f"📝 {ticker} - {created_str}"):
                col_info, col_actions = st.columns([3, 1])
                
                with col_info:
                    st.markdown(f"**Ticker:** {ticker}")
                    st.markdown(f"**Saved:** {created_str}")
                    st.markdown(f"**Path:** `{report_path}`")
                    
                    files_present = []
                    if (report_path / "report.json").exists():
                        files_present.append("JSON")
                    if (report_path / "report.html").exists():
                        files_present.append("HTML")
                    if (report_path / "report.pdf").exists():
                        files_present.append("PDF")
                    st.markdown(f"**Files:** {', '.join(files_present)}")
                
                with col_actions:
                    if (report_path / "report.pdf").exists():
                        with open(report_path / "report.pdf", 'rb') as f:
                            pdf_data = f.read()
                        st.download_button(
                            label="📄 PDF",
                            data=pdf_data,
                            file_name=f"{ticker}_report.pdf",
                            mime="application/pdf",
                            key=f"dl_oneoff_pdf_{idx}",
                            use_container_width=True
                        )
                    
                    if (report_path / "report.html").exists():
                        with open(report_path / "report.html", 'r') as f:
                            html_data = f.read()
                        st.download_button(
                            label="🌐 HTML",
                            data=html_data,
                            file_name=f"{ticker}_report.html",
                            mime="text/html",
                            key=f"dl_oneoff_html_{idx}",
                            use_container_width=True
                        )
                    
                    if st.button("📦 Create Bundle", key=f"bundle_oneoff_{idx}", use_container_width=True):
                        import zipfile
                        import io
                        import uuid
                        
                        zip_buffer = io.BytesIO()
                        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
                            manifest = {
                                "version": "1.0",
                                "source": "oneoff",
                                "created_at": datetime.now().isoformat(),
                                "tickers": [ticker]
                            }
                            zf.writestr("manifest.json", json.dumps(manifest, indent=2))
                            
                            for file_name in ["report.json", "report.html", "report.pdf"]:
                                file_path = report_path / file_name
                                if file_path.exists():
                                    zf.write(file_path, f"{ticker}/{file_name}")
                        
                        zip_buffer.seek(0)
                        unique_id = str(uuid.uuid4())[:8]
                        bundle_name = f"oneoff_{ticker}_{date_key}_{unique_id}.zip"
                        
                        bundles_dir = Path("bundles")
                        bundles_dir.mkdir(exist_ok=True)
                        bundle_path = bundles_dir / bundle_name
                        with open(bundle_path, 'wb') as f:
                            f.write(zip_buffer.getvalue())
                        
                        BundleHistoryRepository.save_bundle(
                            name=f"One-Off: {ticker}",
                            file_path=str(bundle_path),
                            tickers=[ticker],
                            source="oneoff",
                            config={"date_key": date_key, "report_path": str(report_path)}
                        )
                        
                        st.success(f"Bundle created: {bundle_name}")
                        st.rerun()
                    
                    if st.button("🗑️ Delete", key=f"del_oneoff_{idx}", use_container_width=True):
                        import shutil
                        parent_dir = report_path.parent
                        shutil.rmtree(report_path)
                        if parent_dir.exists() and not any(parent_dir.iterdir()):
                            parent_dir.rmdir()
                        st.success(f"Report deleted: {ticker}")
                        st.rerun()

elif st.session_state.active_tab == "🔐 Admin":
    st.header("🔐 Admin Dashboard")
    
    admin_user = get_current_user()
    if not admin_user or admin_user.get('email', '').lower() != 'danquevas@gmail.com':
        st.error("Access denied. This page is only accessible to administrators.")
        st.stop()
    
    st.success(f"Welcome, Admin! Logged in as: {admin_user.get('email')}")
    st.markdown("---")
    
    admin_options = ["👥 User Management", "📊 System Stats", "🔧 Database Tools"]
    if 'admin_subtab' not in st.session_state:
        st.session_state.admin_subtab = admin_options[0]
    admin_index = admin_options.index(st.session_state.admin_subtab) if st.session_state.admin_subtab in admin_options else 0
    selected_admin = st.radio(
        "Admin Options",
        admin_options,
        index=admin_index,
        horizontal=True,
        label_visibility='collapsed'
    )
    if selected_admin != st.session_state.admin_subtab:
        st.session_state.admin_subtab = selected_admin
        st.rerun()
    st.markdown("---")
    
    if st.session_state.admin_subtab == "👥 User Management":
        st.subheader("👥 User Management")
        
        conn = None
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor
            conn = psycopg2.connect(os.environ.get('DATABASE_URL'))
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT id, email, username, tier, is_paid, created_at, updated_at FROM users ORDER BY created_at DESC")
                users = cur.fetchall()
                
                st.markdown(f"**Total Users:** {len(users)}")
                
                if users:
                    import pandas as pd
                    df = pd.DataFrame(users)
                    df['created_at'] = pd.to_datetime(df['created_at']).dt.strftime('%Y-%m-%d %H:%M')
                    df['updated_at'] = pd.to_datetime(df['updated_at']).dt.strftime('%Y-%m-%d %H:%M')
                    st.dataframe(df, use_container_width=True)
                    
                    st.markdown("---")
                    st.subheader("🔧 Modify User")
                    
                    user_emails = [u['email'] for u in users]
                    selected_user_email = st.selectbox("Select User", user_emails)
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        new_tier = st.selectbox("Set Tier", ['free', 'premium', 'admin'], index=0)
                    with col2:
                        new_is_paid = st.checkbox("Is Paid", value=False)
                    
                    if st.button("Update User", type="primary"):
                        cur.execute(
                            "UPDATE users SET tier = %s, is_paid = %s, updated_at = NOW() WHERE email = %s",
                            (new_tier, new_is_paid, selected_user_email)
                        )
                        conn.commit()
                        st.success(f"Updated {selected_user_email} to tier={new_tier}, is_paid={new_is_paid}")
                        st.rerun()
        except Exception as e:
            st.error(f"Database error: {e}")
        finally:
            if conn:
                conn.close()
    
    elif st.session_state.admin_subtab == "📊 System Stats":
        st.subheader("📊 System Statistics")
        
        col1, col2, col3 = st.columns(3)
        
        conn = None
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor
            conn = psycopg2.connect(os.environ.get('DATABASE_URL'))
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT COUNT(*) as total FROM users")
                total_users = cur.fetchone()['total']
                
                cur.execute("SELECT COUNT(*) as paid FROM users WHERE is_paid = true")
                paid_users = cur.fetchone()['paid']
                
                cur.execute("SELECT COUNT(*) as admins FROM users WHERE tier = 'admin'")
                admin_count = cur.fetchone()['admins']
                
                with col1:
                    st.metric("Total Users", total_users)
                with col2:
                    st.metric("Paid Users", paid_users)
                with col3:
                    st.metric("Admin Users", admin_count)
                
                st.markdown("---")
                st.subheader("📅 Recent Signups")
                cur.execute("SELECT email, tier, created_at FROM users ORDER BY created_at DESC LIMIT 10")
                recent = cur.fetchall()
                if recent:
                    for u in recent:
                        st.markdown(f"- **{u['email']}** ({u['tier']}) - {u['created_at']}")
        except Exception as e:
            st.error(f"Database error: {e}")
        finally:
            if conn:
                conn.close()
    
    elif st.session_state.admin_subtab == "🔧 Database Tools":
        st.subheader("🔧 Database Tools")
        st.warning("⚠️ Use these tools with caution!")
        
        st.markdown("### Run Custom SQL Query")
        sql_query = st.text_area("SQL Query (SELECT only)", height=100, placeholder="SELECT * FROM users LIMIT 10;")
        
        if st.button("Execute Query"):
            if sql_query.strip():
                if any(kw in sql_query.upper() for kw in ['DROP', 'DELETE', 'UPDATE', 'INSERT', 'ALTER', 'TRUNCATE']):
                    st.error("Only SELECT queries are allowed for safety.")
                else:
                    conn = None
                    try:
                        import psycopg2
                        from psycopg2.extras import RealDictCursor
                        conn = psycopg2.connect(os.environ.get('DATABASE_URL'))
                        with conn.cursor(cursor_factory=RealDictCursor) as cur:
                            cur.execute(sql_query)
                            results = cur.fetchall()
                            if results:
                                import pandas as pd
                                st.dataframe(pd.DataFrame(results), use_container_width=True)
                            else:
                                st.info("Query returned no results.")
                    except Exception as e:
                        st.error(f"Query error: {e}")
                    finally:
                        if conn:
                            conn.close()
        
        st.markdown("---")
        st.subheader("📊 Database Tables")
        conn = None
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor
            conn = psycopg2.connect(os.environ.get('DATABASE_URL'))
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT table_name 
                    FROM information_schema.tables 
                    WHERE table_schema = 'public'
                    ORDER BY table_name
                """)
                tables = cur.fetchall()
                if tables:
                    st.markdown("**Available Tables:**")
                    for t in tables:
                        st.markdown(f"- `{t['table_name']}`")
        except Exception as e:
            st.error(f"Error listing tables: {e}")
        finally:
            if conn:
                conn.close()

st.markdown("---")
st.markdown("*Built with Streamlit • Powered by TensorFlow & OpenAI*")
