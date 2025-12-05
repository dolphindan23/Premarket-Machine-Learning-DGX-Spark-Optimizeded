"""
Market Intelligence Module - Fetches and displays daily market data.
Provides S&P 500 index data with top movers and sentiment indicators.
Uses Kaggle daily-updated datasets for reliable, rate-limit-free data.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, Tuple


def ensure_kaggle_credentials():
    """Check if Kaggle credentials are available."""
    username = os.getenv('KAGGLE_USERNAME')
    key = os.getenv('KAGGLE_KEY')
    return bool(username and key)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_all_market_data_kaggle() -> Tuple[Optional[Dict], Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """
    Fetch all market data from Kaggle S&P 500 and NASDAQ datasets.
    Returns (index_data, sp500_gainers, sp500_losers, nasdaq_gainers, nasdaq_losers) tuple.
    
    Uses cached Kaggle data - no API rate limits.
    """
    try:
        from utils.kaggle_fetcher import get_kaggle_fetcher, check_kaggle_available
        
        available, _ = check_kaggle_available()
        if not available:
            return None, None, None, None, None
        
        fetcher = get_kaggle_fetcher()
        
        index_summary = fetcher.get_index_summary()
        index_data = {}
        
        if index_summary:
            index_data['S&P 500'] = {
                'price': index_summary.get('price', 0),
                'change': index_summary.get('change', 0),
                'change_pct': index_summary.get('change_pct', 0),
                'symbol': '^GSPC'
            }
        
        sp500_gainers, sp500_losers = fetcher.get_top_movers(n=5)
        
        nasdaq_gainers, nasdaq_losers = fetcher.get_nasdaq_top_movers(n=5)
        
        return index_data if index_data else None, sp500_gainers, sp500_losers, nasdaq_gainers, nasdaq_losers
        
    except Exception as e:
        return None, None, None, None, None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_index_data():
    """Fetch S&P 500 index data from Kaggle."""
    index_data, _, _, _, _ = fetch_all_market_data_kaggle()
    return index_data


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_top_movers():
    """Fetch top gainers and losers from S&P 500 stocks."""
    _, sp500_gainers, sp500_losers, _, _ = fetch_all_market_data_kaggle()
    return sp500_gainers, sp500_losers


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_nasdaq_top_movers():
    """Fetch top gainers and losers from NASDAQ stocks."""
    _, _, _, nasdaq_gainers, nasdaq_losers = fetch_all_market_data_kaggle()
    return nasdaq_gainers, nasdaq_losers


def calculate_market_sentiment(index_data: dict, gainers: pd.DataFrame, losers: pd.DataFrame) -> dict:
    """
    Calculate overall market sentiment based on index movement and stock performance.
    Returns dict with score (0-100), trend, and description.
    """
    sentiment_score = 50
    signals = []
    
    if index_data:
        for name, data in index_data.items():
            change_pct = data.get('change_pct', 0)
            if change_pct > 1:
                sentiment_score += 10
                signals.append(f"{name} +{change_pct:.1f}%")
            elif change_pct > 0:
                sentiment_score += 5
                signals.append(f"{name} +{change_pct:.1f}%")
            elif change_pct < -1:
                sentiment_score -= 10
                signals.append(f"{name} {change_pct:.1f}%")
            elif change_pct < 0:
                sentiment_score -= 5
                signals.append(f"{name} {change_pct:.1f}%")
    
    if gainers is not None and not gainers.empty:
        avg_gain = gainers['Change %'].mean()
        if avg_gain > 2:
            sentiment_score += 10
        elif avg_gain > 1:
            sentiment_score += 5
    
    if losers is not None and not losers.empty:
        avg_loss = losers['Change %'].mean()
        if avg_loss < -2:
            sentiment_score -= 10
        elif avg_loss < -1:
            sentiment_score -= 5
    
    sentiment_score = max(0, min(100, sentiment_score))
    
    if sentiment_score >= 65:
        trend = 'bullish'
        description = 'Markets showing strength'
    elif sentiment_score >= 55:
        trend = 'slightly_bullish'
        description = 'Markets slightly positive'
    elif sentiment_score <= 35:
        trend = 'bearish'
        description = 'Markets under pressure'
    elif sentiment_score <= 45:
        trend = 'slightly_bearish'
        description = 'Markets slightly negative'
    else:
        trend = 'neutral'
        description = 'Markets trading mixed'
    
    return {
        'score': sentiment_score,
        'trend': trend,
        'description': description,
        'signals': signals
    }


@st.cache_data(ttl=3600, show_spinner=False)
def get_market_summary() -> dict:
    """
    Get comprehensive market summary including index data, top movers, and sentiment.
    Uses Kaggle S&P 500 and NASDAQ datasets.
    """
    summary = {
        'indices': None,
        'sp500_gainers': None,
        'sp500_losers': None,
        'nasdaq_gainers': None,
        'nasdaq_losers': None,
        'sentiment': None,
        'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'data_available': False,
        'source': 'Kaggle'
    }
    
    try:
        index_data, sp500_gainers, sp500_losers, nasdaq_gainers, nasdaq_losers = fetch_all_market_data_kaggle()
        
        if index_data:
            summary['indices'] = index_data
            summary['data_available'] = True
        
        if sp500_gainers is not None and not sp500_gainers.empty:
            summary['sp500_gainers'] = sp500_gainers
            summary['data_available'] = True
        if sp500_losers is not None and not sp500_losers.empty:
            summary['sp500_losers'] = sp500_losers
            
        if nasdaq_gainers is not None and not nasdaq_gainers.empty:
            summary['nasdaq_gainers'] = nasdaq_gainers
            summary['data_available'] = True
        if nasdaq_losers is not None and not nasdaq_losers.empty:
            summary['nasdaq_losers'] = nasdaq_losers
        
        summary['sentiment'] = calculate_market_sentiment(
            index_data, sp500_gainers, sp500_losers
        )
    except Exception:
        pass
    
    return summary


def _read_metadata_direct() -> Tuple[Optional[float], bool]:
    """
    Read metadata directly from disk to check freshness WITHOUT using cached fetcher.
    This bypasses all cache layers to get the true data age.
    
    Returns:
        Tuple of (age_hours, is_stale)
    """
    import json
    from pathlib import Path
    
    try:
        meta_path = Path.home() / ".cache" / "stock_predictor_kaggle" / "kaggle_metadata.json"
        if not meta_path.exists():
            return None, True
        
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
        
        sp500_last = metadata.get('sp500', {}).get('last_download')
        if not sp500_last:
            return None, True
        
        last_time = datetime.fromisoformat(sp500_last)
        age_hours = (datetime.now() - last_time).total_seconds() / 3600
        is_stale = age_hours > 24
        
        return age_hours, is_stale
    except Exception:
        return None, True


def get_data_freshness_info() -> Tuple[str, bool]:
    """
    Get information about when Kaggle data was last updated.
    Reads directly from metadata file to bypass all cache layers.
    
    Returns:
        Tuple of (freshness_string, is_stale)
    """
    try:
        from utils.kaggle_fetcher import check_kaggle_available
        
        available, _ = check_kaggle_available()
        if not available:
            return "Kaggle not configured", True
        
        age_hours, is_stale = _read_metadata_direct()
        
        if age_hours is not None:
            if age_hours < 1:
                return "Updated <1h ago", False
            elif age_hours < 24:
                return f"Updated {age_hours:.0f}h ago", False
            else:
                days = age_hours / 24
                return f"⚠️ Data {days:.1f}d old", True
        return "Never updated", True
    except:
        return "Unknown", True


def _clear_kagglehub_cache():
    """Clear the KaggleHub dataset cache to force fresh downloads."""
    import shutil
    from pathlib import Path
    
    try:
        kagglehub_cache = Path.home() / ".cache" / "kagglehub" / "datasets"
        if kagglehub_cache.exists():
            sp500_cache = kagglehub_cache / "andrewmvd" / "sp-500-stocks"
            nasdaq_cache = kagglehub_cache / "svaningelgem" / "nasdaq-daily-stock-prices"
            
            for cache_dir in [sp500_cache, nasdaq_cache]:
                if cache_dir.exists():
                    shutil.rmtree(cache_dir)
        return True
    except Exception:
        return False


def force_clear_all_caches():
    """Force clear all market data caches at every level including KaggleHub disk cache."""
    try:
        from utils.kaggle_fetcher import get_kaggle_fetcher, KaggleFetcher
        
        _clear_kagglehub_cache()
        
        if hasattr(get_kaggle_fetcher, 'clear'):
            get_kaggle_fetcher.clear()
        
        if hasattr(KaggleFetcher.load_sp500_index, 'clear'):
            KaggleFetcher.load_sp500_index.clear()
        if hasattr(KaggleFetcher.load_sp500_companies, 'clear'):
            KaggleFetcher.load_sp500_companies.clear()
        if hasattr(KaggleFetcher.load_sp500_stocks, 'clear'):
            KaggleFetcher.load_sp500_stocks.clear()
        if hasattr(KaggleFetcher.get_nasdaq_top_movers, 'clear'):
            KaggleFetcher.get_nasdaq_top_movers.clear()
        
        get_market_summary.clear()
        fetch_all_market_data_kaggle.clear()
        fetch_index_data.clear()
        fetch_top_movers.clear()
        fetch_nasdaq_top_movers.clear()
        
        fetcher = get_kaggle_fetcher()
        fetcher.get_sp500_path(force_refresh=True)
        fetcher.get_nasdaq_path(force_refresh=True)
        
        return True
    except Exception as e:
        return False


def check_and_auto_refresh() -> bool:
    """
    Check if data is stale and auto-refresh if needed.
    Uses direct metadata read to bypass cache layers.
    Returns True if refresh was performed.
    """
    age_hours, is_stale = _read_metadata_direct()
    
    if is_stale:
        return force_clear_all_caches()
    return False


def render_market_header():
    """Render the full market intelligence header component."""
    
    if not ensure_kaggle_credentials():
        st.info("📊 Configure Kaggle API in Secrets for market intelligence header")
        return
    
    freshness_text, is_stale = get_data_freshness_info()
    
    if is_stale:
        with st.spinner("🔄 Data is stale, refreshing from Kaggle..."):
            if force_clear_all_caches():
                freshness_text, is_stale = get_data_freshness_info()
    
    with st.spinner("Loading market data..."):
        summary = get_market_summary()
    
    if not summary['data_available']:
        st.info("📊 Market data unavailable. Click 'Refresh' to load data from Kaggle.")
        if st.button("🔄 Refresh Market Data", key="refresh_market_full"):
            force_clear_all_caches()
            st.rerun()
        return
    
    st.markdown("""
    <style>
    .market-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 10px;
        padding: 15px 20px;
        margin-bottom: 20px;
        border: 1px solid #0f3460;
    }
    </style>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns([2, 2, 2, 1])
    
    with col1:
        st.markdown("### 📈 Market Intelligence")
        sentiment = summary.get('sentiment', {})
        score = sentiment.get('score', 50)
        trend = sentiment.get('trend', 'neutral')
        description = sentiment.get('description', '')
        
        if 'bullish' in trend:
            trend_emoji = "🟢"
            trend_color = "#00ff88"
        elif 'bearish' in trend:
            trend_emoji = "🔴"
            trend_color = "#ff4444"
        else:
            trend_emoji = "🟡"
            trend_color = "#ffaa00"
        
        st.markdown(f"**Sentiment:** {trend_emoji} {description} ({score}/100)")
        st.progress(score / 100)
        
        indices = summary.get('indices', {})
        if indices:
            index_text = " | ".join([
                f"{name}: {data['change_pct']:+.1f}%" 
                for name, data in indices.items()
            ])
            st.caption(index_text)
    
    with col2:
        st.markdown("**🏆 Top Gainers**")
        
        st.markdown("<span style='font-weight: bold; color: #888;'>S&P 500:</span>", unsafe_allow_html=True)
        sp500_gainers = summary.get('sp500_gainers')
        if sp500_gainers is not None and not sp500_gainers.empty:
            for _, row in sp500_gainers.head(2).iterrows():
                change = row.get('Change %', 0)
                symbol = row.get('Symbol', 'N/A')
                st.markdown(f"<span style='color: #00ff88; font-weight: bold; font-size: 1.05em;'>▲ {symbol}: +{change:.2f}%</span>", unsafe_allow_html=True)
        else:
            st.caption("Loading...")
        
        st.markdown("<span style='font-weight: bold; color: #888;'>NASDAQ:</span>", unsafe_allow_html=True)
        nasdaq_gainers = summary.get('nasdaq_gainers')
        if nasdaq_gainers is not None and not nasdaq_gainers.empty:
            for _, row in nasdaq_gainers.head(2).iterrows():
                change = row.get('Change %', 0)
                symbol = row.get('Symbol', 'N/A')
                st.markdown(f"<span style='color: #00ff88; font-weight: bold; font-size: 1.05em;'>▲ {symbol}: +{change:.2f}%</span>", unsafe_allow_html=True)
        else:
            st.caption("Loading...")
    
    with col3:
        st.markdown("**📉 Top Losers**")
        
        st.markdown("<span style='font-weight: bold; color: #888;'>S&P 500:</span>", unsafe_allow_html=True)
        sp500_losers = summary.get('sp500_losers')
        if sp500_losers is not None and not sp500_losers.empty:
            for _, row in sp500_losers.head(2).iterrows():
                change = row.get('Change %', 0)
                symbol = row.get('Symbol', 'N/A')
                st.markdown(f"<span style='color: #ff4444; font-weight: bold; font-size: 1.05em;'>▼ {symbol}: {change:.2f}%</span>", unsafe_allow_html=True)
        else:
            st.caption("Loading...")
        
        st.markdown("<span style='font-weight: bold; color: #888;'>NASDAQ:</span>", unsafe_allow_html=True)
        nasdaq_losers = summary.get('nasdaq_losers')
        if nasdaq_losers is not None and not nasdaq_losers.empty:
            for _, row in nasdaq_losers.head(2).iterrows():
                change = row.get('Change %', 0)
                symbol = row.get('Symbol', 'N/A')
                st.markdown(f"<span style='color: #ff4444; font-weight: bold; font-size: 1.05em;'>▼ {symbol}: {change:.2f}%</span>", unsafe_allow_html=True)
        else:
            st.caption("Loading...")
    
    with col4:
        freshness_text, is_stale = get_data_freshness_info()
        st.caption(f"Source: Kaggle")
        if is_stale:
            st.caption(f"⚠️ {freshness_text}")
        else:
            st.caption(freshness_text)
        if st.button("🔄 Refresh", key="refresh_market_header"):
            force_clear_all_caches()
            st.rerun()
    
    st.markdown("---")


def render_compact_market_bar():
    """Render a compact market bar for the header area."""
    
    if not ensure_kaggle_credentials():
        return
    
    freshness_text, is_stale = get_data_freshness_info()
    
    if is_stale:
        force_clear_all_caches()
        freshness_text, _ = get_data_freshness_info()
    
    try:
        summary = get_market_summary()
    except Exception:
        return
    
    if not summary.get('data_available', False):
        st.markdown("""
        <div style="
            background: linear-gradient(90deg, #1a1a2e 0%, #16213e 50%, #1a1a2e 100%);
            padding: 8px 15px;
            border-radius: 8px;
            margin-bottom: 15px;
            text-align: center;
            border: 1px solid #0f3460;
            color: #888;
            font-size: 0.9em;
        ">
            📊 Market data loading... (Kaggle S&P 500)
        </div>
        """, unsafe_allow_html=True)
        return
    
    sentiment = summary.get('sentiment', {})
    score = sentiment.get('score', 50)
    trend = sentiment.get('trend', 'neutral')
    description = sentiment.get('description', '')
    
    if 'bullish' in trend:
        trend_color = "#00ff88"
        trend_emoji = "📈"
    elif 'bearish' in trend:
        trend_color = "#ff4444"
        trend_emoji = "📉"
    else:
        trend_color = "#ffaa00"
        trend_emoji = "➡️"
    
    indices = summary.get('indices', {})
    index_html = ""
    if indices:
        for name, data in list(indices.items())[:2]:
            change_pct = data.get('change_pct', 0)
            if change_pct >= 0:
                pct_html = f"<span style='color:#00ff00;font-weight:900;'>+{change_pct:.1f}%</span>"
            else:
                pct_html = f"<span style='color:#ff0000;font-weight:900;'>{change_pct:.1f}%</span>"
            index_html += f"<span style='margin-right: 15px;'>{name}: {pct_html}</span>"
    
    sp500_gainers = summary.get('sp500_gainers')
    sp500_losers = summary.get('sp500_losers')
    nasdaq_gainers = summary.get('nasdaq_gainers')
    nasdaq_losers = summary.get('nasdaq_losers')
    
    sp500_gainer = ""
    sp500_loser = ""
    nasdaq_gainer = ""
    nasdaq_loser = ""
    
    if sp500_gainers is not None and not sp500_gainers.empty:
        row = sp500_gainers.iloc[0]
        pct = row.get('Change %', 0)
        sp500_gainer = f"S&P: {row.get('Symbol', 'N/A')} <span style='color:#00ff00;font-weight:900;'>+{pct:.1f}%</span>"
    else:
        sp500_gainer = "S&P: --"
    
    if sp500_losers is not None and not sp500_losers.empty:
        row = sp500_losers.iloc[0]
        pct = row.get('Change %', 0)
        sp500_loser = f"S&P: {row.get('Symbol', 'N/A')} <span style='color:#ff0000;font-weight:900;'>{pct:.1f}%</span>"
    else:
        sp500_loser = "S&P: --"
    
    if nasdaq_gainers is not None and not nasdaq_gainers.empty:
        row = nasdaq_gainers.iloc[0]
        pct = row.get('Change %', 0)
        nasdaq_gainer = f"NASDAQ: {row.get('Symbol', 'N/A')} <span style='color:#00ff00;font-weight:900;'>+{pct:.1f}%</span>"
    else:
        nasdaq_gainer = "NASDAQ: --"
    
    if nasdaq_losers is not None and not nasdaq_losers.empty:
        row = nasdaq_losers.iloc[0]
        pct = row.get('Change %', 0)
        nasdaq_loser = f"NASDAQ: {row.get('Symbol', 'N/A')} <span style='color:#ff0000;font-weight:900;'>{pct:.1f}%</span>"
    else:
        nasdaq_loser = "NASDAQ: --"
    
    freshness_text, is_stale = get_data_freshness_info()
    freshness_display = f"⚠️ {freshness_text}" if is_stale else freshness_text
    
    bar_col1, bar_col2 = st.columns([20, 1])
    
    with bar_col1:
        bar_html = f"""
        <div style="
            background: linear-gradient(90deg, #1a1a2e 0%, #16213e 50%, #1a1a2e 100%);
            padding: 12px 18px;
            border-radius: 8px;
            margin-bottom: 5px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            border: 1px solid #0f3460;
            font-size: 0.95em;
            font-weight: 500;
        ">
            <span style="color: {trend_color}; font-weight: bold; font-size: 1.05em;">
                {trend_emoji} {description} ({score}/100)
            </span>
            <span style="font-weight: bold;">{index_html}</span>
            <span>▲ {sp500_gainer}</span>
            <span>▼ {sp500_loser}</span>
            <span>▲ {nasdaq_gainer}</span>
            <span>▼ {nasdaq_loser}</span>
            <span style="color: #aaa; font-size: 0.85em;">Kaggle | {freshness_display}</span>
        </div>
        """
        st.markdown(bar_html, unsafe_allow_html=True)
    
    with bar_col2:
        if st.button("🔄", key="refresh_market_compact", help="Refresh market data"):
            force_clear_all_caches()
            st.rerun()
