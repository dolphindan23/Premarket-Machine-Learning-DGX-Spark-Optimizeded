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
def fetch_all_market_data_kaggle() -> Tuple[Optional[Dict], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """
    Fetch all market data from Kaggle S&P 500 dataset.
    Returns (index_data, gainers_df, losers_df) tuple.
    
    Uses cached Kaggle data - no API rate limits.
    """
    try:
        from utils.kaggle_fetcher import get_kaggle_fetcher, check_kaggle_available
        
        available, _ = check_kaggle_available()
        if not available:
            return None, None, None
        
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
        
        gainers, losers = fetcher.get_top_movers(n=5)
        
        return index_data if index_data else None, gainers, losers
        
    except Exception as e:
        return None, None, None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_index_data():
    """Fetch S&P 500 index data from Kaggle."""
    index_data, _, _ = fetch_all_market_data_kaggle()
    return index_data


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_top_movers():
    """Fetch top gainers and losers from S&P 500 stocks."""
    _, gainers, losers = fetch_all_market_data_kaggle()
    return gainers, losers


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
    Uses Kaggle S&P 500 dataset.
    """
    summary = {
        'indices': None,
        'gainers': None,
        'losers': None,
        'sentiment': None,
        'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'data_available': False,
        'source': 'Kaggle S&P 500'
    }
    
    try:
        index_data, gainers, losers = fetch_all_market_data_kaggle()
        
        if index_data:
            summary['indices'] = index_data
            summary['data_available'] = True
        
        if gainers is not None and not gainers.empty:
            summary['gainers'] = gainers
            summary['data_available'] = True
        if losers is not None and not losers.empty:
            summary['losers'] = losers
        
        summary['sentiment'] = calculate_market_sentiment(
            index_data, gainers, losers
        )
    except Exception:
        pass
    
    return summary


def get_data_freshness_info() -> str:
    """Get information about when Kaggle data was last updated."""
    try:
        from utils.kaggle_fetcher import get_kaggle_fetcher, check_kaggle_available
        
        available, _ = check_kaggle_available()
        if not available:
            return "Kaggle not configured"
        
        fetcher = get_kaggle_fetcher()
        freshness = fetcher.get_data_freshness()
        
        sp500_info = freshness.get('sp500', {})
        age_hours = sp500_info.get('age_hours')
        
        if age_hours is not None:
            if age_hours < 1:
                return "Data updated recently"
            elif age_hours < 24:
                return f"Updated {age_hours:.0f}h ago"
            else:
                days = age_hours / 24
                return f"Updated {days:.1f}d ago"
        return "Update pending"
    except:
        return "Unknown"


def render_market_header():
    """Render the full market intelligence header component."""
    
    if not ensure_kaggle_credentials():
        st.info("📊 Configure Kaggle API in Secrets for market intelligence header")
        return
    
    with st.spinner("Loading market data..."):
        summary = get_market_summary()
    
    if not summary['data_available']:
        st.info("📊 Market data unavailable. Click 'Refresh' to load data from Kaggle.")
        if st.button("🔄 Refresh Market Data", key="refresh_market_full"):
            st.cache_data.clear()
            try:
                from utils.kaggle_fetcher import get_kaggle_fetcher
                fetcher = get_kaggle_fetcher()
                fetcher.force_refresh_all()
            except:
                pass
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
        st.markdown("**🏆 Top Gainers (S&P 500)**")
        gainers = summary.get('gainers')
        if gainers is not None and not gainers.empty:
            for _, row in gainers.head(3).iterrows():
                change = row.get('Change %', 0)
                symbol = row.get('Symbol', 'N/A')
                st.markdown(f"<span style='color: #00ff88;'>▲ {symbol}: +{change:.2f}%</span>", unsafe_allow_html=True)
        else:
            st.caption("Loading...")
    
    with col3:
        st.markdown("**📉 Top Losers (S&P 500)**")
        losers = summary.get('losers')
        if losers is not None and not losers.empty:
            for _, row in losers.head(3).iterrows():
                change = row.get('Change %', 0)
                symbol = row.get('Symbol', 'N/A')
                st.markdown(f"<span style='color: #ff4444;'>▼ {symbol}: {change:.2f}%</span>", unsafe_allow_html=True)
        else:
            st.caption("Loading...")
    
    with col4:
        freshness = get_data_freshness_info()
        st.caption(f"Source: Kaggle")
        st.caption(freshness)
        if st.button("🔄 Refresh", key="refresh_market_header"):
            st.cache_data.clear()
            try:
                from utils.kaggle_fetcher import get_kaggle_fetcher
                fetcher = get_kaggle_fetcher()
                fetcher.force_refresh_all()
            except:
                pass
            st.rerun()
    
    st.markdown("---")


def render_compact_market_bar():
    """Render a compact market bar for the header area."""
    
    if not ensure_kaggle_credentials():
        return
    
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
            color = "#00ff88" if change_pct >= 0 else "#ff4444"
            sign = "+" if change_pct >= 0 else ""
            index_html += f"<span style='color: {color}; margin-right: 15px;'>{name}: {sign}{change_pct:.1f}%</span>"
    
    gainers = summary.get('gainers')
    losers = summary.get('losers')
    
    top_gainer = ""
    top_loser = ""
    
    if gainers is not None and not gainers.empty:
        row = gainers.iloc[0]
        top_gainer = f"🏆 Top Gainer: {row.get('Symbol', 'N/A')} +{row.get('Change %', 0):.1f}%"
    
    if losers is not None and not losers.empty:
        row = losers.iloc[0]
        top_loser = f"📉 Top Loser: {row.get('Symbol', 'N/A')} {row.get('Change %', 0):.1f}%"
    
    freshness = get_data_freshness_info()
    
    bar_html = f"""
    <div style="
        background: linear-gradient(90deg, #1a1a2e 0%, #16213e 50%, #1a1a2e 100%);
        padding: 10px 15px;
        border-radius: 8px;
        margin-bottom: 15px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
        border: 1px solid #0f3460;
        font-size: 0.9em;
    ">
        <span style="color: {trend_color}; font-weight: bold;">
            {trend_emoji} {description} ({score}/100)
        </span>
        <span>{index_html}</span>
        <span style="color: #00ff88;">{top_gainer}</span>
        <span style="color: #ff4444;">{top_loser}</span>
        <span style="color: #888; font-size: 0.85em;">S&P 500 via Kaggle • {freshness}</span>
    </div>
    """
    
    st.markdown(bar_html, unsafe_allow_html=True)
