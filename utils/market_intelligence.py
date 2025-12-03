"""
Market Intelligence Module - Fetches and displays daily market data.
Provides S&P 500, NASDAQ index data with top movers and sentiment indicators.
Uses Yahoo Finance batch download for fast parallel data fetching.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed


def ensure_kaggle_credentials():
    """Check if Kaggle credentials are available."""
    username = os.getenv('KAGGLE_USERNAME')
    key = os.getenv('KAGGLE_KEY')
    return bool(username and key)


def _create_curl_session():
    """Create a curl_cffi session with fallback browser impersonation."""
    try:
        from curl_cffi import requests as curl_requests
        browsers = ['chrome131', 'chrome133a', 'chrome', 'safari15_5', 'safari']
        for browser in browsers:
            try:
                session = curl_requests.Session(impersonate=browser)
                return session
            except Exception:
                continue
        return curl_requests.Session()
    except ImportError:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_all_market_data():
    """
    Fetch all market data in a single batch download for maximum speed.
    Uses yfinance.download() with multiple tickers for parallel fetching.
    Returns (index_data, gainers_df, losers_df) tuple.
    """
    try:
        import yfinance as yf
        
        session = _create_curl_session()
        
        indices_map = {
            '^GSPC': 'S&P 500',
            '^IXIC': 'NASDAQ',
            '^DJI': 'DOW'
        }
        
        popular_stocks = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA',
            'JPM', 'V', 'JNJ', 'WMT', 'MA'
        ]
        
        all_symbols = list(indices_map.keys()) + popular_stocks
        
        df = yf.download(
            tickers=all_symbols,
            period='5d',
            group_by='ticker',
            auto_adjust=True,
            progress=False,
            threads=True,
            session=session
        )
        
        if df is None or df.empty:
            return None, None, None
        
        index_data = {}
        for symbol, name in indices_map.items():
            try:
                if symbol in df.columns.get_level_values(0):
                    ticker_df = df[symbol]
                else:
                    continue
                    
                if 'Close' in ticker_df.columns and len(ticker_df) >= 2:
                    close_vals = ticker_df['Close'].dropna()
                    if len(close_vals) >= 2:
                        current = float(close_vals.iloc[-1])
                        previous = float(close_vals.iloc[-2])
                        change = current - previous
                        change_pct = (change / previous) * 100
                        
                        index_data[name] = {
                            'price': current,
                            'change': change,
                            'change_pct': change_pct,
                            'symbol': symbol
                        }
            except Exception:
                continue
        
        stock_changes = []
        for symbol in popular_stocks:
            try:
                if symbol in df.columns.get_level_values(0):
                    ticker_df = df[symbol]
                else:
                    continue
                    
                if 'Close' in ticker_df.columns and len(ticker_df) >= 2:
                    close_vals = ticker_df['Close'].dropna()
                    if len(close_vals) >= 2:
                        current = float(close_vals.iloc[-1])
                        previous = float(close_vals.iloc[-2])
                        change_pct = ((current - previous) / previous) * 100
                        
                        stock_changes.append({
                            'Symbol': symbol,
                            'Price': current,
                            'Change %': change_pct
                        })
            except Exception:
                continue
        
        gainers = None
        losers = None
        
        if stock_changes:
            df_stocks = pd.DataFrame(stock_changes)
            df_stocks = df_stocks.sort_values('Change %', ascending=False)
            gainers = df_stocks.head(5)
            losers = df_stocks.tail(5).sort_values('Change %')
        
        return index_data if index_data else None, gainers, losers
        
    except Exception as e:
        return None, None, None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_index_data():
    """Fetch S&P 500 and NASDAQ index data using batch download."""
    index_data, _, _ = fetch_all_market_data()
    return index_data


@st.cache_data(ttl=300, show_spinner=False)
def fetch_top_movers():
    """Fetch top gainers and losers from popular stocks using batch download."""
    _, gainers, losers = fetch_all_market_data()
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


@st.cache_data(ttl=300, show_spinner=False)
def get_market_summary() -> dict:
    """
    Get comprehensive market summary including index data, top movers, and sentiment.
    Uses single batch download for all data.
    """
    summary = {
        'indices': None,
        'gainers': None,
        'losers': None,
        'sentiment': None,
        'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'data_available': False
    }
    
    try:
        index_data, gainers, losers = fetch_all_market_data()
        
        if index_data:
            summary['indices'] = index_data
            summary['data_available'] = True
        
        if gainers is not None:
            summary['gainers'] = gainers
            summary['data_available'] = True
        if losers is not None:
            summary['losers'] = losers
        
        summary['sentiment'] = calculate_market_sentiment(
            index_data, gainers, losers
        )
    except Exception:
        pass
    
    return summary


def render_market_header():
    """Render the full market intelligence header component."""
    
    with st.spinner("Loading market data..."):
        summary = get_market_summary()
    
    if not summary['data_available']:
        st.info("📊 Market data unavailable. Click 'Refresh' to try again.")
        if st.button("🔄 Refresh Market Data", key="refresh_market_full"):
            st.cache_data.clear()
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
        gainers = summary.get('gainers')
        if gainers is not None and not gainers.empty:
            for _, row in gainers.head(3).iterrows():
                change = row.get('Change %', 0)
                symbol = row.get('Symbol', 'N/A')
                st.markdown(f"<span style='color: #00ff88;'>▲ {symbol}: +{change:.2f}%</span>", unsafe_allow_html=True)
        else:
            st.caption("Loading...")
    
    with col3:
        st.markdown("**📉 Top Losers**")
        losers = summary.get('losers')
        if losers is not None and not losers.empty:
            for _, row in losers.head(3).iterrows():
                change = row.get('Change %', 0)
                symbol = row.get('Symbol', 'N/A')
                st.markdown(f"<span style='color: #ff4444;'>▼ {symbol}: {change:.2f}%</span>", unsafe_allow_html=True)
        else:
            st.caption("Loading...")
    
    with col4:
        st.caption(f"Updated:")
        st.caption(summary.get('last_updated', 'N/A'))
        if st.button("🔄 Refresh", key="refresh_market_header"):
            st.cache_data.clear()
            st.rerun()
    
    st.markdown("---")


def render_compact_market_bar():
    """Render a compact market bar for the header area."""
    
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
            📊 Market data loading... (fetching from Yahoo Finance)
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
        top_gainer = f"🏆 {row.get('Symbol', 'N/A')}: +{row.get('Change %', 0):.1f}%"
    
    if losers is not None and not losers.empty:
        row = losers.iloc[0]
        top_loser = f"📉 {row.get('Symbol', 'N/A')}: {row.get('Change %', 0):.1f}%"
    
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
        <span style="color: #888; font-size: 0.85em;">Updated: {summary.get('last_updated', 'N/A')}</span>
    </div>
    """
    
    st.markdown(bar_html, unsafe_allow_html=True)
