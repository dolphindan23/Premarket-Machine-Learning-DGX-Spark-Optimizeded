"""
Market Intelligence Module - Real-time market data using Alpha Vantage API.
Provides live market data with top gainers, losers, and market sentiment.
"""

import os
import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Dict, Tuple


def check_alphavantage_available() -> Tuple[bool, str]:
    """Check if Alpha Vantage API key is configured."""
    api_key = os.getenv('ALPHAVANTAGE_API_KEY')
    if api_key:
        return True, "Alpha Vantage API configured"
    return False, "ALPHAVANTAGE_API_KEY not set"


@st.cache_data(ttl=300, show_spinner=False)
def fetch_market_data_alphavantage() -> Optional[Dict]:
    """
    Fetch real-time market data from Alpha Vantage.
    Uses TOP_GAINERS_LOSERS endpoint for a single API call.
    
    Caches for 5 minutes to respect rate limits (5 calls/min, 25 calls/day).
    
    Returns:
        Dictionary with gainers, losers, most active, and metadata
    """
    try:
        from utils.alphavantage_fetcher import AlphaVantageFetcher, AlphaVantageError
        
        api_key = os.getenv('ALPHAVANTAGE_API_KEY')
        if not api_key:
            return None
        
        fetcher = AlphaVantageFetcher(api_key)
        data = fetcher.get_top_gainers_losers()
        
        return {
            'top_gainers': data.get('top_gainers', []),
            'top_losers': data.get('top_losers', []),
            'most_active': data.get('most_actively_traded', []),
            'last_updated': data.get('last_updated', ''),
            'fetch_time': datetime.now().isoformat(),
            'source': 'Alpha Vantage'
        }
        
    except Exception as e:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_spy_quote() -> Optional[Dict]:
    """
    Fetch SPY ETF quote as a proxy for S&P 500 performance.
    Uses GLOBAL_QUOTE endpoint.
    """
    try:
        from utils.alphavantage_fetcher import AlphaVantageFetcher, AlphaVantageError
        
        api_key = os.getenv('ALPHAVANTAGE_API_KEY')
        if not api_key:
            return None
        
        fetcher = AlphaVantageFetcher(api_key)
        quote = fetcher.get_quote('SPY')
        
        return {
            'symbol': 'SPY',
            'name': 'S&P 500 ETF',
            'price': quote.get('price', 0),
            'change': quote.get('change', 0),
            'change_pct': float(quote.get('change_percent', '0').replace('%', '')),
            'volume': quote.get('volume', 0),
            'latest_trading_day': quote.get('latest_trading_day', '')
        }
        
    except Exception as e:
        return None


def calculate_market_sentiment(gainers: list, losers: list, spy_data: Optional[Dict] = None) -> dict:
    """
    Calculate overall market sentiment based on gainers/losers and SPY movement.
    Returns dict with score (0-100), trend, and description.
    """
    sentiment_score = 50
    signals = []
    
    if spy_data:
        change_pct = spy_data.get('change_pct', 0)
        if change_pct > 1:
            sentiment_score += 15
            signals.append(f"SPY +{change_pct:.1f}%")
        elif change_pct > 0:
            sentiment_score += 7
            signals.append(f"SPY +{change_pct:.1f}%")
        elif change_pct < -1:
            sentiment_score -= 15
            signals.append(f"SPY {change_pct:.1f}%")
        elif change_pct < 0:
            sentiment_score -= 7
            signals.append(f"SPY {change_pct:.1f}%")
    
    if gainers:
        avg_gain = sum(g.get('change_pct', 0) for g in gainers[:5]) / min(5, len(gainers))
        if avg_gain > 10:
            sentiment_score += 10
        elif avg_gain > 5:
            sentiment_score += 5
    
    if losers:
        avg_loss = sum(l.get('change_pct', 0) for l in losers[:5]) / min(5, len(losers))
        if avg_loss < -10:
            sentiment_score -= 10
        elif avg_loss < -5:
            sentiment_score -= 5
    
    num_gainers = len(gainers) if gainers else 0
    num_losers = len(losers) if losers else 0
    if num_gainers > num_losers * 1.5:
        sentiment_score += 5
    elif num_losers > num_gainers * 1.5:
        sentiment_score -= 5
    
    sentiment_score = max(0, min(100, sentiment_score))
    
    if sentiment_score >= 70:
        trend = 'bullish'
        description = 'Strong buying momentum'
    elif sentiment_score >= 60:
        trend = 'slightly_bullish'
        description = 'Markets trending up'
    elif sentiment_score <= 30:
        trend = 'bearish'
        description = 'Heavy selling pressure'
    elif sentiment_score <= 40:
        trend = 'slightly_bearish'
        description = 'Markets under pressure'
    else:
        trend = 'neutral'
        description = 'Markets mixed'
    
    return {
        'score': sentiment_score,
        'trend': trend,
        'description': description,
        'signals': signals
    }


@st.cache_data(ttl=300, show_spinner=False)
def get_market_summary() -> dict:
    """
    Get comprehensive market summary with real-time Alpha Vantage data.
    Caches for 5 minutes to respect API rate limits.
    
    Note: We only call TOP_GAINERS_LOSERS to conserve API calls (25/day limit).
    SPY quote would use an extra call, so we derive sentiment from gainers/losers only.
    """
    summary = {
        'top_gainers': [],
        'top_losers': [],
        'most_active': [],
        'spy_data': None,
        'sentiment': None,
        'last_updated': None,
        'data_available': False,
        'source': 'Alpha Vantage'
    }
    
    try:
        market_data = fetch_market_data_alphavantage()
        
        if market_data:
            summary['top_gainers'] = market_data.get('top_gainers', [])
            summary['top_losers'] = market_data.get('top_losers', [])
            summary['most_active'] = market_data.get('most_active', [])
            summary['last_updated'] = market_data.get('last_updated', '')
            summary['data_available'] = True
            
            summary['sentiment'] = calculate_market_sentiment(
                summary['top_gainers'],
                summary['top_losers'],
                None
            )
    except Exception:
        pass
    
    return summary


def force_refresh_market_data():
    """Force refresh all market data caches."""
    try:
        fetch_market_data_alphavantage.clear()
        fetch_spy_quote.clear()
        get_market_summary.clear()
        return True
    except Exception:
        return False


def get_freshness_info() -> Tuple[str, bool]:
    """
    Get information about when data was last fetched.
    Returns (freshness_string, is_stale)
    """
    try:
        summary = get_market_summary()
        last_updated = summary.get('last_updated', '')
        
        if last_updated:
            return f"Updated: {last_updated}", False
        return "Live data", False
    except Exception:
        return "Unknown", True


def render_market_header():
    """Render the full market intelligence header with Alpha Vantage data."""
    
    available, msg = check_alphavantage_available()
    if not available:
        st.info("📊 Configure Alpha Vantage API key in Settings for live market data")
        return
    
    with st.spinner("Loading live market data..."):
        summary = get_market_summary()
    
    if not summary['data_available']:
        st.warning("📊 Could not fetch market data. Check API key or rate limits.")
        col1, col2 = st.columns([3, 1])
        with col2:
            if st.button("🔄 Retry", key="refresh_market_full"):
                force_refresh_market_data()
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
        st.markdown("### 📈 Live Market Intelligence")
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
    
    with col2:
        st.markdown("**🏆 Top Gainers**")
        gainers = summary.get('top_gainers', [])
        if gainers:
            for stock in gainers[:3]:
                symbol = stock.get('symbol', 'N/A')
                change = stock.get('change_pct', 0)
                st.markdown(f"<span style='color: #00ff88; font-weight: bold;'>▲ {symbol}: +{change:.1f}%</span>", unsafe_allow_html=True)
        else:
            st.caption("No data")
    
    with col3:
        st.markdown("**📉 Top Losers**")
        losers = summary.get('top_losers', [])
        if losers:
            for stock in losers[:3]:
                symbol = stock.get('symbol', 'N/A')
                change = stock.get('change_pct', 0)
                st.markdown(f"<span style='color: #ff4444; font-weight: bold;'>▼ {symbol}: {change:.1f}%</span>", unsafe_allow_html=True)
        else:
            st.caption("No data")
    
    with col4:
        last_updated = summary.get('last_updated', 'Live')
        st.caption(f"Source: Alpha Vantage")
        st.caption(f"🟢 {last_updated}" if last_updated else "🟢 Live")
        if st.button("🔄 Refresh", key="refresh_market_header"):
            force_refresh_market_data()
            st.rerun()
    
    st.markdown("---")


def render_compact_market_bar():
    """Render a compact market bar for the header area with Alpha Vantage data."""
    
    available, _ = check_alphavantage_available()
    if not available:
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
            📊 Loading live market data...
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
    
    gainers = summary.get('top_gainers', [])
    losers = summary.get('top_losers', [])
    
    gainer_items = []
    loser_items = []
    
    for g in gainers[:2]:
        symbol = g.get('symbol', '??')
        pct = g.get('change_pct', 0)
        gainer_items.append(f'<span class="market-gainer">🏆 {symbol} +{pct:.1f}%</span>')
    
    for l in losers[:2]:
        symbol = l.get('symbol', '??')
        pct = l.get('change_pct', 0)
        loser_items.append(f'<span class="market-loser">📉 {symbol} {pct:.1f}%</span>')
    
    gainer_html = " &nbsp;&nbsp; ".join(gainer_items) if gainer_items else ""
    loser_html = " &nbsp;&nbsp; ".join(loser_items) if loser_items else ""
    
    last_updated = summary.get('last_updated', 'Live')
    
    st.markdown("""
    <style>
    .market-gainer { color: #00ff88 !important; font-weight: bold !important; }
    .market-loser { color: #ff4444 !important; font-weight: bold !important; }
    .market-sentiment { font-weight: bold !important; font-size: 1.05em !important; }
    .market-source { color: #aaa !important; font-size: 0.85em !important; }
    </style>
    """, unsafe_allow_html=True)
    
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
            gap: 15px;
            border: 1px solid #0f3460;
            font-size: 0.95em;
            font-weight: 500;
        ">
            <span class="market-sentiment" style="color: {trend_color};">
                {trend_emoji} {description} ({score}/100)
            </span>
            {gainer_html}
            {loser_html}
            <span class="market-source">🟢 Alpha Vantage Live</span>
        </div>
        """
        st.markdown(bar_html, unsafe_allow_html=True)
    
    with bar_col2:
        if st.button("🔄", key="refresh_market_compact", help="Refresh market data"):
            force_refresh_market_data()
            st.rerun()


def ensure_kaggle_credentials():
    """Legacy function - returns False since we use Alpha Vantage now."""
    return False


def get_data_freshness_info():
    """Legacy function - returns Alpha Vantage status."""
    return get_freshness_info()
