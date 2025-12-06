"""
Trending Stocks Fetcher - Fetches trending stock data from Hugging Face dataset.
Dataset: ronantakizawa/trending-stocks-yahoo-finance
Contains ranked list of most trending stocks on Yahoo Finance (July 2024 - October 2025).
"""

import os
import pandas as pd
import streamlit as st
from datetime import datetime, timedelta
from typing import Optional, Dict, List
import requests
from io import StringIO


YEARLY_DATASET_URL = "https://huggingface.co/datasets/ronantakizawa/trending-stocks-yahoo-finance/resolve/main/yearly/data.csv"
FULL_DATASET_URL = "https://huggingface.co/datasets/ronantakizawa/trending-stocks-yahoo-finance/resolve/main/full/data.csv"

CACHE_DIR = "data_cache"
YEARLY_CACHE_FILE = os.path.join(CACHE_DIR, "trending_stocks_yearly.csv")
FULL_CACHE_FILE = os.path.join(CACHE_DIR, "trending_stocks_full.csv")
CACHE_EXPIRY_HOURS = 24


def _ensure_cache_dir():
    """Ensure the cache directory exists."""
    if not os.path.exists(CACHE_DIR):
        os.makedirs(CACHE_DIR)


def _is_cache_valid(cache_file: str) -> bool:
    """Check if the cache file exists and is not expired."""
    if not os.path.exists(cache_file):
        return False
    
    file_time = datetime.fromtimestamp(os.path.getmtime(cache_file))
    expiry_time = datetime.now() - timedelta(hours=CACHE_EXPIRY_HOURS)
    return file_time > expiry_time


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_trending_stocks_yearly() -> Optional[pd.DataFrame]:
    """
    Fetch yearly trending stocks data from Hugging Face.
    Returns aggregated yearly rankings with times trended, best rank, etc.
    
    Columns:
        - year: Year of data
        - rank: Overall trending rank
        - symbol: Stock ticker
        - name: Company name
        - times_trended: Number of times stock appeared in trending
        - best_rank: Best position achieved
        - avg_rank: Average ranking position
        - median_rank: Median ranking position
        - max_price: Maximum price during period
        - max_market_cap: Maximum market cap
        - max_volume: Maximum trading volume
    """
    _ensure_cache_dir()
    
    if _is_cache_valid(YEARLY_CACHE_FILE):
        try:
            df = pd.read_csv(YEARLY_CACHE_FILE)
            return df
        except Exception:
            pass
    
    try:
        response = requests.get(YEARLY_DATASET_URL, timeout=30)
        response.raise_for_status()
        
        df = pd.read_csv(StringIO(response.text))
        
        df.to_csv(YEARLY_CACHE_FILE, index=False)
        
        return df
        
    except requests.exceptions.RequestException as e:
        if os.path.exists(YEARLY_CACHE_FILE):
            try:
                return pd.read_csv(YEARLY_CACHE_FILE)
            except Exception:
                pass
        return None
    except Exception as e:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_trending_stocks_full() -> Optional[pd.DataFrame]:
    """
    Fetch full monthly trending stocks data from Hugging Face.
    Returns detailed monthly rankings for each stock.
    """
    _ensure_cache_dir()
    
    if _is_cache_valid(FULL_CACHE_FILE):
        try:
            df = pd.read_csv(FULL_CACHE_FILE)
            return df
        except Exception:
            pass
    
    try:
        response = requests.get(FULL_DATASET_URL, timeout=60)
        response.raise_for_status()
        
        df = pd.read_csv(StringIO(response.text))
        
        df.to_csv(FULL_CACHE_FILE, index=False)
        
        return df
        
    except requests.exceptions.RequestException as e:
        if os.path.exists(FULL_CACHE_FILE):
            try:
                return pd.read_csv(FULL_CACHE_FILE)
            except Exception:
                pass
        return None
    except Exception as e:
        return None


def get_top_trending(limit: int = 25, year: int = 2025) -> Optional[pd.DataFrame]:
    """
    Get top trending stocks for a specific year.
    
    Args:
        limit: Number of stocks to return (default 25)
        year: Year to filter (default 2025)
    
    Returns:
        DataFrame with top trending stocks
    """
    df = fetch_trending_stocks_yearly()
    if df is None:
        return None
    
    year_data = df[df['year'] == year].copy()
    if year_data.empty:
        year_data = df.copy()
    
    year_data = year_data.sort_values('rank').head(limit)
    
    return year_data


def get_trending_score(symbol: str) -> Optional[Dict]:
    """
    Get trending score and stats for a specific symbol.
    
    Args:
        symbol: Stock ticker symbol
    
    Returns:
        Dictionary with trending stats or None if not found
    """
    df = fetch_trending_stocks_yearly()
    if df is None:
        return None
    
    df_2025 = df[df['year'] == 2025]
    stock_data = df_2025[df_2025['symbol'].str.upper() == symbol.upper()]
    
    if stock_data.empty:
        stock_data = df[df['symbol'].str.upper() == symbol.upper()]
    
    if stock_data.empty:
        return None
    
    row = stock_data.iloc[0]
    
    total_stocks = len(df_2025) if not df_2025.empty else len(df)
    percentile = 100 - (row['rank'] / total_stocks * 100)
    
    return {
        'symbol': row['symbol'],
        'name': row['name'],
        'rank': int(row['rank']),
        'times_trended': int(row['times_trended']),
        'best_rank': int(row['best_rank']),
        'avg_rank': float(row['avg_rank']),
        'percentile': round(percentile, 1),
        'max_price': float(row['max_price']) if pd.notna(row['max_price']) else None,
        'max_market_cap': float(row['max_market_cap']) if pd.notna(row['max_market_cap']) else None,
        'is_hot': row['rank'] <= 50,
        'trend_badge': _get_trend_badge(row['rank'])
    }


def _get_trend_badge(rank: int) -> str:
    """Get a badge label based on trending rank."""
    if rank <= 10:
        return "🔥 Top 10"
    elif rank <= 25:
        return "📈 Hot"
    elif rank <= 50:
        return "⭐ Trending"
    elif rank <= 100:
        return "👀 Notable"
    else:
        return ""


def search_trending_stocks(query: str, limit: int = 10) -> Optional[pd.DataFrame]:
    """
    Search for stocks by symbol or name in the trending dataset.
    
    Args:
        query: Search query (symbol or company name)
        limit: Maximum results to return
    
    Returns:
        DataFrame with matching stocks
    """
    df = fetch_trending_stocks_yearly()
    if df is None:
        return None
    
    df_2025 = df[df['year'] == 2025].copy()
    if df_2025.empty:
        df_2025 = df.copy()
    
    query_upper = query.upper()
    mask = (
        df_2025['symbol'].str.upper().str.contains(query_upper, na=False) |
        df_2025['name'].str.upper().str.contains(query_upper, na=False)
    )
    
    results = df_2025[mask].sort_values('rank').head(limit)
    return results


def get_sector_trending_summary() -> Dict[str, List[str]]:
    """
    Get a rough sector breakdown of trending stocks.
    (Note: Dataset doesn't include sector info, so this uses known major stocks)
    """
    known_sectors = {
        'Technology': ['NVDA', 'AMD', 'INTC', 'AAPL', 'MSFT', 'GOOG', 'META', 'TSM', 'AVGO'],
        'Electric Vehicles': ['TSLA', 'NIO', 'RIVN', 'LCID'],
        'AI & Software': ['PLTR', 'SOUN', 'BBAI', 'RGTI', 'IONQ'],
        'E-commerce': ['AMZN', 'BABA', 'JD'],
        'Crypto/Bitcoin': ['MSTR', 'COIN', 'HOOD'],
        'Gaming/Social': ['GME', 'RDDT', 'NFLX'],
        'Healthcare': ['LLY', 'HIMS'],
        'Aerospace': ['BA'],
        'Consumer': ['NKE'],
        'Energy': ['OKLO']
    }
    
    df = fetch_trending_stocks_yearly()
    if df is None:
        return known_sectors
    
    df_2025 = df[df['year'] == 2025]
    trending_symbols = set(df_2025['symbol'].str.upper().tolist())
    
    active_sectors = {}
    for sector, symbols in known_sectors.items():
        in_trending = [s for s in symbols if s in trending_symbols]
        if in_trending:
            active_sectors[sector] = in_trending
    
    return active_sectors


def format_market_cap(value: float) -> str:
    """Format market cap value to human readable string."""
    if pd.isna(value) or value is None:
        return "N/A"
    if value >= 1e12:
        return f"${value/1e12:.1f}T"
    elif value >= 1e9:
        return f"${value/1e9:.1f}B"
    elif value >= 1e6:
        return f"${value/1e6:.1f}M"
    else:
        return f"${value:,.0f}"


def format_volume(value: float) -> str:
    """Format volume to human readable string."""
    if pd.isna(value) or value is None:
        return "N/A"
    if value >= 1e9:
        return f"{value/1e9:.1f}B"
    elif value >= 1e6:
        return f"{value/1e6:.1f}M"
    elif value >= 1e3:
        return f"{value/1e3:.1f}K"
    else:
        return f"{value:,.0f}"
