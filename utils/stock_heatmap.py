"""
Stock Heatmap Generator for PreMarketML
Creates interactive treemap visualizations using Kaggle stock data.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

SP500_SECTORS = {
    'AAPL': ('Technology', 'Consumer Electronics'),
    'MSFT': ('Technology', 'Software'),
    'GOOGL': ('Technology', 'Internet'),
    'GOOG': ('Technology', 'Internet'),
    'AMZN': ('Consumer Cyclical', 'E-Commerce'),
    'NVDA': ('Technology', 'Semiconductors'),
    'META': ('Technology', 'Social Media'),
    'TSLA': ('Consumer Cyclical', 'Auto Manufacturers'),
    'BRK.B': ('Financial', 'Insurance'),
    'UNH': ('Healthcare', 'Health Plans'),
    'JNJ': ('Healthcare', 'Pharmaceuticals'),
    'XOM': ('Energy', 'Oil & Gas'),
    'V': ('Financial', 'Credit Services'),
    'JPM': ('Financial', 'Banks'),
    'PG': ('Consumer Defensive', 'Household Products'),
    'MA': ('Financial', 'Credit Services'),
    'HD': ('Consumer Cyclical', 'Home Improvement'),
    'CVX': ('Energy', 'Oil & Gas'),
    'LLY': ('Healthcare', 'Pharmaceuticals'),
    'ABBV': ('Healthcare', 'Pharmaceuticals'),
    'MRK': ('Healthcare', 'Pharmaceuticals'),
    'AVGO': ('Technology', 'Semiconductors'),
    'PEP': ('Consumer Defensive', 'Beverages'),
    'KO': ('Consumer Defensive', 'Beverages'),
    'COST': ('Consumer Defensive', 'Retail'),
    'TMO': ('Healthcare', 'Diagnostics'),
    'MCD': ('Consumer Cyclical', 'Restaurants'),
    'WMT': ('Consumer Defensive', 'Retail'),
    'CSCO': ('Technology', 'Networking'),
    'ABT': ('Healthcare', 'Medical Devices'),
    'CRM': ('Technology', 'Software'),
    'ACN': ('Technology', 'IT Services'),
    'DHR': ('Healthcare', 'Diagnostics'),
    'PFE': ('Healthcare', 'Pharmaceuticals'),
    'LIN': ('Basic Materials', 'Chemicals'),
    'ADBE': ('Technology', 'Software'),
    'TXN': ('Technology', 'Semiconductors'),
    'NKE': ('Consumer Cyclical', 'Apparel'),
    'AMD': ('Technology', 'Semiconductors'),
    'ORCL': ('Technology', 'Software'),
    'NFLX': ('Technology', 'Entertainment'),
    'INTC': ('Technology', 'Semiconductors'),
    'WFC': ('Financial', 'Banks'),
    'BAC': ('Financial', 'Banks'),
    'DIS': ('Communication Services', 'Entertainment'),
    'CMCSA': ('Communication Services', 'Telecom'),
    'VZ': ('Communication Services', 'Telecom'),
    'T': ('Communication Services', 'Telecom'),
    'PM': ('Consumer Defensive', 'Tobacco'),
    'QCOM': ('Technology', 'Semiconductors'),
    'IBM': ('Technology', 'IT Services'),
    'GE': ('Industrials', 'Aerospace'),
    'RTX': ('Industrials', 'Aerospace'),
    'BA': ('Industrials', 'Aerospace'),
    'CAT': ('Industrials', 'Machinery'),
    'HON': ('Industrials', 'Conglomerates'),
    'UNP': ('Industrials', 'Railroads'),
    'LOW': ('Consumer Cyclical', 'Home Improvement'),
    'SPGI': ('Financial', 'Financial Data'),
    'GS': ('Financial', 'Investment Banking'),
    'MS': ('Financial', 'Investment Banking'),
    'BLK': ('Financial', 'Asset Management'),
    'AXP': ('Financial', 'Credit Services'),
    'SYK': ('Healthcare', 'Medical Devices'),
    'ISRG': ('Healthcare', 'Medical Devices'),
    'MDT': ('Healthcare', 'Medical Devices'),
    'GILD': ('Healthcare', 'Biotechnology'),
    'AMGN': ('Healthcare', 'Biotechnology'),
    'BMY': ('Healthcare', 'Pharmaceuticals'),
    'CVS': ('Healthcare', 'Healthcare Plans'),
    'ELV': ('Healthcare', 'Healthcare Plans'),
    'CI': ('Healthcare', 'Healthcare Plans'),
    'DE': ('Industrials', 'Machinery'),
    'MMM': ('Industrials', 'Conglomerates'),
    'USB': ('Financial', 'Banks'),
    'PNC': ('Financial', 'Banks'),
    'TFC': ('Financial', 'Banks'),
    'C': ('Financial', 'Banks'),
    'SCHW': ('Financial', 'Brokerages'),
    'COP': ('Energy', 'Oil & Gas'),
    'EOG': ('Energy', 'Oil & Gas'),
    'SLB': ('Energy', 'Oil Services'),
    'MPC': ('Energy', 'Refining'),
    'PSX': ('Energy', 'Refining'),
    'VLO': ('Energy', 'Refining'),
    'NEE': ('Utilities', 'Electric Utilities'),
    'DUK': ('Utilities', 'Electric Utilities'),
    'SO': ('Utilities', 'Electric Utilities'),
    'D': ('Utilities', 'Electric Utilities'),
    'AEP': ('Utilities', 'Electric Utilities'),
    'SBUX': ('Consumer Cyclical', 'Restaurants'),
    'TGT': ('Consumer Defensive', 'Retail'),
    'MDLZ': ('Consumer Defensive', 'Food Products'),
    'CL': ('Consumer Defensive', 'Household Products'),
    'KMB': ('Consumer Defensive', 'Household Products'),
    'GIS': ('Consumer Defensive', 'Food Products'),
    'K': ('Consumer Defensive', 'Food Products'),
    'HSY': ('Consumer Defensive', 'Food Products'),
    'STZ': ('Consumer Defensive', 'Beverages'),
    'EL': ('Consumer Defensive', 'Personal Products'),
    'NOW': ('Technology', 'Software'),
    'INTU': ('Technology', 'Software'),
    'PYPL': ('Technology', 'Fintech'),
    'SQ': ('Technology', 'Fintech'),
    'SHOP': ('Technology', 'E-Commerce'),
    'UBER': ('Technology', 'Ride-Sharing'),
    'ABNB': ('Consumer Cyclical', 'Travel'),
    'BKNG': ('Consumer Cyclical', 'Travel'),
    'MAR': ('Consumer Cyclical', 'Hotels'),
    'HLT': ('Consumer Cyclical', 'Hotels'),
    'F': ('Consumer Cyclical', 'Auto Manufacturers'),
    'GM': ('Consumer Cyclical', 'Auto Manufacturers'),
    'RIVN': ('Consumer Cyclical', 'EV Manufacturers'),
    'LCID': ('Consumer Cyclical', 'EV Manufacturers'),
    'AMT': ('Real Estate', 'REITs'),
    'PLD': ('Real Estate', 'REITs'),
    'CCI': ('Real Estate', 'REITs'),
    'EQIX': ('Real Estate', 'Data Centers'),
    'SPG': ('Real Estate', 'Retail REITs'),
    'O': ('Real Estate', 'REITs'),
    'PSA': ('Real Estate', 'Storage REITs'),
    'APD': ('Basic Materials', 'Chemicals'),
    'ECL': ('Basic Materials', 'Chemicals'),
    'SHW': ('Basic Materials', 'Chemicals'),
    'NEM': ('Basic Materials', 'Gold'),
    'FCX': ('Basic Materials', 'Copper'),
    'DOW': ('Basic Materials', 'Chemicals'),
    'MU': ('Technology', 'Semiconductors'),
    'AMAT': ('Technology', 'Semiconductors'),
    'LRCX': ('Technology', 'Semiconductors'),
    'KLAC': ('Technology', 'Semiconductors'),
    'ADI': ('Technology', 'Semiconductors'),
    'MRVL': ('Technology', 'Semiconductors'),
    'SNPS': ('Technology', 'Software'),
    'CDNS': ('Technology', 'Software'),
    'PANW': ('Technology', 'Cybersecurity'),
    'CRWD': ('Technology', 'Cybersecurity'),
    'ZS': ('Technology', 'Cybersecurity'),
    'FTNT': ('Technology', 'Cybersecurity'),
    'PLTR': ('Technology', 'Software'),
    'SNOW': ('Technology', 'Software'),
    'DDOG': ('Technology', 'Software'),
    'NET': ('Technology', 'Software'),
    'ZM': ('Technology', 'Software'),
    'TEAM': ('Technology', 'Software'),
    'WDAY': ('Technology', 'Software'),
    'OKTA': ('Technology', 'Cybersecurity'),
    'DOCU': ('Technology', 'Software'),
    'COIN': ('Financial', 'Crypto'),
    'MARA': ('Financial', 'Crypto'),
    'RIOT': ('Financial', 'Crypto'),
    'SU': ('Energy', 'Oil & Gas'),
    'CNQ': ('Energy', 'Oil & Gas'),
    'ENB': ('Energy', 'Pipelines'),
    'TRP': ('Energy', 'Pipelines'),
    'WMB': ('Energy', 'Pipelines'),
    'KMI': ('Energy', 'Pipelines'),
    'OKE': ('Energy', 'Pipelines'),
    'LMT': ('Industrials', 'Defense'),
    'NOC': ('Industrials', 'Defense'),
    'GD': ('Industrials', 'Defense'),
    'LHX': ('Industrials', 'Defense'),
    'FDX': ('Industrials', 'Logistics'),
    'UPS': ('Industrials', 'Logistics'),
    'CSX': ('Industrials', 'Railroads'),
    'NSC': ('Industrials', 'Railroads'),
    'DAL': ('Industrials', 'Airlines'),
    'UAL': ('Industrials', 'Airlines'),
    'AAL': ('Industrials', 'Airlines'),
    'LUV': ('Industrials', 'Airlines'),
    'WM': ('Industrials', 'Waste Management'),
    'RSG': ('Industrials', 'Waste Management'),
    'EMR': ('Industrials', 'Electrical Equipment'),
    'ETN': ('Industrials', 'Electrical Equipment'),
    'ROK': ('Industrials', 'Automation'),
    'CMI': ('Industrials', 'Engines'),
    'ITW': ('Industrials', 'Machinery'),
    'PH': ('Industrials', 'Machinery'),
    'CARR': ('Industrials', 'HVAC'),
    'OTIS': ('Industrials', 'Elevators'),
    'A': ('Healthcare', 'Diagnostics'),
    'DXCM': ('Healthcare', 'Medical Devices'),
    'IQV': ('Healthcare', 'CRO'),
    'ZTS': ('Healthcare', 'Animal Health'),
    'VRTX': ('Healthcare', 'Biotechnology'),
    'REGN': ('Healthcare', 'Biotechnology'),
    'BIIB': ('Healthcare', 'Biotechnology'),
    'MRNA': ('Healthcare', 'Biotechnology'),
    'ILMN': ('Healthcare', 'Diagnostics'),
}

SECTOR_COLORS = {
    'Technology': '#00D4FF',
    'Financial': '#00FF7F',
    'Healthcare': '#FF4757',
    'Consumer Cyclical': '#FFD700',
    'Consumer Defensive': '#FF8C00',
    'Industrials': '#00FFFF',
    'Energy': '#9D4EDD',
    'Communication Services': '#FF00FF',
    'Basic Materials': '#CD853F',
    'Utilities': '#87CEEB',
    'Real Estate': '#FF1493',
    'Unknown': '#C0C0C0',
}


def get_sector_info(symbol: str) -> Tuple[str, str]:
    """Get sector and industry for a stock symbol."""
    return SP500_SECTORS.get(symbol.upper(), ('Unknown', 'Unknown'))


def performance_to_color(value: float) -> str:
    """Convert performance percentage to standard stock heatmap colors (bright red/green only)."""
    if value > 0:
        return '#00FF00'  # Bright green for gains
    elif value < 0:
        return '#FF0000'  # Bright red for losses
    else:
        return '#808080'  # Gray for unchanged


def calculate_daily_performance(df: pd.DataFrame, symbol: str) -> Dict:
    """
    Calculate daily performance metrics for a stock.
    Returns dict with symbol, performance %, latest price, etc.
    """
    try:
        if df is None or df.empty:
            return None
        
        df = df.sort_values('date' if 'date' in df.columns else 'Date')
        
        close_col = 'close' if 'close' in df.columns else 'Close'
        
        if len(df) < 2:
            return None
        
        latest_close = df[close_col].iloc[-1]
        prev_close = df[close_col].iloc[-2]
        
        if prev_close == 0 or pd.isna(prev_close) or pd.isna(latest_close):
            return None
        
        pct_change = ((latest_close - prev_close) / prev_close) * 100
        
        sector, industry = get_sector_info(symbol)
        
        volume_col = 'volume' if 'volume' in df.columns else 'Volume'
        volume = df[volume_col].iloc[-1] if volume_col in df.columns else 0
        
        market_cap = latest_close * volume if volume > 0 else latest_close * 1000000
        
        return {
            'symbol': symbol.upper(),
            'price': latest_close,
            'change_pct': round(pct_change, 2),
            'sector': sector,
            'industry': industry,
            'volume': volume,
            'market_cap': market_cap,
            'color': performance_to_color(pct_change)
        }
    except Exception as e:
        logger.warning(f"Error calculating performance for {symbol}: {e}")
        return None


def generate_demo_heatmap_data() -> pd.DataFrame:
    """Generate demo heatmap data when Kaggle is unavailable."""
    demo_stocks = [
        ('AAPL', 185.50, 1.25, 'Technology', 'Consumer Electronics', 2850000000000),
        ('MSFT', 378.90, 0.85, 'Technology', 'Software', 2810000000000),
        ('GOOGL', 141.20, -0.42, 'Technology', 'Internet', 1770000000000),
        ('AMZN', 178.30, 2.15, 'Consumer Cyclical', 'E-Commerce', 1850000000000),
        ('NVDA', 495.80, 3.45, 'Technology', 'Semiconductors', 1220000000000),
        ('META', 505.60, 1.78, 'Technology', 'Social Media', 1290000000000),
        ('TSLA', 248.50, -1.85, 'Consumer Cyclical', 'Auto Manufacturers', 790000000000),
        ('BRK.B', 362.40, 0.32, 'Financial', 'Insurance', 785000000000),
        ('JPM', 168.20, 0.95, 'Financial', 'Banks', 485000000000),
        ('V', 262.80, 0.55, 'Financial', 'Credit Services', 520000000000),
        ('UNH', 528.90, -0.75, 'Healthcare', 'Health Plans', 487000000000),
        ('JNJ', 156.40, 0.28, 'Healthcare', 'Pharmaceuticals', 376000000000),
        ('XOM', 104.20, 1.45, 'Energy', 'Oil & Gas', 415000000000),
        ('PG', 158.60, 0.18, 'Consumer Defensive', 'Household Products', 372000000000),
        ('HD', 342.70, -0.65, 'Consumer Cyclical', 'Home Improvement', 345000000000),
        ('MA', 428.50, 0.72, 'Financial', 'Credit Services', 398000000000),
        ('CVX', 148.90, 1.12, 'Energy', 'Oil & Gas', 280000000000),
        ('LLY', 585.20, 2.35, 'Healthcare', 'Pharmaceuticals', 555000000000),
        ('ABBV', 162.40, 0.48, 'Healthcare', 'Pharmaceuticals', 287000000000),
        ('MRK', 105.80, -0.35, 'Healthcare', 'Pharmaceuticals', 267000000000),
        ('AVGO', 905.60, 1.95, 'Technology', 'Semiconductors', 375000000000),
        ('PEP', 168.30, -0.22, 'Consumer Defensive', 'Beverages', 232000000000),
        ('KO', 58.90, 0.15, 'Consumer Defensive', 'Beverages', 255000000000),
        ('COST', 585.40, 0.88, 'Consumer Defensive', 'Retail', 260000000000),
        ('WMT', 162.50, 0.42, 'Consumer Defensive', 'Retail', 438000000000),
        ('AMD', 138.20, 2.85, 'Technology', 'Semiconductors', 223000000000),
        ('NFLX', 485.70, 1.55, 'Technology', 'Entertainment', 213000000000),
        ('DIS', 92.40, -1.25, 'Communication Services', 'Entertainment', 169000000000),
        ('INTC', 44.80, -2.15, 'Technology', 'Semiconductors', 190000000000),
        ('CRM', 272.30, 1.28, 'Technology', 'Software', 264000000000),
        ('ORCL', 118.50, 0.65, 'Technology', 'Software', 328000000000),
        ('ACN', 338.40, 0.48, 'Technology', 'IT Services', 212000000000),
        ('ADBE', 578.90, -0.92, 'Technology', 'Software', 266000000000),
        ('TXN', 168.20, 0.38, 'Technology', 'Semiconductors', 153000000000),
        ('NKE', 106.80, -0.55, 'Consumer Cyclical', 'Apparel', 162000000000),
        ('NEE', 72.40, 0.22, 'Utilities', 'Electric Utilities', 149000000000),
        ('LIN', 428.60, 0.35, 'Basic Materials', 'Chemicals', 205000000000),
        ('BA', 215.40, -1.45, 'Industrials', 'Aerospace', 129000000000),
        ('CAT', 285.60, 0.75, 'Industrials', 'Machinery', 142000000000),
        ('GE', 125.80, 1.15, 'Industrials', 'Aerospace', 137000000000),
    ]
    
    data = []
    for symbol, price, change, sector, industry, mcap in demo_stocks:
        data.append({
            'symbol': symbol,
            'price': price,
            'change_pct': change,
            'sector': sector,
            'industry': industry,
            'volume': int(mcap / price / 100),
            'market_cap': mcap,
            'color': performance_to_color(change)
        })
    
    return pd.DataFrame(data)


@st.cache_data(ttl=1800, show_spinner=False)
def load_sp500_heatmap_data(use_demo_fallback: bool = True, use_optimized: bool = True) -> Optional[pd.DataFrame]:
    """
    Load S&P 500 data from Kaggle and calculate performance metrics.
    Cached for 30 minutes. Falls back to demo data if Kaggle unavailable.
    
    Args:
        use_demo_fallback: Return demo data if Kaggle unavailable
        use_optimized: Use DGX Spark optimized loader with parallel processing
    """
    try:
        from utils.kaggle_fetcher import get_kaggle_fetcher
        from pathlib import Path
        
        fetcher = get_kaggle_fetcher()
        
        if use_optimized:
            try:
                from utils.dgx_optimizer import get_heatmap_loader
                loader = get_heatmap_loader(use_gpu=True)
                sp500_path = fetcher.get_sp500_path()
                
                if sp500_path:
                    df = loader.load_dataset_parallel(Path(sp500_path), 'sp500', top_n=500)
                    if df is not None and not df.empty:
                        df = _add_sector_info(df)
                        logger.info(f"Loaded {len(df)} S&P 500 stocks via optimized loader")
                        return df
            except Exception as opt_error:
                logger.warning(f"Optimized loader failed, falling back to standard: {opt_error}")
        
        all_stocks = fetcher.load_sp500_stocks()
        
        if all_stocks is None or all_stocks.empty:
            logger.warning("No S&P 500 data available from Kaggle")
            if use_demo_fallback:
                logger.info("Using demo heatmap data")
                return generate_demo_heatmap_data()
            return None
        
        ticker_col = 'ticker' if 'ticker' in all_stocks.columns else 'Ticker'
        if ticker_col not in all_stocks.columns:
            for col in ['Symbol', 'symbol']:
                if col in all_stocks.columns:
                    ticker_col = col
                    break
        
        if ticker_col not in all_stocks.columns:
            logger.error(f"No ticker column found. Columns: {all_stocks.columns.tolist()}")
            return None
        
        symbols = all_stocks[ticker_col].unique()
        
        heatmap_data = []
        for symbol in symbols:
            symbol_data = all_stocks[all_stocks[ticker_col] == symbol].copy()
            metrics = calculate_daily_performance(symbol_data, symbol)
            if metrics:
                heatmap_data.append(metrics)
        
        if not heatmap_data:
            return None
        
        df = pd.DataFrame(heatmap_data)
        df = df.sort_values('market_cap', ascending=False)
        
        return df
        
    except Exception as e:
        logger.error(f"Error loading S&P 500 heatmap data: {e}")
        if use_demo_fallback:
            logger.info("Using demo heatmap data after error")
            return generate_demo_heatmap_data()
        return None


def _add_sector_info(df: pd.DataFrame) -> pd.DataFrame:
    """Add sector and industry information to a dataframe with symbols"""
    if 'sector' not in df.columns:
        df['sector'] = df['symbol'].apply(lambda x: get_sector_info(x)[0])
    if 'industry' not in df.columns:
        df['industry'] = df['symbol'].apply(lambda x: get_sector_info(x)[1])
    if 'color' not in df.columns:
        df['color'] = df['change_pct'].apply(performance_to_color)
    return df


@st.cache_data(ttl=1800, show_spinner=False)
def load_nasdaq_heatmap_data(top_n: int = 100, use_demo_fallback: bool = True, use_optimized: bool = True) -> Optional[pd.DataFrame]:
    """
    Load NASDAQ data from Kaggle and calculate performance metrics.
    Cached for 30 minutes. Falls back to demo data if Kaggle unavailable.
    
    Args:
        top_n: Number of top stocks by market cap to return
        use_demo_fallback: Return demo data if Kaggle unavailable
        use_optimized: Use DGX Spark optimized parallel loader
    """
    try:
        from utils.kaggle_fetcher import get_kaggle_fetcher
        from pathlib import Path
        
        fetcher = get_kaggle_fetcher()
        nasdaq_path = fetcher.get_nasdaq_path()
        
        if not nasdaq_path:
            logger.warning("No NASDAQ data path available")
            if use_demo_fallback:
                return generate_demo_heatmap_data()
            return None
        
        if use_optimized:
            from utils.dgx_optimizer import get_heatmap_loader
            loader = get_heatmap_loader(use_gpu=True)
            df = loader.load_dataset_parallel(Path(nasdaq_path), 'nasdaq', top_n=top_n)
            if df is not None and not df.empty:
                df = _add_sector_info(df)
                return df
        
        csv_files = list(Path(nasdaq_path).glob("*.csv"))
        
        if not csv_files:
            logger.warning("No NASDAQ CSV files found")
            if use_demo_fallback:
                return generate_demo_heatmap_data()
            return None
        
        heatmap_data = []
        processed = 0
        
        for csv_file in csv_files:
            if processed >= top_n * 2:
                break
                
            symbol = csv_file.stem.upper()
            
            if symbol in ['INDEX', 'README', 'METADATA']:
                continue
            
            try:
                df = pd.read_csv(csv_file)
                
                if 'Date' in df.columns:
                    df['date'] = pd.to_datetime(df['Date'])
                elif 'date' in df.columns:
                    df['date'] = pd.to_datetime(df['date'])
                else:
                    continue
                
                metrics = calculate_daily_performance(df, symbol)
                if metrics:
                    heatmap_data.append(metrics)
                    processed += 1
                    
            except Exception as e:
                continue
        
        if not heatmap_data:
            if use_demo_fallback:
                return generate_demo_heatmap_data()
            return None
        
        df = pd.DataFrame(heatmap_data)
        df = df.sort_values('market_cap', ascending=False).head(top_n)
        
        return df
        
    except Exception as e:
        logger.error(f"Error loading NASDAQ heatmap data: {e}")
        if use_demo_fallback:
            return generate_demo_heatmap_data()
        return None


def create_stock_heatmap(
    data: pd.DataFrame,
    title: str = "Stock Market Heatmap",
    color_by: str = "performance",
    size_by: str = "market_cap"
) -> go.Figure:
    """
    Create an interactive treemap heatmap visualization.
    
    Args:
        data: DataFrame with columns: symbol, price, change_pct, sector, industry, market_cap
        title: Chart title
        color_by: 'performance' for red/green based on change, 'sector' for sector colors
        size_by: Column to use for tile sizes ('market_cap' or 'volume')
    
    Returns:
        Plotly Figure object
    """
    if data is None or data.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20, color="#888")
        )
        fig.update_layout(
            title=title,
            height=600,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        return fig
    
    df = data.copy()
    
    size_col = size_by if size_by in df.columns else 'market_cap'
    df['size_value'] = df[size_col].fillna(1).clip(lower=1)
    
    df['display_text'] = df.apply(
        lambda row: f"{row['symbol']}<br>{row['change_pct']:+.2f}%",
        axis=1
    )
    
    df['hover_text'] = df.apply(
        lambda row: (
            f"<b>{row['symbol']}</b><br>"
            f"Price: ${row['price']:.2f}<br>"
            f"Change: {row['change_pct']:+.2f}%<br>"
            f"Sector: {row['sector']}<br>"
            f"Industry: {row['industry']}"
        ),
        axis=1
    )
    
    if color_by == "performance":
        df['color_category'] = df['change_pct'].apply(
            lambda x: 'positive' if x > 0 else ('negative' if x < 0 else 'neutral')
        )
        
        color_map = {
            'positive': '#00FF00',
            'negative': '#FF0000', 
            'neutral': '#808080'
        }
        
        fig = px.treemap(
            df,
            path=[px.Constant("Market"), 'sector', 'industry', 'symbol'],
            values='size_value',
            color='color_category',
            hover_data=['price', 'change_pct', 'sector', 'industry'],
            color_discrete_map=color_map,
            title=title
        )
    else:
        df['sector_color'] = df['sector'].map(SECTOR_COLORS).fillna('#9E9E9E')
        
        fig = px.treemap(
            df,
            path=[px.Constant("Market"), 'sector', 'industry', 'symbol'],
            values='size_value',
            color='sector',
            hover_data=['price', 'change_pct', 'sector', 'industry'],
            color_discrete_map=SECTOR_COLORS,
            title=title
        )
    
    fig.update_traces(
        textinfo="label+text",
        texttemplate="%{label}<br>%{customdata[1]:+.2f}%",
        hovertemplate="%{customdata[0]}<br>Change: %{customdata[1]:+.2f}%<br>Sector: %{customdata[2]}<extra></extra>",
        textposition="middle center",
        textfont=dict(size=12)
    )
    
    fig.update_layout(
        height=800,
        margin=dict(t=50, l=10, r=10, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Arial, sans-serif")
    )
    
    return fig


def create_sector_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Create a summary of sector performance."""
    if data is None or data.empty:
        return pd.DataFrame()
    
    summary = data.groupby('sector').agg({
        'symbol': 'count',
        'change_pct': 'mean',
        'market_cap': 'sum'
    }).reset_index()
    
    summary.columns = ['Sector', 'Stock Count', 'Avg Change %', 'Total Market Cap']
    summary = summary.sort_values('Avg Change %', ascending=False)
    summary['Avg Change %'] = summary['Avg Change %'].round(2)
    
    return summary


def get_top_movers(data: pd.DataFrame, n: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Get top gainers and losers from the data."""
    if data is None or data.empty:
        return pd.DataFrame(), pd.DataFrame()
    
    sorted_data = data.sort_values('change_pct', ascending=False)
    
    gainers = sorted_data.head(n)[['symbol', 'price', 'change_pct', 'sector']].copy()
    losers = sorted_data.tail(n)[['symbol', 'price', 'change_pct', 'sector']].copy()
    losers = losers.sort_values('change_pct', ascending=True)
    
    return gainers, losers


MAANNG_STOCKS = {
    'META': {'name': 'Meta Platforms', 'sector': 'Technology', 'industry': 'Social Media', 'market_cap': 1290000000000},
    'AAPL': {'name': 'Apple Inc', 'sector': 'Technology', 'industry': 'Consumer Electronics', 'market_cap': 2850000000000},
    'AMZN': {'name': 'Amazon', 'sector': 'Consumer Cyclical', 'industry': 'E-Commerce', 'market_cap': 1850000000000},
    'NFLX': {'name': 'Netflix', 'sector': 'Technology', 'industry': 'Entertainment', 'market_cap': 213000000000},
    'NVDA': {'name': 'NVIDIA', 'sector': 'Technology', 'industry': 'Semiconductors', 'market_cap': 1220000000000},
    'GOOGL': {'name': 'Alphabet', 'sector': 'Technology', 'industry': 'Internet', 'market_cap': 1770000000000},
    'GOOG': {'name': 'Alphabet C', 'sector': 'Technology', 'industry': 'Internet', 'market_cap': 1770000000000},
}

@st.cache_data(ttl=1800, show_spinner=False)
def load_maanng_heatmap_data(use_demo_fallback: bool = True, use_optimized: bool = True) -> Optional[pd.DataFrame]:
    """
    Load MAANNG (Meta, Apple, Amazon, Netflix, NVIDIA, Google) data from Kaggle.
    Cached for 30 minutes. Falls back to demo data if Kaggle unavailable.
    
    Uses DGX Spark optimized parallel loader when available.
    """
    try:
        from utils.kaggle_fetcher import get_kaggle_fetcher
        from pathlib import Path
        
        fetcher = get_kaggle_fetcher()
        maanng_path = fetcher.get_maanng_path()
        
        if not maanng_path:
            logger.warning("No MAANNG data path available")
            if use_demo_fallback:
                return _generate_maanng_demo_data()
            return None
        
        if use_optimized:
            from utils.dgx_optimizer import get_heatmap_loader
            loader = get_heatmap_loader(use_gpu=True)
            df = loader.load_dataset_parallel(Path(maanng_path), 'maanng', top_n=20)
            if df is not None and not df.empty:
                df = _add_maanng_info(df)
                return df
        
        csv_files = list(Path(maanng_path).glob("*.csv"))
        
        if not csv_files:
            logger.warning("No MAANNG CSV files found")
            if use_demo_fallback:
                return _generate_maanng_demo_data()
            return None
        
        heatmap_data = []
        
        for csv_file in csv_files:
            symbol = csv_file.stem.upper()
            
            if symbol in ['INDEX', 'README', 'METADATA', 'MAANG', 'SUMMARY']:
                continue
            
            try:
                df = pd.read_csv(csv_file)
                
                df.columns = [c.lower() for c in df.columns]
                
                if 'date' in df.columns:
                    df = df.sort_values('date', ascending=False)
                
                close_col = None
                for col in ['close', 'adj close', 'adj_close', 'price']:
                    if col in df.columns:
                        close_col = col
                        break
                
                if not close_col or len(df) < 2:
                    continue
                
                latest_close = float(df[close_col].iloc[0])
                prev_close = float(df[close_col].iloc[1])
                
                if prev_close <= 0 or latest_close <= 0:
                    continue
                
                change_pct = ((latest_close - prev_close) / prev_close) * 100
                
                stock_info = MAANNG_STOCKS.get(symbol, {
                    'name': symbol,
                    'sector': 'Technology',
                    'industry': 'Technology',
                    'market_cap': latest_close * 1000000
                })
                
                volume = int(df['volume'].iloc[0]) if 'volume' in df.columns else 10000000
                
                heatmap_data.append({
                    'symbol': symbol,
                    'price': latest_close,
                    'change_pct': round(change_pct, 2),
                    'sector': stock_info['sector'],
                    'industry': stock_info['industry'],
                    'volume': volume,
                    'market_cap': stock_info['market_cap'],
                    'color': performance_to_color(change_pct)
                })
                    
            except Exception as e:
                logger.debug(f"Error processing MAANNG file {csv_file}: {e}")
                continue
        
        if not heatmap_data:
            if use_demo_fallback:
                return _generate_maanng_demo_data()
            return None
        
        df = pd.DataFrame(heatmap_data)
        df = df.sort_values('market_cap', ascending=False)
        
        return df
        
    except Exception as e:
        logger.error(f"Error loading MAANNG heatmap data: {e}")
        if use_demo_fallback:
            return _generate_maanng_demo_data()
        return None


def _generate_maanng_demo_data() -> pd.DataFrame:
    """Generate demo data specifically for MAANNG stocks"""
    demo_stocks = [
        ('META', 505.60, 1.78, 'Technology', 'Social Media', 1290000000000),
        ('AAPL', 185.50, 1.25, 'Technology', 'Consumer Electronics', 2850000000000),
        ('AMZN', 178.30, 2.15, 'Consumer Cyclical', 'E-Commerce', 1850000000000),
        ('NFLX', 485.70, 1.55, 'Technology', 'Entertainment', 213000000000),
        ('NVDA', 495.80, 3.45, 'Technology', 'Semiconductors', 1220000000000),
        ('GOOGL', 141.20, -0.42, 'Technology', 'Internet', 1770000000000),
    ]
    
    data = []
    for symbol, price, change, sector, industry, mcap in demo_stocks:
        data.append({
            'symbol': symbol,
            'price': price,
            'change_pct': change,
            'sector': sector,
            'industry': industry,
            'volume': int(mcap / price / 100),
            'market_cap': mcap,
            'color': performance_to_color(change)
        })
    
    return pd.DataFrame(data)


def _add_maanng_info(df: pd.DataFrame) -> pd.DataFrame:
    """Add MAANNG-specific sector and industry information"""
    if 'sector' not in df.columns:
        df['sector'] = df['symbol'].apply(lambda x: MAANNG_STOCKS.get(x, {}).get('sector', 'Technology'))
    if 'industry' not in df.columns:
        df['industry'] = df['symbol'].apply(lambda x: MAANNG_STOCKS.get(x, {}).get('industry', 'Technology'))
    if 'color' not in df.columns:
        df['color'] = df['change_pct'].apply(performance_to_color)
    for symbol, info in MAANNG_STOCKS.items():
        mask = df['symbol'] == symbol
        if mask.any():
            df.loc[mask, 'market_cap'] = info['market_cap']
    return df
