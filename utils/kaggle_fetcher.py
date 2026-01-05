"""
Kaggle Data Fetcher with Auto-Refresh
Fetches daily-updated S&P 500, MAANNG, and NASDAQ datasets from Kaggle
with smart caching and automatic freshness checking.

MAANNG = Meta, Amazon, Apple, NVIDIA, Netflix, Google
"""

import os
import json
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import streamlit as st


class KaggleDataError(Exception):
    """Custom exception for Kaggle data errors"""
    pass


import re

def normalize_ticker(symbol: str) -> str:
    """
    Normalize a ticker symbol by stripping exchange prefixes/suffixes.
    
    Handles formats like:
    - NYSE:IBM, NASDAQ:ORCL, AMEX:SPY -> IBM, ORCL, SPY
    - ORCL.US, IBM.N, NOW.O -> ORCL, IBM, NOW
    - Regular symbols like AAPL -> AAPL
    
    Args:
        symbol: Raw ticker symbol
        
    Returns:
        Normalized uppercase ticker
    """
    s = symbol.upper().strip()
    s = re.sub(r"^(NASDAQ:|NYSE:|AMEX:|BATS:|ARCA:)", "", s)
    s = re.sub(r"(\.US|\.O|\.N|\.K|\.A|\.B)$", "", s)
    return s


def ticker_matches(symbol_in_data: str, target_ticker: str) -> bool:
    """
    Check if a symbol in the data matches the target ticker.
    
    Uses normalization to handle exchange prefixes/suffixes.
    
    Args:
        symbol_in_data: Symbol found in data (e.g., 'NYSE:IBM')
        target_ticker: Ticker we're looking for (e.g., 'IBM')
        
    Returns:
        True if normalized symbols match
    """
    return normalize_ticker(symbol_in_data) == normalize_ticker(target_ticker)


def ensure_kaggle_credentials():
    """
    Ensure Kaggle credentials are available.
    Sets environment variables from Replit secrets if available.
    """
    username = os.getenv('KAGGLE_USERNAME')
    key = os.getenv('KAGGLE_KEY')
    
    if not username or not key:
        return False
    
    os.environ['KAGGLE_USERNAME'] = username
    os.environ['KAGGLE_KEY'] = key
    return True


class KaggleFetcher:
    """
    Fetches and caches stock data from Kaggle datasets.
    
    Datasets:
    - joebeachcapital/s-and-p500-index-stocks-daily-updated: S&P 500 stocks (daily updated)
    - nikhil1e9/netflix-stock-price: MAANNG stocks - Meta, Amazon, Apple, Netflix, Google (daily updated)
    - isaaclopgu/nvidia-stock-data-daily-updated: NVIDIA stock data (daily updated)
    - svaningelgem/nasdaq-daily-stock-prices: NASDAQ stocks (daily updated)
    """
    
    SP500_DATASET = "joebeachcapital/s-and-p500-index-stocks-daily-updated"
    MAANNG_DATASET = "nikhil1e9/netflix-stock-price"
    NVIDIA_DATASET = "isaaclopgu/nvidia-stock-data-daily-updated"
    NASDAQ_DATASET = "svaningelgem/nasdaq-daily-stock-prices"
    
    MAANNG_COMPANIES = {
        'META': 'Meta Platforms',
        'AMZN': 'Amazon',
        'AAPL': 'Apple',
        'NVDA': 'NVIDIA Corporation',
        'NFLX': 'Netflix',
        'GOOGL': 'Google (Alphabet)'
    }
    
    CACHE_DIR = Path.home() / ".cache" / "stock_predictor_kaggle"
    METADATA_FILE = "kaggle_metadata.json"
    
    REFRESH_INTERVAL_HOURS = 6
    
    def __init__(self):
        """Initialize Kaggle fetcher"""
        self.credentials_valid = ensure_kaggle_credentials()
        self.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._metadata = self._load_metadata()
    
    def _load_metadata(self) -> dict:
        """Load cached metadata"""
        meta_path = self.CACHE_DIR / self.METADATA_FILE
        if meta_path.exists():
            try:
                with open(meta_path, 'r') as f:
                    data = json.load(f)
                    if 'sp500' not in data:
                        data['sp500'] = data.pop('sp100', {'last_download': None, 'last_check': None, 'version': None})
                    if 'maanng' not in data:
                        data['maanng'] = data.pop('maang', {'last_download': None, 'last_check': None, 'version': None})
                    if 'nvidia' not in data:
                        data['nvidia'] = {'last_download': None, 'last_check': None, 'version': None}
                    return data
            except:
                pass
        return {
            'sp500': {'last_download': None, 'last_check': None, 'version': None},
            'maanng': {'last_download': None, 'last_check': None, 'version': None},
            'nvidia': {'last_download': None, 'last_check': None, 'version': None},
            'nasdaq': {'last_download': None, 'last_check': None, 'version': None}
        }
    
    def _save_metadata(self):
        """Save metadata to cache"""
        meta_path = self.CACHE_DIR / self.METADATA_FILE
        with open(meta_path, 'w') as f:
            json.dump(self._metadata, f, indent=2, default=str)
    
    def _needs_refresh(self, dataset_key: str) -> bool:
        """Check if dataset needs refresh based on time interval"""
        last_check = self._metadata.get(dataset_key, {}).get('last_check')
        if not last_check:
            return True
        
        try:
            last_check_time = datetime.fromisoformat(last_check)
            hours_since = (datetime.now() - last_check_time).total_seconds() / 3600
            return hours_since >= self.REFRESH_INTERVAL_HOURS
        except:
            return True
    
    def _download_dataset(self, dataset_slug: str, dataset_key: str, force_download: bool = False) -> Optional[str]:
        """
        Download dataset using kagglehub.
        Returns path to downloaded files.
        
        Args:
            dataset_slug: Kaggle dataset identifier (e.g., 'username/dataset-name')
            dataset_key: Internal key for metadata tracking ('sp500' or 'nasdaq')
            force_download: If True, forces re-download even if cached locally
        """
        if not self.credentials_valid:
            raise KaggleDataError("Kaggle credentials not configured. Add KAGGLE_USERNAME and KAGGLE_KEY secrets.")
        
        try:
            import kagglehub
            
            path = kagglehub.dataset_download(dataset_slug, force_download=force_download)
            
            self._metadata[dataset_key]['last_download'] = datetime.now().isoformat()
            self._metadata[dataset_key]['last_check'] = datetime.now().isoformat()
            self._metadata[dataset_key]['path'] = str(path)
            self._save_metadata()
            
            return path
        except Exception as e:
            raise KaggleDataError(f"Failed to download {dataset_slug}: {str(e)}")
    
    def get_sp500_path(self, force_refresh: bool = False) -> Optional[str]:
        """
        Get path to S&P 500 dataset, downloading if needed.
        
        Args:
            force_refresh: Force re-download even if cached (bypasses kagglehub cache too)
            
        Returns:
            Path to dataset directory
        """
        if force_refresh:
            return self._download_dataset(self.SP500_DATASET, 'sp500', force_download=True)
        
        if self._needs_refresh('sp500'):
            return self._download_dataset(self.SP500_DATASET, 'sp500', force_download=False)
        
        try:
            import kagglehub
            path = kagglehub.dataset_download(self.SP500_DATASET)
            self._metadata['sp500']['last_check'] = datetime.now().isoformat()
            self._metadata['sp500']['path'] = str(path)
            self._save_metadata()
            return path
        except Exception as e:
            raise KaggleDataError(f"Failed to access S&P 500 dataset: {str(e)}")
    
    def get_sp100_path(self, force_refresh: bool = False) -> Optional[str]:
        """Deprecated: Use get_sp500_path instead. Kept for backward compatibility."""
        return self.get_sp500_path(force_refresh)
    
    def get_maanng_path(self, force_refresh: bool = False) -> Optional[str]:
        """
        Get path to MAANNG dataset (Meta, Amazon, Apple, Netflix, Google - excludes NVIDIA which has separate dataset).
        
        Args:
            force_refresh: Force re-download even if cached (bypasses kagglehub cache too)
            
        Returns:
            Path to dataset directory
        """
        if force_refresh:
            return self._download_dataset(self.MAANNG_DATASET, 'maanng', force_download=True)
        
        if self._needs_refresh('maanng'):
            return self._download_dataset(self.MAANNG_DATASET, 'maanng', force_download=False)
        
        try:
            import kagglehub
            path = kagglehub.dataset_download(self.MAANNG_DATASET)
            self._metadata['maanng']['last_check'] = datetime.now().isoformat()
            self._metadata['maanng']['path'] = str(path)
            self._save_metadata()
            return path
        except Exception as e:
            raise KaggleDataError(f"Failed to access MAANNG dataset: {str(e)}")
    
    def get_maang_path(self, force_refresh: bool = False) -> Optional[str]:
        """Deprecated: Use get_maanng_path instead. Kept for backward compatibility."""
        return self.get_maanng_path(force_refresh)
    
    def get_nvidia_path(self, force_refresh: bool = False) -> Optional[str]:
        """
        Get path to NVIDIA dataset (separate daily-updated dataset).
        
        Args:
            force_refresh: Force re-download even if cached (bypasses kagglehub cache too)
            
        Returns:
            Path to dataset directory
        """
        if force_refresh:
            return self._download_dataset(self.NVIDIA_DATASET, 'nvidia', force_download=True)
        
        if self._needs_refresh('nvidia'):
            return self._download_dataset(self.NVIDIA_DATASET, 'nvidia', force_download=False)
        
        try:
            import kagglehub
            path = kagglehub.dataset_download(self.NVIDIA_DATASET)
            self._metadata['nvidia']['last_check'] = datetime.now().isoformat()
            self._metadata['nvidia']['path'] = str(path)
            self._save_metadata()
            return path
        except Exception as e:
            raise KaggleDataError(f"Failed to access NVIDIA dataset: {str(e)}")
    
    def get_nasdaq_path(self, force_refresh: bool = False) -> Optional[str]:
        """
        Get path to NASDAQ dataset, downloading if needed.
        
        Args:
            force_refresh: Force re-download even if cached (bypasses kagglehub cache too)
            
        Returns:
            Path to dataset directory
        """
        if force_refresh:
            return self._download_dataset(self.NASDAQ_DATASET, 'nasdaq', force_download=True)
        
        if self._needs_refresh('nasdaq'):
            return self._download_dataset(self.NASDAQ_DATASET, 'nasdaq', force_download=False)
        
        try:
            import kagglehub
            path = kagglehub.dataset_download(self.NASDAQ_DATASET)
            self._metadata['nasdaq']['last_check'] = datetime.now().isoformat()
            self._metadata['nasdaq']['path'] = str(path)
            self._save_metadata()
            return path
        except Exception as e:
            raise KaggleDataError(f"Failed to access NASDAQ dataset: {str(e)}")
    
    @st.cache_data(ttl=3600, show_spinner=False)
    def load_sp500_stocks(_self) -> Optional[pd.DataFrame]:
        """
        Load all S&P 500 stock prices.
        The S&P 500 dataset has a single consolidated CSV file.
        Cached for 1 hour.
        """
        try:
            path = _self.get_sp500_path()
            possible_files = [
                "sp500_historical_data.csv",
                "sp500_stocks.csv",
                "all_stocks.csv",
                "data.csv"
            ]
            
            def normalize_columns(df):
                """Normalize column names for ticker/symbol variations."""
                if 'ticker' not in df.columns:
                    if 'Ticker' in df.columns:
                        df = df.rename(columns={'Ticker': 'ticker'})
                    elif 'Symbol' in df.columns:
                        df = df.rename(columns={'Symbol': 'ticker'})
                    elif 'symbol' in df.columns:
                        df = df.rename(columns={'symbol': 'ticker'})
                return df
            
            for filename in possible_files:
                stocks_file = Path(path) / filename
                if stocks_file.exists():
                    df = pd.read_csv(stocks_file, parse_dates=['Date'])
                    df = normalize_columns(df)
                    return df
            
            csv_files = list(Path(path).glob("*.csv"))
            if csv_files:
                df = pd.read_csv(csv_files[0], parse_dates=['Date'])
                df = normalize_columns(df)
                return df
            return None
        except Exception as e:
            st.warning(f"Could not load S&P 500 stocks: {e}")
            return None
    
    def load_sp100_stocks(self) -> Optional[pd.DataFrame]:
        """Deprecated: Use load_sp500_stocks instead. Kept for backward compatibility."""
        return self.load_sp500_stocks()
    
    @st.cache_data(ttl=3600, show_spinner=False)
    def load_sp500_companies(_self) -> Optional[pd.DataFrame]:
        """
        Load S&P 500 companies list (extracted from stock data).
        Cached for 1 hour.
        """
        try:
            stocks_df = _self.load_sp500_stocks()
            if stocks_df is not None and 'ticker' in stocks_df.columns:
                companies = stocks_df[['ticker', 'name']].drop_duplicates()
                companies = companies.rename(columns={'ticker': 'Symbol', 'name': 'Shortname'})
                return companies
            return None
        except Exception as e:
            st.warning(f"Could not load S&P 500 companies: {e}")
            return None
    
    def load_sp100_companies(self) -> Optional[pd.DataFrame]:
        """Deprecated: Use load_sp500_companies instead. Kept for backward compatibility."""
        return self.load_sp500_companies()
    
    def get_sp500_stock(self, symbol: str) -> Optional[pd.DataFrame]:
        """
        Get historical data for a specific S&P 500 stock.
        
        Args:
            symbol: Stock ticker symbol (e.g., 'AAPL')
            
        Returns:
            DataFrame with lowercase OHLCV columns: date, open, high, low, close, volume
            Returns None if data is empty or invalid
        """
        stocks_df = self.load_sp500_stocks()
        if stocks_df is None:
            return None
        
        normalized_target = normalize_ticker(symbol)
        stock_data = stocks_df[stocks_df['ticker'].apply(lambda x: normalize_ticker(str(x)) == normalized_target)].copy()
        
        if stock_data.empty:
            stock_data = stocks_df[stocks_df['ticker'] == symbol.upper()].copy()
        
        if stock_data.empty:
            return None
        
        stock_data = stock_data.sort_values('Date').reset_index(drop=True)
        
        column_mapping = {
            'Date': 'date',
            'Open': 'open',
            'High': 'high',
            'Low': 'low',
            'Close': 'close',
            'Volume': 'volume',
            'ticker': 'symbol',
            'name': 'company_name'
        }
        
        stock_data = stock_data.rename(columns=column_mapping)
        
        numeric_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in numeric_cols:
            if col in stock_data.columns:
                stock_data[col] = pd.to_numeric(stock_data[col], errors='coerce')
        
        stock_data = stock_data.dropna(subset=['close'])
        
        if stock_data.empty:
            return None
        
        return stock_data
    
    def get_sp100_stock(self, symbol: str) -> Optional[pd.DataFrame]:
        """Deprecated: Use get_sp500_stock instead. Kept for backward compatibility."""
        return self.get_sp500_stock(symbol)
    
    def get_maanng_stock(self, symbol: str) -> Optional[pd.DataFrame]:
        """
        Get historical data for a specific MAANNG stock.
        MAANNG: Meta, Amazon, Apple, NVIDIA, Netflix, Google
        
        Args:
            symbol: Stock ticker symbol (e.g., 'AAPL', 'META', 'AMZN', 'NVDA', 'NFLX', 'GOOGL')
            
        Returns:
            DataFrame with lowercase OHLCV columns: date, open, high, low, close, volume
        """
        symbol = symbol.upper()
        
        if symbol == 'NVDA':
            return self.get_nvidia_stock()
        
        try:
            path = self.get_maanng_path()
            
            symbol_file_map = {
                'META': 'META_daily.csv',
                'AMZN': 'AMAZON_daily.csv',
                'AAPL': 'APPLE_daily.csv',
                'NFLX': 'NETFLIX_daily.csv',
                'GOOGL': 'GOOGLE_daily.csv',
                'GOOG': 'GOOGLE_daily.csv'
            }
            
            filename = symbol_file_map.get(symbol)
            if not filename:
                return None
            
            stock_file = Path(path) / filename
            
            if stock_file.exists():
                df = pd.read_csv(stock_file)
                
                column_mapping = {
                    'Date': 'date',
                    'Open': 'open',
                    'High': 'high',
                    'Low': 'low',
                    'Close': 'close',
                    'Adj Close': 'adjusted_close',
                    'Volume': 'volume'
                }
                df = df.rename(columns=column_mapping)
                
                if 'date' in df.columns:
                    df['date'] = pd.to_datetime(df['date'])
                    df = df.sort_values('date').reset_index(drop=True)
                
                df['symbol'] = symbol
                df['company_name'] = self.MAANNG_COMPANIES.get(symbol, symbol)
                
                numeric_cols = ['open', 'high', 'low', 'close', 'adjusted_close', 'volume']
                for col in numeric_cols:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                
                df = df.dropna(subset=['close'])
                
                if df.empty:
                    return None
                
                return df
            return None
        except Exception:
            return None
    
    def get_maang_stock(self, symbol: str) -> Optional[pd.DataFrame]:
        """Deprecated: Use get_maanng_stock instead. Kept for backward compatibility."""
        return self.get_maanng_stock(symbol)
    
    def get_nvidia_stock(self) -> Optional[pd.DataFrame]:
        """
        Get historical data for NVIDIA from the dedicated daily-updated dataset.
        
        Returns:
            DataFrame with lowercase OHLCV columns: date, open, high, low, close, volume
        """
        try:
            path = self.get_nvidia_path()
            
            stock_file = Path(path) / "NVIDIA_historical_data.csv"
            
            if stock_file.exists():
                df = pd.read_csv(stock_file)
                
                column_mapping = {
                    'Date': 'date',
                    'Open': 'open',
                    'High': 'high',
                    'Low': 'low',
                    'Close': 'close',
                    'Adj Close': 'adjusted_close',
                    'Volume': 'volume',
                    'ticker': 'symbol',
                    'name': 'company_name'
                }
                df = df.rename(columns=column_mapping)
                
                if 'date' in df.columns:
                    df['date'] = pd.to_datetime(df['date'])
                    df = df.sort_values('date').reset_index(drop=True)
                
                df['symbol'] = 'NVDA'
                df['company_name'] = 'NVIDIA Corporation'
                
                numeric_cols = ['open', 'high', 'low', 'close', 'adjusted_close', 'volume']
                for col in numeric_cols:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                
                df = df.dropna(subset=['close'])
                
                if df.empty:
                    return None
                
                return df
            return None
        except Exception:
            return None
    
    def list_maanng_symbols(self) -> List[str]:
        """Get list of all MAANNG symbols (Meta, Amazon, Apple, NVIDIA, Netflix, Google)"""
        return list(self.MAANNG_COMPANIES.keys())
    
    def list_maang_symbols(self) -> List[str]:
        """Deprecated: Use list_maanng_symbols instead. Kept for backward compatibility."""
        return self.list_maanng_symbols()
    
    def get_nasdaq_stock(self, symbol: str) -> Optional[pd.DataFrame]:
        """
        Get historical data for a specific NASDAQ stock.
        
        Args:
            symbol: Stock ticker symbol (e.g., 'AAPL')
            
        Returns:
            DataFrame with lowercase OHLCV columns: date, open, high, low, close, volume
        """
        try:
            path = self.get_nasdaq_path()
            stock_file = Path(path) / f"{symbol.upper()}.csv"
            
            if stock_file.exists():
                df = pd.read_csv(stock_file)
                
                column_mapping = {
                    'Date': 'date',
                    'Open': 'open',
                    'High': 'high',
                    'Low': 'low',
                    'Close': 'close',
                    'Adj Close': 'adjusted_close',
                    'Volume': 'volume',
                    'ticker': 'symbol'
                }
                df = df.rename(columns=column_mapping)
                
                if 'date' in df.columns:
                    df['date'] = pd.to_datetime(df['date'])
                    df = df.sort_values('date').reset_index(drop=True)
                
                numeric_cols = ['open', 'high', 'low', 'close', 'adjusted_close', 'volume']
                for col in numeric_cols:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                
                if 'volume' not in df.columns:
                    df['volume'] = 0
                
                df = df.dropna(subset=['close'])
                
                if df.empty:
                    return None
                
                return df
            return None
        except Exception:
            return None
    
    def get_stock_data(self, symbol: str, source: str = 'auto') -> Optional[pd.DataFrame]:
        """
        Get stock data from best available source.
        
        Args:
            symbol: Stock ticker symbol
            source: 'sp500', 'maanng', 'maang' (deprecated), 'nasdaq', or 'auto' (tries all)
            
        Returns:
            DataFrame with OHLCV data
        """
        symbol = symbol.upper()
        
        if source == 'sp500' or source == 'sp100':
            return self.get_sp500_stock(symbol)
        elif source == 'maanng' or source == 'maang':
            return self.get_maanng_stock(symbol)
        elif source == 'nasdaq':
            return self.get_nasdaq_stock(symbol)
        else:
            if symbol in self.MAANNG_COMPANIES:
                data = self.get_maanng_stock(symbol)
                if data is not None and not data.empty:
                    return data
            
            data = self.get_sp500_stock(symbol)
            if data is not None and not data.empty:
                return data
            
            return self.get_nasdaq_stock(symbol)
    
    def list_sp500_symbols(self) -> List[str]:
        """Get list of all S&P 500 symbols"""
        companies = self.load_sp500_companies()
        if companies is not None and 'Symbol' in companies.columns:
            return sorted(companies['Symbol'].unique().tolist())
        return []
    
    def list_nasdaq_symbols(self) -> List[str]:
        """Get list of all NASDAQ symbols"""
        try:
            path = self.get_nasdaq_path()
            csv_files = list(Path(path).glob("*.csv"))
            symbols = [f.stem for f in csv_files if f.stem.isalpha() or f.stem.replace('.', '').isalnum()]
            return sorted(symbols)
        except:
            return []
    
    def list_sp100_symbols(self) -> List[str]:
        """Deprecated: Use list_sp500_symbols instead."""
        return self.list_sp500_symbols()
    
    def get_top_movers(self, n: int = 5) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """
        Calculate top gainers and losers from S&P 500 stocks.
        
        Args:
            n: Number of top movers to return
            
        Returns:
            Tuple of (gainers_df, losers_df)
        """
        stocks_df = self.load_sp500_stocks()
        if stocks_df is None:
            return None, None
        
        latest_date = stocks_df['Date'].max()
        prev_date = stocks_df[stocks_df['Date'] < latest_date]['Date'].max()
        
        if pd.isna(prev_date):
            return None, None
        
        latest_prices = stocks_df[stocks_df['Date'] == latest_date][['ticker', 'Close', 'name']].copy()
        latest_prices = latest_prices.rename(columns={'Close': 'Latest', 'ticker': 'Symbol', 'name': 'Name'})
        
        prev_prices = stocks_df[stocks_df['Date'] == prev_date][['ticker', 'Close']].copy()
        prev_prices = prev_prices.rename(columns={'Close': 'Previous', 'ticker': 'Symbol'})
        
        merged = latest_prices.merge(prev_prices, on='Symbol')
        merged['Change'] = merged['Latest'] - merged['Previous']
        merged['Change %'] = ((merged['Latest'] / merged['Previous']) - 1) * 100
        
        gainers = merged.nlargest(n, 'Change %')[['Symbol', 'Name', 'Latest', 'Change', 'Change %']]
        losers = merged.nsmallest(n, 'Change %')[['Symbol', 'Name', 'Latest', 'Change', 'Change %']]
        
        return gainers.reset_index(drop=True), losers.reset_index(drop=True)
    
    @st.cache_data(ttl=3600, show_spinner=False)
    def get_nasdaq_top_movers(_self, n: int = 5) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """
        Calculate top gainers and losers from ALL NASDAQ stocks.
        Uses DGX Spark optimized parallel processing with optional GPU acceleration.
        Results are cached for 1 hour.
        
        Args:
            n: Number of top movers to return
            
        Returns:
            Tuple of (gainers_df, losers_df)
        """
        try:
            from utils.dgx_optimizer import get_nasdaq_processor
            
            path = _self.get_nasdaq_path()
            
            processor = get_nasdaq_processor(use_gpu=True)
            gainers, losers = processor.get_top_movers(Path(path), n=n)
            
            stats = processor.get_stats()
            if stats.get('last_process_time_seconds'):
                import logging
                logging.info(
                    f"NASDAQ processed {stats['last_file_count']} files in "
                    f"{stats['last_process_time_seconds']:.2f}s "
                    f"({stats['files_per_second']:.0f} files/sec) "
                    f"[GPU: {stats['using_gpu']}]"
                )
            
            return gainers, losers
            
        except Exception as e:
            import logging
            logging.warning(f"Optimized NASDAQ processing failed, using fallback: {e}")
            return _self._get_nasdaq_top_movers_fallback(n)
    
    def _get_nasdaq_top_movers_fallback(self, n: int = 5) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """Fallback sequential processing if parallel fails"""
        try:
            path = self.get_nasdaq_path()
            csv_files = list(Path(path).glob("*.csv"))
            
            if not csv_files:
                return None, None
            
            movers_data = []
            
            for csv_file in csv_files:
                try:
                    symbol = csv_file.stem
                    if not symbol or len(symbol) > 5:
                        continue
                    if not (symbol.isalpha() or symbol.replace('.', '').replace('-', '').isalnum()):
                        continue
                    
                    df = pd.read_csv(csv_file, usecols=['Date', 'Close'], parse_dates=['Date'], nrows=5)
                    
                    if len(df) < 2:
                        continue
                    
                    df = df.sort_values('Date', ascending=False)
                    latest_close = float(df.iloc[0]['Close'])
                    prev_close = float(df.iloc[1]['Close'])
                    
                    if prev_close <= 0 or latest_close <= 0 or latest_close < 1.0:
                        continue
                    
                    change_pct = ((latest_close / prev_close) - 1) * 100
                    
                    if abs(change_pct) > 50:
                        continue
                    
                    movers_data.append({
                        'Symbol': symbol,
                        'Name': symbol,
                        'Latest': latest_close,
                        'Change': latest_close - prev_close,
                        'Change %': change_pct
                    })
                except Exception:
                    continue
            
            if not movers_data:
                return None, None
            
            df = pd.DataFrame(movers_data)
            gainers = df.nlargest(n, 'Change %')[['Symbol', 'Name', 'Latest', 'Change', 'Change %']]
            losers = df.nsmallest(n, 'Change %')[['Symbol', 'Name', 'Latest', 'Change', 'Change %']]
            
            return gainers.reset_index(drop=True), losers.reset_index(drop=True)
            
        except Exception:
            return None, None
    
    def get_index_summary(self) -> Optional[Dict]:
        """
        Get S&P 500 index summary for market intelligence.
        Uses average of all S&P 500 stocks as proxy for index value.
        
        Returns:
            Dict with index price, change, change %
        """
        stocks_df = self.load_sp500_stocks()
        if stocks_df is None or stocks_df.empty:
            return None
        
        latest_date = stocks_df['Date'].max()
        prev_date = stocks_df[stocks_df['Date'] < latest_date]['Date'].max()
        
        if pd.isna(prev_date):
            return None
        
        latest_avg = stocks_df[stocks_df['Date'] == latest_date]['Close'].mean()
        prev_avg = stocks_df[stocks_df['Date'] == prev_date]['Close'].mean()
        
        change = latest_avg - prev_avg
        change_pct = ((latest_avg / prev_avg) - 1) * 100 if prev_avg != 0 else 0
        
        return {
            'name': 'S&P 500',
            'price': latest_avg,
            'change': change,
            'change_pct': change_pct,
            'date': latest_date
        }
    
    def get_data_date_range(self, source: str = 'sp500') -> Dict:
        """
        Get the actual date range of data in the dataset.
        This shows what dates the data covers, not when it was downloaded.
        Uses cached helper to avoid repeated CSV reads.
        
        Args:
            source: 'sp500', 'maanng', 'maang' (deprecated), 'nvidia', or 'nasdaq'
            
        Returns:
            Dict with min_date, max_date, total_days, and data_year
        """
        if source == 'maang':
            source = 'maanng'
        return _get_cached_date_range(source, self)
    
    def get_data_freshness(self, include_date_ranges: bool = False) -> Dict:
        """
        Get information about data freshness.
        
        Args:
            include_date_ranges: If True, loads CSV files to get actual date ranges (slower).
                                 If False, only returns metadata-based freshness info (fast).
        
        Returns:
            Dict with last update times and status
        """
        sp500_last = self._metadata.get('sp500', {}).get('last_download')
        maanng_last = self._metadata.get('maanng', {}).get('last_download')
        nvidia_last = self._metadata.get('nvidia', {}).get('last_download')
        nasdaq_last = self._metadata.get('nasdaq', {}).get('last_download')
        
        def parse_time(t):
            if t:
                try:
                    return datetime.fromisoformat(t)
                except:
                    pass
            return None
        
        sp500_time = parse_time(sp500_last)
        maanng_time = parse_time(maanng_last)
        nvidia_time = parse_time(nvidia_last)
        nasdaq_time = parse_time(nasdaq_last)
        
        now = datetime.now()
        
        def empty_range():
            return {
                'min_date': None, 'max_date': None, 'total_days': None,
                'data_year': None, 'latest_date_str': 'Unknown', 'is_current_year': False
            }
        
        if include_date_ranges:
            sp500_date_range = self.get_data_date_range('sp500')
            maanng_date_range = self.get_data_date_range('maanng')
            nvidia_date_range = self.get_data_date_range('nvidia')
            nasdaq_date_range = self.get_data_date_range('nasdaq')
        else:
            sp500_date_range = empty_range()
            maanng_date_range = empty_range()
            nvidia_date_range = empty_range()
            nasdaq_date_range = empty_range()
        
        return {
            'sp500': {
                'last_update': sp500_time,
                'age_hours': (now - sp500_time).total_seconds() / 3600 if sp500_time else None,
                'status': 'fresh' if sp500_time and (now - sp500_time).total_seconds() / 3600 < 24 else 'stale',
                'data_range': sp500_date_range
            },
            'maanng': {
                'last_update': maanng_time,
                'age_hours': (now - maanng_time).total_seconds() / 3600 if maanng_time else None,
                'status': 'fresh' if maanng_time and (now - maanng_time).total_seconds() / 3600 < 24 else 'stale',
                'data_range': maanng_date_range
            },
            'nvidia': {
                'last_update': nvidia_time,
                'age_hours': (now - nvidia_time).total_seconds() / 3600 if nvidia_time else None,
                'status': 'fresh' if nvidia_time and (now - nvidia_time).total_seconds() / 3600 < 24 else 'stale',
                'data_range': nvidia_date_range
            },
            'nasdaq': {
                'last_update': nasdaq_time,
                'age_hours': (now - nasdaq_time).total_seconds() / 3600 if nasdaq_time else None,
                'status': 'fresh' if nasdaq_time and (now - nasdaq_time).total_seconds() / 3600 < 24 else 'stale',
                'data_range': nasdaq_date_range
            },
            'next_refresh_hours': self.REFRESH_INTERVAL_HOURS
        }
    
    def force_refresh_all(self, clear_streamlit_cache: bool = True):
        """
        Force refresh all datasets, bypassing all caches.
        
        Args:
            clear_streamlit_cache: If True, clears Streamlit's data cache too
        """
        errors = []
        
        if clear_streamlit_cache:
            try:
                st.cache_data.clear()
            except:
                pass
        
        try:
            self.get_sp500_path(force_refresh=True)
        except Exception as e:
            errors.append(f"S&P 500: {e}")
        
        try:
            self.get_maanng_path(force_refresh=True)
        except Exception as e:
            errors.append(f"MAANNG: {e}")
        
        try:
            self.get_nvidia_path(force_refresh=True)
        except Exception as e:
            errors.append(f"NVIDIA: {e}")
        
        try:
            self.get_nasdaq_path(force_refresh=True)
        except Exception as e:
            errors.append(f"NASDAQ: {e}")
        
        if errors:
            raise KaggleDataError("; ".join(errors))
        
        return True


@st.cache_data(ttl=300, show_spinner=False)
def _get_cached_date_range(source: str, _fetcher: 'KaggleFetcher') -> Dict:
    """
    Cached helper to get date range from datasets.
    Caches for 5 minutes to avoid repeated CSV reads during tab switching.
    The _fetcher parameter is prefixed with underscore to prevent Streamlit from hashing it.
    """
    default_result = {
        'min_date': None,
        'max_date': None,
        'total_days': None,
        'data_year': None,
        'latest_date_str': 'Unknown',
        'is_current_year': False
    }
    
    try:
        if source == 'sp500' or source == 'sp100':
            stocks_df = _fetcher.load_sp500_stocks()
            if stocks_df is not None and 'Date' in stocks_df.columns:
                min_date = stocks_df['Date'].min()
                max_date = stocks_df['Date'].max()
                
                if pd.notna(min_date) and pd.notna(max_date):
                    return {
                        'min_date': min_date,
                        'max_date': max_date,
                        'total_days': (max_date - min_date).days,
                        'data_year': max_date.year,
                        'latest_date_str': max_date.strftime('%Y-%m-%d'),
                        'is_current_year': max_date.year == datetime.now().year
                    }
        elif source == 'maanng' or source == 'maang':
            path = _fetcher.get_maanng_path()
            if path:
                sample_file = Path(path) / "APPLE_daily.csv"
                
                if sample_file.exists():
                    df = pd.read_csv(sample_file, parse_dates=['Date'])
                    if 'Date' in df.columns:
                        min_date = df['Date'].min()
                        max_date = df['Date'].max()
                        
                        if pd.notna(min_date) and pd.notna(max_date):
                            return {
                                'min_date': min_date,
                                'max_date': max_date,
                                'total_days': (max_date - min_date).days,
                                'data_year': max_date.year,
                                'latest_date_str': max_date.strftime('%Y-%m-%d'),
                                'is_current_year': max_date.year == datetime.now().year
                            }
        elif source == 'nvidia':
            path = _fetcher.get_nvidia_path()
            if path:
                sample_file = Path(path) / "NVIDIA_historical_data.csv"
                
                if sample_file.exists():
                    df = pd.read_csv(sample_file, parse_dates=['Date'])
                    if 'Date' in df.columns:
                        min_date = df['Date'].min()
                        max_date = df['Date'].max()
                        
                        if pd.notna(min_date) and pd.notna(max_date):
                            return {
                                'min_date': min_date,
                                'max_date': max_date,
                                'total_days': (max_date - min_date).days,
                                'data_year': max_date.year,
                                'latest_date_str': max_date.strftime('%Y-%m-%d'),
                                'is_current_year': max_date.year == datetime.now().year
                            }
        elif source == 'nasdaq':
            path = _fetcher.get_nasdaq_path()
            if path:
                preferred_symbols = ['AAPL', 'MSFT', 'GOOGL', 'NVDA', 'AMZN', 'META']
                sample_file = None
                for sym in preferred_symbols:
                    test_file = Path(path) / f"{sym}.csv"
                    if test_file.exists():
                        sample_file = test_file
                        break
                
                if sample_file is None:
                    csv_files = list(Path(path).glob("*.csv"))
                    if csv_files:
                        sample_file = csv_files[0]
                
                if sample_file and sample_file.exists():
                    df = pd.read_csv(sample_file, parse_dates=['Date'])
                    if 'Date' in df.columns:
                        min_date = df['Date'].min()
                        max_date = df['Date'].max()
                        
                        if pd.notna(min_date) and pd.notna(max_date):
                            return {
                                'min_date': min_date,
                                'max_date': max_date,
                                'total_days': (max_date - min_date).days,
                                'data_year': max_date.year,
                                'latest_date_str': max_date.strftime('%Y-%m-%d'),
                                'is_current_year': max_date.year == datetime.now().year
                            }
    except Exception:
        pass
    
    return default_result


@st.cache_resource
def get_kaggle_fetcher() -> KaggleFetcher:
    """
    Get singleton Kaggle fetcher instance.
    Cached across Streamlit reruns.
    """
    return KaggleFetcher()


def check_kaggle_available() -> Tuple[bool, str]:
    """
    Check if Kaggle integration is available.
    
    Returns:
        Tuple of (is_available, message)
    """
    if not ensure_kaggle_credentials():
        return False, "Kaggle credentials not configured. Add KAGGLE_USERNAME and KAGGLE_KEY secrets."
    
    try:
        import kagglehub
        return True, "Kaggle integration ready"
    except ImportError:
        return False, "kagglehub library not installed"
