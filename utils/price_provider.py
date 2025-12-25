"""
Price Provider - Unified OHLCV Data Fetcher

Centralizes stock price data fetching from multiple sources:
- Kaggle datasets (S&P 500, MAANNG, NASDAQ)
- Yahoo Finance (fallback for any ticker)

Returns validated, normalized OHLCV data with per-ticker caching.

Environment variables:
- PRICE_OFFLINE=1: Only use cache and Kaggle (no network fetches)
"""

import os
import json
import logging
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, Tuple

PRICE_OFFLINE_VALUES = ("1", "true", "yes", "on")
PRICE_OFFLINE = os.environ.get("PRICE_OFFLINE", "0").strip().lower() in PRICE_OFFLINE_VALUES

from utils.ohlcv_validator import (
    normalize_ohlcv_dataframe,
    OHLCVValidationResult,
    MIN_ROWS_REQUIRED
)

logger = logging.getLogger(__name__)

# Cache settings
CACHE_DIR = Path.home() / ".cache" / "premarketml" / "price_cache"
CACHE_TTL_HOURS = 6  # Cache validity in hours
CACHE_METADATA_FILE = "cache_metadata.json"


class PriceProviderError(Exception):
    """Custom exception for price provider errors."""
    pass


class PriceProvider:
    """
    Unified price data provider with multi-source support.
    
    Fetches OHLCV data from the best available source:
    1. Kaggle datasets (S&P 500, MAANNG, NASDAQ) - fastest, local
    2. Yahoo Finance - fallback for any ticker
    
    All data is validated and normalized to standard format:
    {date, open, high, low, close, volume}
    """
    
    def __init__(self, cache_dir: Optional[Path] = None, cache_ttl_hours: int = CACHE_TTL_HOURS):
        """
        Initialize the price provider.
        
        Args:
            cache_dir: Directory for caching price data (default: ~/.cache/premarketml/price_cache)
            cache_ttl_hours: Hours before cache expires (default: 6)
        """
        self.cache_dir = cache_dir or CACHE_DIR
        self.cache_ttl_hours = cache_ttl_hours
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Lazy-loaded fetchers
        self._kaggle_fetcher = None
        self._yahoo_fetcher = None
        
        # Cache metadata
        self._metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load cache metadata."""
        meta_path = self.cache_dir / CACHE_METADATA_FILE
        if meta_path.exists():
            try:
                with open(meta_path, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        return {}
    
    def _save_metadata(self):
        """Save cache metadata."""
        meta_path = self.cache_dir / CACHE_METADATA_FILE
        try:
            with open(meta_path, 'w') as f:
                json.dump(self._metadata, f, indent=2, default=str)
        except Exception as e:
            logger.warning(f"Failed to save cache metadata: {e}")
    
    def _get_cache_path(self, ticker: str) -> Path:
        """Get cache file path for a ticker."""
        return self.cache_dir / f"{ticker.upper()}.parquet"
    
    def _is_cache_valid(self, ticker: str) -> bool:
        """Check if cached data for ticker is still valid."""
        ticker = ticker.upper()
        cache_path = self._get_cache_path(ticker)
        
        if not cache_path.exists():
            return False
        
        cache_info = self._metadata.get(ticker, {})
        cached_at = cache_info.get('cached_at')
        
        if not cached_at:
            return False
        
        try:
            cached_time = datetime.fromisoformat(cached_at)
            hours_since = (datetime.now() - cached_time).total_seconds() / 3600
            return hours_since < self.cache_ttl_hours
        except Exception:
            return False
    
    def _read_cache(self, ticker: str) -> Optional[pd.DataFrame]:
        """Read cached data for a ticker."""
        ticker = ticker.upper()
        cache_path = self._get_cache_path(ticker)
        
        if not cache_path.exists():
            return None
        
        try:
            df = pd.read_parquet(cache_path)
            logger.debug(f"Loaded {len(df)} rows from cache for {ticker}")
            return df
        except Exception as e:
            logger.warning(f"Failed to read cache for {ticker}: {e}")
            return None
    
    def _write_cache(self, ticker: str, df: pd.DataFrame, source: str):
        """Write data to cache."""
        ticker = ticker.upper()
        cache_path = self._get_cache_path(ticker)
        
        try:
            df.to_parquet(cache_path, index=False)
            self._metadata[ticker] = {
                'cached_at': datetime.now().isoformat(),
                'source': source,
                'rows': len(df)
            }
            self._save_metadata()
            logger.debug(f"Cached {len(df)} rows for {ticker} from {source}")
        except Exception as e:
            logger.warning(f"Failed to write cache for {ticker}: {e}")
    
    @property
    def kaggle_fetcher(self):
        """Lazy-load Kaggle fetcher."""
        if self._kaggle_fetcher is None:
            try:
                from utils.kaggle_fetcher import KaggleFetcher
                self._kaggle_fetcher = KaggleFetcher()
            except Exception as e:
                logger.warning(f"Kaggle fetcher not available: {e}")
                self._kaggle_fetcher = False  # Mark as unavailable
        return self._kaggle_fetcher if self._kaggle_fetcher else None
    
    @property
    def yahoo_fetcher(self):
        """Lazy-load Yahoo Finance fetcher."""
        if self._yahoo_fetcher is None:
            try:
                from utils.yahoo_finance import YahooFinanceFetcher
                self._yahoo_fetcher = YahooFinanceFetcher()
            except Exception as e:
                logger.warning(f"Yahoo Finance fetcher not available: {e}")
                self._yahoo_fetcher = False
        return self._yahoo_fetcher if self._yahoo_fetcher else None
    
    def _fetch_from_kaggle(self, ticker: str) -> Optional[pd.DataFrame]:
        """Fetch data from Kaggle datasets."""
        if not self.kaggle_fetcher:
            return None
        
        try:
            df = self.kaggle_fetcher.get_stock_data(ticker, source='auto')
            if df is not None and not df.empty:
                logger.info(f"Fetched {len(df)} rows from Kaggle for {ticker}")
                return df
        except Exception as e:
            logger.debug(f"Kaggle fetch failed for {ticker}: {e}")
        
        return None
    
    def _fetch_from_yahoo(self, ticker: str, period: str = "2y") -> Optional[pd.DataFrame]:
        """Fetch data from Yahoo Finance."""
        if not self.yahoo_fetcher:
            return None
        
        try:
            df = self.yahoo_fetcher.get_stock_history(ticker, period=period)
            if df is not None and not df.empty:
                logger.info(f"Fetched {len(df)} rows from Yahoo Finance for {ticker}")
                return df
        except Exception as e:
            logger.debug(f"Yahoo Finance fetch failed for {ticker}: {e}")
        
        return None
    
    def _fetch_from_yfinance_direct(self, ticker: str, period: str = "2y") -> Optional[pd.DataFrame]:
        """Fallback: fetch directly using yfinance."""
        try:
            import yfinance as yf
            
            stock = yf.Ticker(ticker)
            df = stock.history(period=period)
            
            if df is not None and not df.empty:
                # yfinance returns DatetimeIndex, reset to column
                df = df.reset_index()
                
                # Normalize column names
                column_mapping = {
                    'Date': 'date',
                    'Open': 'open',
                    'High': 'high',
                    'Low': 'low',
                    'Close': 'close',
                    'Volume': 'volume'
                }
                df = df.rename(columns=column_mapping)
                
                # Keep only OHLCV columns
                keep_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
                df = df[[c for c in keep_cols if c in df.columns]]
                
                logger.info(f"Fetched {len(df)} rows from yfinance direct for {ticker}")
                return df
        except Exception as e:
            logger.debug(f"yfinance direct fetch failed for {ticker}: {e}")
        
        return None
    
    def get_price_data(
        self,
        ticker: str,
        use_cache: bool = True,
        validate: bool = True,
        min_rows: int = MIN_ROWS_REQUIRED
    ) -> Tuple[Optional[pd.DataFrame], OHLCVValidationResult]:
        """
        Get validated OHLCV price data for a ticker.
        
        Tries sources in order:
        1. Cache (if valid)
        2. Kaggle datasets
        3. Yahoo Finance
        4. yfinance direct
        
        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL')
            use_cache: Whether to use cached data (default: True)
            validate: Whether to validate the data (default: True)
            min_rows: Minimum rows required for validation (default: 60)
        
        Returns:
            Tuple of (DataFrame, OHLCVValidationResult)
            DataFrame is None if fetch fails or validation fails
        """
        ticker = ticker.upper()
        source_used = None
        df = None
        
        # Try cache first
        if use_cache and self._is_cache_valid(ticker):
            df = self._read_cache(ticker)
            if df is not None:
                source_used = 'cache'
        
        # Try Kaggle
        if df is None:
            df = self._fetch_from_kaggle(ticker)
            if df is not None:
                source_used = 'kaggle'
        
        # Try Yahoo Finance fetcher (skip if PRICE_OFFLINE)
        if df is None and not PRICE_OFFLINE:
            df = self._fetch_from_yahoo(ticker)
            if df is not None:
                source_used = 'yahoo'
        
        # Try yfinance direct (skip if PRICE_OFFLINE)
        if df is None and not PRICE_OFFLINE:
            df = self._fetch_from_yfinance_direct(ticker)
            if df is not None:
                source_used = 'yfinance_direct'
        
        # No data found
        if df is None:
            result = OHLCVValidationResult()
            result.errors.append(f"No price data found for ticker {ticker}")
            logger.warning(f"No price data found for {ticker} from any source")
            return None, result
        
        # Normalize and validate
        if validate:
            normalized_df, result = normalize_ohlcv_dataframe(df)
            
            if not result.is_valid:
                logger.warning(f"Validation failed for {ticker}: {result.errors}")
                return None, result
            
            # Additional check for minimum rows
            if len(normalized_df) < min_rows:
                result.is_valid = False
                result.errors.append(
                    f"Insufficient rows: {len(normalized_df)}, need at least {min_rows}"
                )
                return None, result
            
            df = normalized_df
        else:
            result = OHLCVValidationResult()
            result.is_valid = True
            result.row_count = len(df)
        
        # Cache the result (only if not from cache)
        if source_used != 'cache' and df is not None:
            self._write_cache(ticker, df, source_used)
        
        logger.info(f"Returning {len(df)} rows for {ticker} from {source_used}")
        return df, result
    
    def get_validated_prices(
        self,
        ticker: str,
        min_rows: int = MIN_ROWS_REQUIRED
    ) -> Optional[pd.DataFrame]:
        """
        Convenience method to get validated price data or None.
        
        Args:
            ticker: Stock ticker symbol
            min_rows: Minimum rows required
        
        Returns:
            Validated DataFrame or None
        """
        df, result = self.get_price_data(ticker, validate=True, min_rows=min_rows)
        return df if result.is_valid else None
    
    def clear_cache(self, ticker: Optional[str] = None):
        """
        Clear cached data.
        
        Args:
            ticker: Specific ticker to clear, or None to clear all
        """
        if ticker:
            ticker = ticker.upper()
            cache_path = self._get_cache_path(ticker)
            if cache_path.exists():
                cache_path.unlink()
            if ticker in self._metadata:
                del self._metadata[ticker]
                self._save_metadata()
            logger.info(f"Cleared cache for {ticker}")
        else:
            # Clear all parquet files
            for f in self.cache_dir.glob("*.parquet"):
                f.unlink()
            self._metadata = {}
            self._save_metadata()
            logger.info("Cleared all price cache")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get cache statistics."""
        cache_files = list(self.cache_dir.glob("*.parquet"))
        total_size = sum(f.stat().st_size for f in cache_files)
        
        return {
            'cache_dir': str(self.cache_dir),
            'tickers_cached': len(cache_files),
            'total_size_mb': round(total_size / (1024 * 1024), 2),
            'cache_ttl_hours': self.cache_ttl_hours,
            'tickers': list(self._metadata.keys())
        }


# Module-level singleton
_provider_instance: Optional[PriceProvider] = None


def get_price_provider() -> PriceProvider:
    """Get the singleton PriceProvider instance."""
    global _provider_instance
    if _provider_instance is None:
        _provider_instance = PriceProvider()
    return _provider_instance


def get_validated_ohlcv(ticker: str, min_rows: int = MIN_ROWS_REQUIRED) -> Optional[pd.DataFrame]:
    """
    Convenience function to get validated OHLCV data.
    
    Args:
        ticker: Stock ticker symbol
        min_rows: Minimum rows required (default 60)
    
    Returns:
        Validated DataFrame with columns [date, open, high, low, close, volume]
        Returns None if data is invalid or insufficient
    """
    provider = get_price_provider()
    return provider.get_validated_prices(ticker, min_rows=min_rows)
