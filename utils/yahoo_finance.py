"""
Yahoo Finance Data Fetcher

Free, no-API-key-required stock market data fetching using yfinance.
Perfect for local DGX Spark deployment - users don't need any paid subscriptions.

Includes fix for Chrome 136 impersonation error by using compatible browser targets.
"""

import pandas as pd
from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple


def _create_session():
    """
    Create a requests session with compatible browser impersonation.
    Fixes the 'Impersonating chrome136 is not supported' error.
    Falls back to standard requests if curl_cffi fails.
    """
    try:
        from curl_cffi import requests as curl_requests
        SUPPORTED_BROWSERS = ['chrome110', 'chrome107', 'chrome', 'safari15_3', 'safari', 'edge99']
        
        for browser in SUPPORTED_BROWSERS:
            try:
                session = curl_requests.Session(impersonate=browser)
                session.get("https://finance.yahoo.com", timeout=5)
                return session
            except Exception:
                continue
        
        try:
            session = curl_requests.Session()
            return session
        except:
            pass
        
    except ImportError:
        pass
    
    try:
        import requests
        session = requests.Session()
        session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        })
        return session
    except:
        return None


def _get_ticker(symbol: str):
    """Get a yfinance Ticker with a compatible session."""
    import yfinance as yf
    
    session = _create_session()
    if session:
        return yf.Ticker(symbol, session=session)
    else:
        return yf.Ticker(symbol)


class YahooFinanceFetcher:
    """
    Fetches stock market data from Yahoo Finance.
    No API key required - completely free for local use.
    
    Includes automatic browser impersonation fallback to fix Chrome 136 errors.
    """
    
    def __init__(self):
        self.last_error = None
        self._session = None
    
    def _get_session(self):
        """Get or create a compatible session."""
        if self._session is None:
            self._session = _create_session()
        return self._session
    
    def _get_ticker(self, symbol: str):
        """Get a yfinance Ticker with compatible session."""
        import yfinance as yf
        session = self._get_session()
        if session:
            return yf.Ticker(symbol, session=session)
        return yf.Ticker(symbol)
    
    def search_symbol(self, query: str, limit: int = 10) -> List[Dict[str, str]]:
        """
        Search for stock symbols matching a query.
        
        Args:
            query: Company name or partial symbol to search
            limit: Maximum number of results to return
            
        Returns:
            List of dicts with 'symbol' and 'name' keys
        """
        try:
            ticker = self._get_ticker(query.upper())
            info = ticker.info
            
            results = []
            
            if info and info.get('symbol'):
                results.append({
                    'symbol': info.get('symbol', query.upper()),
                    'name': info.get('longName') or info.get('shortName') or query.upper(),
                    'type': info.get('quoteType', 'EQUITY'),
                    'exchange': info.get('exchange', 'Unknown')
                })
            
            if not results:
                results.append({
                    'symbol': query.upper(),
                    'name': query.upper(),
                    'type': 'EQUITY',
                    'exchange': 'Unknown'
                })
            
            return results[:limit]
            
        except Exception as e:
            self.last_error = str(e)
            if 'Impersonating' in str(e) and 'not supported' in str(e):
                return [{
                    'symbol': query.upper(),
                    'name': query.upper(),
                    'type': 'EQUITY',
                    'exchange': 'Unknown',
                    'note': 'Browser impersonation issue - data may be limited'
                }]
            return [{
                'symbol': query.upper(),
                'name': query.upper(),
                'type': 'EQUITY',
                'exchange': 'Unknown'
            }]
    
    def get_company_info(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Get company information and fundamentals.
        
        Args:
            symbol: Stock ticker symbol (e.g., 'AAPL')
            
        Returns:
            Dict with company info or None if failed
        """
        try:
            ticker = self._get_ticker(symbol)
            info = ticker.info
            
            if not info:
                return None
            
            return {
                'symbol': info.get('symbol', symbol),
                'name': info.get('longName') or info.get('shortName', symbol),
                'sector': info.get('sector', 'N/A'),
                'industry': info.get('industry', 'N/A'),
                'country': info.get('country', 'N/A'),
                'website': info.get('website', 'N/A'),
                'description': info.get('longBusinessSummary', 'N/A'),
                'employees': info.get('fullTimeEmployees', 'N/A'),
                'market_cap': info.get('marketCap', 0),
                'pe_ratio': info.get('trailingPE', 'N/A'),
                'forward_pe': info.get('forwardPE', 'N/A'),
                'dividend_yield': info.get('dividendYield', 0) or 0,
                'beta': info.get('beta', 'N/A'),
                '52_week_high': info.get('fiftyTwoWeekHigh', 'N/A'),
                '52_week_low': info.get('fiftyTwoWeekLow', 'N/A'),
                'avg_volume': info.get('averageVolume', 0),
                'currency': info.get('currency', 'USD'),
                'exchange': info.get('exchange', 'N/A'),
            }
            
        except Exception as e:
            self.last_error = str(e)
            return None
    
    def get_current_quote(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Get current/latest quote for a symbol.
        
        Args:
            symbol: Stock ticker symbol
            
        Returns:
            Dict with current price data or None if failed
        """
        try:
            ticker = self._get_ticker(symbol)
            info = ticker.info
            
            if not info:
                return None
            
            return {
                'symbol': info.get('symbol', symbol),
                'price': info.get('currentPrice') or info.get('regularMarketPrice', 0),
                'open': info.get('regularMarketOpen', 0),
                'high': info.get('regularMarketDayHigh', 0),
                'low': info.get('regularMarketDayLow', 0),
                'previous_close': info.get('regularMarketPreviousClose', 0),
                'volume': info.get('regularMarketVolume', 0),
                'change': info.get('regularMarketChange', 0),
                'change_percent': info.get('regularMarketChangePercent', 0),
                'market_cap': info.get('marketCap', 0),
                'pe_ratio': info.get('trailingPE', 'N/A'),
                '52_week_high': info.get('fiftyTwoWeekHigh', 'N/A'),
                '52_week_low': info.get('fiftyTwoWeekLow', 'N/A'),
                'timestamp': datetime.now().isoformat(),
            }
            
        except Exception as e:
            self.last_error = str(e)
            return None
    
    def get_historical_data(
        self, 
        symbol: str, 
        period: str = "1y",
        interval: str = "1d",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        """
        Get historical OHLCV data for a symbol.
        
        Args:
            symbol: Stock ticker symbol
            period: Time period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
            interval: Data interval ('1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo')
            start_date: Optional start date (YYYY-MM-DD format)
            end_date: Optional end date (YYYY-MM-DD format)
            
        Returns:
            Tuple of (DataFrame with OHLCV data, error message or None)
        """
        try:
            ticker = self._get_ticker(symbol)
            
            if start_date and end_date:
                df = ticker.history(start=start_date, end=end_date, interval=interval)
            else:
                df = ticker.history(period=period, interval=interval)
            
            if df.empty:
                return None, f"No data found for {symbol}"
            
            df = df.reset_index()
            
            if 'Date' in df.columns:
                df = df.rename(columns={'Date': 'date'})
            elif 'Datetime' in df.columns:
                df = df.rename(columns={'Datetime': 'date'})
            
            df = df.rename(columns={
                'Open': 'open',
                'High': 'high',
                'Low': 'low',
                'Close': 'close',
                'Volume': 'volume',
                'Dividends': 'dividends',
                'Stock Splits': 'stock_splits'
            })
            
            required_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
            for col in required_cols:
                if col not in df.columns:
                    if col == 'volume':
                        df[col] = 0
                    else:
                        return None, f"Missing required column: {col}"
            
            df = df[['date', 'open', 'high', 'low', 'close', 'volume']]
            
            df = df.sort_values('date').reset_index(drop=True)
            
            return df, None
            
        except Exception as e:
            self.last_error = str(e)
            error_msg = str(e)
            
            if 'Impersonating' in error_msg and 'not supported' in error_msg:
                return None, "Browser compatibility issue. Please try again or use Alpha Vantage as an alternative."
            
            return None, error_msg
    
    def get_stock_history(self, symbol: str, period: str = "2y", retries: int = 3) -> Optional[pd.DataFrame]:
        """
        Get stock history with retry logic and alternate path fallback.
        
        Args:
            symbol: Stock ticker symbol
            period: Time period (default: '2y')
            retries: Number of retry attempts (default: 3)
            
        Returns:
            DataFrame with OHLCV data or None
        """
        import time
        last_err = None
        
        for attempt in range(retries):
            try:
                df, error = self.get_historical_data(symbol, period=period)
                if df is not None and len(df) > 10:
                    return df
                
                if df is None or len(df) <= 10:
                    ticker = self._get_ticker(symbol)
                    alt_df = ticker.history(period="max")
                    if alt_df is not None and len(alt_df) > 10:
                        alt_df = alt_df.reset_index()
                        if 'Date' in alt_df.columns:
                            alt_df = alt_df.rename(columns={'Date': 'date'})
                        alt_df = alt_df.rename(columns={
                            'Open': 'open', 'High': 'high', 'Low': 'low',
                            'Close': 'close', 'Volume': 'volume'
                        })
                        keep_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
                        alt_df = alt_df[[c for c in keep_cols if c in alt_df.columns]]
                        return alt_df.tail(500)
                        
            except Exception as e:
                last_err = e
                self.last_error = str(e)
            
            time.sleep(1.5 * (attempt + 1))
        
        return None
    
    def get_intraday_data(
        self, 
        symbol: str, 
        interval: str = "5m",
        period: str = "1d"
    ) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        """
        Get intraday OHLCV data for a symbol.
        
        Args:
            symbol: Stock ticker symbol
            interval: Data interval ('1m', '2m', '5m', '15m', '30m', '60m', '90m')
            period: Time period ('1d', '5d', '1mo')
            
        Returns:
            Tuple of (DataFrame with OHLCV data, error message or None)
        """
        return self.get_historical_data(symbol, period=period, interval=interval)
    
    def get_multiple_quotes(self, symbols: List[str]) -> Dict[str, Optional[Dict[str, Any]]]:
        """
        Get current quotes for multiple symbols at once.
        
        Args:
            symbols: List of stock ticker symbols
            
        Returns:
            Dict mapping symbol to quote data
        """
        results = {}
        for symbol in symbols:
            results[symbol] = self.get_current_quote(symbol)
        return results


_yahoo_fetcher = None

def get_yahoo_fetcher() -> YahooFinanceFetcher:
    """Get singleton instance of Yahoo Finance fetcher"""
    global _yahoo_fetcher
    if _yahoo_fetcher is None:
        _yahoo_fetcher = YahooFinanceFetcher()
    return _yahoo_fetcher
