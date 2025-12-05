"""
Alpha Vantage Data Fetcher
Fetches live stock market data using Alpha Vantage free API
"""

import os
import requests
import pandas as pd
from datetime import datetime
import time


class AlphaVantageError(Exception):
    """Custom exception for Alpha Vantage API errors"""
    pass


class _RateLimiter:
    """Singleton rate limiter that persists across Streamlit reruns"""
    _instance = None
    _last_request_time = 0
    _min_request_interval = 12  # seconds (5 requests/min = 12 sec interval)
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(_RateLimiter, cls).__new__(cls)
        return cls._instance
    
    def wait_if_needed(self):
        """Wait if necessary to respect rate limits"""
        current_time = time.time()
        time_since_last = current_time - self._last_request_time
        
        if time_since_last < self._min_request_interval:
            wait_time = self._min_request_interval - time_since_last
            time.sleep(wait_time)
        
        self._last_request_time = time.time()


class AlphaVantageFetcher:
    """
    Fetches stock data from Alpha Vantage API
    
    Free tier limits (2025):
    - 5 requests per minute
    - 25 requests per day (strictly enforced)
    
    WARNING: With only 25 requests/day, use this API sparingly:
    - Each search, quote, fetch, or overview = 1 request
    - Cache/save fetched data to avoid re-fetching
    - Consider upgrading to premium if you need more requests
    """
    
    def __init__(self, api_key=None):
        """
        Initialize Alpha Vantage fetcher
        
        Args:
            api_key: Alpha Vantage API key (reads from env if not provided)
        """
        self.api_key = api_key or os.getenv('ALPHAVANTAGE_API_KEY')
        if not self.api_key:
            raise AlphaVantageError("ALPHAVANTAGE_API_KEY not found in environment variables")
        
        self.base_url = "https://www.alphavantage.co/query"
        self._rate_limiter = _RateLimiter()
    
    def _rate_limit_wait(self):
        """Wait if necessary to respect rate limits"""
        self._rate_limiter.wait_if_needed()
    
    def _make_request(self, params):
        """Make API request with error handling"""
        self._rate_limit_wait()
        
        params['apikey'] = self.api_key
        
        try:
            response = requests.get(self.base_url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            # Check for API error messages
            if 'Error Message' in data:
                raise AlphaVantageError(f"API Error: {data['Error Message']}")
            
            if 'Note' in data:
                raise AlphaVantageError(f"Rate limit exceeded: {data['Note']}")
            
            if 'Information' in data:
                raise AlphaVantageError(f"API Info: {data['Information']}")
            
            return data
            
        except requests.exceptions.RequestException as e:
            raise AlphaVantageError(f"Request failed: {str(e)}")
    
    def search_symbol(self, keywords):
        """
        Search for stock symbols
        
        Args:
            keywords: Search keywords (e.g., "Apple", "AAPL", "Microsoft")
            
        Returns:
            List of matching symbols with details
        """
        params = {
            'function': 'SYMBOL_SEARCH',
            'keywords': keywords
        }
        
        data = self._make_request(params)
        
        if 'bestMatches' not in data:
            return []
        
        matches = []
        for match in data['bestMatches']:
            matches.append({
                'symbol': match.get('1. symbol', ''),
                'name': match.get('2. name', ''),
                'type': match.get('3. type', ''),
                'region': match.get('4. region', ''),
                'currency': match.get('8. currency', '')
            })
        
        return matches
    
    def get_daily_data(self, symbol, outputsize='full'):
        """
        Fetch daily stock data (OHLCV)
        
        Args:
            symbol: Stock ticker symbol (e.g., "AAPL", "MSFT")
            outputsize: 'compact' (100 days) or 'full' (20+ years)
            
        Returns:
            DataFrame with columns: date, open, high, low, close, volume
        """
        params = {
            'function': 'TIME_SERIES_DAILY',
            'symbol': symbol.upper(),
            'outputsize': outputsize
        }
        
        data = self._make_request(params)
        
        if 'Time Series (Daily)' not in data:
            raise AlphaVantageError(f"No daily data found for symbol: {symbol}")
        
        # Convert to DataFrame
        time_series = data['Time Series (Daily)']
        
        records = []
        for date_str, values in time_series.items():
            records.append({
                'date': pd.to_datetime(date_str),
                'open': float(values['1. open']),
                'high': float(values['2. high']),
                'low': float(values['3. low']),
                'close': float(values['4. close']),
                'volume': int(values['5. volume'])
            })
        
        df = pd.DataFrame(records)
        df = df.sort_values('date').reset_index(drop=True)
        
        return df
    
    def get_daily_adjusted(self, symbol, outputsize='full'):
        """
        Fetch daily adjusted stock data (includes dividends and splits)
        
        Args:
            symbol: Stock ticker symbol
            outputsize: 'compact' or 'full'
            
        Returns:
            DataFrame with OHLCV + adjusted close
        """
        params = {
            'function': 'TIME_SERIES_DAILY_ADJUSTED',
            'symbol': symbol.upper(),
            'outputsize': outputsize
        }
        
        data = self._make_request(params)
        
        if 'Time Series (Daily)' not in data:
            raise AlphaVantageError(f"No adjusted daily data found for symbol: {symbol}")
        
        time_series = data['Time Series (Daily)']
        
        records = []
        for date_str, values in time_series.items():
            records.append({
                'date': pd.to_datetime(date_str),
                'open': float(values['1. open']),
                'high': float(values['2. high']),
                'low': float(values['3. low']),
                'close': float(values['4. close']),
                'adjusted_close': float(values['5. adjusted close']),
                'volume': int(values['6. volume']),
                'dividend': float(values['7. dividend amount']),
                'split_coefficient': float(values['8. split coefficient'])
            })
        
        df = pd.DataFrame(records)
        df = df.sort_values('date').reset_index(drop=True)
        
        return df
    
    def get_intraday_data(self, symbol, interval='5min', outputsize='compact'):
        """
        Fetch intraday stock data
        
        Args:
            symbol: Stock ticker symbol
            interval: '1min', '5min', '15min', '30min', '60min'
            outputsize: 'compact' (last 100 points) or 'full' (last 30 days)
            
        Returns:
            DataFrame with intraday OHLCV data
        """
        params = {
            'function': 'TIME_SERIES_INTRADAY',
            'symbol': symbol.upper(),
            'interval': interval,
            'outputsize': outputsize
        }
        
        data = self._make_request(params)
        
        time_series_key = f'Time Series ({interval})'
        if time_series_key not in data:
            raise AlphaVantageError(f"No intraday data found for symbol: {symbol}")
        
        time_series = data[time_series_key]
        
        records = []
        for datetime_str, values in time_series.items():
            records.append({
                'date': pd.to_datetime(datetime_str),
                'open': float(values['1. open']),
                'high': float(values['2. high']),
                'low': float(values['3. low']),
                'close': float(values['4. close']),
                'volume': int(values['5. volume'])
            })
        
        df = pd.DataFrame(records)
        df = df.sort_values('date').reset_index(drop=True)
        
        return df
    
    def get_quote(self, symbol):
        """
        Get real-time quote for a symbol
        
        Args:
            symbol: Stock ticker symbol
            
        Returns:
            Dictionary with latest price, volume, and change info
        """
        params = {
            'function': 'GLOBAL_QUOTE',
            'symbol': symbol.upper()
        }
        
        data = self._make_request(params)
        
        if 'Global Quote' not in data or not data['Global Quote']:
            raise AlphaVantageError(f"No quote data found for symbol: {symbol}")
        
        quote = data['Global Quote']
        
        return {
            'symbol': quote.get('01. symbol', ''),
            'price': float(quote.get('05. price', 0)),
            'volume': int(quote.get('06. volume', 0)),
            'latest_trading_day': quote.get('07. latest trading day', ''),
            'previous_close': float(quote.get('08. previous close', 0)),
            'change': float(quote.get('09. change', 0)),
            'change_percent': quote.get('10. change percent', '0%').replace('%', ''),
            'open': float(quote.get('02. open', 0)),
            'high': float(quote.get('03. high', 0)),
            'low': float(quote.get('04. low', 0))
        }
    
    def get_company_overview(self, symbol):
        """
        Get company fundamental data and overview
        
        Args:
            symbol: Stock ticker symbol
            
        Returns:
            Dictionary with company information
        """
        params = {
            'function': 'OVERVIEW',
            'symbol': symbol.upper()
        }
        
        data = self._make_request(params)
        
        if not data or 'Symbol' not in data:
            raise AlphaVantageError(f"No company overview found for symbol: {symbol}")
        
        return {
            'symbol': data.get('Symbol', ''),
            'name': data.get('Name', ''),
            'description': data.get('Description', ''),
            'sector': data.get('Sector', ''),
            'industry': data.get('Industry', ''),
            'market_cap': data.get('MarketCapitalization', ''),
            'pe_ratio': data.get('PERatio', ''),
            'dividend_yield': data.get('DividendYield', ''),
            '52_week_high': data.get('52WeekHigh', ''),
            '52_week_low': data.get('52WeekLow', ''),
            'exchange': data.get('Exchange', ''),
            'currency': data.get('Currency', '')
        }
    
    def get_top_gainers_losers(self):
        """
        Get top gainers, losers, and most actively traded stocks.
        
        This endpoint returns market-wide data with a single API call:
        - Top 20 gainers
        - Top 20 losers  
        - Top 20 most actively traded
        
        Returns:
            Dictionary with 'top_gainers', 'top_losers', 'most_actively_traded',
            'last_updated', and 'metadata' keys
        """
        params = {
            'function': 'TOP_GAINERS_LOSERS'
        }
        
        data = self._make_request(params)
        
        if 'top_gainers' not in data:
            raise AlphaVantageError("No top gainers/losers data available")
        
        def parse_stocks(stock_list):
            """Parse stock list into standardized format"""
            parsed = []
            for stock in stock_list:
                change_pct = stock.get('change_percentage', '0%')
                if isinstance(change_pct, str):
                    change_pct = change_pct.replace('%', '').replace('+', '')
                    try:
                        change_pct = float(change_pct)
                    except ValueError:
                        change_pct = 0.0
                
                parsed.append({
                    'symbol': stock.get('ticker', ''),
                    'price': float(stock.get('price', 0)),
                    'change': float(stock.get('change_amount', 0)),
                    'change_pct': change_pct,
                    'volume': int(stock.get('volume', 0))
                })
            return parsed
        
        return {
            'top_gainers': parse_stocks(data.get('top_gainers', [])),
            'top_losers': parse_stocks(data.get('top_losers', [])),
            'most_actively_traded': parse_stocks(data.get('most_actively_traded', [])),
            'last_updated': data.get('last_updated', ''),
            'metadata': data.get('metadata', '')
        }
