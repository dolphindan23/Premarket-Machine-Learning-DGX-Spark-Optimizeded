import pandas as pd
import numpy as np
import json
import os
from openai import OpenAI

class CSVCleaner:
    def __init__(self):
        # Using Replit's AI Integrations service for OpenAI access
        # This doesn't require your own API key and charges are billed to your Replit credits
        # Reference: blueprint:python_openai_ai_integrations
        api_key = os.environ.get("AI_INTEGRATIONS_OPENAI_API_KEY")
        base_url = os.environ.get("AI_INTEGRATIONS_OPENAI_BASE_URL")
        
        self.ai_available = api_key and base_url
        if self.ai_available:
            try:
                self.client = OpenAI(api_key=api_key, base_url=base_url)
            except Exception:
                self.ai_available = False
        
        self.ticker_database = self._load_ticker_database()
    
    def _load_ticker_database(self):
        try:
            ticker_db_path = os.path.join(os.path.dirname(__file__), 'ticker_database.json')
            with open(ticker_db_path, 'r') as f:
                return json.load(f)
        except Exception:
            return {}
    
    def _manual_column_mapping(self, df):
        column_names = df.columns.tolist()
        mappings = {}
        
        required_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
        common_variations = {
            'date': ['date', 'Date', 'DATE', 'timestamp', 'time', 'Time', 'datetime'],
            'open': ['open', 'Open', 'OPEN', 'open_price', 'Open Price'],
            'high': ['high', 'High', 'HIGH', 'high_price', 'High Price'],
            'low': ['low', 'Low', 'LOW', 'low_price', 'Low Price'],
            'close': ['close', 'Close', 'CLOSE', 'close_price', 'Close Price', 'adj_close', 'Adj Close'],
            'volume': ['volume', 'Volume', 'VOLUME', 'vol', 'Vol']
        }
        
        for standard_name, variations in common_variations.items():
            for col in column_names:
                if col in variations:
                    mappings[standard_name] = col
                    break
        
        return mappings
    
    def _validate_company_name(self, company_name):
        """
        Validate that a company name looks reasonable before persisting
        Returns: (is_valid, reason)
        """
        if not company_name or not isinstance(company_name, str):
            return False, "Empty or invalid company name"
        
        # Basic validation: should be at least 2 characters, not just numbers
        if len(company_name.strip()) < 2:
            return False, "Company name too short"
        
        # Should contain at least one letter
        if not any(c.isalpha() for c in company_name):
            return False, "Company name must contain letters"
        
        # Shouldn't be a common error pattern
        error_patterns = ['error', 'unknown', 'not found', 'n/a', 'null', 'none']
        if company_name.lower().strip() in error_patterns:
            return False, "Company name appears to be an error message"
        
        return True, "Valid"
    
    def _lookup_ticker_with_agent(self, ticker_symbol, status_callback=None):
        """
        Agentic RAG: Use AI agent to look up ticker symbol information
        when it's not in the local database
        
        Args:
            ticker_symbol: The stock ticker to look up
            status_callback: Optional function to call with status updates
        """
        if not self.ai_available:
            if status_callback:
                status_callback("⚠️ AI agent not available")
            return None, "AI agent not available"
        
        try:
            if status_callback:
                status_callback(f"🤖 Looking up {ticker_symbol}...")
            
            prompt = f"""You are a stock market information assistant. Look up the ticker symbol "{ticker_symbol}" and provide the official company name.

Return ONLY a JSON object with this exact format (no markdown, no explanations):
{{
  "ticker": "{ticker_symbol}",
  "company_name": "Full Official Company Name",
  "found": true
}}

If the ticker is not found or invalid, return:
{{
  "ticker": "{ticker_symbol}",
  "company_name": null,
  "found": false
}}

Important: Use your knowledge of public companies and stock markets. Only return valid, well-known companies."""
            
            # The newest OpenAI model is "gpt-5" which was released August 7, 2025.
            # Do not change this unless explicitly requested by the user
            response = self.client.chat.completions.create(
                model="gpt-5-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_completion_tokens=500
            )
            
            result = json.loads(response.choices[0].message.content)
            
            if result.get('found') and result.get('company_name'):
                company_name = result['company_name']
                
                # Validate the company name before persisting
                is_valid, validation_reason = self._validate_company_name(company_name)
                
                if not is_valid:
                    if status_callback:
                        status_callback(f"⚠️ Invalid result: {validation_reason}")
                    return None, f"Agent returned invalid name: {validation_reason}"
                
                # Update local database for future use
                self.ticker_database[ticker_symbol] = company_name
                
                # Save to file
                try:
                    ticker_db_path = os.path.join(os.path.dirname(__file__), 'ticker_database.json')
                    with open(ticker_db_path, 'w') as f:
                        json.dump(self.ticker_database, f, indent=2)
                    if status_callback:
                        status_callback(f"✓ Found: {company_name}")
                except Exception as save_error:
                    # Still return the result even if we couldn't save it
                    print(f"Warning: Could not save to database: {save_error}")
                    if status_callback:
                        status_callback(f"✓ Found: {company_name} (not cached)")
                
                return company_name, "Success"
            
            if status_callback:
                status_callback(f"⚠️ Ticker {ticker_symbol} not found")
            return None, f"Ticker {ticker_symbol} not found in database"
            
        except Exception as e:
            error_msg = f"Agent lookup failed: {str(e)}"
            print(error_msg)
            if status_callback:
                status_callback(f"❌ {error_msg}")
            return None, error_msg
    
    def extract_ticker_info(self, df, filename='', status_callback=None):
        ticker = None
        company_name = None
        agent_used = False
        agent_status = None
        
        # Step 1: Try to find ticker in CSV columns
        if 'ticker' in df.columns or 'symbol' in df.columns:
            ticker_col = 'ticker' if 'ticker' in df.columns else 'symbol'
            ticker_value = df[ticker_col].iloc[0] if len(df) > 0 else None
            if ticker_value:
                ticker = str(ticker_value).upper().strip()
                company_name = self.ticker_database.get(ticker)
        
        # Step 2: Try to extract ticker from filename
        if not ticker and filename:
            filename_upper = filename.upper()
            for tick in self.ticker_database.keys():
                if tick in filename_upper:
                    ticker = tick
                    company_name = self.ticker_database.get(tick)
                    break
        
        # Step 3: AGENTIC RAG - If ticker found but no company name, use AI agent to look it up
        if ticker and ticker != 'Unknown' and not company_name:
            print(f"🤖 AI Agent: Looking up ticker '{ticker}'...")
            agent_result, agent_status = self._lookup_ticker_with_agent(ticker, status_callback)
            if agent_result:
                company_name = agent_result
                agent_used = True
                print(f"✓ AI Agent found: {company_name}")
        
        return {
            'ticker': ticker if ticker else 'Unknown',
            'company_name': company_name if company_name else 'Unknown Company',
            'agent_used': agent_used,
            'agent_status': agent_status
        }
    
    def clean_csv(self, df, filename='', status_callback=None):
        try:
            column_names = df.columns.tolist()
            sample_data = df.head(5).to_dict('records')
            
            prompt = f"""You are a data cleaning assistant. Analyze this CSV file and identify which columns correspond to stock market data.

Column names: {column_names}

Sample data (first 5 rows):
{json.dumps(sample_data, indent=2, default=str)}

Required columns for stock market prediction:
- date: Trading date (could be named: date, Date, DATE, timestamp, time, etc.)
- open: Opening price (could be named: open, Open, OPEN, open_price, etc.)
- high: Highest price (could be named: high, High, HIGH, high_price, etc.)
- low: Lowest price (could be named: low, Low, LOW, low_price, etc.)
- close: Closing price (could be named: close, Close, CLOSE, close_price, adj_close, Adj Close, etc.)
- volume: Trading volume (could be named: volume, Volume, VOLUME, vol, etc.)

Please respond with ONLY a JSON object (no markdown, no explanations) in this exact format:
{{
  "mappings": {{
    "date": "actual_column_name_or_null",
    "open": "actual_column_name_or_null",
    "high": "actual_column_name_or_null",
    "low": "actual_column_name_or_null",
    "close": "actual_column_name_or_null",
    "volume": "actual_column_name_or_null"
  }},
  "confidence": "high/medium/low",
  "notes": "brief explanation of mappings"
}}"""
            
            if self.ai_available:
                try:
                    # The newest OpenAI model is "gpt-5" which was released August 7, 2025.
                    # Do not change this unless explicitly requested by the user
                    response = self.client.chat.completions.create(
                        model="gpt-5-mini",
                        messages=[{"role": "user", "content": prompt}],
                        response_format={"type": "json_object"},
                        max_completion_tokens=1000
                    )
                    
                    result = json.loads(response.choices[0].message.content)
                    mappings = result.get('mappings', {})
                except Exception as ai_error:
                    mappings = self._manual_column_mapping(df)
                    result = {'confidence': 'medium', 'notes': f'AI unavailable, used pattern matching (Error: {str(ai_error)})'}
            else:
                mappings = self._manual_column_mapping(df)
                result = {'confidence': 'medium', 'notes': 'AI integration not configured, used pattern matching fallback'}
            
            rename_dict = {}
            for standard_name, actual_name in mappings.items():
                if actual_name and actual_name in df.columns:
                    rename_dict[actual_name] = standard_name
            
            if not rename_dict:
                return {
                    'success': False,
                    'error': 'Could not identify required columns in the CSV file.'
                }
            
            df_cleaned = df[list(rename_dict.keys())].copy()
            df_cleaned = df_cleaned.rename(columns=rename_dict)
            
            if 'date' in df_cleaned.columns:
                df_cleaned['date'] = pd.to_datetime(df_cleaned['date'], errors='coerce')
                df_cleaned = df_cleaned.sort_values('date')
            
            df_cleaned = df_cleaned.dropna()
            
            df_cleaned = df_cleaned.drop_duplicates()
            
            for col in ['open', 'high', 'low', 'close', 'volume']:
                if col in df_cleaned.columns:
                    df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')
            
            df_cleaned = df_cleaned.dropna()
            
            # Extract ticker info with agentic lookup (pass status_callback)
            ticker_info = self.extract_ticker_info(df, filename, status_callback=status_callback)
            
            last_close = df_cleaned['close'].iloc[-1] if 'close' in df_cleaned.columns and len(df_cleaned) > 0 else None
            last_date = df_cleaned['date'].iloc[-1] if 'date' in df_cleaned.columns and len(df_cleaned) > 0 else None
            
            # Build report with agent usage info
            agent_note = ""
            if ticker_info.get('agent_used'):
                agent_note = f"\n🤖 AI Agent: Auto-discovered company name for {ticker_info['ticker']}"
            elif ticker_info.get('agent_status'):
                # Show agent status even if lookup failed
                agent_note = f"\n⚠️ Agent lookup attempted: {ticker_info.get('agent_status')}"
            
            report = f"""
✓ Successfully mapped {len(rename_dict)} columns
✓ Confidence: {result.get('confidence', 'unknown')}
✓ Final dataset: {len(df_cleaned)} rows × {len(df_cleaned.columns)} columns
✓ Date range: {df_cleaned['date'].min()} to {df_cleaned['date'].max() if 'date' in df_cleaned.columns else 'N/A'}
✓ Ticker: {ticker_info['ticker']} - {ticker_info['company_name']}{agent_note}

Column Mappings:
{chr(10).join([f'  • {k} → {v}' for k, v in rename_dict.items()])}

Notes: {result.get('notes', 'N/A')}
"""
            
            return {
                'success': True,
                'cleaned_df': df_cleaned,
                'report': report,
                'mappings': mappings,
                'ticker': ticker_info['ticker'],
                'company_name': ticker_info['company_name'],
                'last_close': last_close,
                'last_date': last_date
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
