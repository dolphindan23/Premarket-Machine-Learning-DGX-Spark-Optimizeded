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
    
    def clean_csv(self, df):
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
            
            report = f"""
✓ Successfully mapped {len(rename_dict)} columns
✓ Confidence: {result.get('confidence', 'unknown')}
✓ Final dataset: {len(df_cleaned)} rows × {len(df_cleaned.columns)} columns
✓ Date range: {df_cleaned['date'].min()} to {df_cleaned['date'].max() if 'date' in df_cleaned.columns else 'N/A'}

Column Mappings:
{chr(10).join([f'  • {k} → {v}' for k, v in rename_dict.items()])}

Notes: {result.get('notes', 'N/A')}
"""
            
            return {
                'success': True,
                'cleaned_df': df_cleaned,
                'report': report,
                'mappings': mappings
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
