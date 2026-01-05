"""
OHLCV Data Validator
Provides robust validation for stock price data including:
- Minimum rows check (60 rows required for LSTM/technicals)
- Robust close column detection with multiple naming conventions
- OHLCV column normalization
"""

import pandas as pd
import logging
from typing import Optional, Tuple, List, Dict

logger = logging.getLogger(__name__)

# Minimum rows required for LSTM models and technical indicators
MIN_ROWS_REQUIRED = 60

# Close column name variants (priority order)
CLOSE_COLUMN_VARIANTS = [
    'close',
    'adj_close', 
    'adj close',
    'adjusted_close',
    'adjusted close',
    'close_price',
    'closeprice',
    '4. close',
    '4._close',
    '4.close',
]

# Open column variants
OPEN_COLUMN_VARIANTS = [
    'open',
    '1. open',
    '1._open',
    '1.open',
    'open_price',
]

# High column variants
HIGH_COLUMN_VARIANTS = [
    'high',
    '2. high',
    '2._high', 
    '2.high',
    'high_price',
]

# Low column variants
LOW_COLUMN_VARIANTS = [
    'low',
    '3. low',
    '3._low',
    '3.low',
    'low_price',
]

# Volume column variants
VOLUME_COLUMN_VARIANTS = [
    'volume',
    '5. volume',
    '5._volume',
    '5.volume',
    'vol',
]

# Date column variants
DATE_COLUMN_VARIANTS = [
    'date',
    'datetime',
    'timestamp',
    'time',
    'index',
]


def _normalize_column_name(col: str) -> str:
    """Normalize column name for comparison."""
    return str(col).lower().strip().replace(' ', '_').replace('.', '_')


def _find_column(df: pd.DataFrame, variants: List[str]) -> Optional[str]:
    """
    Find a column in the DataFrame matching any of the variants.
    Returns the original column name if found, None otherwise.
    """
    # Build lookup dict: normalized_name -> original_name
    col_map = {_normalize_column_name(c): c for c in df.columns}
    
    for variant in variants:
        normalized = _normalize_column_name(variant)
        if normalized in col_map:
            return col_map[normalized]
    
    # Fallback: partial match for special cases
    for col in df.columns:
        col_lower = str(col).lower().strip()
        for variant in variants:
            if variant in col_lower:
                return col
    
    return None


def pick_close_column(df: pd.DataFrame) -> Optional[str]:
    """
    Find the close price column in a DataFrame.
    
    Supports various naming conventions:
    - close, Close, CLOSE
    - adj_close, Adj Close, adjusted_close
    - close_price, 4. close (AlphaVantage format)
    
    Returns:
        Original column name if found, None otherwise.
    """
    return _find_column(df, CLOSE_COLUMN_VARIANTS)


def pick_ohlcv_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """
    Find all OHLCV columns in a DataFrame.
    
    Returns:
        Dict mapping standard names to original column names:
        {'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volume': 'Volume'}
    """
    return {
        'open': _find_column(df, OPEN_COLUMN_VARIANTS),
        'high': _find_column(df, HIGH_COLUMN_VARIANTS),
        'low': _find_column(df, LOW_COLUMN_VARIANTS),
        'close': _find_column(df, CLOSE_COLUMN_VARIANTS),
        'volume': _find_column(df, VOLUME_COLUMN_VARIANTS),
    }


def pick_date_column(df: pd.DataFrame) -> Optional[str]:
    """Find the date column in a DataFrame."""
    # First check index
    if isinstance(df.index, pd.DatetimeIndex):
        return None  # Date is in index
    
    # Check for datetime index name
    if df.index.name and 'date' in str(df.index.name).lower():
        return None
    
    return _find_column(df, DATE_COLUMN_VARIANTS)


class OHLCVValidationResult:
    """Result of OHLCV validation."""
    
    def __init__(self):
        self.is_valid = False
        self.row_count = 0
        self.has_close = False
        self.close_column = None
        self.ohlcv_columns = {}
        self.date_column = None
        self.errors: List[str] = []
        self.warnings: List[str] = []
    
    def __bool__(self):
        return self.is_valid
    
    def __repr__(self):
        return f"OHLCVValidationResult(valid={self.is_valid}, rows={self.row_count}, close={self.close_column})"


def validate_ohlcv(df: pd.DataFrame, min_rows: int = MIN_ROWS_REQUIRED) -> OHLCVValidationResult:
    """
    Validate a DataFrame has valid OHLCV data for ML models.
    
    Requirements:
    - At least min_rows rows (default 60 for LSTM/technicals)
    - Must have a close price column
    - Close column must have numeric data
    
    Args:
        df: DataFrame to validate
        min_rows: Minimum number of rows required (default 60)
    
    Returns:
        OHLCVValidationResult with validation status and detected columns
    """
    result = OHLCVValidationResult()
    
    if df is None or df.empty:
        result.errors.append("DataFrame is None or empty")
        return result
    
    result.row_count = len(df)
    
    # Check minimum rows
    if result.row_count < min_rows:
        result.errors.append(
            f"Insufficient data: {result.row_count} rows, need at least {min_rows} for LSTM/technicals"
        )
    
    # Find OHLCV columns
    result.ohlcv_columns = pick_ohlcv_columns(df)
    result.close_column = result.ohlcv_columns.get('close')
    result.date_column = pick_date_column(df)
    
    # Check for close column
    if result.close_column:
        result.has_close = True
        
        # Verify close column is numeric
        try:
            close_data = pd.to_numeric(df[result.close_column], errors='coerce')
            null_count = close_data.isna().sum()
            if null_count > 0:
                result.warnings.append(f"Close column has {null_count} non-numeric values")
            if null_count == len(close_data):
                result.errors.append("Close column has no valid numeric values")
                result.has_close = False
        except Exception as e:
            result.errors.append(f"Error validating close column: {e}")
            result.has_close = False
    else:
        result.errors.append(
            f"No close price column found. Available columns: {list(df.columns)}"
        )
    
    # Check for other OHLCV columns (warnings only)
    for col_type in ['open', 'high', 'low', 'volume']:
        if not result.ohlcv_columns.get(col_type):
            result.warnings.append(f"Missing {col_type} column - some features may be unavailable")
    
    # Set overall validity
    result.is_valid = len(result.errors) == 0 and result.has_close and result.row_count >= min_rows
    
    return result


def normalize_ohlcv_dataframe(df: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], OHLCVValidationResult]:
    """
    Normalize a DataFrame to have standard OHLCV column names.
    
    Returns a new DataFrame with columns renamed to:
    - date (or DatetimeIndex)
    - open, high, low, close, volume
    
    Args:
        df: Input DataFrame with various column naming conventions
    
    Returns:
        Tuple of (normalized_df, validation_result)
        normalized_df is None if validation fails
    """
    result = validate_ohlcv(df)
    
    if not result.is_valid:
        logger.warning(f"OHLCV validation failed: {result.errors}")
        return None, result
    
    # Create copy for normalization
    normalized = df.copy()
    
    # Rename columns to standard names
    rename_map = {}
    for std_name, orig_name in result.ohlcv_columns.items():
        if orig_name and orig_name != std_name:
            rename_map[orig_name] = std_name
    
    if result.date_column and result.date_column != 'date':
        rename_map[result.date_column] = 'date'
    
    if rename_map:
        normalized = normalized.rename(columns=rename_map)
    
    # Ensure date column or index
    if 'date' in normalized.columns:
        try:
            normalized['date'] = pd.to_datetime(normalized['date'])
        except Exception as e:
            logger.warning(f"Could not parse date column: {e}")
    
    # Ensure close is numeric
    if 'close' in normalized.columns:
        normalized['close'] = pd.to_numeric(normalized['close'], errors='coerce')
    
    # Keep only relevant columns
    keep_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
    available_cols = [c for c in keep_cols if c in normalized.columns]
    normalized = normalized[available_cols]
    
    logger.info(f"Normalized OHLCV data: {len(normalized)} rows, columns: {list(normalized.columns)}")
    
    return normalized, result


def is_valid_for_lstm(df: pd.DataFrame, min_rows: int = MIN_ROWS_REQUIRED) -> bool:
    """
    Quick check if DataFrame is valid for LSTM models.
    
    Args:
        df: DataFrame to check
        min_rows: Minimum rows required
    
    Returns:
        True if valid, False otherwise
    """
    result = validate_ohlcv(df, min_rows)
    return result.is_valid
