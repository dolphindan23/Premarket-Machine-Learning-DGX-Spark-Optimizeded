"""
Data Format Handler
Parquet-first data format with automatic CSV to Parquet conversion.
"""

import hashlib
import os
from datetime import datetime
from typing import Optional, Tuple, Dict, Any, List
import logging

import pandas as pd

from utils.artifact_layout import TickerCache
from utils.pipeline_versions import DATA_FORMAT_VERSION

logger = logging.getLogger(__name__)

DATA_FORMAT = os.environ.get('DATA_FORMAT', 'parquet')
PREMARKETML_DGX_ONLY = os.environ.get('PREMARKETML_DGX_ONLY', '0') == '1'

CANONICAL_COLUMNS = ['date', 'open', 'high', 'low', 'close', 'volume']
OHLCV_COLUMNS = ['open', 'high', 'low', 'close', 'volume']


def get_data_format() -> str:
    if PREMARKETML_DGX_ONLY:
        return 'parquet'
    return DATA_FORMAT.lower()


def compute_data_hash(df: pd.DataFrame) -> str:
    hash_input = f"{len(df)}_{df.index[0]}_{df.index[-1]}_{df['close'].iloc[-1]}"
    return hashlib.md5(hash_input.encode()).hexdigest()[:12]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.lower().str.strip()
    
    column_map = {
        'datetime': 'date',
        'timestamp': 'date',
        'time': 'date',
        'adj close': 'adj_close',
        'adjusted close': 'adj_close',
        'vol': 'volume'
    }
    df.rename(columns=column_map, inplace=True)
    
    if 'date' in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)
    
    df.index.name = 'date'
    
    return df


def validate_ohlcv(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    errors = []
    
    for col in OHLCV_COLUMNS:
        if col not in df.columns:
            errors.append(f"Missing required column: {col}")
    
    if not isinstance(df.index, pd.DatetimeIndex):
        errors.append("Index must be DatetimeIndex")
    
    if len(df) == 0:
        errors.append("DataFrame is empty")
    
    return len(errors) == 0, errors


def read_csv_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df = normalize_columns(df)
    
    valid, errors = validate_ohlcv(df)
    if not valid:
        logger.warning(f"CSV validation warnings: {errors}")
    
    return df


def read_parquet_data(file_path: str) -> pd.DataFrame:
    df = pd.read_parquet(file_path)
    
    if not isinstance(df.index, pd.DatetimeIndex):
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
    
    return df


def write_parquet_data(df: pd.DataFrame, file_path: str) -> None:
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    df.to_parquet(file_path, engine='pyarrow', compression='snappy')
    logger.debug(f"Wrote Parquet: {file_path} ({len(df)} rows)")


def convert_csv_to_parquet(csv_path: str, parquet_path: Optional[str] = None) -> str:
    if parquet_path is None:
        parquet_path = csv_path.rsplit('.', 1)[0] + '.parquet'
    
    df = read_csv_data(csv_path)
    write_parquet_data(df, parquet_path)
    
    logger.info(f"Converted CSV to Parquet: {csv_path} -> {parquet_path}")
    return parquet_path


def load_ticker_data(
    ticker: str,
    data_source: str = "cache",
    interval: str = "1d",
    lookback_days: int = 365,
    force_refresh: bool = False
) -> Optional[pd.DataFrame]:
    cache = TickerCache(ticker)
    target_format = get_data_format()
    
    if not force_refresh and cache.is_cache_valid(data_source, interval, lookback_days):
        parquet_path = cache.raw_data_path('parquet')
        if os.path.exists(parquet_path):
            logger.info(f"Cache hit (parquet): {ticker}")
            return read_parquet_data(parquet_path)
        
        csv_path = cache.raw_data_path('csv')
        if os.path.exists(csv_path):
            if target_format == 'parquet':
                logger.info(f"Converting cached CSV to Parquet: {ticker}")
                convert_csv_to_parquet(csv_path, parquet_path)
                return read_parquet_data(parquet_path)
            else:
                logger.info(f"Cache hit (csv): {ticker}")
                return read_csv_data(csv_path)
    
    return None


def save_ticker_data(
    ticker: str,
    df: pd.DataFrame,
    data_source: str,
    interval: str = "1d",
    lookback_days: int = 365
) -> str:
    df = normalize_columns(df)
    valid, errors = validate_ohlcv(df)
    if not valid:
        logger.warning(f"Data validation warnings for {ticker}: {errors}")
    
    cache = TickerCache(ticker)
    cache.ensure_dir()
    
    target_format = get_data_format()
    
    if target_format == 'parquet':
        file_path = cache.raw_data_path('parquet')
        write_parquet_data(df, file_path)
    else:
        file_path = cache.raw_data_path('csv')
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        df.to_csv(file_path)
    
    date_range = None
    if len(df) > 0:
        date_range = {
            'start': str(df.index[0]),
            'end': str(df.index[-1])
        }
    
    cache.update_manifest(
        data_source=data_source,
        interval=interval,
        lookback_days=lookback_days,
        row_count=len(df),
        date_range=date_range,
        columns=list(df.columns),
        data_hash=compute_data_hash(df)
    )
    
    logger.info(f"Saved ticker data: {ticker} ({len(df)} rows, format={target_format})")
    return file_path


def ensure_parquet_format(ticker: str) -> Optional[str]:
    cache = TickerCache(ticker)
    
    parquet_path = cache.raw_data_path('parquet')
    if os.path.exists(parquet_path):
        return parquet_path
    
    csv_path = cache.raw_data_path('csv')
    if os.path.exists(csv_path):
        return convert_csv_to_parquet(csv_path, parquet_path)
    
    return None


def get_cached_tickers() -> List[Dict[str, Any]]:
    from utils.artifact_layout import TICKERS_CACHE_DIR
    
    tickers = []
    if not os.path.exists(TICKERS_CACHE_DIR):
        return tickers
    
    for ticker_name in os.listdir(TICKERS_CACHE_DIR):
        ticker_dir = os.path.join(TICKERS_CACHE_DIR, ticker_name)
        if os.path.isdir(ticker_dir):
            cache = TickerCache(ticker_name)
            manifest = cache.manifest
            
            has_parquet = os.path.exists(cache.raw_data_path('parquet'))
            has_csv = os.path.exists(cache.raw_data_path('csv'))
            
            tickers.append({
                'ticker': ticker_name,
                'has_parquet': has_parquet,
                'has_csv': has_csv,
                'manifest': manifest.to_dict() if manifest else None,
                'valid': cache.is_cache_valid(
                    manifest.data_source if manifest else '',
                    manifest.interval if manifest else '',
                    manifest.lookback_days if manifest else 0
                ) if manifest else False
            })
    
    return tickers


def migrate_csv_to_parquet(dry_run: bool = True) -> Dict[str, Any]:
    tickers = get_cached_tickers()
    results = {
        'total': len(tickers),
        'converted': 0,
        'already_parquet': 0,
        'failed': 0,
        'details': []
    }
    
    for t in tickers:
        ticker = t['ticker']
        if t['has_parquet']:
            results['already_parquet'] += 1
            results['details'].append({'ticker': ticker, 'status': 'already_parquet'})
        elif t['has_csv']:
            if dry_run:
                results['details'].append({'ticker': ticker, 'status': 'would_convert'})
            else:
                try:
                    ensure_parquet_format(ticker)
                    results['converted'] += 1
                    results['details'].append({'ticker': ticker, 'status': 'converted'})
                except Exception as e:
                    results['failed'] += 1
                    results['details'].append({'ticker': ticker, 'status': 'failed', 'error': str(e)})
        else:
            results['details'].append({'ticker': ticker, 'status': 'no_data'})
    
    return results
