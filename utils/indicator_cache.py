"""
Indicator Caching Module
Per-ticker/run caching for technical indicators to avoid recomputation across batch runs.
Includes version-based cache invalidation and Parquet storage for computed indicators.
"""

import hashlib
import json
import os
import time
from typing import Optional, Dict, Any, Tuple, List
from functools import lru_cache
import logging

import pandas as pd

from utils.pipeline_versions import INDICATOR_VERSION, get_cache_version_key

logger = logging.getLogger(__name__)

INDICATOR_CACHE_DIR = os.environ.get('INDICATOR_CACHE_DIR', '/tmp/indicator_cache')
INDICATOR_CACHE_TTL = int(os.environ.get('INDICATOR_CACHE_TTL', 3600))

_memory_cache: Dict[str, Tuple[float, Any]] = {}


def _cache_key(ticker: str, data_hash: str, indicator_name: str) -> str:
    version_key = get_cache_version_key()
    return f"{ticker.upper()}_{indicator_name}_{data_hash}_{version_key}"


def _compute_data_hash(df_shape: Tuple[int, int], date_range: Tuple[str, str]) -> str:
    hash_input = f"{df_shape[0]}_{df_shape[1]}_{date_range[0]}_{date_range[1]}"
    return hashlib.md5(hash_input.encode()).hexdigest()[:10]


def get_cached_indicator(
    ticker: str,
    df_shape: Tuple[int, int],
    date_range: Tuple[str, str],
    indicator_name: str
) -> Optional[Any]:
    data_hash = _compute_data_hash(df_shape, date_range)
    key = _cache_key(ticker, data_hash, indicator_name)
    
    if key in _memory_cache:
        cached_time, value = _memory_cache[key]
        if time.time() - cached_time < INDICATOR_CACHE_TTL:
            logger.debug(f"Cache hit (memory): {key}")
            return value
        else:
            del _memory_cache[key]
    
    cache_file = os.path.join(INDICATOR_CACHE_DIR, f"{key}.json")
    if os.path.exists(cache_file):
        try:
            file_age = time.time() - os.path.getmtime(cache_file)
            if file_age < INDICATOR_CACHE_TTL:
                with open(cache_file, 'r') as f:
                    value = json.load(f)
                _memory_cache[key] = (time.time(), value)
                logger.debug(f"Cache hit (disk): {key}")
                return value
            else:
                os.remove(cache_file)
        except Exception as e:
            logger.warning(f"Error reading cache file {cache_file}: {e}")
    
    return None


def set_cached_indicator(
    ticker: str,
    df_shape: Tuple[int, int],
    date_range: Tuple[str, str],
    indicator_name: str,
    value: Any
) -> None:
    data_hash = _compute_data_hash(df_shape, date_range)
    key = _cache_key(ticker, data_hash, indicator_name)
    
    _memory_cache[key] = (time.time(), value)
    
    try:
        os.makedirs(INDICATOR_CACHE_DIR, exist_ok=True)
        cache_file = os.path.join(INDICATOR_CACHE_DIR, f"{key}.json")
        with open(cache_file, 'w') as f:
            json.dump(value, f)
        logger.debug(f"Cache set: {key}")
    except Exception as e:
        logger.warning(f"Error writing cache file: {e}")


def clear_cache(ticker: Optional[str] = None) -> int:
    cleared = 0
    
    keys_to_remove = []
    for key in _memory_cache:
        if ticker is None or key.startswith(ticker.upper()):
            keys_to_remove.append(key)
    for key in keys_to_remove:
        del _memory_cache[key]
        cleared += 1
    
    if os.path.exists(INDICATOR_CACHE_DIR):
        for filename in os.listdir(INDICATOR_CACHE_DIR):
            if ticker is None or filename.startswith(ticker.upper()):
                try:
                    os.remove(os.path.join(INDICATOR_CACHE_DIR, filename))
                    cleared += 1
                except Exception:
                    pass
    
    return cleared


def cached_indicator(indicator_name: str):
    def decorator(func):
        def wrapper(ticker: str, df, *args, **kwargs):
            if hasattr(df, 'shape') and hasattr(df, 'index'):
                try:
                    date_range = (str(df.index[0]), str(df.index[-1]))
                    cached = get_cached_indicator(ticker, df.shape, date_range, indicator_name)
                    if cached is not None:
                        return cached
                except Exception:
                    pass
            
            result = func(ticker, df, *args, **kwargs)
            
            if hasattr(df, 'shape') and hasattr(df, 'index'):
                try:
                    date_range = (str(df.index[0]), str(df.index[-1]))
                    if isinstance(result, (dict, list, float, int, str, bool)):
                        set_cached_indicator(ticker, df.shape, date_range, indicator_name, result)
                except Exception:
                    pass
            
            return result
        return wrapper
    return decorator


class IndicatorParquetCache:
    def __init__(self, ticker: str, base_dir: Optional[str] = None):
        from utils.artifact_layout import TICKERS_CACHE_DIR
        self.ticker = ticker.upper()
        self.base_dir = base_dir or TICKERS_CACHE_DIR
        self.ticker_dir = os.path.join(self.base_dir, self.ticker)
    
    def _manifest_path(self) -> str:
        return os.path.join(self.ticker_dir, 'indicators_manifest.json')
    
    def _parquet_path(self) -> str:
        return os.path.join(self.ticker_dir, 'indicators.parquet')
    
    def get_manifest(self) -> Optional[Dict[str, Any]]:
        path = self._manifest_path()
        if not os.path.exists(path):
            return None
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except Exception:
            return None
    
    def is_valid(self, data_hash: str) -> bool:
        manifest = self.get_manifest()
        if manifest is None:
            return False
        if manifest.get('indicator_version') != INDICATOR_VERSION:
            logger.debug(f"Indicator cache invalid: version mismatch")
            return False
        if manifest.get('data_hash') != data_hash:
            logger.debug(f"Indicator cache invalid: data hash mismatch")
            return False
        if not os.path.exists(self._parquet_path()):
            return False
        return True
    
    def load(self) -> Optional[pd.DataFrame]:
        path = self._parquet_path()
        if not os.path.exists(path):
            return None
        try:
            df = pd.read_parquet(path)
            logger.info(f"Loaded cached indicators for {self.ticker}")
            return df
        except Exception as e:
            logger.warning(f"Failed to load indicator cache: {e}")
            return None
    
    def save(self, df: pd.DataFrame, data_hash: str, columns: List[str]) -> None:
        os.makedirs(self.ticker_dir, exist_ok=True)
        
        df.to_parquet(self._parquet_path(), engine='pyarrow', compression='snappy')
        
        manifest = {
            'ticker': self.ticker,
            'indicator_version': INDICATOR_VERSION,
            'data_hash': data_hash,
            'columns': columns,
            'row_count': len(df),
            'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        }
        with open(self._manifest_path(), 'w') as f:
            json.dump(manifest, f, indent=2)
        
        logger.info(f"Saved indicator cache for {self.ticker}: {len(columns)} indicators")
    
    def invalidate(self) -> None:
        for path in [self._manifest_path(), self._parquet_path()]:
            if os.path.exists(path):
                os.remove(path)
        logger.info(f"Invalidated indicator cache for {self.ticker}")


def get_or_compute_indicators(
    ticker: str,
    df: pd.DataFrame,
    compute_fn,
    force_recompute: bool = False
) -> pd.DataFrame:
    if len(df) == 0:
        return df
    
    data_hash = hashlib.md5(
        f"{len(df)}_{df.index[0]}_{df.index[-1]}_{df['close'].iloc[-1]}".encode()
    ).hexdigest()[:12]
    
    cache = IndicatorParquetCache(ticker)
    
    if not force_recompute and cache.is_valid(data_hash):
        cached_df = cache.load()
        if cached_df is not None:
            return cached_df
    
    result_df = compute_fn(df)
    
    cache.save(result_df, data_hash, list(result_df.columns))
    
    return result_df
