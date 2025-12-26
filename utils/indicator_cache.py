"""
Indicator Caching Module
Per-ticker/run caching for technical indicators to avoid recomputation across batch runs.
"""

import hashlib
import json
import os
import time
from typing import Optional, Dict, Any, Tuple
from functools import lru_cache
import logging

logger = logging.getLogger(__name__)

INDICATOR_CACHE_DIR = os.environ.get('INDICATOR_CACHE_DIR', '/tmp/indicator_cache')
INDICATOR_CACHE_TTL = int(os.environ.get('INDICATOR_CACHE_TTL', 3600))

_memory_cache: Dict[str, Tuple[float, Any]] = {}


def _cache_key(ticker: str, data_hash: str, indicator_name: str) -> str:
    return f"{ticker.upper()}_{indicator_name}_{data_hash}"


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
