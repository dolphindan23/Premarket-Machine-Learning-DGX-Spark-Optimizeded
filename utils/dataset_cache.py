"""
Dataset Cache Module
tf.data disk caching for pre-windowed sequences.
Caches preprocessed datasets keyed by ticker+lookback+feature_set_hash+scaler_hash.
"""

import hashlib
import json
import os
import shutil
import time
from typing import Optional, Dict, Any, Tuple
import logging

import numpy as np

from utils.pipeline_versions import get_cache_version_key, SCALER_VERSION, FEATURE_PIPELINE_VERSION

logger = logging.getLogger(__name__)

DATASET_CACHE = os.environ.get('DATASET_CACHE', 'none')
DATASET_CACHE_DIR = os.environ.get('DATASET_CACHE_DIR', 'data_cache/datasets')
DATASET_CACHE_TTL = int(os.environ.get('DATASET_CACHE_TTL', 86400))


def is_cache_enabled() -> bool:
    return DATASET_CACHE.lower() in ('disk', 'ram')


def get_cache_mode() -> str:
    return DATASET_CACHE.lower()


def compute_dataset_key(
    ticker: str,
    lookback: int,
    feature_columns: list,
    scaler_type: str,
    model_type: str
) -> str:
    feature_hash = hashlib.md5('|'.join(sorted(feature_columns)).encode()).hexdigest()[:8]
    version_key = get_cache_version_key()
    
    key_parts = [
        ticker.upper(),
        f"lb{lookback}",
        f"feat{feature_hash}",
        f"sc{scaler_type}",
        f"mt{model_type}",
        version_key
    ]
    return '_'.join(key_parts)


def _cache_dir_for_key(cache_key: str) -> str:
    return os.path.join(DATASET_CACHE_DIR, cache_key)


def _manifest_path(cache_key: str) -> str:
    return os.path.join(_cache_dir_for_key(cache_key), 'manifest.json')


class DatasetCacheEntry:
    def __init__(self, cache_key: str):
        self.cache_key = cache_key
        self.cache_dir = _cache_dir_for_key(cache_key)
        self._manifest: Optional[Dict[str, Any]] = None
    
    def exists(self) -> bool:
        manifest_path = _manifest_path(self.cache_key)
        if not os.path.exists(manifest_path):
            return False
        
        manifest = self._load_manifest()
        if manifest is None:
            return False
        
        created_at = manifest.get('created_at', 0)
        if time.time() - created_at > DATASET_CACHE_TTL:
            logger.debug(f"Cache expired: {self.cache_key}")
            self.invalidate()
            return False
        
        if manifest.get('scaler_version') != SCALER_VERSION:
            logger.debug(f"Cache version mismatch: {self.cache_key}")
            self.invalidate()
            return False
        
        return True
    
    def _load_manifest(self) -> Optional[Dict[str, Any]]:
        if self._manifest is not None:
            return self._manifest
        
        manifest_path = _manifest_path(self.cache_key)
        if not os.path.exists(manifest_path):
            return None
        
        try:
            with open(manifest_path, 'r') as f:
                self._manifest = json.load(f)
            return self._manifest
        except Exception as e:
            logger.warning(f"Failed to load manifest: {e}")
            return None
    
    def _save_manifest(self, manifest: Dict[str, Any]) -> None:
        os.makedirs(self.cache_dir, exist_ok=True)
        manifest_path = _manifest_path(self.cache_key)
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        self._manifest = manifest
    
    def load_arrays(self) -> Optional[Dict[str, np.ndarray]]:
        if not self.exists():
            return None
        
        try:
            manifest = self._load_manifest()
            arrays = {}
            
            for array_name in manifest.get('arrays', []):
                array_path = os.path.join(self.cache_dir, f"{array_name}.npy")
                if os.path.exists(array_path):
                    arrays[array_name] = np.load(array_path)
                else:
                    logger.warning(f"Missing array file: {array_path}")
                    return None
            
            logger.info(f"Cache hit: {self.cache_key}")
            return arrays
        except Exception as e:
            logger.warning(f"Failed to load cached arrays: {e}")
            return None
    
    def save_arrays(
        self,
        arrays: Dict[str, np.ndarray],
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        os.makedirs(self.cache_dir, exist_ok=True)
        
        array_names = []
        for name, arr in arrays.items():
            array_path = os.path.join(self.cache_dir, f"{name}.npy")
            np.save(array_path, arr)
            array_names.append(name)
        
        manifest = {
            'cache_key': self.cache_key,
            'created_at': time.time(),
            'scaler_version': SCALER_VERSION,
            'feature_pipeline_version': FEATURE_PIPELINE_VERSION,
            'arrays': array_names,
            'shapes': {name: list(arr.shape) for name, arr in arrays.items()},
            'dtypes': {name: str(arr.dtype) for name, arr in arrays.items()}
        }
        
        if metadata:
            manifest['metadata'] = metadata
        
        self._save_manifest(manifest)
        logger.info(f"Cache saved: {self.cache_key}")
    
    def invalidate(self) -> None:
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)
            logger.debug(f"Cache invalidated: {self.cache_key}")
        self._manifest = None
    
    def get_info(self) -> Optional[Dict[str, Any]]:
        manifest = self._load_manifest()
        if manifest is None:
            return None
        
        return {
            'cache_key': self.cache_key,
            'created_at': manifest.get('created_at'),
            'shapes': manifest.get('shapes', {}),
            'metadata': manifest.get('metadata', {})
        }


_ram_cache: Dict[str, Dict[str, np.ndarray]] = {}
RAM_CACHE_MAX_ENTRIES = int(os.environ.get('RAM_CACHE_MAX_ENTRIES', 10))


def get_cached_dataset(
    ticker: str,
    lookback: int,
    feature_columns: list,
    scaler_type: str,
    model_type: str
) -> Optional[Dict[str, np.ndarray]]:
    if not is_cache_enabled():
        logger.debug("Dataset cache disabled")
        return None
    
    cache_key = compute_dataset_key(ticker, lookback, feature_columns, scaler_type, model_type)
    
    mode = get_cache_mode()
    
    if mode == 'ram' and cache_key in _ram_cache:
        logger.info(f"RAM cache hit: {cache_key}")
        return _ram_cache[cache_key]
    
    if mode in ('disk', 'ram'):
        entry = DatasetCacheEntry(cache_key)
        arrays = entry.load_arrays()
        
        if arrays is not None and mode == 'ram':
            if len(_ram_cache) >= RAM_CACHE_MAX_ENTRIES:
                oldest_key = next(iter(_ram_cache))
                del _ram_cache[oldest_key]
            _ram_cache[cache_key] = arrays
        
        return arrays
    
    return None


def save_cached_dataset(
    ticker: str,
    lookback: int,
    feature_columns: list,
    scaler_type: str,
    model_type: str,
    arrays: Dict[str, np.ndarray],
    metadata: Optional[Dict[str, Any]] = None
) -> None:
    if not is_cache_enabled():
        return
    
    cache_key = compute_dataset_key(ticker, lookback, feature_columns, scaler_type, model_type)
    mode = get_cache_mode()
    
    if mode == 'ram':
        if len(_ram_cache) >= RAM_CACHE_MAX_ENTRIES:
            oldest_key = next(iter(_ram_cache))
            del _ram_cache[oldest_key]
        _ram_cache[cache_key] = arrays.copy()
        logger.info(f"RAM cache saved: {cache_key}")
    
    if mode == 'disk':
        entry = DatasetCacheEntry(cache_key)
        entry.save_arrays(arrays, metadata)


def clear_dataset_cache(ticker: Optional[str] = None) -> int:
    cleared = 0
    
    keys_to_remove = []
    for key in _ram_cache:
        if ticker is None or key.startswith(ticker.upper()):
            keys_to_remove.append(key)
    for key in keys_to_remove:
        del _ram_cache[key]
        cleared += 1
    
    if os.path.exists(DATASET_CACHE_DIR):
        for entry_name in os.listdir(DATASET_CACHE_DIR):
            if ticker is None or entry_name.startswith(ticker.upper()):
                entry_path = os.path.join(DATASET_CACHE_DIR, entry_name)
                if os.path.isdir(entry_path):
                    try:
                        shutil.rmtree(entry_path)
                        cleared += 1
                    except Exception:
                        pass
    
    return cleared


def get_cache_stats() -> Dict[str, Any]:
    stats = {
        'mode': get_cache_mode(),
        'enabled': is_cache_enabled(),
        'ram_entries': len(_ram_cache),
        'disk_entries': 0,
        'total_size_mb': 0
    }
    
    if os.path.exists(DATASET_CACHE_DIR):
        total_size = 0
        for entry_name in os.listdir(DATASET_CACHE_DIR):
            entry_path = os.path.join(DATASET_CACHE_DIR, entry_name)
            if os.path.isdir(entry_path):
                stats['disk_entries'] += 1
                for filename in os.listdir(entry_path):
                    file_path = os.path.join(entry_path, filename)
                    if os.path.isfile(file_path):
                        total_size += os.path.getsize(file_path)
        stats['total_size_mb'] = round(total_size / (1024 * 1024), 2)
    
    return stats
