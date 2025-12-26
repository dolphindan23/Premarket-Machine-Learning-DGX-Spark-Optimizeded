"""
Debate Cache Module
Caches debate outputs with safe keys including evidence_hash, prompt_version, and config_hash.
Supports invalidation on schema version bumps.
"""

import hashlib
import json
import os
import time
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

DEBATE_CACHE_DIR = os.environ.get('DEBATE_CACHE_DIR', 'data_cache/debates')
DEBATE_CACHE_TTL = int(os.environ.get('DEBATE_CACHE_TTL', 86400 * 7))
DEBATE_CACHE_ENABLED = os.environ.get('DEBATE_CACHE_ENABLED', '1') == '1'


@dataclass
class DebateCacheKey:
    symbol: str
    evidence_hash: str
    prompt_version: str
    config_hash: str
    model: str
    fast_mode: bool
    
    def to_string(self) -> str:
        key_parts = {
            'symbol': self.symbol.upper(),
            'evidence_hash': self.evidence_hash,
            'prompt_version': self.prompt_version,
            'config_hash': self.config_hash,
            'model': self.model,
            'fast_mode': self.fast_mode
        }
        key_str = json.dumps(key_parts, sort_keys=True)
        return hashlib.sha256(key_str.encode()).hexdigest()[:32]
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DebateCacheEntry:
    key: DebateCacheKey
    bull_reports: list
    bear_reports: list
    timings: Optional[Dict[str, Any]] = None
    created_at: float = 0.0
    expires_at: float = 0.0
    version: str = "1.0.0"
    
    def is_expired(self) -> bool:
        return time.time() > self.expires_at
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'key': self.key.to_dict(),
            'bull_reports': self.bull_reports,
            'bear_reports': self.bear_reports,
            'timings': self.timings,
            'created_at': self.created_at,
            'expires_at': self.expires_at,
            'version': self.version
        }


class DebateCache:
    def __init__(self, cache_dir: Optional[str] = None, ttl: int = DEBATE_CACHE_TTL):
        self.cache_dir = Path(cache_dir or DEBATE_CACHE_DIR)
        self.ttl = ttl
        self.enabled = DEBATE_CACHE_ENABLED
        self._memory_cache: Dict[str, DebateCacheEntry] = {}
        
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_cache_path(self, key_str: str) -> Path:
        return self.cache_dir / f"{key_str}.json"
    
    def get(self, key: DebateCacheKey) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        
        key_str = key.to_string()
        
        if key_str in self._memory_cache:
            entry = self._memory_cache[key_str]
            if not entry.is_expired():
                logger.debug(f"Debate cache hit (memory): {key.symbol}")
                return {
                    'bull_reports': entry.bull_reports,
                    'bear_reports': entry.bear_reports,
                    'timings': entry.timings,
                    'cached': True,
                    'cache_age_s': time.time() - entry.created_at
                }
            else:
                del self._memory_cache[key_str]
        
        cache_path = self._get_cache_path(key_str)
        if cache_path.exists():
            try:
                with open(cache_path, 'r') as f:
                    data = json.load(f)
                
                if data.get('expires_at', 0) > time.time():
                    logger.debug(f"Debate cache hit (disk): {key.symbol}")
                    return {
                        'bull_reports': data['bull_reports'],
                        'bear_reports': data['bear_reports'],
                        'timings': data.get('timings'),
                        'cached': True,
                        'cache_age_s': time.time() - data.get('created_at', 0)
                    }
                else:
                    cache_path.unlink()
                    logger.debug(f"Debate cache expired: {key.symbol}")
            except Exception as e:
                logger.warning(f"Failed to read debate cache: {e}")
        
        return None
    
    def set(
        self,
        key: DebateCacheKey,
        bull_reports: list,
        bear_reports: list,
        timings: Optional[Dict[str, Any]] = None
    ):
        if not self.enabled:
            return
        
        key_str = key.to_string()
        now = time.time()
        
        serializable_bull = []
        for report in bull_reports:
            if hasattr(report, 'to_dict'):
                serializable_bull.append(report.to_dict())
            elif hasattr(report, '__dict__'):
                serializable_bull.append(self._serialize_report(report))
            else:
                serializable_bull.append(report)
        
        serializable_bear = []
        for report in bear_reports:
            if hasattr(report, 'to_dict'):
                serializable_bear.append(report.to_dict())
            elif hasattr(report, '__dict__'):
                serializable_bear.append(self._serialize_report(report))
            else:
                serializable_bear.append(report)
        
        entry = DebateCacheEntry(
            key=key,
            bull_reports=serializable_bull,
            bear_reports=serializable_bear,
            timings=timings,
            created_at=now,
            expires_at=now + self.ttl
        )
        
        self._memory_cache[key_str] = entry
        
        try:
            cache_path = self._get_cache_path(key_str)
            with open(cache_path, 'w') as f:
                json.dump(entry.to_dict(), f)
            logger.debug(f"Debate cached: {key.symbol} -> {key_str[:8]}...")
        except Exception as e:
            logger.warning(f"Failed to write debate cache: {e}")
    
    def _serialize_report(self, report) -> Dict[str, Any]:
        result = {}
        for attr in ['agent_name', 'agent_type', 'symbol', 'analysis', 
                     'confidence', 'key_points', 'metrics', 'recommendation',
                     'latency_ms', 'model_used']:
            if hasattr(report, attr):
                val = getattr(report, attr)
                if hasattr(val, 'isoformat'):
                    val = val.isoformat()
                result[attr] = val
        return result
    
    def invalidate(self, symbol: Optional[str] = None):
        if symbol:
            keys_to_remove = [
                k for k, v in self._memory_cache.items()
                if v.key.symbol.upper() == symbol.upper()
            ]
            for k in keys_to_remove:
                del self._memory_cache[k]
            
            for cache_file in self.cache_dir.glob("*.json"):
                try:
                    with open(cache_file, 'r') as f:
                        data = json.load(f)
                    if data.get('key', {}).get('symbol', '').upper() == symbol.upper():
                        cache_file.unlink()
                except Exception:
                    pass
        else:
            self._memory_cache.clear()
            for cache_file in self.cache_dir.glob("*.json"):
                try:
                    cache_file.unlink()
                except Exception:
                    pass
        
        logger.info(f"Debate cache invalidated: {symbol or 'all'}")
    
    def invalidate_by_version(self, prompt_version: str):
        keys_to_remove = [
            k for k, v in self._memory_cache.items()
            if v.key.prompt_version != prompt_version
        ]
        for k in keys_to_remove:
            del self._memory_cache[k]
        
        for cache_file in self.cache_dir.glob("*.json"):
            try:
                with open(cache_file, 'r') as f:
                    data = json.load(f)
                if data.get('key', {}).get('prompt_version') != prompt_version:
                    cache_file.unlink()
            except Exception:
                pass
        
        logger.info(f"Invalidated debate caches with old prompt versions (keeping {prompt_version})")
    
    def get_stats(self) -> Dict[str, Any]:
        memory_count = len(self._memory_cache)
        disk_count = len(list(self.cache_dir.glob("*.json"))) if self.cache_dir.exists() else 0
        
        return {
            'enabled': self.enabled,
            'memory_entries': memory_count,
            'disk_entries': disk_count,
            'ttl_seconds': self.ttl,
            'cache_dir': str(self.cache_dir)
        }


_default_cache: Optional[DebateCache] = None


def get_debate_cache() -> DebateCache:
    global _default_cache
    if _default_cache is None:
        _default_cache = DebateCache()
    return _default_cache


def create_cache_key(
    symbol: str,
    evidence_hash: str,
    debate_config: Any
) -> DebateCacheKey:
    if hasattr(debate_config, 'prompt_version'):
        prompt_version = debate_config.prompt_version
    else:
        prompt_version = debate_config.get('prompt_version', '1.0.0')
    
    if hasattr(debate_config, 'compute_config_hash'):
        config_hash = debate_config.compute_config_hash()
    else:
        config_hash = hashlib.sha256(
            json.dumps(debate_config, sort_keys=True, default=str).encode()
        ).hexdigest()[:12]
    
    if hasattr(debate_config, 'model_primary'):
        model = debate_config.model_primary
    else:
        model = debate_config.get('model_primary', 'unknown')
    
    if hasattr(debate_config, 'fast_mode'):
        fast_mode = debate_config.fast_mode
    else:
        fast_mode = debate_config.get('fast_mode', False)
    
    return DebateCacheKey(
        symbol=symbol.upper(),
        evidence_hash=evidence_hash,
        prompt_version=prompt_version,
        config_hash=config_hash,
        model=model,
        fast_mode=fast_mode
    )
