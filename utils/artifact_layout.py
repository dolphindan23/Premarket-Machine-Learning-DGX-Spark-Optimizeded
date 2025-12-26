"""
Canonical Artifact Layout
Unified structure for all run artifacts: raw data, features, datasets, models, and metrics.
Each run gets an immutable directory: runs/{run_id}/
"""

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional, Dict, Any, List
import logging

from utils.pipeline_versions import get_all_versions, versions_match

logger = logging.getLogger(__name__)

RUNS_BASE_DIR = os.environ.get('RUNS_BASE_DIR', 'runs')
TICKERS_CACHE_DIR = os.environ.get('TICKERS_CACHE_DIR', 'data_cache/tickers')


@dataclass
class RunManifest:
    run_id: str
    symbol: str
    model_type: str
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    completed_at: Optional[str] = None
    status: str = "created"
    data_source: Optional[str] = None
    data_interval: Optional[str] = None
    lookback_days: Optional[int] = None
    feature_set: Optional[List[str]] = None
    versions: Dict[str, str] = field(default_factory=get_all_versions)
    config_hash: Optional[str] = None
    data_hash: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    timings: Dict[str, float] = field(default_factory=dict)
    paths: Dict[str, str] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'RunManifest':
        return cls(**data)
    
    def save(self, run_dir: str) -> None:
        manifest_path = os.path.join(run_dir, 'manifest.json')
        with open(manifest_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.debug(f"Saved manifest: {manifest_path}")
    
    @classmethod
    def load(cls, run_dir: str) -> Optional['RunManifest']:
        manifest_path = os.path.join(run_dir, 'manifest.json')
        if not os.path.exists(manifest_path):
            return None
        try:
            with open(manifest_path, 'r') as f:
                data = json.load(f)
            return cls.from_dict(data)
        except Exception as e:
            logger.warning(f"Failed to load manifest from {manifest_path}: {e}")
            return None


@dataclass
class TickerCacheManifest:
    ticker: str
    data_source: str
    interval: str
    lookback_days: int
    fetched_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    versions: Dict[str, str] = field(default_factory=get_all_versions)
    data_hash: Optional[str] = None
    row_count: int = 0
    date_range: Optional[Dict[str, str]] = None
    columns: Optional[List[str]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TickerCacheManifest':
        return cls(**data)
    
    def is_valid(self) -> bool:
        return versions_match(self.versions)
    
    def save(self, ticker_dir: str) -> None:
        manifest_path = os.path.join(ticker_dir, 'cache_manifest.json')
        with open(manifest_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, ticker_dir: str) -> Optional['TickerCacheManifest']:
        manifest_path = os.path.join(ticker_dir, 'cache_manifest.json')
        if not os.path.exists(manifest_path):
            return None
        try:
            with open(manifest_path, 'r') as f:
                data = json.load(f)
            return cls.from_dict(data)
        except Exception as e:
            logger.warning(f"Failed to load ticker manifest from {manifest_path}: {e}")
            return None


class RunArtifacts:
    def __init__(self, run_id: str, symbol: str, model_type: str, base_dir: Optional[str] = None):
        self.run_id = run_id
        self.symbol = symbol.upper()
        self.model_type = model_type
        self.base_dir = base_dir or RUNS_BASE_DIR
        self.run_dir = os.path.join(self.base_dir, run_id)
        
        self.raw_dir = os.path.join(self.run_dir, 'raw')
        self.features_dir = os.path.join(self.run_dir, 'features')
        self.datasets_dir = os.path.join(self.run_dir, 'datasets')
        self.models_dir = os.path.join(self.run_dir, 'models')
        self.metrics_dir = os.path.join(self.run_dir, 'metrics')
        
        self._manifest: Optional[RunManifest] = None
    
    def create(self) -> 'RunArtifacts':
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.features_dir, exist_ok=True)
        os.makedirs(self.datasets_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.metrics_dir, exist_ok=True)
        
        self._manifest = RunManifest(
            run_id=self.run_id,
            symbol=self.symbol,
            model_type=self.model_type
        )
        self._manifest.paths = {
            'raw': self.raw_dir,
            'features': self.features_dir,
            'datasets': self.datasets_dir,
            'models': self.models_dir,
            'metrics': self.metrics_dir
        }
        self._manifest.save(self.run_dir)
        logger.info(f"Created run artifacts: {self.run_dir}")
        return self
    
    def exists(self) -> bool:
        return os.path.exists(self.run_dir) and os.path.exists(os.path.join(self.run_dir, 'manifest.json'))
    
    @property
    def manifest(self) -> Optional[RunManifest]:
        if self._manifest is None:
            self._manifest = RunManifest.load(self.run_dir)
        return self._manifest
    
    def update_manifest(self, **kwargs) -> None:
        if self._manifest is None:
            self._manifest = self.manifest
        if self._manifest:
            for key, value in kwargs.items():
                if hasattr(self._manifest, key):
                    setattr(self._manifest, key, value)
            self._manifest.save(self.run_dir)
    
    def raw_data_path(self, filename: Optional[str] = None) -> str:
        if filename is None:
            filename = f"{self.symbol}_raw.parquet"
        return os.path.join(self.raw_dir, filename)
    
    def features_path(self, filename: Optional[str] = None) -> str:
        if filename is None:
            filename = f"{self.symbol}_features.parquet"
        return os.path.join(self.features_dir, filename)
    
    def dataset_path(self, split: str = "train") -> str:
        return os.path.join(self.datasets_dir, f"{split}_dataset")
    
    def model_path(self, suffix: str = "") -> str:
        name = f"{self.symbol}_{self.model_type}{suffix}.keras"
        return os.path.join(self.models_dir, name)
    
    def checkpoint_path(self) -> str:
        return os.path.join(self.models_dir, "checkpoint.keras")
    
    def best_weights_path(self) -> str:
        return os.path.join(self.models_dir, "best_weights.keras")
    
    def metrics_path(self, filename: str = "training_metrics.json") -> str:
        return os.path.join(self.metrics_dir, filename)
    
    def timings_path(self) -> str:
        return os.path.join(self.metrics_dir, "timings.json")
    
    def profile_dir(self) -> str:
        return os.path.join(self.metrics_dir, "profile")
    
    def save_metrics(self, metrics: Dict[str, Any], filename: str = "training_metrics.json") -> None:
        path = self.metrics_path(filename)
        with open(path, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.debug(f"Saved metrics: {path}")
    
    def save_timings(self, timings: Dict[str, float]) -> None:
        path = self.timings_path()
        with open(path, 'w') as f:
            json.dump(timings, f, indent=2)
        if self._manifest:
            self._manifest.timings = timings
            self._manifest.save(self.run_dir)
    
    def cleanup(self) -> None:
        if os.path.exists(self.run_dir):
            shutil.rmtree(self.run_dir)
            logger.info(f"Cleaned up run artifacts: {self.run_dir}")


class TickerCache:
    def __init__(self, ticker: str, base_dir: Optional[str] = None):
        self.ticker = ticker.upper()
        self.base_dir = base_dir or TICKERS_CACHE_DIR
        self.ticker_dir = os.path.join(self.base_dir, self.ticker)
        self._manifest: Optional[TickerCacheManifest] = None
    
    def ensure_dir(self) -> str:
        os.makedirs(self.ticker_dir, exist_ok=True)
        return self.ticker_dir
    
    def exists(self) -> bool:
        return os.path.exists(self.ticker_dir)
    
    @property
    def manifest(self) -> Optional[TickerCacheManifest]:
        if self._manifest is None:
            self._manifest = TickerCacheManifest.load(self.ticker_dir)
        return self._manifest
    
    def is_cache_valid(self, data_source: str, interval: str, lookback_days: int) -> bool:
        manifest = self.manifest
        if manifest is None:
            return False
        if not manifest.is_valid():
            logger.info(f"Cache invalid for {self.ticker}: version mismatch")
            return False
        if manifest.data_source != data_source:
            return False
        if manifest.interval != interval:
            return False
        if manifest.lookback_days < lookback_days:
            return False
        return True
    
    def raw_data_path(self, format: str = "parquet") -> str:
        return os.path.join(self.ticker_dir, f"raw.{format}")
    
    def indicators_path(self) -> str:
        return os.path.join(self.ticker_dir, "indicators.parquet")
    
    def update_manifest(
        self,
        data_source: str,
        interval: str,
        lookback_days: int,
        row_count: int = 0,
        date_range: Optional[Dict[str, str]] = None,
        columns: Optional[List[str]] = None,
        data_hash: Optional[str] = None
    ) -> TickerCacheManifest:
        self.ensure_dir()
        self._manifest = TickerCacheManifest(
            ticker=self.ticker,
            data_source=data_source,
            interval=interval,
            lookback_days=lookback_days,
            row_count=row_count,
            date_range=date_range,
            columns=columns,
            data_hash=data_hash
        )
        self._manifest.save(self.ticker_dir)
        return self._manifest
    
    def invalidate(self) -> None:
        manifest_path = os.path.join(self.ticker_dir, 'cache_manifest.json')
        if os.path.exists(manifest_path):
            os.remove(manifest_path)
        self._manifest = None
        logger.info(f"Invalidated cache for {self.ticker}")
    
    def cleanup(self) -> None:
        if os.path.exists(self.ticker_dir):
            shutil.rmtree(self.ticker_dir)
            logger.info(f"Cleaned up ticker cache: {self.ticker_dir}")


def get_run_artifacts(run_id: str, symbol: str, model_type: str) -> RunArtifacts:
    return RunArtifacts(run_id, symbol, model_type)


def create_run_artifacts(run_id: str, symbol: str, model_type: str) -> RunArtifacts:
    artifacts = RunArtifacts(run_id, symbol, model_type)
    return artifacts.create()


def get_ticker_cache(ticker: str) -> TickerCache:
    return TickerCache(ticker)


def list_runs(base_dir: Optional[str] = None, symbol: Optional[str] = None, status: Optional[str] = None) -> List[RunManifest]:
    base_dir = base_dir or RUNS_BASE_DIR
    runs = []
    if not os.path.exists(base_dir):
        return runs
    
    for run_id in os.listdir(base_dir):
        run_dir = os.path.join(base_dir, run_id)
        if os.path.isdir(run_dir):
            manifest = RunManifest.load(run_dir)
            if manifest:
                if symbol and manifest.symbol.upper() != symbol.upper():
                    continue
                if status and manifest.status != status:
                    continue
                runs.append(manifest)
    
    runs.sort(key=lambda m: m.created_at, reverse=True)
    return runs


def cleanup_old_runs(max_age_days: int = 7, max_count: int = 100, base_dir: Optional[str] = None) -> int:
    base_dir = base_dir or RUNS_BASE_DIR
    runs = list_runs(base_dir)
    cleaned = 0
    
    now = datetime.utcnow()
    for manifest in runs[max_count:]:
        try:
            created = datetime.fromisoformat(manifest.created_at.replace('Z', '+00:00').replace('+00:00', ''))
            age_days = (now - created).days
            if age_days > max_age_days:
                run_dir = os.path.join(base_dir, manifest.run_id)
                if os.path.exists(run_dir):
                    shutil.rmtree(run_dir)
                    cleaned += 1
        except Exception as e:
            logger.warning(f"Failed to cleanup run {manifest.run_id}: {e}")
    
    return cleaned
