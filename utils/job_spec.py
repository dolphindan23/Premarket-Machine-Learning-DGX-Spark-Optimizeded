"""
Unified Job Specification Module
Canonical schema for ML training and prediction jobs across the PreMarketML system.
"""

import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional, Dict, Any, List
from enum import Enum


class TaskType(str, Enum):
    PREDICTION_TRAIN = "prediction_train"
    BATCH_ANALYSIS = "batch_analysis"
    INFERENCE = "inference"
    INDICATOR_COMPUTE = "indicator_compute"


class BackendPreference(str, Enum):
    AUTO = "auto"
    DGX_LOCAL = "dgx_local"
    REMOTE = "remote"
    JETSON_THOR = "jetson_thor"


@dataclass
class OutputPaths:
    model_path: Optional[str] = None
    log_path: Optional[str] = None
    metrics_path: Optional[str] = None
    profile_path: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Optional[str]]:
        return asdict(self)


@dataclass
class JobSpec:
    job_id: str
    task_type: TaskType
    symbol: str
    model_type: str
    backend_preference: BackendPreference = BackendPreference.AUTO
    dataset_id: Optional[str] = None
    config: Dict[str, Any] = field(default_factory=dict)
    config_hash: Optional[str] = None
    output_paths: OutputPaths = field(default_factory=OutputPaths)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    priority: int = 0
    tags: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        if self.config_hash is None:
            self.config_hash = self._compute_config_hash()
    
    def _compute_config_hash(self) -> str:
        config_str = json.dumps(self.config, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:12]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'job_id': self.job_id,
            'task_type': self.task_type.value if isinstance(self.task_type, TaskType) else self.task_type,
            'symbol': self.symbol,
            'model_type': self.model_type,
            'backend_preference': self.backend_preference.value if isinstance(self.backend_preference, BackendPreference) else self.backend_preference,
            'dataset_id': self.dataset_id,
            'config': self.config,
            'config_hash': self.config_hash,
            'output_paths': self.output_paths.to_dict(),
            'created_at': self.created_at,
            'priority': self.priority,
            'tags': self.tags
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'JobSpec':
        task_type = data.get('task_type', TaskType.PREDICTION_TRAIN)
        if isinstance(task_type, str):
            task_type = TaskType(task_type)
        
        backend_preference = data.get('backend_preference', BackendPreference.AUTO)
        if isinstance(backend_preference, str):
            backend_preference = BackendPreference(backend_preference)
        
        output_paths_data = data.get('output_paths', {})
        output_paths = OutputPaths(**output_paths_data) if output_paths_data else OutputPaths()
        
        return cls(
            job_id=data['job_id'],
            task_type=task_type,
            symbol=data['symbol'],
            model_type=data['model_type'],
            backend_preference=backend_preference,
            dataset_id=data.get('dataset_id'),
            config=data.get('config', {}),
            config_hash=data.get('config_hash'),
            output_paths=output_paths,
            created_at=data.get('created_at', datetime.utcnow().isoformat()),
            priority=data.get('priority', 0),
            tags=data.get('tags', [])
        )
    
    @classmethod
    def from_prediction_job(cls, job: Dict[str, Any]) -> 'JobSpec':
        config = json.loads(job.get('config_json', '{}')) if isinstance(job.get('config_json'), str) else job.get('config_json', {})
        
        return cls(
            job_id=job['id'],
            task_type=TaskType.PREDICTION_TRAIN,
            symbol=job['symbol'],
            model_type=job['model_type'],
            backend_preference=BackendPreference.AUTO,
            config=config,
            created_at=job.get('created_at', datetime.utcnow().isoformat())
        )
    
    def generate_output_paths(self, base_dir: str = "models") -> OutputPaths:
        job_dir = os.path.join(base_dir, self.task_type.value, self.job_id)
        self.output_paths = OutputPaths(
            model_path=os.path.join(job_dir, f"{self.symbol}_{self.model_type}.keras"),
            log_path=os.path.join(job_dir, "training.log"),
            metrics_path=os.path.join(job_dir, "metrics.json"),
            profile_path=os.path.join(job_dir, "profile")
        )
        return self.output_paths


def create_prediction_job_spec(
    job_id: str,
    symbol: str,
    model_type: str,
    config: Dict[str, Any],
    backend: str = "auto"
) -> JobSpec:
    backend_pref = BackendPreference.AUTO
    if backend in ('dgx_local', 'dgx_spark'):
        backend_pref = BackendPreference.DGX_LOCAL
    elif backend in ('remote', 'gpu_server'):
        backend_pref = BackendPreference.REMOTE
    elif backend in ('thor', 'jetson', 'jetson_thor'):
        backend_pref = BackendPreference.JETSON_THOR
    
    spec = JobSpec(
        job_id=job_id,
        task_type=TaskType.PREDICTION_TRAIN,
        symbol=symbol.upper(),
        model_type=model_type,
        backend_preference=backend_pref,
        config=config
    )
    spec.generate_output_paths()
    return spec
