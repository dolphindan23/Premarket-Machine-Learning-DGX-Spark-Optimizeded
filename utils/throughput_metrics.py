"""
Throughput Metrics Module
Logs per-job speed metrics for training and debate phases.
Supports verification of DGX Spark optimizations.
"""

import time
import logging
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class TrainingMetrics:
    job_id: str
    symbol: str
    model_type: str
    backend: str = ''
    
    data_load_s: float = 0.0
    feature_compute_s: float = 0.0
    dataset_build_s: float = 0.0
    training_s: float = 0.0
    model_save_s: float = 0.0
    total_s: float = 0.0
    
    samples_count: int = 0
    batch_size: int = 0
    epochs_completed: int = 0
    samples_per_second: float = 0.0
    
    precision_policy: str = 'float32'
    xla_enabled: bool = False
    tfdata_enabled: bool = False
    batch_autotuned: bool = False
    selected_batch_size: Optional[int] = None
    
    started_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    completed_at: Optional[str] = None
    
    def compute_derived_metrics(self):
        if self.training_s > 0 and self.samples_count > 0 and self.epochs_completed > 0:
            total_samples = self.samples_count * self.epochs_completed
            self.samples_per_second = total_samples / self.training_s
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    def log_summary(self):
        self.compute_derived_metrics()
        logger.info(
            f"Training metrics [{self.job_id}]: "
            f"data={self.data_load_s:.1f}s, features={self.feature_compute_s:.1f}s, "
            f"train={self.training_s:.1f}s, total={self.total_s:.1f}s, "
            f"samples/s={self.samples_per_second:.1f}, batch={self.batch_size}, "
            f"precision={self.precision_policy}, xla={self.xla_enabled}"
        )


@dataclass
class DebateMetrics:
    job_id: str
    symbol: str
    model: str
    backend: str = ''
    
    thesis_bull_s: float = 0.0
    thesis_bear_s: float = 0.0
    critique_bull_s: float = 0.0
    critique_bear_s: float = 0.0
    judge_s: float = 0.0
    total_s: float = 0.0
    
    thesis_parallel: bool = False
    critique_parallel: bool = False
    fast_mode: bool = False
    rounds: int = 2
    
    tokens_thesis_bull: int = 0
    tokens_thesis_bear: int = 0
    tokens_critique_bull: int = 0
    tokens_critique_bear: int = 0
    tokens_judge: int = 0
    tokens_total: int = 0
    tokens_per_second: float = 0.0
    
    num_predict_thesis: int = 450
    num_predict_critique: int = 350
    num_predict_judge: int = 280
    num_ctx: int = 8192
    
    cache_hit: bool = False
    
    started_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    completed_at: Optional[str] = None
    
    def compute_derived_metrics(self):
        self.tokens_total = (
            self.tokens_thesis_bull + self.tokens_thesis_bear +
            self.tokens_critique_bull + self.tokens_critique_bear +
            self.tokens_judge
        )
        if self.total_s > 0 and self.tokens_total > 0:
            self.tokens_per_second = self.tokens_total / self.total_s
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    def log_summary(self):
        self.compute_derived_metrics()
        logger.info(
            f"Debate metrics [{self.job_id}]: "
            f"thesis_bull={self.thesis_bull_s:.1f}s, thesis_bear={self.thesis_bear_s:.1f}s, "
            f"critique_bull={self.critique_bull_s:.1f}s, critique_bear={self.critique_bear_s:.1f}s, "
            f"judge={self.judge_s:.1f}s, total={self.total_s:.1f}s, "
            f"tokens={self.tokens_total}, tok/s={self.tokens_per_second:.1f}, "
            f"model={self.model}, fast_mode={self.fast_mode}, cache_hit={self.cache_hit}"
        )


class MetricsCollector:
    def __init__(self):
        self.training_metrics: Dict[str, TrainingMetrics] = {}
        self.debate_metrics: Dict[str, DebateMetrics] = {}
    
    def start_training(
        self,
        job_id: str,
        symbol: str,
        model_type: str,
        backend: str = ''
    ) -> TrainingMetrics:
        metrics = TrainingMetrics(
            job_id=job_id,
            symbol=symbol,
            model_type=model_type,
            backend=backend
        )
        self.training_metrics[job_id] = metrics
        return metrics
    
    def finish_training(self, job_id: str):
        if job_id in self.training_metrics:
            metrics = self.training_metrics[job_id]
            metrics.completed_at = datetime.utcnow().isoformat()
            metrics.log_summary()
    
    def start_debate(
        self,
        job_id: str,
        symbol: str,
        model: str,
        backend: str = ''
    ) -> DebateMetrics:
        metrics = DebateMetrics(
            job_id=job_id,
            symbol=symbol,
            model=model,
            backend=backend
        )
        self.debate_metrics[job_id] = metrics
        return metrics
    
    def finish_debate(self, job_id: str):
        if job_id in self.debate_metrics:
            metrics = self.debate_metrics[job_id]
            metrics.completed_at = datetime.utcnow().isoformat()
            metrics.log_summary()
    
    def get_recent_training(self, limit: int = 10) -> List[Dict[str, Any]]:
        sorted_metrics = sorted(
            self.training_metrics.values(),
            key=lambda m: m.started_at,
            reverse=True
        )[:limit]
        return [m.to_dict() for m in sorted_metrics]
    
    def get_recent_debates(self, limit: int = 10) -> List[Dict[str, Any]]:
        sorted_metrics = sorted(
            self.debate_metrics.values(),
            key=lambda m: m.started_at,
            reverse=True
        )[:limit]
        return [m.to_dict() for m in sorted_metrics]


_default_collector: Optional[MetricsCollector] = None


def get_metrics_collector() -> MetricsCollector:
    global _default_collector
    if _default_collector is None:
        _default_collector = MetricsCollector()
    return _default_collector


class TrainingTimer:
    def __init__(self, metrics: TrainingMetrics):
        self.metrics = metrics
        self._phase_start = None
        self._phase_name = None
        self._total_start = time.time()
    
    def start_phase(self, phase: str):
        self._phase_name = phase
        self._phase_start = time.time()
    
    def end_phase(self):
        if self._phase_start and self._phase_name:
            elapsed = time.time() - self._phase_start
            if self._phase_name == 'data_load':
                self.metrics.data_load_s = elapsed
            elif self._phase_name == 'features':
                self.metrics.feature_compute_s = elapsed
            elif self._phase_name == 'dataset':
                self.metrics.dataset_build_s = elapsed
            elif self._phase_name == 'training':
                self.metrics.training_s = elapsed
            elif self._phase_name == 'save':
                self.metrics.model_save_s = elapsed
            self._phase_start = None
            self._phase_name = None
    
    def finish(self):
        self.metrics.total_s = time.time() - self._total_start
        self.metrics.compute_derived_metrics()


class DebateTimer:
    def __init__(self, metrics: DebateMetrics):
        self.metrics = metrics
        self._phase_start = None
        self._phase_name = None
        self._total_start = time.time()
    
    def start_phase(self, phase: str):
        self._phase_name = phase
        self._phase_start = time.time()
    
    def end_phase(self, tokens: int = 0):
        if self._phase_start and self._phase_name:
            elapsed = time.time() - self._phase_start
            if self._phase_name == 'thesis_bull':
                self.metrics.thesis_bull_s = elapsed
                self.metrics.tokens_thesis_bull = tokens
            elif self._phase_name == 'thesis_bear':
                self.metrics.thesis_bear_s = elapsed
                self.metrics.tokens_thesis_bear = tokens
            elif self._phase_name == 'critique_bull':
                self.metrics.critique_bull_s = elapsed
                self.metrics.tokens_critique_bull = tokens
            elif self._phase_name == 'critique_bear':
                self.metrics.critique_bear_s = elapsed
                self.metrics.tokens_critique_bear = tokens
            elif self._phase_name == 'judge':
                self.metrics.judge_s = elapsed
                self.metrics.tokens_judge = tokens
            self._phase_start = None
            self._phase_name = None
    
    def finish(self):
        self.metrics.total_s = time.time() - self._total_start
        self.metrics.compute_derived_metrics()
