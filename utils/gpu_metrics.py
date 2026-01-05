"""
GPU and UMA Metrics Sampler
Real-time GPU utilization, memory, temperature, and UMA memory monitoring.
Stores metrics in job heartbeat records for observability.
"""

import os
import subprocess
import threading
import time
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, List, Callable
import logging

from utils.spark_memory_budget import get_memory_status

logger = logging.getLogger(__name__)

GPU_SAMPLE_INTERVAL = float(os.environ.get('GPU_SAMPLE_INTERVAL', 2.0))
ENABLE_GPU_METRICS = os.environ.get('ENABLE_GPU_METRICS', '1') == '1'


@dataclass
class GPUMetrics:
    gpu_index: int = 0
    name: str = ""
    utilization_pct: float = 0.0
    memory_used_mb: float = 0.0
    memory_total_mb: float = 0.0
    memory_pct: float = 0.0
    temperature_c: float = 0.0
    power_draw_w: float = 0.0
    power_limit_w: float = 0.0
    clock_speed_mhz: int = 0
    max_clock_speed_mhz: int = 0
    throttle_detected: bool = False
    timestamp: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SystemMetrics:
    gpu_metrics: List[GPUMetrics]
    uma_available_gb: float = 0.0
    uma_total_gb: float = 0.0
    uma_usage_pct: float = 0.0
    timestamp: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'gpu_metrics': [g.to_dict() for g in self.gpu_metrics],
            'uma_available_gb': self.uma_available_gb,
            'uma_total_gb': self.uma_total_gb,
            'uma_usage_pct': self.uma_usage_pct,
            'timestamp': self.timestamp
        }


def query_nvidia_smi() -> List[GPUMetrics]:
    metrics = []
    
    try:
        cmd = [
            'nvidia-smi',
            '--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.current.graphics,clocks.max.graphics',
            '--format=csv,noheader,nounits'
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        
        if result.returncode != 0:
            logger.debug("nvidia-smi query failed")
            return metrics
        
        now = time.time()
        for line in result.stdout.strip().split('\n'):
            if not line.strip():
                continue
            
            parts = [p.strip() for p in line.split(',')]
            if len(parts) < 10:
                continue
            
            try:
                gpu_index = int(parts[0])
                name = parts[1]
                util_pct = float(parts[2]) if parts[2] != '[N/A]' else 0.0
                mem_used = float(parts[3]) if parts[3] != '[N/A]' else 0.0
                mem_total = float(parts[4]) if parts[4] != '[N/A]' else 1.0
                temp = float(parts[5]) if parts[5] != '[N/A]' else 0.0
                power_draw = float(parts[6]) if parts[6] != '[N/A]' else 0.0
                power_limit = float(parts[7]) if parts[7] != '[N/A]' else 0.0
                clock_speed = int(float(parts[8])) if parts[8] != '[N/A]' else 0
                max_clock = int(float(parts[9])) if parts[9] != '[N/A]' else 0
                
                throttle_detected = False
                if max_clock > 0 and clock_speed < max_clock * 0.85:
                    throttle_detected = True
                if temp > 80:
                    throttle_detected = True
                
                gpu = GPUMetrics(
                    gpu_index=gpu_index,
                    name=name,
                    utilization_pct=util_pct,
                    memory_used_mb=mem_used,
                    memory_total_mb=mem_total,
                    memory_pct=(mem_used / mem_total * 100) if mem_total > 0 else 0,
                    temperature_c=temp,
                    power_draw_w=power_draw,
                    power_limit_w=power_limit,
                    clock_speed_mhz=clock_speed,
                    max_clock_speed_mhz=max_clock,
                    throttle_detected=throttle_detected,
                    timestamp=now
                )
                metrics.append(gpu)
            except (ValueError, IndexError) as e:
                logger.debug(f"Failed to parse GPU metrics line: {e}")
                continue
        
    except subprocess.TimeoutExpired:
        logger.warning("nvidia-smi query timed out")
    except FileNotFoundError:
        logger.debug("nvidia-smi not found")
    except Exception as e:
        logger.warning(f"GPU metrics query failed: {e}")
    
    return metrics


def get_system_metrics() -> SystemMetrics:
    gpu_metrics = query_nvidia_smi() if ENABLE_GPU_METRICS else []
    
    uma_status = get_memory_status()
    
    return SystemMetrics(
        gpu_metrics=gpu_metrics,
        uma_available_gb=uma_status.get('available_gb', 0.0),
        uma_total_gb=uma_status.get('total_gb', 0.0),
        uma_usage_pct=uma_status.get('usage_pct', 0.0),
        timestamp=time.time()
    )


def detect_thermal_throttling(metrics: List[GPUMetrics]) -> Dict[int, bool]:
    throttle_status = {}
    for gpu in metrics:
        throttle_status[gpu.gpu_index] = gpu.throttle_detected
    return throttle_status


class MetricsSampler:
    def __init__(
        self,
        sample_interval: Optional[float] = None,
        on_sample: Optional[Callable[[SystemMetrics], None]] = None,
        on_throttle: Optional[Callable[[int, GPUMetrics], None]] = None
    ):
        self.sample_interval = sample_interval or GPU_SAMPLE_INTERVAL
        self.on_sample = on_sample
        self.on_throttle = on_throttle
        
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._samples: List[SystemMetrics] = []
        self._max_samples = 1000
        self._lock = threading.Lock()
    
    def start(self) -> None:
        if self._running:
            return
        
        self._running = True
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        logger.info(f"Metrics sampler started (interval={self.sample_interval}s)")
    
    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("Metrics sampler stopped")
    
    def _sample_loop(self) -> None:
        while self._running:
            try:
                metrics = get_system_metrics()
                
                with self._lock:
                    self._samples.append(metrics)
                    if len(self._samples) > self._max_samples:
                        self._samples = self._samples[-self._max_samples:]
                
                if self.on_sample:
                    self.on_sample(metrics)
                
                if self.on_throttle:
                    for gpu in metrics.gpu_metrics:
                        if gpu.throttle_detected:
                            self.on_throttle(gpu.gpu_index, gpu)
                
            except Exception as e:
                logger.warning(f"Metrics sampling error: {e}")
            
            time.sleep(self.sample_interval)
    
    def get_latest(self) -> Optional[SystemMetrics]:
        with self._lock:
            return self._samples[-1] if self._samples else None
    
    def get_samples(self, count: int = 10) -> List[SystemMetrics]:
        with self._lock:
            return self._samples[-count:]
    
    def get_average(self, window_seconds: float = 60.0) -> Optional[Dict[str, float]]:
        now = time.time()
        cutoff = now - window_seconds
        
        with self._lock:
            recent = [s for s in self._samples if s.timestamp >= cutoff]
        
        if not recent:
            return None
        
        avg = {
            'gpu_utilization_pct': 0.0,
            'gpu_memory_pct': 0.0,
            'gpu_temperature_c': 0.0,
            'uma_usage_pct': 0.0,
            'sample_count': len(recent)
        }
        
        gpu_count = 0
        for sample in recent:
            avg['uma_usage_pct'] += sample.uma_usage_pct
            for gpu in sample.gpu_metrics:
                avg['gpu_utilization_pct'] += gpu.utilization_pct
                avg['gpu_memory_pct'] += gpu.memory_pct
                avg['gpu_temperature_c'] += gpu.temperature_c
                gpu_count += 1
        
        n = len(recent)
        avg['uma_usage_pct'] /= n
        if gpu_count > 0:
            avg['gpu_utilization_pct'] /= gpu_count
            avg['gpu_memory_pct'] /= gpu_count
            avg['gpu_temperature_c'] /= gpu_count
        
        return avg


_global_sampler: Optional[MetricsSampler] = None


def start_global_sampler(
    on_sample: Optional[Callable] = None,
    on_throttle: Optional[Callable] = None
) -> MetricsSampler:
    global _global_sampler
    if _global_sampler is None:
        _global_sampler = MetricsSampler(on_sample=on_sample, on_throttle=on_throttle)
        _global_sampler.start()
    return _global_sampler


def stop_global_sampler() -> None:
    global _global_sampler
    if _global_sampler:
        _global_sampler.stop()
        _global_sampler = None


def get_global_sampler() -> Optional[MetricsSampler]:
    return _global_sampler
