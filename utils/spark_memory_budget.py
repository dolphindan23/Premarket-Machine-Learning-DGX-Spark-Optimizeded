"""
UMA Memory Guard Module
Monitors available memory on DGX Spark and delays jobs if below threshold.
Reads from /proc/meminfo to determine available memory.
"""

import os
import logging
import time
from typing import Tuple, Optional

logger = logging.getLogger(__name__)

MEMORY_THRESHOLD_GB = float(os.environ.get('MEMORY_THRESHOLD_GB', 8.0))
MEMORY_CHECK_INTERVAL = float(os.environ.get('MEMORY_CHECK_INTERVAL', 5.0))
MAX_MEMORY_WAIT_TIME = float(os.environ.get('MAX_MEMORY_WAIT_TIME', 300.0))


def read_meminfo() -> dict:
    meminfo = {}
    try:
        with open('/proc/meminfo', 'r') as f:
            for line in f:
                parts = line.split(':')
                if len(parts) == 2:
                    key = parts[0].strip()
                    value = parts[1].strip().split()[0]
                    meminfo[key] = int(value)
    except Exception as e:
        logger.warning(f"Could not read /proc/meminfo: {e}")
    return meminfo


def get_available_memory_gb() -> float:
    meminfo = read_meminfo()
    mem_available_kb = meminfo.get('MemAvailable', meminfo.get('MemFree', 0))
    return mem_available_kb / (1024 * 1024)


def get_memory_status() -> dict:
    meminfo = read_meminfo()
    total_gb = meminfo.get('MemTotal', 0) / (1024 * 1024)
    available_gb = meminfo.get('MemAvailable', meminfo.get('MemFree', 0)) / (1024 * 1024)
    used_gb = total_gb - available_gb
    
    return {
        'total_gb': round(total_gb, 2),
        'available_gb': round(available_gb, 2),
        'used_gb': round(used_gb, 2),
        'usage_pct': round((used_gb / total_gb * 100) if total_gb > 0 else 0, 1),
        'threshold_gb': MEMORY_THRESHOLD_GB,
        'can_proceed': available_gb >= MEMORY_THRESHOLD_GB
    }


def check_memory_available(threshold_gb: Optional[float] = None) -> Tuple[bool, float]:
    threshold = threshold_gb or MEMORY_THRESHOLD_GB
    available = get_available_memory_gb()
    return available >= threshold, available


def wait_for_memory(
    threshold_gb: Optional[float] = None,
    max_wait_seconds: Optional[float] = None,
    update_stage_fn=None,
    job_id: Optional[str] = None
) -> Tuple[bool, float]:
    threshold = threshold_gb or MEMORY_THRESHOLD_GB
    max_wait = max_wait_seconds or MAX_MEMORY_WAIT_TIME
    
    start_time = time.time()
    waited = False
    
    while True:
        can_proceed, available = check_memory_available(threshold)
        
        if can_proceed:
            if waited:
                logger.info(f"Memory available ({available:.1f}GB >= {threshold:.1f}GB), proceeding")
            return True, available
        
        elapsed = time.time() - start_time
        if elapsed >= max_wait:
            logger.warning(f"Memory wait timeout after {elapsed:.1f}s (available: {available:.1f}GB)")
            return False, available
        
        if not waited:
            logger.info(f"Waiting for memory: {available:.1f}GB < {threshold:.1f}GB threshold")
            waited = True
            if update_stage_fn and job_id:
                try:
                    update_stage_fn(job_id, 'waiting_for_memory')
                except Exception:
                    pass
        
        time.sleep(MEMORY_CHECK_INTERVAL)


def estimate_job_memory_gb(
    model_type: str,
    batch_size: int,
    sequence_length: int = 60,
    feature_count: int = 50
) -> float:
    base_memory = {
        'lstm': 1.5,
        'gru': 1.2,
        'conv1d_lstm': 2.0,
        'xgboost': 0.8,
        'random_forest': 1.0,
        'transformer': 2.5,
        'ensemble': 4.0
    }
    
    base = base_memory.get(model_type.lower(), 1.5)
    batch_factor = (batch_size / 256) * 0.5
    sequence_factor = (sequence_length / 60) * 0.3
    feature_factor = (feature_count / 50) * 0.2
    
    return round(base + batch_factor + sequence_factor + feature_factor, 2)
