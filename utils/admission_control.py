"""
Admission Control Module
Pre-flight checks before training jobs: UMA memory, GPU token, disk space.
Prevents thrash loops and resource exhaustion.
"""

import os
import shutil
import asyncio
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, Callable
import logging

from utils.spark_memory_budget import check_memory_available, wait_for_memory, get_memory_status
from utils.job_state_machine import JobState

logger = logging.getLogger(__name__)

MIN_DISK_SPACE_GB = float(os.environ.get('MIN_DISK_SPACE_GB', 5.0))
ADMISSION_RETRY_DELAY = float(os.environ.get('ADMISSION_RETRY_DELAY', 5.0))
ADMISSION_MAX_RETRIES = int(os.environ.get('ADMISSION_MAX_RETRIES', 60))


@dataclass
class AdmissionResult:
    admitted: bool
    reason: Optional[str] = None
    memory_available_gb: float = 0.0
    disk_available_gb: float = 0.0
    gpu_available: bool = False
    wait_time_s: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'admitted': self.admitted,
            'reason': self.reason,
            'memory_available_gb': self.memory_available_gb,
            'disk_available_gb': self.disk_available_gb,
            'gpu_available': self.gpu_available,
            'wait_time_s': self.wait_time_s
        }


def check_disk_space(min_gb: Optional[float] = None) -> Tuple[bool, float]:
    min_gb = min_gb or MIN_DISK_SPACE_GB
    
    try:
        stat = shutil.disk_usage('/')
        available_gb = stat.free / (1024 ** 3)
        return available_gb >= min_gb, available_gb
    except Exception as e:
        logger.warning(f"Failed to check disk space: {e}")
        return True, 0.0


def check_gpu_semaphore(semaphore) -> bool:
    if semaphore is None:
        return True
    
    try:
        if hasattr(semaphore, '_value'):
            return semaphore._value > 0
        return True
    except Exception:
        return True


async def acquire_gpu_semaphore(semaphore, timeout: float = 60.0) -> bool:
    if semaphore is None:
        return True
    
    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=timeout)
        return True
    except asyncio.TimeoutError:
        logger.warning("GPU semaphore acquisition timed out")
        return False
    except Exception as e:
        logger.warning(f"GPU semaphore acquisition failed: {e}")
        return False


def run_admission_checks(
    job_id: str,
    memory_threshold_gb: Optional[float] = None,
    disk_threshold_gb: Optional[float] = None,
    gpu_semaphore=None,
    update_stage_fn: Optional[Callable] = None
) -> AdmissionResult:
    import time
    start_time = time.time()
    
    if update_stage_fn:
        update_stage_fn(job_id, JobState.WAITING_FOR_MEMORY.value)
    
    memory_ok, memory_available = wait_for_memory(
        threshold_gb=memory_threshold_gb,
        job_id=job_id,
        update_stage_fn=update_stage_fn
    )
    
    if not memory_ok:
        return AdmissionResult(
            admitted=False,
            reason=f"Insufficient memory: {memory_available:.1f}GB available",
            memory_available_gb=memory_available,
            wait_time_s=time.time() - start_time
        )
    
    if update_stage_fn:
        update_stage_fn(job_id, JobState.WAITING_FOR_GPU.value)
    
    gpu_ok = check_gpu_semaphore(gpu_semaphore)
    if not gpu_ok:
        return AdmissionResult(
            admitted=False,
            reason="GPU not available",
            memory_available_gb=memory_available,
            gpu_available=False,
            wait_time_s=time.time() - start_time
        )
    
    disk_ok, disk_available = check_disk_space(disk_threshold_gb)
    if not disk_ok:
        return AdmissionResult(
            admitted=False,
            reason=f"Insufficient disk space: {disk_available:.1f}GB available",
            memory_available_gb=memory_available,
            disk_available_gb=disk_available,
            gpu_available=True,
            wait_time_s=time.time() - start_time
        )
    
    if update_stage_fn:
        update_stage_fn(job_id, JobState.ADMITTED.value)
    
    return AdmissionResult(
        admitted=True,
        memory_available_gb=memory_available,
        disk_available_gb=disk_available,
        gpu_available=True,
        wait_time_s=time.time() - start_time
    )


async def run_admission_checks_async(
    job_id: str,
    memory_threshold_gb: Optional[float] = None,
    disk_threshold_gb: Optional[float] = None,
    gpu_semaphore=None,
    update_stage_fn: Optional[Callable] = None,
    max_retries: Optional[int] = None
) -> AdmissionResult:
    import time
    start_time = time.time()
    max_retries = max_retries or ADMISSION_MAX_RETRIES
    
    if update_stage_fn:
        update_stage_fn(job_id, JobState.WAITING_FOR_MEMORY.value)
    
    memory_ok, memory_available = check_memory_available(memory_threshold_gb)
    retries = 0
    while not memory_ok and retries < max_retries:
        await asyncio.sleep(ADMISSION_RETRY_DELAY)
        memory_ok, memory_available = check_memory_available(memory_threshold_gb)
        retries += 1
    
    if not memory_ok:
        return AdmissionResult(
            admitted=False,
            reason=f"Memory timeout after {retries} retries: {memory_available:.1f}GB",
            memory_available_gb=memory_available,
            wait_time_s=time.time() - start_time
        )
    
    if update_stage_fn:
        update_stage_fn(job_id, JobState.WAITING_FOR_GPU.value)
    
    gpu_ok = await acquire_gpu_semaphore(gpu_semaphore)
    if not gpu_ok:
        return AdmissionResult(
            admitted=False,
            reason="GPU semaphore timeout",
            memory_available_gb=memory_available,
            gpu_available=False,
            wait_time_s=time.time() - start_time
        )
    
    disk_ok, disk_available = check_disk_space(disk_threshold_gb)
    if not disk_ok:
        return AdmissionResult(
            admitted=False,
            reason=f"Insufficient disk: {disk_available:.1f}GB",
            memory_available_gb=memory_available,
            disk_available_gb=disk_available,
            gpu_available=True,
            wait_time_s=time.time() - start_time
        )
    
    if update_stage_fn:
        update_stage_fn(job_id, JobState.ADMITTED.value)
    
    return AdmissionResult(
        admitted=True,
        memory_available_gb=memory_available,
        disk_available_gb=disk_available,
        gpu_available=True,
        wait_time_s=time.time() - start_time
    )


def get_system_resources() -> Dict[str, Any]:
    memory_status = get_memory_status()
    disk_ok, disk_gb = check_disk_space()
    
    return {
        'memory': memory_status,
        'disk': {
            'available_gb': disk_gb,
            'sufficient': disk_ok,
            'threshold_gb': MIN_DISK_SPACE_GB
        }
    }
