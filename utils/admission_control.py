"""
Admission Control Module
Pre-flight checks before training jobs: UMA memory, GPU token, disk space.
Prevents thrash loops and resource exhaustion.
Extended with DGX training/debate concurrency controls.
"""

import os
import shutil
import asyncio
import threading
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, Callable
import logging

from utils.spark_memory_budget import check_memory_available, wait_for_memory, get_memory_status
from utils.job_state_machine import JobState

logger = logging.getLogger(__name__)

MIN_DISK_SPACE_GB = float(os.environ.get('MIN_DISK_SPACE_GB', 5.0))
MEMORY_THRESHOLD_GB = float(os.environ.get('MEMORY_THRESHOLD_GB', 8.0))
ADMISSION_RETRY_DELAY = float(os.environ.get('ADMISSION_RETRY_DELAY', 5.0))
ADMISSION_MAX_RETRIES = int(os.environ.get('ADMISSION_MAX_RETRIES', 60))

TRAIN_MAX_CONCURRENCY = int(os.environ.get('TRAIN_MAX_CONCURRENCY', 1))
DEBATE_MAX_CONCURRENCY = int(os.environ.get('DEBATE_MAX_CONCURRENCY', 2))
DEBATE_MAX_DURING_TRAINING = int(os.environ.get('DEBATE_MAX_DURING_TRAINING', 1))
FORCE_FAST_MODE_DURING_TRAINING = os.environ.get('FORCE_FAST_MODE_DURING_TRAINING', '1') == '1'

_training_semaphore = threading.Semaphore(TRAIN_MAX_CONCURRENCY)
_debate_semaphore = threading.Semaphore(DEBATE_MAX_CONCURRENCY)
_active_training_jobs = 0
_training_lock = threading.Lock()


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


def check_resource_semaphore(semaphore) -> bool:
    if semaphore is None:
        return True
    
    try:
        if hasattr(semaphore, '_value'):
            return semaphore._value > 0
        return True
    except Exception:
        return True


check_gpu_semaphore = check_resource_semaphore


async def acquire_resource_semaphore(semaphore, timeout: float = 60.0) -> bool:
    if semaphore is None:
        return True
    
    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=timeout)
        return True
    except asyncio.TimeoutError:
        logger.warning("Resource semaphore acquisition timed out")
        return False
    except Exception as e:
        logger.warning(f"Resource semaphore acquisition failed: {e}")
        return False


acquire_gpu_semaphore = acquire_resource_semaphore


def run_admission_checks(
    job_id: str,
    memory_threshold_gb: Optional[float] = None,
    disk_threshold_gb: Optional[float] = None,
    resource_semaphore=None,
    update_stage_fn: Optional[Callable] = None,
    gpu_semaphore=None
) -> AdmissionResult:
    import time
    start_time = time.time()
    
    effective_semaphore = resource_semaphore if resource_semaphore is not None else gpu_semaphore
    effective_memory_threshold = memory_threshold_gb if memory_threshold_gb is not None else MEMORY_THRESHOLD_GB
    
    if update_stage_fn:
        update_stage_fn(job_id, JobState.WAITING_FOR_MEMORY.value)
    
    memory_ok, memory_available = wait_for_memory(
        threshold_gb=effective_memory_threshold,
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
    
    resource_ok = check_resource_semaphore(effective_semaphore)
    if not resource_ok:
        return AdmissionResult(
            admitted=False,
            reason="Resource not available",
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
    resource_semaphore=None,
    update_stage_fn: Optional[Callable] = None,
    max_retries: Optional[int] = None,
    gpu_semaphore=None
) -> AdmissionResult:
    import time
    start_time = time.time()
    max_retries = max_retries or ADMISSION_MAX_RETRIES
    effective_semaphore = resource_semaphore if resource_semaphore is not None else gpu_semaphore
    effective_memory_threshold = memory_threshold_gb if memory_threshold_gb is not None else MEMORY_THRESHOLD_GB
    
    if update_stage_fn:
        update_stage_fn(job_id, JobState.WAITING_FOR_MEMORY.value)
    
    memory_ok, memory_available = check_memory_available(effective_memory_threshold)
    retries = 0
    while not memory_ok and retries < max_retries:
        await asyncio.sleep(ADMISSION_RETRY_DELAY)
        memory_ok, memory_available = check_memory_available(effective_memory_threshold)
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
    
    resource_ok = await acquire_resource_semaphore(effective_semaphore)
    if not resource_ok:
        return AdmissionResult(
            admitted=False,
            reason="Resource semaphore timeout",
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


def is_training_active() -> bool:
    global _active_training_jobs
    with _training_lock:
        return _active_training_jobs > 0


def get_active_training_count() -> int:
    global _active_training_jobs
    with _training_lock:
        return _active_training_jobs


def acquire_training_slot(timeout: float = 0) -> bool:
    global _active_training_jobs
    acquired = _training_semaphore.acquire(blocking=timeout > 0, timeout=timeout if timeout > 0 else None)
    if acquired:
        with _training_lock:
            _active_training_jobs += 1
        logger.info(f"Training slot acquired, active={_active_training_jobs}")
    return acquired


def release_training_slot():
    global _active_training_jobs
    with _training_lock:
        _active_training_jobs = max(0, _active_training_jobs - 1)
    _training_semaphore.release()
    logger.info(f"Training slot released, active={_active_training_jobs}")


def acquire_debate_slot(timeout: float = 0) -> bool:
    if is_training_active() and FORCE_FAST_MODE_DURING_TRAINING:
        logger.info("Training active - debate will use fast mode (bypassing semaphore)")
        return True
    
    acquired = _debate_semaphore.acquire(blocking=timeout > 0, timeout=timeout if timeout > 0 else None)
    if acquired:
        logger.debug("Debate slot acquired")
    return acquired


def release_debate_slot():
    _debate_semaphore.release()
    logger.debug("Debate slot released")


def should_use_fast_mode() -> bool:
    return FORCE_FAST_MODE_DURING_TRAINING and is_training_active()


@dataclass
class DebateAdmissionResult:
    admitted: bool
    fast_mode_required: bool = False
    reason: Optional[str] = None
    wait_time_s: float = 0.0


def admit_debate_job(job_id: str, timeout: float = 30.0) -> DebateAdmissionResult:
    import time
    start_time = time.time()
    
    fast_mode_required = should_use_fast_mode()
    
    if fast_mode_required:
        logger.info(f"Debate {job_id} admitted with fast_mode (training active)")
        return DebateAdmissionResult(
            admitted=True,
            fast_mode_required=True,
            reason="Training active - using fast mode",
            wait_time_s=time.time() - start_time
        )
    
    if acquire_debate_slot(timeout=timeout):
        return DebateAdmissionResult(
            admitted=True,
            fast_mode_required=False,
            wait_time_s=time.time() - start_time
        )
    else:
        return DebateAdmissionResult(
            admitted=False,
            reason="Debate concurrency limit reached",
            wait_time_s=time.time() - start_time
        )


class TrainingSlotContext:
    def __enter__(self):
        acquire_training_slot(timeout=300)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        release_training_slot()
        return False


class DebateSlotContext:
    def __init__(self):
        self.fast_mode_required = False
    
    def __enter__(self):
        self.fast_mode_required = should_use_fast_mode()
        if not self.fast_mode_required:
            acquire_debate_slot(timeout=60)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.fast_mode_required:
            release_debate_slot()
        return False


def get_concurrency_status() -> Dict[str, Any]:
    return {
        'training': {
            'active': get_active_training_count(),
            'max': TRAIN_MAX_CONCURRENCY,
            'available': TRAIN_MAX_CONCURRENCY - get_active_training_count()
        },
        'debate': {
            'max': DEBATE_MAX_CONCURRENCY,
            'max_during_training': DEBATE_MAX_DURING_TRAINING,
            'force_fast_mode': FORCE_FAST_MODE_DURING_TRAINING,
            'training_active': is_training_active()
        }
    }
