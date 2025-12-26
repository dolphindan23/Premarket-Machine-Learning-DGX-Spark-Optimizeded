"""
Job Lifecycle State Machine
Standardized job states with transition validation.
States: queued, admitted, running, retrying, paused, canceled, failed, succeeded, stalled
"""

import os
import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional, Dict, Any, List, Set
import logging

logger = logging.getLogger(__name__)

STALL_TIMEOUT = int(os.environ.get('STALL_TIMEOUT', 300))


class JobState(str, Enum):
    QUEUED = "queued"
    ADMITTED = "admitted"
    RUNNING = "running"
    RETRYING = "retrying"
    PAUSED = "paused"
    CANCELED = "canceled"
    FAILED = "failed"
    SUCCEEDED = "succeeded"
    STALLED = "stalled"
    WAITING_FOR_MEMORY = "waiting_for_memory"
    WAITING_FOR_GPU = "waiting_for_gpu"
    FETCHING_DATA = "fetching_data"
    PREPARING_DATA = "preparing_data"
    TRAINING = "training"
    SAVING_MODEL = "saving_model"


TERMINAL_STATES: Set[JobState] = {
    JobState.CANCELED,
    JobState.FAILED,
    JobState.SUCCEEDED
}

ACTIVE_STATES: Set[JobState] = {
    JobState.QUEUED,
    JobState.ADMITTED,
    JobState.RUNNING,
    JobState.RETRYING,
    JobState.WAITING_FOR_MEMORY,
    JobState.WAITING_FOR_GPU,
    JobState.FETCHING_DATA,
    JobState.PREPARING_DATA,
    JobState.TRAINING,
    JobState.SAVING_MODEL
}

VALID_TRANSITIONS: Dict[JobState, Set[JobState]] = {
    JobState.QUEUED: {
        JobState.ADMITTED, JobState.CANCELED, JobState.FAILED,
        JobState.WAITING_FOR_MEMORY, JobState.WAITING_FOR_GPU
    },
    JobState.WAITING_FOR_MEMORY: {
        JobState.ADMITTED, JobState.QUEUED, JobState.CANCELED, JobState.FAILED, JobState.STALLED
    },
    JobState.WAITING_FOR_GPU: {
        JobState.ADMITTED, JobState.QUEUED, JobState.CANCELED, JobState.FAILED, JobState.STALLED
    },
    JobState.ADMITTED: {
        JobState.RUNNING, JobState.FETCHING_DATA, JobState.CANCELED, JobState.FAILED
    },
    JobState.FETCHING_DATA: {
        JobState.PREPARING_DATA, JobState.FAILED, JobState.CANCELED, JobState.STALLED
    },
    JobState.PREPARING_DATA: {
        JobState.TRAINING, JobState.FAILED, JobState.CANCELED, JobState.STALLED
    },
    JobState.TRAINING: {
        JobState.SAVING_MODEL, JobState.PAUSED, JobState.FAILED, JobState.CANCELED, JobState.STALLED
    },
    JobState.SAVING_MODEL: {
        JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELED
    },
    JobState.RUNNING: {
        JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELED, JobState.PAUSED, JobState.STALLED,
        JobState.FETCHING_DATA, JobState.PREPARING_DATA, JobState.TRAINING, JobState.SAVING_MODEL
    },
    JobState.RETRYING: {
        JobState.RUNNING, JobState.ADMITTED, JobState.FAILED, JobState.CANCELED
    },
    JobState.PAUSED: {
        JobState.RUNNING, JobState.CANCELED, JobState.FAILED
    },
    JobState.STALLED: {
        JobState.RETRYING, JobState.CANCELED, JobState.FAILED, JobState.QUEUED
    },
    JobState.CANCELED: set(),
    JobState.FAILED: {JobState.RETRYING, JobState.QUEUED},
    JobState.SUCCEEDED: set()
}


def is_valid_transition(from_state: JobState, to_state: JobState) -> bool:
    if from_state == to_state:
        return True
    valid = VALID_TRANSITIONS.get(from_state, set())
    return to_state in valid


def is_terminal(state: JobState) -> bool:
    return state in TERMINAL_STATES


def is_active(state: JobState) -> bool:
    return state in ACTIVE_STATES


def can_retry(state: JobState) -> bool:
    return state in {JobState.FAILED, JobState.STALLED}


def can_cancel(state: JobState) -> bool:
    return state not in TERMINAL_STATES


@dataclass
class JobStateInfo:
    state: JobState
    entered_at: float
    previous_state: Optional[JobState] = None
    retry_count: int = 0
    last_heartbeat: Optional[float] = None
    error_message: Optional[str] = None
    progress_pct: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'state': self.state.value,
            'entered_at': self.entered_at,
            'previous_state': self.previous_state.value if self.previous_state else None,
            'retry_count': self.retry_count,
            'last_heartbeat': self.last_heartbeat,
            'error_message': self.error_message,
            'progress_pct': self.progress_pct
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'JobStateInfo':
        return cls(
            state=JobState(data['state']),
            entered_at=data['entered_at'],
            previous_state=JobState(data['previous_state']) if data.get('previous_state') else None,
            retry_count=data.get('retry_count', 0),
            last_heartbeat=data.get('last_heartbeat'),
            error_message=data.get('error_message'),
            progress_pct=data.get('progress_pct', 0.0)
        )


class JobStateMachine:
    def __init__(self, job_id: str, initial_state: JobState = JobState.QUEUED):
        self.job_id = job_id
        self.current_state = initial_state
        self.state_history: List[JobStateInfo] = []
        self.retry_count = 0
        self.last_heartbeat = time.time()
        self.progress_pct = 0.0
        self.error_message: Optional[str] = None
        
        self._record_state(initial_state)
    
    def _record_state(self, state: JobState, error: Optional[str] = None) -> None:
        info = JobStateInfo(
            state=state,
            entered_at=time.time(),
            previous_state=self.state_history[-1].state if self.state_history else None,
            retry_count=self.retry_count,
            last_heartbeat=self.last_heartbeat,
            error_message=error,
            progress_pct=self.progress_pct
        )
        self.state_history.append(info)
    
    def transition(self, to_state: JobState, error: Optional[str] = None) -> bool:
        if not is_valid_transition(self.current_state, to_state):
            logger.warning(
                f"Invalid state transition for job {self.job_id}: "
                f"{self.current_state.value} -> {to_state.value}"
            )
            return False
        
        old_state = self.current_state
        self.current_state = to_state
        self.error_message = error
        
        if to_state == JobState.RETRYING:
            self.retry_count += 1
        
        self._record_state(to_state, error)
        logger.info(f"Job {self.job_id}: {old_state.value} -> {to_state.value}")
        return True
    
    def heartbeat(self, progress_pct: Optional[float] = None) -> None:
        self.last_heartbeat = time.time()
        if progress_pct is not None:
            self.progress_pct = progress_pct
    
    def is_stalled(self, timeout: Optional[int] = None) -> bool:
        timeout = timeout or STALL_TIMEOUT
        if self.last_heartbeat is None:
            return False
        return time.time() - self.last_heartbeat > timeout
    
    def mark_stalled(self) -> bool:
        if is_active(self.current_state):
            return self.transition(JobState.STALLED, "Heartbeat timeout")
        return False
    
    def get_state_info(self) -> JobStateInfo:
        return JobStateInfo(
            state=self.current_state,
            entered_at=self.state_history[-1].entered_at if self.state_history else time.time(),
            previous_state=self.state_history[-2].state if len(self.state_history) > 1 else None,
            retry_count=self.retry_count,
            last_heartbeat=self.last_heartbeat,
            error_message=self.error_message,
            progress_pct=self.progress_pct
        )
    
    def get_duration_in_state(self) -> float:
        if not self.state_history:
            return 0.0
        return time.time() - self.state_history[-1].entered_at
    
    def get_total_duration(self) -> float:
        if not self.state_history:
            return 0.0
        return time.time() - self.state_history[0].entered_at


def detect_stalled_jobs(jobs: List[Dict[str, Any]], timeout: Optional[int] = None) -> List[str]:
    timeout = timeout or STALL_TIMEOUT
    stalled_job_ids = []
    now = time.time()
    
    for job in jobs:
        state = job.get('state', job.get('status', ''))
        last_heartbeat = job.get('heartbeat_at') or job.get('last_heartbeat')
        
        if state in [s.value for s in ACTIVE_STATES]:
            if last_heartbeat:
                if isinstance(last_heartbeat, str):
                    try:
                        dt = datetime.fromisoformat(last_heartbeat.replace('Z', '+00:00'))
                        last_heartbeat = dt.timestamp()
                    except Exception:
                        continue
                
                if now - last_heartbeat > timeout:
                    stalled_job_ids.append(job.get('id', job.get('job_id', '')))
    
    return stalled_job_ids
