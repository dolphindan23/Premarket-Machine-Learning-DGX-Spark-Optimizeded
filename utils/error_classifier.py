"""
Error Classifier Module
Classifies training errors and suggests recovery strategies.
"""

import re
import logging
from enum import Enum
from typing import Tuple, Optional, Dict, Any

logger = logging.getLogger(__name__)


class ErrorType(str, Enum):
    OOM = "out_of_memory"
    NUMERIC_INSTABILITY = "numeric_instability"
    REMOTE_FAILURE = "remote_failure"
    DATA_ERROR = "data_error"
    MODEL_ERROR = "model_error"
    TIMEOUT = "timeout"
    UNKNOWN = "unknown"


class RecoveryStrategy(str, Enum):
    REDUCE_BATCH_SIZE = "reduce_batch_size"
    DISABLE_MIXED_PRECISION = "disable_mixed_precision"
    USE_LOCAL = "use_local"
    RETRY = "retry"
    SKIP = "skip"
    NONE = "none"


OOM_PATTERNS = [
    r'OOM|out of memory|OutOfMemory',
    r'CUDA out of memory',
    r'ResourceExhaustedError',
    r'failed to allocate',
    r'memory allocation failed',
    r'CUDA_ERROR_OUT_OF_MEMORY',
    r'cudaMalloc failed',
]

NUMERIC_PATTERNS = [
    r'nan|NaN|inf|Inf',
    r'loss.*nan',
    r'gradient.*nan',
    r'FloatingPointError',
    r'overflow|underflow',
    r'loss is NaN',
    r'check_numerics',
]

REMOTE_PATTERNS = [
    r'Connection.*refused|refused',
    r'timeout|Timeout|TIMEOUT',
    r'ConnectionError|ConnectError',
    r'Remote.*error|remote.*fail',
    r'HTTPError|ConnectionReset',
    r'could not reach|unreachable',
    r'ECONNREFUSED',
]


def classify_error(error: Exception) -> Tuple[ErrorType, RecoveryStrategy]:
    error_str = str(error)
    error_type = type(error).__name__
    combined = f"{error_type}: {error_str}"
    
    for pattern in OOM_PATTERNS:
        if re.search(pattern, combined, re.IGNORECASE):
            logger.info(f"Classified error as OOM: {error_str[:100]}")
            return ErrorType.OOM, RecoveryStrategy.REDUCE_BATCH_SIZE
    
    for pattern in NUMERIC_PATTERNS:
        if re.search(pattern, combined, re.IGNORECASE):
            logger.info(f"Classified error as numeric instability: {error_str[:100]}")
            return ErrorType.NUMERIC_INSTABILITY, RecoveryStrategy.DISABLE_MIXED_PRECISION
    
    for pattern in REMOTE_PATTERNS:
        if re.search(pattern, combined, re.IGNORECASE):
            logger.info(f"Classified error as remote failure: {error_str[:100]}")
            return ErrorType.REMOTE_FAILURE, RecoveryStrategy.USE_LOCAL
    
    if 'ValueError' in error_type or 'KeyError' in error_type:
        return ErrorType.DATA_ERROR, RecoveryStrategy.SKIP
    
    if 'TimeoutError' in error_type or 'timeout' in error_str.lower():
        return ErrorType.TIMEOUT, RecoveryStrategy.RETRY
    
    return ErrorType.UNKNOWN, RecoveryStrategy.NONE


def get_recovery_config(
    error_type: ErrorType,
    current_config: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    if error_type == ErrorType.OOM:
        current_batch = current_config.get('batch_size', 256)
        new_batch = max(32, current_batch // 2)
        if new_batch < current_batch:
            new_config = current_config.copy()
            new_config['batch_size'] = new_batch
            new_config['_recovery_attempt'] = current_config.get('_recovery_attempt', 0) + 1
            logger.info(f"OOM recovery: reducing batch size from {current_batch} to {new_batch}")
            return new_config
    
    elif error_type == ErrorType.NUMERIC_INSTABILITY:
        if current_config.get('mixed_precision', 'auto') != 'off':
            new_config = current_config.copy()
            new_config['mixed_precision'] = 'off'
            new_config['_recovery_attempt'] = current_config.get('_recovery_attempt', 0) + 1
            logger.info("Numeric instability recovery: disabling mixed precision")
            return new_config
    
    elif error_type == ErrorType.REMOTE_FAILURE:
        if current_config.get('backend', 'auto') not in ('dgx_local', 'local'):
            new_config = current_config.copy()
            new_config['backend'] = 'dgx_local'
            new_config['_recovery_attempt'] = current_config.get('_recovery_attempt', 0) + 1
            logger.info("Remote failure recovery: switching to local backend")
            return new_config
    
    return None


def should_retry(error_type: ErrorType, attempt: int, max_attempts: int = 3) -> bool:
    if attempt >= max_attempts:
        return False
    
    return error_type in (
        ErrorType.OOM,
        ErrorType.NUMERIC_INSTABILITY,
        ErrorType.REMOTE_FAILURE,
        ErrorType.TIMEOUT
    )
