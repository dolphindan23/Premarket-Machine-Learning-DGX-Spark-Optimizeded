"""
DGX Profile Mode
Auto-sets Spark-optimized defaults with a single switch.
"""

import os
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

DGX_PROFILE = os.environ.get('DGX_PROFILE', '0') == '1'

DGX_PROFILE_DEFAULTS = {
    'BATCH_AUTOTUNE': '1',
    'MIXED_PRECISION': 'auto',
    'USE_TFDATA': '1',
    'DEBATE_PARALLEL': '1',
    'DEBATE_CACHE_ENABLED': '1',
    'FORCE_FAST_MODE_DURING_TRAINING': '1',
    'TRAIN_MAX_CONCURRENCY': '1',
    'DEBATE_MAX_CONCURRENCY': '2',
    'OLLAMA_NUM_PARALLEL': '2',
    'OLLAMA_MAX_LOADED_MODELS': '1',
    'OLLAMA_KEEP_ALIVE': '30m',
    'ENABLE_CHECKPOINTING': '1',
    'DATASET_CACHE': 'disk',
    'DATA_FORMAT': 'parquet',
    'GPU_SAMPLE_INTERVAL': '2.0',
    'ENABLE_GPU_METRICS': '1',
    'MEMORY_THRESHOLD_GB': '8.0',
}


def apply_dgx_profile():
    if not DGX_PROFILE:
        logger.debug("DGX_PROFILE not enabled")
        return False
    
    applied = []
    for key, value in DGX_PROFILE_DEFAULTS.items():
        if key not in os.environ:
            os.environ[key] = value
            applied.append(f"{key}={value}")
    
    if applied:
        logger.info(f"DGX_PROFILE applied: {', '.join(applied)}")
    
    logger.info(f"DGX effective training config: {get_dgx_optimized_training_config()}")
    logger.info(f"DGX effective debate config: {get_dgx_optimized_debate_config()}")
    
    return True


def get_dgx_profile_status() -> Dict[str, Any]:
    status = {
        'enabled': DGX_PROFILE,
        'defaults': DGX_PROFILE_DEFAULTS,
        'current_values': {}
    }
    
    for key in DGX_PROFILE_DEFAULTS:
        status['current_values'][key] = os.environ.get(key, 'not set')
    
    return status


def get_dgx_optimized_training_config() -> Dict[str, Any]:
    return {
        'batch_autotune': os.environ.get('BATCH_AUTOTUNE', '1') == '1',
        'mixed_precision': os.environ.get('MIXED_PRECISION', 'auto'),
        'use_tfdata': os.environ.get('USE_TFDATA', '1') == '1',
        'enable_checkpointing': os.environ.get('ENABLE_CHECKPOINTING', '1') == '1',
        'dataset_cache': os.environ.get('DATASET_CACHE', 'disk'),
        'data_format': os.environ.get('DATA_FORMAT', 'parquet'),
    }


def get_dgx_optimized_debate_config() -> Dict[str, Any]:
    return {
        'parallel_agents': os.environ.get('DEBATE_PARALLEL', '1') == '1',
        'cache_enabled': os.environ.get('DEBATE_CACHE_ENABLED', '1') == '1',
        'force_fast_mode_during_training': os.environ.get('FORCE_FAST_MODE_DURING_TRAINING', '1') == '1',
        'max_concurrency': int(os.environ.get('DEBATE_MAX_CONCURRENCY', 2)),
        'ollama_num_parallel': int(os.environ.get('OLLAMA_NUM_PARALLEL', 2)),
        'ollama_max_loaded_models': int(os.environ.get('OLLAMA_MAX_LOADED_MODELS', 1)),
        'keep_alive': os.environ.get('OLLAMA_KEEP_ALIVE', '30m'),
    }


if DGX_PROFILE:
    apply_dgx_profile()
