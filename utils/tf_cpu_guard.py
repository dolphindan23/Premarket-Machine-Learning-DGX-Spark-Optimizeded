"""
TensorFlow CPU Guard - Forces TensorFlow to CPU-only mode.

This module MUST be called before any other TensorFlow import in the process.
It uses tf.config.set_visible_devices([], "GPU") to hide GPUs from TensorFlow
without affecting PyTorch's CUDA access.

Usage:
    from utils.tf_cpu_guard import force_tf_cpu
    tf = force_tf_cpu()

This approach works with tensorflow-cpu package (preferred) or regular tensorflow.
"""
import os
import logging

logger = logging.getLogger(__name__)

_tf_module = None
_initialized = False


def force_tf_cpu():
    """
    Force TensorFlow to CPU-only mode and return the tensorflow module.
    
    This function:
    1. Sets TF_CPP_MIN_LOG_LEVEL to reduce log noise
    2. Imports TensorFlow
    3. Immediately hides GPUs from TensorFlow via set_visible_devices
    4. Returns the tensorflow module for use
    
    Safe to call multiple times - only initializes once.
    
    Returns:
        The tensorflow module configured for CPU-only operation
    """
    global _tf_module, _initialized
    
    if _initialized and _tf_module is not None:
        return _tf_module

    # NOTE: Do NOT set CUDA_VISIBLE_DEVICES here - it would hide GPUs from PyTorch too!
    # We only use tf.config.set_visible_devices() which only affects TensorFlow.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    
    import tensorflow as tf
    
    try:
        tf.config.set_visible_devices([], "GPU")
        visible_gpus = tf.config.get_visible_devices("GPU")
        visible_cpus = tf.config.get_visible_devices("CPU")
        logger.info(f"TensorFlow CPU-only mode enabled. GPUs: {visible_gpus}, CPUs: {visible_cpus}")
    except RuntimeError as e:
        logger.warning(f"TensorFlow device config failed (already initialized?): {e}")
    except Exception as e:
        logger.warning(f"TensorFlow GPU hiding failed: {e}")
    
    _tf_module = tf
    _initialized = True
    return tf


def get_tf_device_info() -> dict:
    """
    Get TensorFlow device configuration info for diagnostics.
    
    Returns:
        dict with 'gpus', 'cpus', 'version', 'cpu_only_mode'
    """
    tf = force_tf_cpu()
    
    gpus = tf.config.get_visible_devices("GPU")
    cpus = tf.config.get_visible_devices("CPU")
    
    return {
        'version': tf.__version__,
        'gpus': [str(g) for g in gpus],
        'cpus': [str(c) for c in cpus],
        'cpu_only_mode': len(gpus) == 0
    }


def is_tf_cpu_only() -> bool:
    """Check if TensorFlow is running in CPU-only mode."""
    info = get_tf_device_info()
    return info['cpu_only_mode']
