"""
GPU Compatibility Handler

Handles GPU architecture incompatibility gracefully.
Forces CPU mode if needed with clear warnings.
"""

import os
import logging

logger = logging.getLogger(__name__)

_gpu_checked = False
_gpu_available = False
_gpu_error = None


def check_gpu_compatibility() -> dict:
    """
    Check GPU compatibility and configure TensorFlow appropriately.
    
    Returns:
        Dict with status, available, and any error message
    """
    global _gpu_checked, _gpu_available, _gpu_error
    
    if _gpu_checked:
        return {
            'available': _gpu_available,
            'error': _gpu_error,
            'status': 'gpu' if _gpu_available else 'cpu'
        }
    
    _gpu_checked = True
    
    try:
        # Use tf_cpu_guard for CPU-only TensorFlow
        from utils.tf_cpu_guard import force_tf_cpu
        tf = force_tf_cpu()
        
        gpus = tf.config.list_physical_devices('GPU')
        
        if gpus:
            try:
                # Test GPU access
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                
                # Quick test computation
                with tf.device('/GPU:0'):
                    a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
                    b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
                    _ = tf.matmul(a, b)
                
                _gpu_available = True
                logger.info(f"GPU available: {len(gpus)} device(s) detected")
                
            except Exception as e:
                _gpu_error = str(e)
                _gpu_available = False
                
                # Check for architecture incompatibility
                if 'compute capability' in str(e).lower() or 'arch' in str(e).lower():
                    logger.warning(f"GPU architecture incompatible: {e}")
                    logger.warning("Forcing CPU mode - GPU detected but not compatible with installed CUDA")
                else:
                    logger.warning(f"GPU initialization failed: {e}")
                
                # Force CPU mode
                os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
                tf.config.set_visible_devices([], 'GPU')
        else:
            _gpu_available = False
            logger.info("No GPU detected - using CPU mode")
    
    except ImportError:
        _gpu_available = False
        _gpu_error = "TensorFlow not installed"
        logger.warning("TensorFlow not available")
    
    except Exception as e:
        _gpu_available = False
        _gpu_error = str(e)
        logger.warning(f"GPU check failed: {e}")
    
    return {
        'available': _gpu_available,
        'error': _gpu_error,
        'status': 'gpu' if _gpu_available else 'cpu'
    }


def ensure_compatible_device():
    """
    Ensure TensorFlow uses a compatible device.
    Call this before any ML operations.
    """
    result = check_gpu_compatibility()
    
    if not result['available'] and result['error']:
        # Already configured for CPU
        pass
    
    return result['status']


def get_device_info() -> dict:
    """Get current device configuration info."""
    result = check_gpu_compatibility()
    
    info = {
        'mode': result['status'],
        'gpu_available': result['available'],
    }
    
    if result['error']:
        info['error'] = result['error']
    
    try:
        from utils.tf_cpu_guard import get_tf_device_info
        tf_info = get_tf_device_info()
        info['tf_version'] = tf_info['version']
        info['tf_cpu_only'] = tf_info['cpu_only_mode']
        info['gpus_visible'] = len(tf_info['gpus'])
    except:
        pass
    
    return info
