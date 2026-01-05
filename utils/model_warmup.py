"""
Model Warmup Module
Warms up Ollama and TensorFlow models at worker startup to reduce first-run latency.
"""

import os
import time
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

WARMUP_ENABLED = os.environ.get('MODEL_WARMUP_ENABLED', '1') == '1'
WARMUP_OLLAMA_MODELS = os.environ.get('WARMUP_OLLAMA_MODELS', 'qwen3:8b,phi4-mini-reasoning:3.8b')
WARMUP_TF = os.environ.get('WARMUP_TF', '1') == '1'


def warmup_ollama_models(
    models: Optional[List[str]] = None,
    base_url: Optional[str] = None,
    keep_alive: str = '30m'
) -> Dict[str, bool]:
    if not WARMUP_ENABLED:
        logger.debug("Model warmup disabled")
        return {}
    
    models = models or [m.strip() for m in WARMUP_OLLAMA_MODELS.split(',') if m.strip()]
    
    try:
        from utils.ollama_client import OllamaClient
    except ImportError:
        logger.warning("OllamaClient not available for warmup")
        return {}
    
    results = {}
    client = OllamaClient(base_url=base_url)
    
    if not client.is_available():
        logger.warning("Ollama server not available for warmup")
        return {}
    
    available_models = client.list_models()
    
    for model in models:
        if model in available_models or any(model in m for m in available_models):
            logger.info(f"Warming up Ollama model: {model}")
            start = time.time()
            success = client.warmup(model, keep_alive=keep_alive)
            elapsed = time.time() - start
            results[model] = success
            if success:
                logger.info(f"Warmed up {model} in {elapsed:.1f}s")
            else:
                logger.warning(f"Failed to warm up {model}")
        else:
            logger.debug(f"Model {model} not available on server")
            results[model] = False
    
    return results


def warmup_tensorflow(
    lstm_units: int = 128,
    sequence_length: int = 60,
    features: int = 10
) -> bool:
    if not WARMUP_ENABLED or not WARMUP_TF:
        return True
    
    try:
        logger.info("Warming up TensorFlow...")
        start = time.time()
        
        from utils.tf_cpu_guard import force_tf_cpu
        tf = force_tf_cpu()
        
        with tf.device("/CPU:0"):
            tf.constant([1.0])
            
            model = tf.keras.Sequential([
                tf.keras.layers.Input(shape=(sequence_length, features)),
                tf.keras.layers.LSTM(lstm_units),
                tf.keras.layers.Dense(1)
            ])
            model.compile(optimizer='adam', loss='mse')
            
            import numpy as np
            x_dummy = np.random.randn(4, sequence_length, features).astype(np.float32)
            y_dummy = np.random.randn(4, 1).astype(np.float32)
            
            model.fit(x_dummy, y_dummy, epochs=1, verbose=0)
            
            del model
        
        tf.keras.backend.clear_session()
        
        elapsed = time.time() - start
        logger.info(f"TensorFlow warmed up in {elapsed:.1f}s (CPU-only to avoid cuDNN)")
        return True
        
    except Exception as e:
        logger.warning(f"TensorFlow warmup failed: {e}")
        return False


def run_full_warmup(
    ollama_models: Optional[List[str]] = None,
    ollama_url: Optional[str] = None,
    include_tf: bool = True
) -> Dict[str, Any]:
    results = {
        'ollama': {},
        'tensorflow': False,
        'total_time_s': 0.0
    }
    
    start = time.time()
    
    results['ollama'] = warmup_ollama_models(
        models=ollama_models,
        base_url=ollama_url
    )
    
    if include_tf:
        results['tensorflow'] = warmup_tensorflow()
    
    results['total_time_s'] = time.time() - start
    
    logger.info(
        f"Model warmup complete: "
        f"ollama={sum(results['ollama'].values())}/{len(results['ollama'])}, "
        f"tf={results['tensorflow']}, "
        f"time={results['total_time_s']:.1f}s"
    )
    
    return results


def should_run_warmup() -> bool:
    return WARMUP_ENABLED


class WarmupContext:
    def __init__(self, ollama_models: Optional[List[str]] = None, include_tf: bool = True):
        self.ollama_models = ollama_models
        self.include_tf = include_tf
        self.results = {}
    
    def __enter__(self):
        self.results = run_full_warmup(
            ollama_models=self.ollama_models,
            include_tf=self.include_tf
        )
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        return False
