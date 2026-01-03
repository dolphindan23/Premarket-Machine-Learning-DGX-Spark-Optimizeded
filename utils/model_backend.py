# utils/model_backend.py
"""
Model-to-backend mapping for dual-worker GPU architecture.

TensorFlow models (LSTM, GRU, BiLSTM) run in TF NGC container.
Everything else (XGBoost, RandomForest, Transformer, Ensemble) runs in PyTorch container.
"""

TF_MODELS = {
    "lstm",
    "gru",
    "bidirectional_lstm",
    "bilstm",
    "keras_lstm",
    "keras_gru",
    "conv1d_lstm_mc",
    "ensemble",
}

TORCH_MODELS = {
    "transformer",
    "torch_transformer",
    "xgboost",
    "random_forest",
}


def normalize_model_type(model_type: str) -> str:
    """Normalize model type string for consistent comparison."""
    return (model_type or "").strip().lower()


def backend_for_model(model_type: str) -> str:
    """
    Determine which backend (tf or torch) should handle a given model type.
    
    Args:
        model_type: The model type string (e.g., 'lstm', 'xgboost', 'transformer')
                    Also handles task_type format (e.g., 'lstm_prediction' -> 'lstm')
        
    Returns:
        'tf' for TensorFlow/Keras models, 'torch' for everything else
    """
    mt = normalize_model_type(model_type)
    
    # Handle task_type format: 'lstm_prediction' -> 'lstm'
    if mt.endswith('_prediction'):
        mt = mt.replace('_prediction', '')
    
    if mt in TF_MODELS:
        return "tf"
    return "torch"


def is_tf_model(model_type: str) -> bool:
    """Check if model type requires TensorFlow backend."""
    return backend_for_model(model_type) == "tf"


def is_torch_model(model_type: str) -> bool:
    """Check if model type requires PyTorch backend."""
    return backend_for_model(model_type) == "torch"


def validate_job_backend(job_item: dict, worker_backend: str) -> tuple:
    """
    Fail-fast invariant check: validate job backend matches model and worker.
    
    Args:
        job_item: Job item dict with config_json/model_type/backend
        worker_backend: The backend this worker is configured for ('tf' or 'torch')
    
    Returns:
        (status, expected_backend, error_message)
        
        status values:
        - 'valid': Job is correct and matches worker
        - 'job_mismatch': Job backend doesn't match model_type (needs auto-correction)
        - 'worker_mismatch': Job is correct but wrong worker claimed it (just release, no correction)
    """
    import json
    
    # Get model_type from config if available
    config = job_item.get('config_json')
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except:
            config = {}
    config = config or {}
    
    model_type = config.get('model_type') or job_item.get('task_type', '')
    expected_backend = backend_for_model(model_type)
    job_backend = job_item.get('backend', 'torch')
    
    # Check if the job's stored backend matches what the model needs
    if job_backend != expected_backend:
        return ('job_mismatch', expected_backend, 
                f"Job backend mismatch: job.backend={job_backend} but model_type={model_type} needs {expected_backend}")
    
    # Check if this worker can handle the job
    if worker_backend and job_backend != worker_backend:
        return ('worker_mismatch', expected_backend,
                f"Worker mismatch: worker={worker_backend} claimed job for backend={job_backend}")
    
    return ('valid', expected_backend, None)
