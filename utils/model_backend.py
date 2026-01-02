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
}

TORCH_MODELS = {
    "transformer",
    "torch_transformer",
    "xgboost",
    "random_forest",
    "ensemble",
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
