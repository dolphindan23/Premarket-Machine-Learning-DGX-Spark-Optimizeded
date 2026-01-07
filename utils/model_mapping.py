"""
Canonical Model Mapping Table

Single source of truth for model_type to model_label mappings.
All components must import from here - NO inferring from filenames, section names, or task names.
"""

MODEL_TYPE_TO_LABEL = {
    'lstm': 'LSTM',
    'gru': 'GRU',
    'bidirectional_lstm': 'BiLSTM',
    'bilstm': 'BiLSTM',
    'xgboost': 'XGBoost',
    'random_forest': 'Random Forest',
    'transformer': 'Transformer',
    'ensemble': 'Ensemble',
}

MODEL_TYPE_TO_DESCRIPTION = {
    'lstm': 'LSTM (Long Short-Term Memory) - A neural network that learns patterns in price history',
    'gru': 'GRU (Gated Recurrent Unit) - Similar to LSTM but faster to train',
    'bidirectional_lstm': 'Bidirectional LSTM - Analyzes price data forwards and backwards',
    'bilstm': 'Bidirectional LSTM - Analyzes price data forwards and backwards',
    'xgboost': 'XGBoost - A powerful decision tree algorithm',
    'random_forest': 'Random Forest - Combines many decision trees for predictions',
    'transformer': 'Transformer - Attention-based neural network architecture',
    'ensemble': 'Ensemble - Combines multiple models for better accuracy',
}

VALID_MODEL_TYPES = set(MODEL_TYPE_TO_LABEL.keys())

RNN_MODEL_TYPES = {'lstm', 'gru', 'bidirectional_lstm', 'bilstm', 'transformer', 'ensemble'}
TREE_MODEL_TYPES = {'xgboost', 'random_forest', 'ensemble'}


def get_model_label(model_type: str) -> str:
    """
    Get the canonical human-readable label for a model type.
    
    Args:
        model_type: The internal model type string (e.g., 'lstm', 'xgboost')
        
    Returns:
        Human-readable label (e.g., 'LSTM', 'XGBoost')
        
    Raises:
        ValueError: If model_type is None, empty, or unknown
    """
    if not model_type:
        raise ValueError("model_type is required and cannot be None or empty")
    
    model_type_lower = model_type.lower()
    if model_type_lower not in MODEL_TYPE_TO_LABEL:
        raise ValueError(f"Unknown model_type '{model_type}'. Valid types: {sorted(VALID_MODEL_TYPES)}")
    
    return MODEL_TYPE_TO_LABEL[model_type_lower]


def get_model_description(model_type: str) -> str:
    """
    Get the full description for a model type.
    
    Args:
        model_type: The internal model type string
        
    Returns:
        Full description string
    """
    if not model_type:
        raise ValueError("model_type is required and cannot be None or empty")
    
    model_type_lower = model_type.lower()
    return MODEL_TYPE_TO_DESCRIPTION.get(model_type_lower, f'{model_type.upper()} model')


def is_valid_model_type(model_type: str) -> bool:
    """Check if a model type is valid."""
    if not model_type:
        return False
    return model_type.lower() in VALID_MODEL_TYPES


def validate_model_type(model_type: str) -> tuple:
    """
    Validate a model type and return validation result.
    
    Returns:
        Tuple of (is_valid: bool, error_message: str or None)
    """
    if model_type is None:
        return (False, "model_type is required but was None")
    if not model_type:
        return (False, "model_type is required but was empty")
    if model_type.lower() not in VALID_MODEL_TYPES:
        return (False, f"Unknown model_type '{model_type}'. Valid types: {sorted(VALID_MODEL_TYPES)}")
    return (True, None)


def is_rnn_model(model_type: str) -> bool:
    """Check if model type is an RNN-based model (requires epochs)."""
    if not model_type:
        return False
    return model_type.lower() in RNN_MODEL_TYPES


def is_tree_model(model_type: str) -> bool:
    """Check if model type is a tree-based model (uses n_estimators)."""
    if not model_type:
        return False
    return model_type.lower() in TREE_MODEL_TYPES


def validate_prediction_output(output: dict) -> list:
    """
    Validate a prediction output has all required canonical fields.
    
    Returns:
        List of validation errors (empty if valid)
    """
    errors = []
    
    if output.get('analysis_kind') != 'prediction':
        errors.append(f"analysis_kind must be 'prediction', got '{output.get('analysis_kind')}'")
    
    model_type = output.get('model_type')
    if not model_type:
        errors.append("model_type is required but missing")
    elif not is_valid_model_type(model_type):
        errors.append(f"Unknown model_type '{model_type}'")
    
    model_label = output.get('model_label')
    if not model_label:
        errors.append("model_label is required but missing")
    elif model_type and is_valid_model_type(model_type):
        expected_label = get_model_label(model_type)
        if model_label != expected_label:
            errors.append(f"model_label mismatch: got '{model_label}', expected '{expected_label}' for model_type '{model_type}'")
    
    if model_type and model_type.lower() != 'lstm':
        for key in output.keys():
            if key.startswith('lstm_') or key == 'lstm':
                errors.append(f"Legacy 'lstm_*' key '{key}' found but model_type is '{model_type}'")
    
    return errors
