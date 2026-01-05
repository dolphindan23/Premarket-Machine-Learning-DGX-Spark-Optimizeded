# utils/trainers/tf_trainer.py
"""
TensorFlow trainer for LSTM/GRU/BiLSTM models.
Uses tensorflow-cpu and tf_cpu_guard for CPU-only execution.
This avoids cuDNN/GPU conflicts while keeping PyTorch GPU-accelerated.
"""

import logging

logger = logging.getLogger(__name__)


class TFTrainer:
    """
    Trainer class for TensorFlow/Keras models (LSTM, GRU, BiLSTM).
    
    Uses tensorflow-cpu package + tf_cpu_guard for CPU-only execution.
    This runs in the same PyTorch NGC container as other models.
    """
    
    def __init__(self, model_type: str):
        self.model_type = model_type.lower().strip()
        self._tf = None
        self._keras = None
    
    def _ensure_tf_cpu(self):
        """
        Lazy-load TensorFlow in CPU-only mode via tf_cpu_guard.
        """
        if self._tf is not None:
            return
        
        from utils.tf_cpu_guard import force_tf_cpu
        self._tf = force_tf_cpu()
        self._keras = self._tf.keras
        
        logger.info("TFTrainer initialized (CPU-only mode)")
    
    def train_and_predict(self, df, config: dict, **kwargs):
        """
        Train a TF/Keras model and return predictions.
        
        This method lazy-imports TensorFlow (CPU-only) and calls the existing
        training logic from ml_trainer.
        """
        self._ensure_tf_cpu()
        
        from utils.ml_trainer import ModelTrainer
        
        trainer = ModelTrainer()
        config['model_type'] = self.model_type
        
        result = trainer.train_model(df=df, config=config, **kwargs)
        return result
    
    def predict(self, model, X, **kwargs):
        """Run prediction using a trained TF/Keras model."""
        self._ensure_tf_cpu()
        return model.predict(X, **kwargs)
