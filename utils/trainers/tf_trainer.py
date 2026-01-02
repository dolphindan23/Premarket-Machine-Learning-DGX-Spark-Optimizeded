# utils/trainers/tf_trainer.py
"""
TensorFlow trainer for LSTM/GRU/BiLSTM models.
This module should ONLY be imported in the TF worker container.
TensorFlow is imported lazily inside methods, not at module level.
"""

import logging

logger = logging.getLogger(__name__)


class TFTrainer:
    """
    Trainer class for TensorFlow/Keras models (LSTM, GRU, BiLSTM).
    
    IMPORTANT: This class lazy-imports TensorFlow to avoid loading it
    in the PyTorch worker container where TF would be CPU-only.
    """
    
    def __init__(self, model_type: str):
        self.model_type = model_type.lower().strip()
        self._tf = None
        self._keras = None
    
    def _ensure_tf_gpu(self):
        """
        Lazy-load TensorFlow and verify GPU is available.
        Raises RuntimeError if no GPU visible (expected in NGC TF container).
        """
        if self._tf is not None:
            return
        
        import tensorflow as tf
        self._tf = tf
        self._keras = tf.keras
        
        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            raise RuntimeError(
                "TFTrainer: No GPU visible to TensorFlow. "
                "Expected NGC TF GPU container (nvcr.io/nvidia/tensorflow:25.02-tf2-py3). "
                "Check: tf.config.list_physical_devices('GPU') returns []"
            )
        
        logger.info(f"TFTrainer initialized with GPU: {gpus}")
        
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as e:
                logger.warning(f"Could not set memory growth for {gpu}: {e}")
    
    def train_and_predict(self, df, config: dict, **kwargs):
        """
        Train a TF/Keras model and return predictions.
        
        This method lazy-imports TensorFlow and calls the existing
        training logic from ml_trainer.
        """
        self._ensure_tf_gpu()
        
        from utils.ml_trainer import ModelTrainer
        
        trainer = ModelTrainer()
        config['model_type'] = self.model_type
        
        result = trainer.train_model(df=df, config=config, **kwargs)
        return result
    
    def predict(self, model, X, **kwargs):
        """Run prediction using a trained TF/Keras model."""
        self._ensure_tf_gpu()
        return model.predict(X, **kwargs)
