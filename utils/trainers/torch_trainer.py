# utils/trainers/torch_trainer.py
"""
PyTorch/sklearn trainer for Transformer, XGBoost, RandomForest, Ensemble models.
This module should ONLY be imported in the PyTorch worker container.
"""

import logging

logger = logging.getLogger(__name__)


class TorchTrainer:
    """
    Trainer class for PyTorch and sklearn models (Transformer, XGBoost, RF, Ensemble).
    
    Verifies CUDA is available at initialization.
    """
    
    def __init__(self, model_type: str):
        self.model_type = model_type.lower().strip()
        self._device = None
    
    def _ensure_torch_gpu(self):
        """
        Verify PyTorch CUDA is available.
        Raises RuntimeError if CUDA not available (expected in NGC PyTorch container).
        """
        if self._device is not None:
            return
        
        import torch
        
        if not torch.cuda.is_available():
            raise RuntimeError(
                "TorchTrainer: CUDA not available. "
                "Expected NGC PyTorch container with --gpus all. "
                "Check: torch.cuda.is_available() returns False"
            )
        
        self._device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"TorchTrainer initialized with GPU: {gpu_name}")
    
    def train_and_predict(self, df, config: dict, **kwargs):
        """
        Train a PyTorch/sklearn model and return predictions.
        
        For XGBoost and RandomForest, GPU check is advisory (they use sklearn).
        For Transformer, CUDA is required.
        """
        if self.model_type in ('transformer', 'torch_transformer'):
            self._ensure_torch_gpu()
        else:
            try:
                self._ensure_torch_gpu()
            except RuntimeError as e:
                logger.warning(f"GPU not available for {self.model_type}, proceeding with CPU: {e}")
        
        from utils.ml_trainer import ModelTrainer
        
        trainer = ModelTrainer()
        config['model_type'] = self.model_type
        
        result = trainer.train_model(df=df, config=config, **kwargs)
        return result
    
    def predict(self, model, X, **kwargs):
        """Run prediction using a trained model."""
        if hasattr(model, 'predict'):
            return model.predict(X, **kwargs)
        elif hasattr(model, '__call__'):
            import torch
            with torch.no_grad():
                return model(X)
        else:
            raise ValueError(f"Model {type(model)} has no predict method")
