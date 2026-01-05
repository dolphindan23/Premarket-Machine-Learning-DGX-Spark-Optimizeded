"""
Keras Callbacks for Prediction Job Control
Provides epoch-boundary checking of cancel and pause flags for background training jobs.
"""

import time
import logging
from typing import Optional, Callable

try:
    from utils.tf_cpu_guard import force_tf_cpu
    tf = force_tf_cpu()
    from tensorflow import keras
    TF_AVAILABLE = True
except ImportError:
    tf = None
    keras = None
    TF_AVAILABLE = False

logger = logging.getLogger(__name__)


class JobControlCallback:
    """
    Keras callback that checks cancel/pause flags at epoch boundaries.
    Designed for integration with PredictionJobRepository.
    """
    
    def __init__(
        self,
        job_id: str,
        check_flags_fn: Callable[[], dict],
        update_progress_fn: Callable[[int, int, float, float], None],
        mark_paused_fn: Callable[[], None],
        add_log_fn: Callable[[str, str], None],
        pause_poll_interval: float = 2.0
    ):
        """
        Initialize the job control callback.
        
        Args:
            job_id: The prediction job ID
            check_flags_fn: Function that returns {'cancel': bool, 'pause': bool}
            update_progress_fn: Function(current_epoch, total_epochs, loss, val_loss)
            mark_paused_fn: Function to mark job as paused
            add_log_fn: Function(level, message) to add log entries
            pause_poll_interval: Seconds between pause flag checks when paused
        """
        self.job_id = job_id
        self.check_flags = check_flags_fn
        self.update_progress = update_progress_fn
        self.mark_paused = mark_paused_fn
        self.add_log = add_log_fn
        self.pause_poll_interval = pause_poll_interval
        
        self.should_stop = False
        self.total_epochs = 0
        self.current_epoch = 0
    
    def set_params(self, params):
        """Called by Keras to set training parameters."""
        self.total_epochs = params.get('epochs', 0)
    
    def set_model(self, model):
        """Called by Keras to set the model."""
        self.model = model
    
    def on_train_begin(self, logs=None):
        """Called at the start of training."""
        self.add_log("info", f"Training started: {self.total_epochs} epochs")
    
    def on_epoch_begin(self, epoch, logs=None):
        """Called at the beginning of an epoch."""
        self.current_epoch = epoch
    
    def on_epoch_end(self, epoch, logs=None):
        """
        Called at the end of each epoch.
        Checks cancel and pause flags and handles accordingly.
        """
        logs = logs or {}
        loss = logs.get('loss', 0)
        val_loss = logs.get('val_loss', logs.get('loss', 0))
        
        self.update_progress(epoch + 1, self.total_epochs, loss, val_loss)
        
        flags = self.check_flags()
        
        if flags.get('cancel'):
            self.add_log("warning", f"Cancel detected at epoch {epoch + 1}")
            self.should_stop = True
            self.model.stop_training = True
            return
        
        if flags.get('pause'):
            self.add_log("info", f"Pause detected at epoch {epoch + 1}")
            self.mark_paused()
            
            while True:
                time.sleep(self.pause_poll_interval)
                flags = self.check_flags()
                
                if flags.get('cancel'):
                    self.add_log("warning", "Cancel during pause")
                    self.should_stop = True
                    self.model.stop_training = True
                    return
                
                if not flags.get('pause'):
                    self.add_log("info", "Resuming training")
                    break
    
    def on_train_end(self, logs=None):
        """Called at the end of training."""
        if self.should_stop:
            self.add_log("warning", "Training stopped by user")
        else:
            self.add_log("info", "Training epochs completed")


if TF_AVAILABLE and keras is not None:
    class JobControlKerasCallback(keras.callbacks.Callback, JobControlCallback):
        """
        Keras-compatible callback for job control.
        Inherits from both keras.callbacks.Callback and JobControlCallback.
        """
        
        def __init__(
            self,
            job_id: str,
            check_flags_fn: Callable[[], dict],
            update_progress_fn: Callable[[int, int, float, float], None],
            mark_paused_fn: Callable[[], None],
            add_log_fn: Callable[[str, str], None],
            pause_poll_interval: float = 2.0
        ):
            keras.callbacks.Callback.__init__(self)
            JobControlCallback.__init__(
                self, job_id, check_flags_fn, update_progress_fn,
                mark_paused_fn, add_log_fn, pause_poll_interval
            )
else:
    JobControlKerasCallback = None


def create_job_callback(job_id: str):
    """
    Factory function to create a job control callback with repository integration.
    
    Args:
        job_id: The prediction job ID
        
    Returns:
        JobControlKerasCallback instance or None if TensorFlow not available
    """
    if not TF_AVAILABLE or JobControlKerasCallback is None:
        logger.warning("TensorFlow not available - job callbacks disabled")
        return None
    
    from utils.prediction_jobs_db import PredictionJobRepository
    
    def check_flags():
        return PredictionJobRepository.check_flags(job_id)
    
    def update_progress(epoch, total, loss, val_loss):
        PredictionJobRepository.update_progress(job_id, epoch, total, loss, val_loss)
    
    def mark_paused():
        PredictionJobRepository.mark_paused(job_id)
    
    def add_log(level, message):
        PredictionJobRepository.add_log(job_id, level, message)
    
    return JobControlKerasCallback(
        job_id=job_id,
        check_flags_fn=check_flags,
        update_progress_fn=update_progress,
        mark_paused_fn=mark_paused,
        add_log_fn=add_log
    )


class ProgressCallback:
    """
    Simple progress callback for tracking training without job database integration.
    Useful for direct training in Streamlit.
    """
    
    def __init__(self, total_epochs: int, progress_bar=None, status_text=None):
        self.total_epochs = total_epochs
        self.progress_bar = progress_bar
        self.status_text = status_text
        self.current_epoch = 0
        self.best_val_loss = float('inf')
    
    def set_params(self, params):
        self.total_epochs = params.get('epochs', self.total_epochs)
    
    def set_model(self, model):
        self.model = model
    
    def on_epoch_end(self, epoch, logs=None):
        self.current_epoch = epoch + 1
        logs = logs or {}
        loss = logs.get('loss', 0)
        val_loss = logs.get('val_loss', loss)
        
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
        
        progress = self.current_epoch / self.total_epochs
        if self.progress_bar:
            self.progress_bar.progress(progress)
        
        if self.status_text:
            self.status_text.text(
                f"Epoch {self.current_epoch}/{self.total_epochs} - "
                f"Loss: {loss:.4f} - Val Loss: {val_loss:.4f}"
            )


if TF_AVAILABLE and keras is not None:
    class ProgressKerasCallback(keras.callbacks.Callback, ProgressCallback):
        """Keras-compatible progress callback for Streamlit integration."""
        
        def __init__(self, total_epochs: int, progress_bar=None, status_text=None):
            keras.callbacks.Callback.__init__(self)
            ProgressCallback.__init__(self, total_epochs, progress_bar, status_text)
else:
    ProgressKerasCallback = None
