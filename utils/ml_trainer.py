import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
import plotly.graph_objects as go
import json
import os
import logging
import xgboost as xgb

USE_TFDATA = os.environ.get('USE_TFDATA', '1') == '1'
BATCH_AUTOTUNE = os.environ.get('BATCH_AUTOTUNE', '0') == '1'
MIXED_PRECISION = os.environ.get('MIXED_PRECISION', 'auto')
PROFILE_MODE = os.environ.get('PROFILE_MODE', '0') == '1'
USE_CUDF = os.environ.get('USE_CUDF', '0') == '1'


_tf_module = None
_keras_module = None
_layers_module = None


def _ensure_tf():
    """
    Lazy-load TensorFlow in CPU-only mode using the tf_cpu_guard module.
    
    This ensures TensorFlow never touches GPU, avoiding cuDNN conflicts
    while keeping PyTorch GPU-accelerated in the same process.
    """
    global _tf_module, _keras_module, _layers_module
    if _tf_module is not None:
        return _tf_module, _keras_module, _layers_module
    
    try:
        from utils.tf_cpu_guard import force_tf_cpu
        tf = force_tf_cpu()
        from tensorflow import keras
        from tensorflow.keras import layers
        
        _tf_module = tf
        _keras_module = keras
        _layers_module = layers
        return tf, keras, layers
    except ImportError:
        raise ImportError(
            "TensorFlow is required for LSTM/GRU/BiLSTM models. "
            "Install with: pip install tensorflow-cpu"
        )


def is_tf_available():
    """Check if TensorFlow can be imported without actually loading it."""
    try:
        import importlib.util
        return importlib.util.find_spec("tensorflow") is not None
    except Exception:
        return False


TF_AVAILABLE = is_tf_available()

from utils.compute_orchestrator import (
    get_orchestrator, TaskType, should_use_remote
)

logger = logging.getLogger(__name__)

MIN_BACKTEST_POINTS = 10  # Minimum points required for a valid backtest


def build_backtest_payload(
    predictions: list,
    actuals: list,
    dates: list = None,
    model_type: str = None,
    metrics: dict = None,
    config: dict = None,
    status: str = "complete",
    reason: str = None,
    data_meta: dict = None,
    run_meta: dict = None
) -> dict:
    """
    Build a standardized backtest payload with all fields AlphaInsight expects.
    
    This is the single source of truth for backtest structure across all model types
    (LSTM, GRU, XGBoost, Random Forest, Ensemble).
    
    Args:
        predictions: List of predicted values
        actuals: List of actual values
        dates: Optional list of date strings
        model_type: Model type (lstm, gru, xgboost, random_forest, ensemble)
        metrics: Dict with mse, mae, rmse, r2, mape etc.
        config: Training config dict
        status: 'complete', 'empty', or 'partial'
        reason: Reason string if status is 'empty'
        data_meta: Dict with timezone, currency, source, n_points
        run_meta: Dict with created_at, duration_ms, backend, gpu/cpu
        
    Returns:
        Standardized backtest dict with plot_html and all metadata
    """
    from datetime import datetime
    
    if predictions is not None:
        predictions = list(predictions) if hasattr(predictions, '__iter__') else []
    else:
        predictions = []
    
    if actuals is not None:
        actuals = list(actuals) if hasattr(actuals, '__iter__') else []
    else:
        actuals = []
    
    if dates is not None:
        dates = list(dates) if hasattr(dates, '__iter__') else []
    else:
        dates = []
    
    pred_len = len(predictions)
    actual_len = len(actuals)
    
    if pred_len != actual_len and pred_len > 0 and actual_len > 0:
        min_len = min(pred_len, actual_len)
        logger.warning(f"Backtest length mismatch: predictions={pred_len}, actuals={actual_len}. Truncating to {min_len}")
        predictions = predictions[:min_len]
        actuals = actuals[:min_len]
    
    count = len(predictions)
    
    if len(dates) != count and count > 0:
        if len(dates) > count:
            dates = dates[:count]
        else:
            dates = dates + [None] * (count - len(dates))
    
    default_data_meta = {
        'timezone': 'UTC',
        'currency': 'USD',
        'source': 'unknown',
        'n_points': count
    }
    if data_meta:
        default_data_meta.update(data_meta)
    
    default_run_meta = {
        'created_at': datetime.utcnow().isoformat() + 'Z',
        'duration_ms': None,
        'backend': 'local',
        'device': 'cpu'
    }
    if run_meta:
        default_run_meta.update(run_meta)
    
    if count == 0 or len(actuals) == 0:
        return {
            'status': 'empty',
            'reason': reason or 'No prediction data available',
            'points': [],
            'predictions': [],
            'actuals': [],
            'count': 0,
            'dates': dates if dates is not None else [],
            'metrics': metrics or {},
            'plot_html': '',
            'model_meta': {
                'model_type': model_type,
                'params': config or {}
            },
            'data_meta': default_data_meta,
            'run_meta': default_run_meta
        }
    
    points = []
    for i in range(count):
        point = {
            'y_pred': float(predictions[i]),
            'y_true': float(actuals[i])
        }
        if dates and i < len(dates):
            point['date'] = dates[i]
        points.append(point)
    
    plot_html = _generate_backtest_plot_html(predictions, actuals, dates, model_type)
    
    return {
        'status': status,
        'reason': reason,
        'points': points,
        'predictions': predictions if isinstance(predictions, list) else list(predictions),
        'actuals': actuals if isinstance(actuals, list) else list(actuals),
        'count': count,
        'dates': dates if dates is not None else [],
        'metrics': metrics or {},
        'plot_html': plot_html,
        'model_meta': {
            'model_type': model_type,
            'params': config or {}
        },
        'data_meta': default_data_meta,
        'run_meta': default_run_meta
    }


def _generate_backtest_plot_html(predictions, actuals, dates=None, model_type=None):
    """Generate HTML for backtest comparison chart."""
    try:
        fig = go.Figure()
        
        x_axis = dates if dates else list(range(len(actuals)))
        
        fig.add_trace(go.Scatter(
            x=x_axis,
            y=actuals,
            mode='lines',
            name='Actual',
            line=dict(color='#00ff88', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=x_axis,
            y=predictions,
            mode='lines',
            name='Predicted',
            line=dict(color='#ff6b6b', width=2, dash='dash')
        ))
        
        title = f'{model_type.upper() if model_type else "Model"} Backtest: Predicted vs Actual'
        
        fig.update_layout(
            title=title,
            xaxis_title='Date' if dates else 'Index',
            yaxis_title='Price ($)',
            template='plotly_dark',
            height=400,
            hovermode='x unified',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        return fig.to_html(full_html=False, include_plotlyjs='cdn')
    except Exception as e:
        logger.warning(f"Failed to generate backtest plot: {e}")
        return ''


# MC Dropout for uncertainty quantification - lazy loaded
_MCDropout_class = None


def get_mc_dropout_class():
    """Lazy-load MCDropout class, only importing TF when needed."""
    global _MCDropout_class
    if _MCDropout_class is not None:
        return _MCDropout_class
    
    tf, keras, layers = _ensure_tf()
    
    class MCDropout(layers.Dropout):
        """Monte Carlo Dropout - keeps dropout active during inference for uncertainty estimation"""
        def call(self, inputs, training=None):
            return super().call(inputs, training=True)
    
    _MCDropout_class = MCDropout
    return _MCDropout_class


# Backward compatibility alias
MCDropout = None

def mc_dropout_predict(model, X, n_samples=50):
    """
    Run multiple forward passes with dropout for uncertainty quantification.
    
    Args:
        model: Trained Keras model with Dropout layers
        X: Input data for prediction
        n_samples: Number of Monte Carlo samples
        
    Returns:
        tuple: (mean predictions, std predictions, all samples)
    """
    preds = np.array([model(X, training=True).numpy() for _ in range(n_samples)])
    return preds.mean(axis=0), preds.std(axis=0), preds


def get_optimal_batch_size(data_size, gpu_memory_gb=128, is_dgx_spark=None):
    """
    Calculate optimal batch size for DGX Spark GB10 with 128GB unified memory.
    
    Args:
        data_size: Number of training samples
        gpu_memory_gb: Available GPU memory (default 128GB for DGX Spark)
        is_dgx_spark: Whether running on DGX Spark (auto-detected if None)
        
    Returns:
        Optimal batch size for the hardware
    """
    if is_dgx_spark is None:
        try:
            from utils.dgx_optimizer import IS_DGX_SPARK
            is_dgx_spark = IS_DGX_SPARK
        except ImportError:
            is_dgx_spark = False
    
    if is_dgx_spark:
        # DGX Spark with 128GB UMA can handle much larger batches
        # Larger batches improve GPU utilization and training stability
        if data_size > 10000:
            return 256  # Large dataset
        elif data_size > 1000:
            return 128  # Medium dataset
        else:
            return 64   # Small dataset
    else:
        # Standard GPU or CPU - use conservative batch sizes
        if data_size > 10000:
            return 64
        elif data_size > 1000:
            return 32
        else:
            return 16

def get_xgboost_device():
    """
    Get XGBoost device and tree_method.
    
    Forces CPU mode for XGBoost to avoid GPU compatibility issues and
    'device changed from GPU to CPU' warnings. TensorFlow/Keras models
    still use GPU freely for LSTM/GRU/Transformer training.
    
    Returns: (device, tree_method) tuple - always ('cpu', 'hist')
    """
    return ('cpu', 'hist')


def autotune_batch_size(model, train_ds_or_X, y_train=None, candidates=None, warmup_steps=2, measure_steps=10):
    """
    Probe batch sizes to find optimal throughput on DGX Spark.
    
    Measures samples/sec for each candidate batch size and returns the one
    with highest throughput. Used when BATCH_AUTOTUNE=1.
    
    Args:
        model: Compiled Keras model
        train_ds_or_X: Either tf.data.Dataset or X_train numpy array
        y_train: Labels if using numpy arrays (ignored for tf.data)
        candidates: List of batch sizes to try (default [256, 512, 1024, 2048])
        warmup_steps: Steps to warm up before timing
        measure_steps: Steps to measure for timing
        
    Returns:
        dict with 'batch_size', 'samples_per_sec', 'all_results'
    """
    import time
    
    if candidates is None:
        candidates = [256, 512, 1024, 2048]
    
    results = []
    best_batch = candidates[0]
    best_throughput = 0
    
    is_tfdata = hasattr(train_ds_or_X, 'batch') and hasattr(train_ds_or_X, 'take')
    
    for batch_size in candidates:
        try:
            if is_tfdata:
                test_ds = train_ds_or_X.unbatch().batch(batch_size).take(warmup_steps + measure_steps)
                test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
            else:
                n_samples = min(batch_size * (warmup_steps + measure_steps), len(train_ds_or_X))
                X_subset = train_ds_or_X[:n_samples]
                y_subset = y_train[:n_samples] if y_train is not None else None
            
            for _ in range(warmup_steps):
                if is_tfdata:
                    for batch in test_ds.take(1):
                        _ = model(batch[0], training=False)
                else:
                    _ = model(X_subset[:batch_size], training=False)
            
            start_time = time.perf_counter()
            samples_processed = 0
            
            if is_tfdata:
                for batch_x, batch_y in test_ds.skip(warmup_steps).take(measure_steps):
                    _ = model.train_on_batch(batch_x, batch_y)
                    samples_processed += batch_x.shape[0]
            else:
                for step in range(measure_steps):
                    start_idx = (step * batch_size) % (len(X_subset) - batch_size)
                    end_idx = start_idx + batch_size
                    if y_subset is not None:
                        _ = model.train_on_batch(X_subset[start_idx:end_idx], y_subset[start_idx:end_idx])
                    samples_processed += batch_size
            
            elapsed = time.perf_counter() - start_time
            throughput = samples_processed / elapsed if elapsed > 0 else 0
            
            results.append({
                'batch_size': batch_size,
                'samples_per_sec': round(throughput, 1),
                'elapsed_s': round(elapsed, 3)
            })
            
            logger.info(f"Autotune batch={batch_size}: {throughput:.1f} samples/sec")
            
            if throughput > best_throughput:
                best_throughput = throughput
                best_batch = batch_size
                
        except Exception as e:
            logger.warning(f"Autotune batch={batch_size} failed (likely OOM): {e}")
            results.append({
                'batch_size': batch_size,
                'samples_per_sec': 0,
                'error': str(e)
            })
            break
    
    logger.info(f"Autotune selected batch_size={best_batch} ({best_throughput:.1f} samples/sec)")
    
    return {
        'batch_size': best_batch,
        'samples_per_sec': best_throughput,
        'all_results': results
    }

class ModelTrainer:
    """
    ML Model Trainer optimized for NVIDIA DGX Spark GB10
    Features:
    - Grace Blackwell GPU acceleration
    - Mixed precision training (FP16)
    - XLA compiler optimization
    - Unified memory architecture support
    - Remote GPU compute offloading support
    """
    
    def __init__(self, use_standard_scaler=True):
        # StandardScaler works better for LSTM/neural networks (zero mean, unit variance)
        # MinMaxScaler available as fallback for specific use cases
        self.scaler = StandardScaler() if use_standard_scaler else MinMaxScaler()
        self.use_standard_scaler = use_standard_scaler
        self.model_type = 'lstm'
        self._configure_dgx_spark_optimizations()
        self._setup_remote_compute()
    
    def _setup_remote_compute(self):
        """Setup remote compute client for GPU offloading via ComputeOrchestrator."""
        try:
            from utils.remote_compute_client import get_remote_compute_client
            self.remote_client = get_remote_compute_client()
            self.orchestrator = get_orchestrator()
            
            if self.remote_client and self.remote_client.is_configured:
                self.use_remote = should_use_remote(TaskType.TRAINING)
            else:
                self.use_remote = False
                logger.info("Remote compute not configured - using local training")
            
            if self.use_remote:
                backend = self.orchestrator.get_backend_for_task(TaskType.TRAINING)
                logger.info(f"Remote GPU compute enabled via {backend.value} - training will be offloaded")
            else:
                env = self.orchestrator.environment if self.orchestrator else "unknown"
                logger.info(f"Using local training (environment: {env})")
        except Exception as e:
            logger.warning(f"Remote compute setup failed: {e}")
            self.remote_client = None
            self.orchestrator = None
            self.use_remote = False
    
    def _configure_dgx_spark_optimizations(self):
        """Configure TensorFlow for optimal DGX Spark GB10 performance.
        
        Uses TensorFlow GPU detection as the single source of truth for
        GPU availability. XGBoost uses CPU-only mode separately.
        
        Supports MIXED_PRECISION env var:
        - auto: prefer bf16 if supported, else fp16, else float32
        - bf16: force bfloat16 mixed precision
        - fp16: force float16 mixed precision  
        - off: disable mixed precision (float32)
        """
        if not TF_AVAILABLE:
            logger.warning("TensorFlow not available - ML training disabled")
            self.gpu_available = False
            self.mixed_precision_enabled = False
            self.precision_policy = 'float32'
            return
            
        try:
            tf, keras, layers = _ensure_tf()
            gpus = tf.config.list_physical_devices('GPU')
            
            tf_version = getattr(tf, '__version__', 'unknown')
            tf_build_info = getattr(tf.sysconfig, 'get_build_info', lambda: {})()
            cuda_version = tf_build_info.get('cuda_version', 'N/A')
            cudnn_version = tf_build_info.get('cudnn_version', 'N/A')
            
            if gpus:
                gpu_names = [gpu.name for gpu in gpus]
                logger.info(f"TensorFlow {tf_version} GPU Status: {len(gpus)} device(s) available")
                logger.info(f"  CUDA: {cuda_version}, cuDNN: {cudnn_version}")
                for gpu in gpus:
                    logger.info(f"  Device: {gpu.name}")
                
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                
                tf.config.optimizer.set_jit(True)
                logger.info("TensorFlow optimizations enabled: XLA JIT, memory growth")
                
                precision_mode = MIXED_PRECISION.lower()
                selected_policy = 'float32'
                
                if precision_mode == 'off':
                    selected_policy = 'float32'
                    logger.info("Mixed precision disabled (MIXED_PRECISION=off)")
                elif precision_mode == 'bf16':
                    try:
                        policy = tf.keras.mixed_precision.Policy('mixed_bfloat16')
                        tf.keras.mixed_precision.set_global_policy(policy)
                        selected_policy = 'mixed_bfloat16'
                        logger.info("Mixed precision BF16 enabled (MIXED_PRECISION=bf16)")
                    except Exception as e:
                        logger.warning(f"BF16 not supported: {e}, falling back to FP16")
                        precision_mode = 'fp16'
                elif precision_mode == 'fp16':
                    policy = tf.keras.mixed_precision.Policy('mixed_float16')
                    tf.keras.mixed_precision.set_global_policy(policy)
                    selected_policy = 'mixed_float16'
                    logger.info("Mixed precision FP16 enabled (MIXED_PRECISION=fp16)")
                else:
                    try:
                        policy = tf.keras.mixed_precision.Policy('mixed_bfloat16')
                        tf.keras.mixed_precision.set_global_policy(policy)
                        selected_policy = 'mixed_bfloat16'
                        logger.info("Mixed precision BF16 enabled (auto-detected)")
                    except Exception:
                        try:
                            policy = tf.keras.mixed_precision.Policy('mixed_float16')
                            tf.keras.mixed_precision.set_global_policy(policy)
                            selected_policy = 'mixed_float16'
                            logger.info("Mixed precision FP16 enabled (BF16 not available)")
                        except Exception as e2:
                            logger.warning(f"Mixed precision not available: {e2}")
                            selected_policy = 'float32'
                
                if selected_policy == 'float32':
                    policy = tf.keras.mixed_precision.Policy('float32')
                    tf.keras.mixed_precision.set_global_policy(policy)
                
                self.gpu_available = True
                self.mixed_precision_enabled = selected_policy != 'float32'
                self.precision_policy = selected_policy
            else:
                logger.info(f"TensorFlow {tf_version}: No GPU detected, using CPU (float32)")
                logger.info("  Note: XGBoost always uses CPU mode for compatibility")
                policy = tf.keras.mixed_precision.Policy('float32')
                tf.keras.mixed_precision.set_global_policy(policy)
                self.gpu_available = False
                self.mixed_precision_enabled = False
                self.precision_policy = 'float32'
                
        except Exception as e:
            logger.warning(f"GPU configuration error: {e} - falling back to CPU")
            try:
                policy = tf.keras.mixed_precision.Policy('float32')
                tf.keras.mixed_precision.set_global_policy(policy)
            except:
                pass
            self.gpu_available = False
            self.mixed_precision_enabled = False
            self.precision_policy = 'float32'
    
    def prepare_data(self, df, lookback=60, ticker=None, use_total_return=False):
        """Prepare data for LSTM training with optional total return adjustment.
        
        Args:
            df: DataFrame with 'close' column
            lookback: Number of days to look back for each sample
            ticker: Stock ticker (required for total return calculation)
            use_total_return: If True and dividends exist, use total return instead of raw close
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        self.used_total_return = False
        
        if use_total_return and ticker:
            try:
                from utils.dividend_fetcher import adjust_prices_for_total_return
                df, self.used_total_return = adjust_prices_for_total_return(df, ticker)
                if self.used_total_return:
                    logger.info(f"Using total return prices for {ticker} LSTM training")
            except Exception as e:
                logger.warning(f"Failed to apply total return for {ticker}: {e}")
        
        data = df[['close']].values
        
        scaled_data = self.scaler.fit_transform(data)
        
        X, y = [], []
        for i in range(lookback, len(scaled_data)):
            X.append(scaled_data[i-lookback:i, 0])
            y.append(scaled_data[i, 0])
        
        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        
        return X_train, X_test, y_train, y_test
    
    def prepare_dataset(self, df, lookback=60, batch_size=32, ticker=None, use_total_return=False, shuffle=True):
        """Prepare tf.data.Dataset for efficient GPU training on DGX Spark.
        
        Uses tf.data pipeline with windowing, caching, prefetching for optimal throughput.
        This eliminates Python overhead and keeps the GPU fed during training.
        
        Args:
            df: DataFrame with 'close' column
            lookback: Number of days to look back for each sample
            batch_size: Batch size for training
            ticker: Stock ticker (required for total return calculation)
            use_total_return: If True and dividends exist, use total return
            shuffle: Whether to shuffle training data
            
        Returns:
            Tuple of (train_ds, val_ds, X_test_np, y_test_np) - datasets + numpy for eval
        """
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow not available for tf.data pipeline")
        
        tf, keras, layers = _ensure_tf()
        
        self.used_total_return = False
        
        if use_total_return and ticker:
            try:
                from utils.dividend_fetcher import adjust_prices_for_total_return
                df, self.used_total_return = adjust_prices_for_total_return(df, ticker)
                if self.used_total_return:
                    logger.info(f"Using total return prices for {ticker} tf.data training")
            except Exception as e:
                logger.warning(f"Failed to apply total return for {ticker}: {e}")
        
        data = df[['close']].values
        scaled_data = self.scaler.fit_transform(data)
        scaled_close = scaled_data.flatten().astype(np.float32)
        
        split_idx = int(0.8 * len(scaled_close))
        train_data = scaled_close[:split_idx]
        val_data = scaled_close[split_idx - lookback:]
        
        def make_dataset(data_array, is_training=True):
            ds = tf.data.Dataset.from_tensor_slices(data_array)
            ds = ds.window(lookback + 1, shift=1, drop_remainder=True)
            ds = ds.flat_map(lambda w: w.batch(lookback + 1))
            ds = ds.map(lambda w: (tf.reshape(w[:-1], (lookback, 1)), w[-1]), 
                       num_parallel_calls=tf.data.AUTOTUNE)
            
            ds = ds.cache()
            
            if is_training and shuffle:
                ds = ds.shuffle(buffer_size=min(1000, len(data_array)))
            
            ds = ds.batch(batch_size, drop_remainder=is_training)
            
            if is_training:
                ds = ds.repeat()
            
            ds = ds.prefetch(tf.data.AUTOTUNE)
            
            return ds
        
        n_train_samples = len(train_data) - lookback
        n_val_samples = len(val_data) - lookback
        
        if n_train_samples < batch_size:
            raise ValueError(f"Insufficient training data: {n_train_samples} samples < {batch_size} batch_size. Need at least {lookback + batch_size} data points.")
        if n_val_samples < 1:
            raise ValueError(f"Insufficient validation data: need at least {lookback + 1} data points after 80% split.")
        
        steps_per_epoch = max(1, (n_train_samples + batch_size - 1) // batch_size)
        val_batches = n_val_samples // batch_size
        validation_steps = val_batches if val_batches > 0 else None
        
        train_ds = make_dataset(train_data, is_training=True)
        val_ds = make_dataset(val_data, is_training=False)
        
        X_test, y_test = [], []
        for i in range(lookback, len(val_data)):
            X_test.append(val_data[i-lookback:i])
            y_test.append(val_data[i])
        X_test_np = np.array(X_test).reshape(-1, lookback, 1)
        y_test_np = np.array(y_test)
        
        logger.info(f"tf.data pipeline: steps_per_epoch={steps_per_epoch}, validation_steps={validation_steps}, batch_size={batch_size}")
        
        return train_ds, val_ds, X_test_np, y_test_np, steps_per_epoch, validation_steps
    
    def _make_rnn(self, layer_cls, units, **kwargs):
        """
        Create an RNN layer (LSTM/GRU) with optional cuDNN disabled for GB10 compatibility.
        
        On GB10 hardware with cuDNN 9 + TF 2.17, fused cuDNN RNN kernels can fail
        mid-training with "Sequence lengths for RNN are required from CUDNN 9.0+".
        
        Uses a 3-level fallback strategy when DISABLE_CUDNN_RNN=1:
        1. Try use_cudnn=False (best when supported by Keras build)
        2. Force non-cuDNN via reset_after=False (GRU) + unroll=True
        3. Last resort: recurrent_dropout=1e-6 blocks cuDNN in many builds
        
        Set DISABLE_CUDNN_RNN=1 for GB10/cuDNN 9 environments.
        """
        import os
        disable_cudnn = os.environ.get('DISABLE_CUDNN_RNN', '0') == '1'
        name = getattr(layer_cls, '__name__', str(layer_cls))
        
        if not disable_cudnn:
            return layer_cls(units, **kwargs)
        
        # Level 1: Prefer explicit use_cudnn=False if supported
        try:
            return layer_cls(units, use_cudnn=False, **kwargs)
        except TypeError:
            pass
        
        # Level 2: Force non-cuDNN via known incompatibilities
        forced = dict(kwargs)
        
        # GRU: reset_after=False tends to avoid cuDNN GRU kernel
        if 'GRU' in name and 'reset_after' not in forced:
            forced['reset_after'] = False
        
        # unroll=True forces a non-fused path (slower, but reliable)
        forced.setdefault('unroll', True)
        
        try:
            layer = layer_cls(units, **forced)
            logger.info(f"RNN: DISABLE_CUDNN_RNN=1 -> using non-cuDNN path via unroll=True for {name}")
            return layer
        except TypeError:
            pass
        
        # Level 3: Last resort - recurrent_dropout blocks cuDNN in many builds
        forced.pop('unroll', None)
        forced.setdefault('recurrent_dropout', 1e-6)
        logger.info(f"RNN: DISABLE_CUDNN_RNN=1 -> using non-cuDNN path via recurrent_dropout for {name}")
        return layer_cls(units, **forced)
    
    def build_model(self, config, input_shape):
        tf, keras, layers = _ensure_tf()
        model_type = config.get('model_type', 'lstm')
        
        if model_type == 'conv1d_lstm_mc':
            model = self._build_conv1d_lstm_mc_model(input_shape, config)
            return model
        
        elif model_type == 'transformer':
            model = self._build_transformer_model(input_shape, config)
            return model
        
        # Get dense activation from config (v1.1.0)
        dense_activation = config.get('rnn_dense_activation', 'relu')
        dropout_rate = config.get('dropout_rate', 0.2)
        
        if model_type == 'gru':
            model = keras.Sequential([
                layers.Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
                layers.MaxPooling1D(pool_size=2),
                
                self._make_rnn(layers.GRU, config.get('lstm_units_1', 128), return_sequences=True),
                layers.Dropout(dropout_rate),
                
                self._make_rnn(layers.GRU, config.get('lstm_units_2', 64), return_sequences=False),
                layers.Dropout(dropout_rate),
                
                layers.Dense(32, activation=dense_activation),
                layers.Dropout(dropout_rate),
                
                layers.Dense(1, dtype='float32')
            ])
        
        elif model_type == 'bidirectional_lstm':
            model = keras.Sequential([
                layers.Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
                layers.MaxPooling1D(pool_size=2),
                
                layers.Bidirectional(self._make_rnn(layers.LSTM, config.get('lstm_units_1', 128), return_sequences=True)),
                layers.Dropout(dropout_rate),
                
                layers.Bidirectional(self._make_rnn(layers.LSTM, config.get('lstm_units_2', 64), return_sequences=False)),
                layers.Dropout(dropout_rate),
                
                layers.Dense(32, activation=dense_activation),
                layers.Dropout(dropout_rate),
                
                layers.Dense(1, dtype='float32')
            ])
        
        else:
            model = keras.Sequential([
                layers.Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
                layers.MaxPooling1D(pool_size=2),
                
                self._make_rnn(layers.LSTM, config.get('lstm_units_1', 128), return_sequences=True),
                layers.Dropout(dropout_rate),
                
                self._make_rnn(layers.LSTM, config.get('lstm_units_2', 64), return_sequences=False),
                layers.Dropout(dropout_rate),
                
                layers.Dense(32, activation=dense_activation),
                layers.Dropout(dropout_rate),
                
                layers.Dense(1, dtype='float32')
            ])
        
        # Get RNN advanced parameters (v1.1.0)
        learning_rate = config.get('learning_rate', 0.001)
        gradient_clipnorm = config.get('rnn_gradient_clipnorm', 1.0)
        weight_decay = config.get('rnn_weight_decay', 0.0)
        loss_function = config.get('loss_function', 'mse')
        
        # Configure optimizer with gradient clipping and weight decay
        if weight_decay > 0:
            optimizer = keras.optimizers.AdamW(
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                clipnorm=gradient_clipnorm if gradient_clipnorm > 0 else None
            )
        else:
            optimizer = keras.optimizers.Adam(
                learning_rate=learning_rate,
                clipnorm=gradient_clipnorm if gradient_clipnorm > 0 else None
            )
        
        # Loss function selection
        loss_map = {
            'mse': keras.losses.MeanSquaredError(),
            'mae': keras.losses.MeanAbsoluteError(),
            'huber': keras.losses.Huber(),
        }
        loss = loss_map.get(loss_function, keras.losses.MeanSquaredError())
        
        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=['mae']
        )
        
        return model
    
    def _build_conv1d_lstm_mc_model(self, input_shape, config):
        """
        Build Conv1D + LSTM model with MC Dropout for DGX Spark.
        
        Features:
        - Conv1D feature extraction with BatchNormalization
        - MCDropout for uncertainty quantification during inference
        - Optimized for mixed precision training on Grace Blackwell
        
        Args:
            input_shape: Input tensor shape (timesteps, features)
            config: Model configuration dict
            
        Returns:
            Compiled Keras model
        """
        tf, keras, layers = _ensure_tf()
        
        dropout_rate = config.get('dropout_rate', 0.2)
        lstm_units_1 = config.get('lstm_units_1', 128)
        lstm_units_2 = config.get('lstm_units_2', 64)
        learning_rate = config.get('learning_rate', 0.001)
        
        # Use MCDropout if available, otherwise fall back to regular Dropout
        try:
            DropoutLayer = get_mc_dropout_class()
        except Exception:
            DropoutLayer = layers.Dropout
        
        model = keras.Sequential([
            # Conv1D feature extraction
            layers.Conv1D(64, 3, activation='relu', padding='same', input_shape=input_shape),
            layers.BatchNormalization(),
            DropoutLayer(dropout_rate),
            
            # First LSTM layer
            self._make_rnn(layers.LSTM, lstm_units_1, return_sequences=True),
            layers.BatchNormalization(),
            DropoutLayer(dropout_rate),
            
            # Second LSTM layer
            self._make_rnn(layers.LSTM, lstm_units_2),
            layers.BatchNormalization(),
            DropoutLayer(dropout_rate),
            
            # Dense layers
            layers.Dense(32, activation='relu'),
            layers.Dense(1, dtype='float32')  # Output always float32 for mixed precision
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def _build_transformer_model(self, input_shape, config):
        """
        Build Transformer Encoder model for stock price prediction.
        
        Features:
        - Multi-head self-attention for temporal pattern learning
        - Positional encoding (learnable embeddings)
        - Feed-forward layers with GELU activation
        - Global average pooling for sequence-to-value regression
        - Optimized for GPU with mixed precision support
        
        Args:
            input_shape: Input tensor shape (seq_len, n_features)
            config: Model configuration dict
            
        Returns:
            Compiled Keras model with model_type='transformer'
        """
        tf, keras, layers = _ensure_tf()
        
        seq_len = input_shape[0]
        n_features = input_shape[1] if len(input_shape) > 1 else 1
        
        d_model = config.get('d_model', 64)
        n_heads = config.get('n_heads', 4)
        ff_dim = config.get('ff_dim', d_model * 2)
        n_layers = config.get('n_layers', 2)
        dropout_rate = config.get('dropout_rate', 0.1)
        learning_rate = config.get('learning_rate', 0.001)
        
        inputs = keras.Input(shape=input_shape)
        
        x = layers.Dense(d_model)(inputs)
        
        pos_emb = layers.Embedding(input_dim=seq_len, output_dim=d_model)
        positions = tf.range(start=0, limit=seq_len, delta=1)
        x = x + pos_emb(positions)
        
        for _ in range(n_layers):
            attn = layers.MultiHeadAttention(num_heads=n_heads, key_dim=d_model)(x, x)
            attn = layers.Dropout(dropout_rate)(attn)
            x = layers.LayerNormalization(epsilon=1e-6)(x + attn)
            
            ff = layers.Dense(ff_dim, activation="gelu")(x)
            ff = layers.Dropout(dropout_rate)(ff)
            ff = layers.Dense(d_model)(ff)
            x = layers.LayerNormalization(epsilon=1e-6)(x + ff)
        
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dropout(dropout_rate)(x)
        
        outputs = layers.Dense(1, dtype='float32')(x)
        
        model = keras.Model(inputs, outputs, name="transformer_regressor")
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss="mse",
            metrics=['mae']
        )
        
        return model
    
    def _normalize_model_type(self, model_type: str) -> str:
        """Normalize model type string for remote server compatibility."""
        model_type = model_type.lower().strip()
        mapping = {
            'lstm': 'LSTM',
            'gru': 'GRU',
            'bilstm': 'BiLSTM',
            'bidirectional_lstm': 'BiLSTM',
            'bidirectional': 'BiLSTM',
            'bi-lstm': 'BiLSTM',
            'transformer': 'Transformer',
        }
        return mapping.get(model_type, 'LSTM')
    
    def train_model(self, df, config, progress_bar=None, status_text=None, extra_callbacks=None):
        """
        Train a model using the appropriate backend (remote or local).
        
        Args:
            df: DataFrame with stock price data
            config: Training configuration dict
            progress_bar: Optional Streamlit progress bar
            status_text: Optional Streamlit status text widget
            extra_callbacks: Optional list of additional Keras callbacks (e.g., job control)
            
        Returns:
            Dict with model, history, test_score, and success flag
        """
        raw_model_type = config.get('model_type', 'LSTM')
        normalized_type = self._normalize_model_type(raw_model_type)
        
        use_remote_now = should_use_remote(TaskType.TRAINING) if self.remote_client and self.remote_client.is_configured else False
        
        if use_remote_now and normalized_type in ['LSTM', 'GRU', 'BiLSTM']:
            return self._train_model_remote(df, config, progress_bar, status_text)
        else:
            return self._train_model_local(df, config, progress_bar, status_text, extra_callbacks)
    
    def _train_model_remote(self, df, config, progress_bar=None, status_text=None):
        """Train model on remote GPU server."""
        try:
            if status_text:
                status_text.text("Offloading training to remote GPU server...")
            
            lookback = config.get('lookback', 60)
            epochs = config.get('epochs', 50)
            batch_size = config.get('batch_size', 32)
            raw_model_type = config.get('model_type', 'LSTM')
            model_type = self._normalize_model_type(raw_model_type)
            hidden_units = config.get('lstm_units_1', 128)
            dropout = config.get('dropout_rate', 0.2)
            
            if 'close' in df.columns:
                target_col = 'close'
            elif 'Close' in df.columns:
                target_col = 'Close'
            else:
                target_col = df.columns[0]
            
            df_clean = df.copy()
            if 'date' in df_clean.columns:
                df_clean['Date'] = df_clean['date'].astype(str)
                df_clean = df_clean.drop(columns=['date'])
            elif 'Date' in df_clean.columns:
                df_clean['Date'] = df_clean['Date'].astype(str)
            
            df_clean['Close'] = df_clean[target_col]
            
            data_records = df_clean.to_dict('records')
            
            if progress_bar:
                progress_bar.progress(0.1)
            
            if status_text:
                status_text.text(f"Training {model_type} on remote GPU ({epochs} epochs)...")
            
            logger.info(f"Sending training request to remote GPU: {model_type}, {epochs} epochs")
            
            result = self.remote_client.train_model(
                data=data_records,
                target_column='Close',
                sequence_length=lookback,
                epochs=epochs,
                batch_size=batch_size,
                model_type=model_type,
                hidden_units=hidden_units,
                dropout=dropout
            )
            
            if progress_bar:
                progress_bar.progress(1.0)
            
            if status_text:
                training_time = result.get('training_time_seconds', 0)
                status_text.text(f"Remote training complete! ({training_time:.1f}s on GPU)")
            
            logger.info(f"Remote training successful: {result.get('metrics', {})}")
            
            tf, keras, layers = _ensure_tf()
            model = keras.models.model_from_json(result['model_config_json'])
            
            weights = result.get('model_weights', [])
            if weights:
                model.set_weights([np.array(w) for w in weights])
            
            model.compile(optimizer='adam', loss='mse', metrics=['mae'])
            
            scaler_params = result.get('scaler_params', {})
            if scaler_params:
                # Check which type of scaler we have and what params are available
                if self.use_standard_scaler:
                    # StandardScaler needs mean_ and scale_ (and var_ = scale_^2)
                    if 'mean' in scaler_params and 'scale' in scaler_params:
                        scale_arr = np.array(scaler_params.get('scale', [1]))
                        self.scaler.mean_ = np.array(scaler_params.get('mean', [0]))
                        self.scaler.scale_ = scale_arr
                        # var_ must be scale_^2 for StandardScaler consistency
                        self.scaler.var_ = np.array(scaler_params.get('var', np.square(scale_arr)))
                        self.scaler.n_features_in_ = 1
                        self.scaler.n_samples_seen_ = scaler_params.get('n_samples_seen', 1)
                        logger.info("StandardScaler reconstructed from remote training params")
                    else:
                        # Remote server sent MinMaxScaler params - fallback to MinMaxScaler
                        logger.warning("Remote sent MinMaxScaler params, creating MinMaxScaler for compatibility")
                        self.scaler = MinMaxScaler()
                        self.use_standard_scaler = False  # Update flag to match actual scaler
                        self.scaler.data_min_ = np.array(scaler_params.get('data_min', [0]))
                        self.scaler.data_max_ = np.array(scaler_params.get('data_max', [1]))
                        self.scaler.scale_ = np.array(scaler_params.get('scale', [1]))
                        self.scaler.min_ = np.array(scaler_params.get('min', [0]))
                        self.scaler.n_features_in_ = 1
                        self.scaler.feature_range = (0, 1)
                else:
                    # MinMaxScaler needs data_min_, data_max_, scale_, min_
                    self.scaler.data_min_ = np.array(scaler_params.get('data_min', [0]))
                    self.scaler.data_max_ = np.array(scaler_params.get('data_max', [1]))
                    self.scaler.scale_ = np.array(scaler_params.get('scale', [1]))
                    self.scaler.min_ = np.array(scaler_params.get('min', [0]))
                    self.scaler.n_features_in_ = 1
                    self.scaler.feature_range = (0, 1)
                    logger.info("MinMaxScaler reconstructed from remote training params")
            
            self._remote_scaler_params = scaler_params
            self._remote_model_weights = weights
            self._remote_model_config = result['model_config_json']
            
            return {
                'success': True,
                'model': model,
                'history': result.get('training_history', {}),
                'test_score': [result['metrics'].get('mse', 0), result['metrics'].get('mae', 0)],
                'remote_trained': True,
                'scaler_params': result.get('scaler_params', {}),
                'model_weights': weights,
                'model_config_json': result['model_config_json']
            }
            
        except Exception as e:
            logger.warning(f"Remote training failed, falling back to local: {e}")
            if status_text:
                status_text.text("Remote training failed, using local CPU...")
            return self._train_model_local(df, config, progress_bar, status_text)
    
    def _compute_time_weights(self, n_samples, decay_factor=0.01):
        """
        Compute exponential time weights for training samples.
        
        More recent samples get higher weights, allowing the model to
        prioritize learning from recent market patterns while still
        benefiting from historical data.
        
        Args:
            n_samples: Number of training samples
            decay_factor: Controls decay rate (higher = more emphasis on recent)
            
        Returns:
            numpy array of sample weights
        """
        # Exponential decay: weight = exp(-decay_factor * time_from_end)
        # time_from_end goes from n_samples-1 (oldest) to 0 (newest)
        time_indices = np.arange(n_samples)
        time_from_end = n_samples - 1 - time_indices
        weights = np.exp(-decay_factor * time_from_end)
        
        # Normalize so mean weight = 1 (preserves loss scale)
        weights = weights / weights.mean()
        
        return weights
    
    def _train_model_local(self, df, config, progress_bar=None, status_text=None, extra_callbacks=None):
        """Train model locally with optional time-weighted learning.
        
        Uses tf.data pipeline when USE_TFDATA=1 (default) for optimal DGX Spark performance.
        Falls back to NumPy arrays when USE_TFDATA=0.
        
        Args:
            extra_callbacks: Optional list of additional Keras callbacks (e.g., job control)
        """
        tf, keras, layers = _ensure_tf()
        try:
            lookback = config.get('lookback', 60)
            epochs = config.get('epochs', 50)
            batch_size = config.get('batch_size', 32)
            use_time_weights = config.get('use_time_weights', True)
            time_decay = config.get('time_decay', 0.01)
            ticker = config.get('ticker')
            use_total_return = config.get('use_total_return', False)
            
            use_tfdata = USE_TFDATA and TF_AVAILABLE
            
            steps_per_epoch = None
            validation_steps = None
            
            if use_tfdata:
                logger.info("Using tf.data pipeline for optimal CPU throughput")
                train_ds, val_ds, X_test, y_test, steps_per_epoch, validation_steps = self.prepare_dataset(
                    df, lookback, batch_size, ticker=ticker, use_total_return=use_total_return
                )
                sample_weight = None
            else:
                X_train, X_test, y_train, y_test = self.prepare_data(
                    df, lookback, ticker=ticker, use_total_return=use_total_return
                )
                sample_weight = None
                if use_time_weights:
                    sample_weight = self._compute_time_weights(len(y_train), time_decay)
                    logger.info(f"Using time-weighted training (decay={time_decay})")
            
            model = self.build_model(config, input_shape=(lookback, 1))
            
            autotune_result = None
            if BATCH_AUTOTUNE and use_tfdata:
                logger.info("Running batch size autotune...")
                autotune_result = autotune_batch_size(model, train_ds)
                selected_batch = autotune_result['batch_size']
                if selected_batch != batch_size:
                    logger.info(f"Autotune: rebatching train_ds from {batch_size} to {selected_batch}")
                    train_ds, val_ds, X_test, y_test, steps_per_epoch, validation_steps = self.prepare_dataset(
                        df, lookback, selected_batch, ticker=ticker, use_total_return=use_total_return
                    )
                    batch_size = selected_batch
            
            class ProgressCallback(keras.callbacks.Callback):
                def __init__(self, progress_bar, status_text, total_epochs):
                    self.progress_bar = progress_bar
                    self.status_text = status_text
                    self.total_epochs = total_epochs
                
                def on_epoch_end(self, epoch, logs=None):
                    if self.progress_bar:
                        self.progress_bar.progress((epoch + 1) / self.total_epochs)
                    if self.status_text:
                        self.status_text.text(
                            f"Epoch {epoch + 1}/{self.total_epochs} - "
                            f"Loss: {logs['loss']:.4f} - "
                            f"Val Loss: {logs['val_loss']:.4f}"
                        )
            
            callbacks = []
            if progress_bar and status_text:
                callbacks.append(ProgressCallback(progress_bar, status_text, epochs))
            
            # Early stopping config (v1.1.0)
            early_stop_cfg = config.get('early_stopping_config', {})
            if isinstance(early_stop_cfg, str):
                try:
                    early_stop_cfg = json.loads(early_stop_cfg)
                except:
                    early_stop_cfg = {}
            early_stop_enabled = early_stop_cfg.get('enabled', True) if early_stop_cfg else True
            early_stop_patience = early_stop_cfg.get('patience', 10) if early_stop_cfg else 10
            early_stop_min_delta = early_stop_cfg.get('min_delta', 0.0001) if early_stop_cfg else 0.0001
            early_stop_monitor = early_stop_cfg.get('monitor', 'val_loss') if early_stop_cfg else 'val_loss'
            
            if early_stop_enabled:
                callbacks.append(keras.callbacks.EarlyStopping(
                    monitor=early_stop_monitor,
                    patience=early_stop_patience,
                    min_delta=early_stop_min_delta,
                    restore_best_weights=True
                ))
            
            # Learning rate scheduler config (v1.1.0)
            lr_sched_cfg = config.get('lr_scheduler_config', {})
            if isinstance(lr_sched_cfg, str):
                try:
                    lr_sched_cfg = json.loads(lr_sched_cfg)
                except:
                    lr_sched_cfg = {}
            lr_sched_enabled = lr_sched_cfg.get('enabled', True) if lr_sched_cfg else True
            lr_factor = lr_sched_cfg.get('factor', 0.5) if lr_sched_cfg else 0.5
            lr_patience = lr_sched_cfg.get('patience', 5) if lr_sched_cfg else 5
            lr_min = lr_sched_cfg.get('min_lr', 1e-5) if lr_sched_cfg else 1e-5
            
            if lr_sched_enabled:
                callbacks.append(keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=lr_factor,
                    patience=lr_patience,
                    min_lr=lr_min,
                    verbose=0
                ))
            
            if extra_callbacks:
                callbacks.extend(extra_callbacks)
            
            profile_logdir = None
            if PROFILE_MODE and TF_AVAILABLE:
                import tempfile
                profile_logdir = tempfile.mkdtemp(prefix='tf_profile_')
                logger.info(f"Profiling enabled: traces will be saved to {profile_logdir}")
            
            if use_tfdata:
                if profile_logdir:
                    profile_epochs = min(epochs, 5)
                    with tf.profiler.experimental.Profile(profile_logdir):
                        history = model.fit(
                            train_ds,
                            epochs=profile_epochs,
                            steps_per_epoch=steps_per_epoch,
                            validation_data=val_ds,
                            validation_steps=validation_steps,
                            callbacks=callbacks,
                            verbose=0
                        )
                    if epochs > profile_epochs:
                        history2 = model.fit(
                            train_ds,
                            epochs=epochs,
                            steps_per_epoch=steps_per_epoch,
                            validation_data=val_ds,
                            validation_steps=validation_steps,
                            callbacks=callbacks,
                            verbose=0,
                            initial_epoch=profile_epochs
                        )
                        for key in history.history:
                            if key in history2.history:
                                history.history[key].extend(history2.history[key])
                else:
                    history = model.fit(
                        train_ds,
                        epochs=epochs,
                        steps_per_epoch=steps_per_epoch,
                        validation_data=val_ds,
                        validation_steps=validation_steps,
                        callbacks=callbacks,
                        verbose=0
                    )
            else:
                if profile_logdir:
                    profile_epochs = min(epochs, 5)
                    with tf.profiler.experimental.Profile(profile_logdir):
                        history = model.fit(
                            X_train, y_train,
                            epochs=profile_epochs,
                            batch_size=batch_size,
                            validation_data=(X_test, y_test),
                            sample_weight=sample_weight,
                            callbacks=callbacks,
                            verbose=0
                        )
                    if epochs > profile_epochs:
                        history2 = model.fit(
                            X_train, y_train,
                            epochs=epochs,
                            batch_size=batch_size,
                            validation_data=(X_test, y_test),
                            sample_weight=sample_weight,
                            callbacks=callbacks,
                            verbose=0,
                            initial_epoch=profile_epochs
                        )
                        for key in history.history:
                            if key in history2.history:
                                history.history[key].extend(history2.history[key])
                else:
                    history = model.fit(
                        X_train, y_train,
                        epochs=epochs,
                        batch_size=batch_size,
                        validation_data=(X_test, y_test),
                        sample_weight=sample_weight,
                        callbacks=callbacks,
                        verbose=0
                    )
            
            test_predictions_scaled = model.predict(X_test, verbose=0).flatten()
            test_actuals_scaled = y_test.flatten()
            
            test_predictions = self.scaler.inverse_transform(test_predictions_scaled.reshape(-1, 1)).flatten()
            test_actuals = self.scaler.inverse_transform(test_actuals_scaled.reshape(-1, 1)).flatten()
            
            mse = float(np.mean((test_actuals - test_predictions) ** 2))
            mae = float(np.mean(np.abs(test_actuals - test_predictions)))
            rmse = float(np.sqrt(mse))
            
            backtest = {
                'predictions': test_predictions.tolist(),
                'actuals': test_actuals.tolist(),
                'count': len(test_predictions)
            }
            
            result = {
                'success': True,
                'model': model,
                'history': history.history,
                'test_score': model.evaluate(X_test, y_test, verbose=0),
                'used_total_return': getattr(self, 'used_total_return', False),
                'used_tfdata': use_tfdata,
                'batch_size_used': batch_size,
                'precision_policy': getattr(self, 'precision_policy', 'float32'),
                'backtest': backtest,
                'metrics': {'mse': mse, 'mae': mae, 'rmse': rmse}
            }
            if autotune_result:
                result['autotune'] = autotune_result
            if profile_logdir:
                result['profile_logdir'] = profile_logdir
            return result
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def train_xgboost_model(self, df, config, progress_bar=None, status_text=None):
        """
        Train an XGBoost model with GPU acceleration on DGX Spark.
        
        Uses device='cuda' and tree_method='hist' when GPU is available.
        This provides significant speedup for gradient boosting on large datasets.
        
        Args:
            df: DataFrame with stock price data
            config: Training configuration dict
            progress_bar: Optional Streamlit progress bar
            status_text: Optional Streamlit status text widget
            
        Returns:
            Dict with model, predictions, and metrics
        """
        try:
            lookback = config.get('lookback', 60)
            
            # Core XGBoost parameters
            n_estimators = config.get('xgboost_n_estimators', config.get('n_estimators', 200))
            max_depth = config.get('xgboost_max_depth', config.get('max_depth', 6))
            learning_rate = config.get('xgboost_learning_rate', config.get('learning_rate', 0.1))
            
            # Advanced XGBoost parameters (v1.1.0)
            subsample = config.get('xgboost_subsample', 0.8)
            colsample_bytree = config.get('xgboost_colsample_bytree', 0.8)
            gamma = config.get('xgboost_gamma', 0.0)
            min_child_weight = config.get('xgboost_min_child_weight', 1)
            reg_lambda = config.get('xgboost_reg_lambda', 1.0)
            reg_alpha = config.get('xgboost_reg_alpha', 0.0)
            early_stopping_rounds = config.get('xgboost_early_stopping_rounds', 25)
            seed = config.get('seed', 42)
            
            device, tree_method = get_xgboost_device()
            
            if status_text:
                status_text.text(f"Preparing data (lookback={lookback})...")
            
            data = df[['close']].values
            scaled_data = self.scaler.fit_transform(data)
            
            X, y = [], []
            for i in range(lookback, len(scaled_data)):
                X.append(scaled_data[i-lookback:i, 0])
                y.append(scaled_data[i, 0])
            
            X, y = np.array(X), np.array(y)
            
            split = int(0.8 * len(X))
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]
            
            if status_text:
                device_name = "GPU (CUDA)" if device == 'cuda' else "CPU"
                status_text.text(f"Training XGBoost on {device_name}...")
            
            model = xgb.XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                gamma=gamma,
                min_child_weight=min_child_weight,
                reg_lambda=reg_lambda,
                reg_alpha=reg_alpha,
                device=device,
                tree_method=tree_method,
                objective='reg:squarederror',
                random_state=seed
            )
            
            model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                early_stopping_rounds=early_stopping_rounds if early_stopping_rounds > 0 else None,
                verbose=False
            )
            
            if progress_bar:
                progress_bar.progress(1.0)
            
            y_pred_scaled = model.predict(X_test)
            
            # Inverse transform to get real USD prices for backtest and metrics
            test_predictions = self.scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
            test_actuals = self.scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
            
            # Calculate metrics in real USD price space
            mse = float(np.mean((test_actuals - test_predictions) ** 2))
            mae = float(np.mean(np.abs(test_actuals - test_predictions)))
            rmse = float(np.sqrt(mse))
            
            backtest = {
                'predictions': test_predictions.tolist(),
                'actuals': test_actuals.tolist(),
                'count': len(test_predictions)
            }
            
            if status_text:
                status_text.text(f"Training complete! MAE: ${mae:.2f}, RMSE: ${rmse:.2f}")
            
            return {
                'success': True,
                'model': model,
                'model_type': 'xgboost',
                'device': device,
                'predictions': y_pred_scaled,
                'actuals': y_test,
                'mse': mse,
                'mae': mae,
                'rmse': rmse,
                'test_score': [mse, mae],
                'backtest': backtest,
                'metrics': {'mse': mse, 'mae': mae, 'rmse': rmse}
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def train_random_forest_model(self, df, config, progress_bar=None, status_text=None):
        """
        Train a Random Forest model for stock prediction.
        
        Args:
            df: DataFrame with stock price data
            config: Training configuration dict
            progress_bar: Optional Streamlit progress bar
            status_text: Optional Streamlit status text widget
            
        Returns:
            Dict with model, predictions, and metrics
        """
        try:
            lookback = config.get('lookback', 60)
            
            # Core Random Forest parameters
            n_estimators = config.get('rf_n_estimators', config.get('n_estimators', 200))
            max_depth = config.get('rf_max_depth', config.get('max_depth', 15))
            
            # Advanced Random Forest parameters (v1.1.0)
            max_features = config.get('rf_max_features', 'sqrt')
            min_samples_leaf = config.get('rf_min_samples_leaf', 10)
            min_samples_split = config.get('rf_min_samples_split', 2)
            bootstrap = config.get('rf_bootstrap', True)
            seed = config.get('seed', 42)
            
            if status_text:
                status_text.text(f"Preparing data (lookback={lookback})...")
            
            data = df[['close']].values
            scaled_data = self.scaler.fit_transform(data)
            
            X, y = [], []
            for i in range(lookback, len(scaled_data)):
                X.append(scaled_data[i-lookback:i, 0])
                y.append(scaled_data[i, 0])
            
            X, y = np.array(X), np.array(y)
            
            split = int(0.8 * len(X))
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]
            
            if status_text:
                status_text.text(f"Training Random Forest with {n_estimators} trees...")
            
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                max_features=max_features,
                min_samples_leaf=min_samples_leaf,
                min_samples_split=min_samples_split,
                bootstrap=bootstrap,
                n_jobs=-1,
                random_state=seed
            )
            
            model.fit(X_train, y_train)
            
            if progress_bar:
                progress_bar.progress(1.0)
            
            y_pred_scaled = model.predict(X_test)
            
            # Inverse transform to get real USD prices for backtest and metrics
            test_predictions = self.scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
            test_actuals = self.scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
            
            # Calculate metrics in real USD price space
            mse = float(np.mean((test_actuals - test_predictions) ** 2))
            mae = float(np.mean(np.abs(test_actuals - test_predictions)))
            rmse = float(np.sqrt(mse))
            
            backtest = {
                'predictions': test_predictions.tolist(),
                'actuals': test_actuals.tolist(),
                'count': len(test_predictions)
            }
            
            if status_text:
                status_text.text(f"Training complete! MAE: ${mae:.2f}, RMSE: ${rmse:.2f}")
            
            return {
                'success': True,
                'model': model,
                'model_type': 'random_forest',
                'predictions': y_pred_scaled,
                'actuals': y_test,
                'mse': mse,
                'mae': mae,
                'rmse': rmse,
                'test_score': [mse, mae],
                'backtest': backtest,
                'metrics': {'mse': mse, 'mae': mae, 'rmse': rmse}
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def train_ensemble_model(self, df, config, progress_bar=None, status_text=None):
        """
        Train an ensemble model combining LSTM, GRU, XGBoost, and Random Forest.
        Weights models based on their validation performance (Inverse MAE).
        
        Args:
            df: DataFrame with stock price data
            config: Training configuration dict
            progress_bar: Optional Streamlit progress bar
            status_text: Optional Streamlit status text widget
            
        Returns:
            Dict with ensemble payload including sub_models, weights, and consensus data
        """
        try:
            results = {}
            # Define the diverse architectures to include in the consensus
            model_types = ['lstm', 'gru', 'xgboost', 'random_forest']
            total_models = len(model_types)
            
            for i, m_type in enumerate(model_types):
                if status_text:
                    status_text.text(f"Training {m_type.upper()} component ({i+1}/{total_models})...")
                
                # Logic for Keras-based temporal models
                if m_type in ['lstm', 'gru']:
                    m_config = config.copy()
                    m_config['model_type'] = m_type
                    res = self.train_model(df, m_config, progress_bar=None, status_text=None)
                # Logic for Gradient Boosting
                elif m_type == 'xgboost':
                    res = self.train_xgboost_model(df, config, progress_bar=None, status_text=None)
                # Logic for Bagging/Trees
                elif m_type == 'random_forest':
                    res = self.train_random_forest_model(df, config, progress_bar=None, status_text=None)
                
                if res.get('success'):
                    results[m_type] = res
                    logger.info(f"Ensemble: {m_type.upper()} trained successfully")
                else:
                    logger.warning(f"Ensemble: {m_type.upper()} failed - {res.get('error', 'unknown error')}")
                
                if progress_bar:
                    progress_bar.progress((i + 1) / total_models)

            if not results:
                return {'success': False, 'error': "All models in ensemble failed to train."}

            # --- CALCULATE PERFORMANCE-BASED WEIGHTS ---
            # We use Inverse MAE weighting: Better models get higher weights.
            # Safe MAE extraction to handle models that failed mid-training with empty test_score
            def _safe_get_mae(res: dict):
                """Return MAE float if present, else None. Handles various result shapes."""
                if not isinstance(res, dict):
                    return None
                if res.get("success") is False:
                    return None
                ts = res.get("test_score")
                if isinstance(ts, (list, tuple)) and len(ts) >= 2 and ts[1] is not None:
                    try:
                        return float(ts[1])
                    except (TypeError, ValueError):
                        pass
                if 'mae' in res and res['mae'] is not None:
                    try:
                        return float(res['mae'])
                    except (TypeError, ValueError):
                        pass
                metrics = res.get("metrics")
                if isinstance(metrics, dict):
                    for k in ("mae", "test_mae", "val_mae"):
                        if k in metrics and metrics[k] is not None:
                            try:
                                return float(metrics[k])
                            except (TypeError, ValueError):
                                pass
                return None
            
            maes = {}
            valid_results = {}
            models_excluded = []
            for m_type, res in results.items():
                mae = _safe_get_mae(res)
                if mae is None:
                    logger.warning(f"Ensemble: {m_type.upper()} has no valid MAE, excluding from weighted ensemble")
                    models_excluded.append({'model': m_type, 'reason': 'missing/invalid MAE'})
                    continue
                maes[m_type] = mae
                valid_results[m_type] = res
            
            models_used = list(valid_results.keys())
            
            if not maes:
                ensemble_mode = 'no_valid_models'
                logger.warning(f"Ensemble complete: ensemble_mode={ensemble_mode} valid_count=0 excluded_count={len(models_excluded)} models_used=[] models_excluded_names={[e['model'] for e in models_excluded]}")
                return {'success': False, 'error': "No valid models available for ensemble weighting (all missing MAE).", 'ensemble_mode': ensemble_mode, 'models_used': [], 'models_excluded': models_excluded}
            
            if len(valid_results) == 1:
                ensemble_mode = 'single_model_fallback'
                only_model = next(iter(valid_results.keys()))
                logger.info(f"Ensemble: Only {only_model.upper()} succeeded, using single-model fallback")
            else:
                ensemble_mode = 'full'
            
            epsilon = 1e-10  # Prevent division by zero
            inv_maes = {m: 1.0 / (mae + epsilon) for m, mae in maes.items()}
            total_inv_mae = sum(inv_maes.values())
            weights = {m: inv / total_inv_mae for m, inv in inv_maes.items()}
            
            if status_text:
                status_text.text("Ensemble complete with performance-based weighting!")
                
            logger.info(f"Ensemble weights calculated: {weights}")

            # Prepare the ensemble structure for the predictor (use valid_results only)
            ensemble_payload = {
                'sub_models': {m: valid_results[m]['model'] for m in valid_results},
                'weights': weights,
                'model_type': 'ensemble'
            }
            
            # Aggregate average metrics for UI display (use valid_results only)
            mse_values = []
            mae_values = []
            for res in valid_results.values():
                if 'mse' in res:
                    mse_values.append(res['mse'])
                elif 'test_score' in res and len(res['test_score']) >= 1:
                    mse_values.append(res['test_score'][0])
                if 'mae' in res:
                    mae_values.append(res['mae'])
                elif 'test_score' in res and len(res['test_score']) >= 2:
                    mae_values.append(res['test_score'][1])
            
            avg_mse = np.mean(mse_values) if mse_values else 0.0
            avg_mae = np.mean(mae_values) if mae_values else 0.0
            avg_rmse = float(np.sqrt(avg_mse))
            
            # Extract history from LSTM/GRU for UI display (use first available from valid_results)
            ensemble_history = {'loss': [], 'val_loss': []}
            for m_type in ['lstm', 'gru']:
                if m_type in valid_results and 'history' in valid_results[m_type]:
                    ensemble_history = valid_results[m_type]['history']
                    break
            
            # Combine backtest data from all models using weighted average
            # First, collect all backtest data - FILTER OUT EMPTY SERIES (use valid_results only)
            backtest_data = {}
            for m_type in ['lstm', 'gru', 'xgboost', 'random_forest']:
                if m_type in valid_results and 'backtest' in valid_results[m_type]:
                    bt = valid_results[m_type]['backtest']
                    if bt and bt.get('count', 0) > 0 and bt.get('predictions') and bt.get('actuals'):
                        backtest_data[m_type] = {
                            'predictions': np.array(bt['predictions']),
                            'actuals': np.array(bt['actuals']),
                            'count': bt['count']
                        }
                    else:
                        logger.warning(f"Ensemble: {m_type.upper()} produced 0 predictions; excluding from backtest alignment")
            
            ensemble_metrics = {'mse': float(avg_mse), 'mae': float(avg_mae), 'rmse': avg_rmse}
            
            # If no valid backtest data from any model, return empty backtest payload
            if not backtest_data:
                backtest = build_backtest_payload(
                    predictions=[],
                    actuals=[],
                    model_type='ensemble',
                    metrics=ensemble_metrics,
                    config=config,
                    status='empty',
                    reason='All component models produced empty predictions'
                )
            else:
                # Find minimum length across all models (only non-empty ones)
                min_len = min(bd['count'] for bd in backtest_data.values())
                counts_str = ", ".join([f"{m}:{bd['count']}" for m, bd in backtest_data.items()])
                logger.info(f"Ensemble backtest alignment: min_len={min_len}, per-model counts={{{counts_str}}}")
                
                # Check if we have enough points after alignment
                if min_len < MIN_BACKTEST_POINTS:
                    backtest = build_backtest_payload(
                        predictions=[],
                        actuals=[],
                        model_type='ensemble',
                        metrics=ensemble_metrics,
                        config=config,
                        status='empty',
                        reason=f'Not enough aligned points: {min_len} < {MIN_BACKTEST_POINTS} required'
                    )
                else:
                    # Use last min_len elements (most recent predictions) from each model
                    combined_predictions = np.zeros(min_len)
                    combined_actuals = None
                    
                    for m_type, bd in backtest_data.items():
                        # Truncate to min_len from the end (keep most recent)
                        preds = bd['predictions'][-min_len:]
                        w = weights.get(m_type, 0)
                        combined_predictions += preds * w
                        
                        # Set actuals from first model (they should all be the same after alignment)
                        if combined_actuals is None:
                            combined_actuals = bd['actuals'][-min_len:]
                    
                    # Build the full backtest payload with plot_html
                    backtest = build_backtest_payload(
                        predictions=combined_predictions.tolist(),
                        actuals=combined_actuals.tolist() if combined_actuals is not None else [],
                        model_type='ensemble',
                        metrics=ensemble_metrics,
                        config=config,
                        status='complete'
                    )

            logger.info(f"Ensemble complete: ensemble_mode={ensemble_mode} valid_count={len(models_used)} excluded_count={len(models_excluded)} models_used={models_used} models_excluded_names={[e['model'] for e in models_excluded]}")
            
            return {
                'success': True,
                'model': ensemble_payload,
                'model_type': 'ensemble',
                'ensemble_mode': ensemble_mode,
                'models_used': models_used,
                'models_excluded': models_excluded,
                'individual_results': results,
                'weights': weights,
                'maes': maes,
                'test_score': [avg_mse, avg_mae],
                'history': ensemble_history,
                'backtest': backtest,
                'metrics': {'mse': float(avg_mse), 'mae': float(avg_mae), 'rmse': avg_rmse}
            }
            
        except Exception as e:
            logger.error(f"Ensemble training failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }

    def plot_training_history(self, history, metric='loss'):
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            y=history[metric],
            mode='lines',
            name=f'Training {metric}',
            line=dict(color='#00ff88', width=2)
        ))
        
        val_metric = f'val_{metric}'
        if val_metric in history:
            fig.add_trace(go.Scatter(
                y=history[val_metric],
                mode='lines',
                name=f'Validation {metric}',
                line=dict(color='#ff4444', width=2)
            ))
        
        fig.update_layout(
            title=f'Model {metric.upper()} over Epochs',
            xaxis_title='Epoch',
            yaxis_title=metric.upper(),
            template='plotly_dark',
            height=400,
            hovermode='x unified'
        )
        
        return fig
    
    def save_model(self, model, name, config):
        if not os.path.exists('models'):
            os.makedirs('models')
        
        model_path = os.path.join('models', f'{name}.h5')
        model.save(model_path)
        
        config_path = os.path.join('models', f'{name}_config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        return model_path
    
    def load_model(self, name):
        tf, keras, layers = _ensure_tf()
        model_path = os.path.join('models', f'{name}.h5')
        config_path = os.path.join('models', f'{name}_config.json')
        
        model = keras.models.load_model(model_path)
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        return model, config
    
    def save_to_registry(
        self,
        symbol: str,
        model,
        config: dict,
        result: dict,
        training_time: float = None,
        source: str = 'interactive',
        batch_job_id: str = None,
        name: str = None
    ) -> str:
        """
        Save a trained model to the model registry.
        
        Args:
            symbol: Stock ticker symbol
            model: The trained model (fallback if not in result)
            config: Training configuration
            result: Training result dict from train_model()
            training_time: Training duration in seconds
            source: 'interactive' or 'batch'
            batch_job_id: ID of batch job if applicable
            name: Optional custom name
            
        Returns:
            model_id: Unique identifier for the saved model
        """
        from utils.model_registry import ModelRegistry
        
        result_model_type = result.get('model_type') or config.get('model_type') or 'lstm'
        model_type = str(result_model_type).lower().strip()
        
        model_to_save = result.get('model', model)
        
        if model_type == 'xgboost' and not hasattr(model_to_save, 'save_model'):
            raise TypeError(
                f"save_to_registry mismatch: model_type='xgboost' but model is {type(model_to_save)} "
                f"(missing save_model). Check caller: you likely passed a Keras model while saving xgboost."
            )
        if model_type not in ('xgboost', 'random_forest', 'ensemble') and not hasattr(model_to_save, 'save'):
            raise TypeError(
                f"save_to_registry mismatch: model_type='{model_type}' but model is {type(model_to_save)} "
                f"(missing Keras .save())."
            )
        
        history = result.get('history', {}) or {}
        test_score = result.get('test_score', [None, None])
        
        if isinstance(test_score, (list, tuple)) and len(test_score) >= 2:
            val_loss = test_score[0]
            val_mae = test_score[1]
        else:
            val_loss = test_score if isinstance(test_score, (int, float)) else None
            val_mae = None
        
        metrics = {
            'val_loss': val_loss,
            'val_mae': val_mae,
            'train_loss': history.get('loss', [None])[-1] if history.get('loss') else None,
            'train_mae': history.get('mae', [None])[-1] if history.get('mae') else None,
            'mse': result.get('mse'),
            'training_samples': result.get('training_samples'),
            'validation_samples': result.get('validation_samples'),
            'total_epochs_run': len(history.get('loss', [])) if history.get('loss') else config.get('epochs'),
        }
        
        model_id = ModelRegistry.save_model(
            symbol=symbol,
            model_type=model_type,
            model=model_to_save,
            scaler=self.scaler,
            config=config,
            metrics=metrics,
            history=history,
            training_time=training_time,
            gpu_used=self.gpu_available,
            source=source,
            batch_job_id=batch_job_id,
            name=name
        )
        
        return model_id
