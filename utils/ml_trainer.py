import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
import plotly.graph_objects as go
import json
import os
import xgboost as xgb

def get_xgboost_device():
    """
    Get the optimal XGBoost device and tree_method for DGX Spark.
    
    On DGX Spark GB10 with CUDA 13.0, use GPU acceleration.
    Returns: (device, tree_method) tuple
    """
    try:
        from utils.dgx_optimizer import GPU_AVAILABLE, IS_DGX_SPARK
        if GPU_AVAILABLE:
            return ('cuda', 'hist')
        else:
            return ('cpu', 'hist')
    except ImportError:
        pass
    
    try:
        import torch
        if torch.cuda.is_available():
            return ('cuda', 'hist')
    except ImportError:
        pass
    
    return ('cpu', 'hist')

class ModelTrainer:
    """
    ML Model Trainer optimized for NVIDIA DGX Spark GB10
    Features:
    - Grace Blackwell GPU acceleration
    - Mixed precision training (FP16)
    - XLA compiler optimization
    - Unified memory architecture support
    """
    
    def __init__(self):
        self.scaler = MinMaxScaler()
        self.model_type = 'lstm'
        self._configure_dgx_spark_optimizations()
    
    def _configure_dgx_spark_optimizations(self):
        """Configure TensorFlow for optimal DGX Spark GB10 performance"""
        try:
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                print(f"✓ TensorFlow GPU detected: {len(gpus)} device(s)")
                
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                    print(f"  {gpu.name}: Memory growth enabled (128GB unified memory)")
                
                tf.config.optimizer.set_jit(True)
                print("✓ XLA JIT compiler enabled for Grace Blackwell optimization")
                
                policy = tf.keras.mixed_precision.Policy('mixed_float16')
                tf.keras.mixed_precision.set_global_policy(policy)
                print("✓ Mixed precision (FP16) enabled for faster training")
                
                self.gpu_available = True
                self.mixed_precision_enabled = True
            else:
                print("⚠ No GPU detected - training will use CPU with float32")
                policy = tf.keras.mixed_precision.Policy('float32')
                tf.keras.mixed_precision.set_global_policy(policy)
                self.gpu_available = False
                self.mixed_precision_enabled = False
                
        except Exception as e:
            print(f"⚠ GPU configuration warning: {e}")
            policy = tf.keras.mixed_precision.Policy('float32')
            tf.keras.mixed_precision.set_global_policy(policy)
            self.gpu_available = False
            self.mixed_precision_enabled = False
    
    def prepare_data(self, df, lookback=60):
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
    
    def build_model(self, config, input_shape):
        model_type = config.get('model_type', 'lstm')
        
        if model_type == 'gru':
            model = keras.Sequential([
                layers.Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
                layers.MaxPooling1D(pool_size=2),
                
                layers.GRU(config.get('lstm_units_1', 128), return_sequences=True),
                layers.Dropout(config.get('dropout_rate', 0.2)),
                
                layers.GRU(config.get('lstm_units_2', 64), return_sequences=False),
                layers.Dropout(config.get('dropout_rate', 0.2)),
                
                layers.Dense(32, activation='relu'),
                layers.Dropout(config.get('dropout_rate', 0.2)),
                
                layers.Dense(1, dtype='float32')
            ])
        
        elif model_type == 'bidirectional_lstm':
            model = keras.Sequential([
                layers.Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
                layers.MaxPooling1D(pool_size=2),
                
                layers.Bidirectional(layers.LSTM(config.get('lstm_units_1', 128), return_sequences=True)),
                layers.Dropout(config.get('dropout_rate', 0.2)),
                
                layers.Bidirectional(layers.LSTM(config.get('lstm_units_2', 64), return_sequences=False)),
                layers.Dropout(config.get('dropout_rate', 0.2)),
                
                layers.Dense(32, activation='relu'),
                layers.Dropout(config.get('dropout_rate', 0.2)),
                
                layers.Dense(1, dtype='float32')
            ])
        
        else:
            model = keras.Sequential([
                layers.Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
                layers.MaxPooling1D(pool_size=2),
                
                layers.LSTM(config.get('lstm_units_1', 128), return_sequences=True),
                layers.Dropout(config.get('dropout_rate', 0.2)),
                
                layers.LSTM(config.get('lstm_units_2', 64), return_sequences=False),
                layers.Dropout(config.get('dropout_rate', 0.2)),
                
                layers.Dense(32, activation='relu'),
                layers.Dropout(config.get('dropout_rate', 0.2)),
                
                layers.Dense(1, dtype='float32')
            ])
        
        optimizer = keras.optimizers.Adam(learning_rate=0.001)
        loss = keras.losses.MeanSquaredError()
        
        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=['mae']
        )
        
        return model
    
    def train_model(self, df, config, progress_bar=None, status_text=None):
        try:
            lookback = config.get('lookback', 60)
            epochs = config.get('epochs', 50)
            batch_size = config.get('batch_size', 32)
            
            X_train, X_test, y_train, y_test = self.prepare_data(df, lookback)
            
            model = self.build_model(config, input_shape=(X_train.shape[1], 1))
            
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
            
            callbacks.append(keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ))
            
            history = model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=batch_size,
                validation_data=(X_test, y_test),
                callbacks=callbacks,
                verbose=0
            )
            
            return {
                'success': True,
                'model': model,
                'history': history.history,
                'test_score': model.evaluate(X_test, y_test, verbose=0)
            }
            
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
            n_estimators = config.get('n_estimators', 100)
            max_depth = config.get('max_depth', 6)
            learning_rate = config.get('learning_rate', 0.1)
            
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
                device=device,
                tree_method=tree_method,
                objective='reg:squarederror',
                random_state=42
            )
            
            model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                verbose=False
            )
            
            if progress_bar:
                progress_bar.progress(1.0)
            
            y_pred = model.predict(X_test)
            mse = np.mean((y_test - y_pred) ** 2)
            mae = np.mean(np.abs(y_test - y_pred))
            
            if status_text:
                status_text.text(f"Training complete! MSE: {mse:.6f}, MAE: {mae:.6f}")
            
            return {
                'success': True,
                'model': model,
                'model_type': 'xgboost',
                'device': device,
                'predictions': y_pred,
                'actuals': y_test,
                'mse': mse,
                'mae': mae,
                'test_score': [mse, mae]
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
            n_estimators = config.get('n_estimators', 100)
            max_depth = config.get('max_depth', 10)
            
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
                n_jobs=-1,
                random_state=42
            )
            
            model.fit(X_train, y_train)
            
            if progress_bar:
                progress_bar.progress(1.0)
            
            y_pred = model.predict(X_test)
            mse = np.mean((y_test - y_pred) ** 2)
            mae = np.mean(np.abs(y_test - y_pred))
            
            if status_text:
                status_text.text(f"Training complete! MSE: {mse:.6f}, MAE: {mae:.6f}")
            
            return {
                'success': True,
                'model': model,
                'model_type': 'random_forest',
                'predictions': y_pred,
                'actuals': y_test,
                'mse': mse,
                'mae': mae,
                'test_score': [mse, mae]
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def train_ensemble_model(self, df, config, progress_bar=None, status_text=None):
        """
        Train an ensemble model combining LSTM and XGBoost predictions.
        
        Args:
            df: DataFrame with stock price data
            config: Training configuration dict
            progress_bar: Optional Streamlit progress bar
            status_text: Optional Streamlit status text widget
            
        Returns:
            Dict with combined predictions and metrics
        """
        try:
            if status_text:
                status_text.text("Training LSTM component...")
            
            lstm_result = self.train_model(df, config, progress_bar=None, status_text=None)
            
            if progress_bar:
                progress_bar.progress(0.5)
            
            if status_text:
                status_text.text("Training XGBoost component...")
            
            xgb_result = self.train_xgboost_model(df, config, progress_bar=None, status_text=None)
            
            if progress_bar:
                progress_bar.progress(1.0)
            
            if not lstm_result.get('success') or not xgb_result.get('success'):
                error = lstm_result.get('error', '') or xgb_result.get('error', '')
                return {'success': False, 'error': f"Ensemble training failed: {error}"}
            
            if status_text:
                status_text.text("Ensemble training complete!")
            
            return {
                'success': True,
                'model': {'lstm': lstm_result['model'], 'xgboost': xgb_result['model']},
                'model_type': 'ensemble',
                'lstm_result': lstm_result,
                'xgboost_result': xgb_result,
                'test_score': [
                    (lstm_result['test_score'][0] + xgb_result['mse']) / 2,
                    (lstm_result['test_score'][1] + xgb_result['mae']) / 2
                ]
            }
            
        except Exception as e:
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
            model: The trained model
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
        
        model_type = config.get('model_type', 'lstm')
        
        history = result.get('history', {})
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
            model=model,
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
