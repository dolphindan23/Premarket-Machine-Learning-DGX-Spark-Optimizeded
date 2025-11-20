import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import MinMaxScaler
import plotly.graph_objects as go
import json
import os
import xgboost as xgb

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
