"""
ML Model Trainer for Jetson Thor
Trains LSTM/GRU models on GPU using TensorFlow/Keras
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime
import os
import json


class JetsonModelTrainer:
    """
    Trains stock prediction models on Jetson GPU
    Supports LSTM, GRU, and Bidirectional LSTM architectures
    """
    
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)
        
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"✓ Found {len(gpus)} GPU(s): {[gpu.name for gpu in gpus]}")
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        else:
            print("⚠ No GPU found, training will use CPU")
    
    def train(self, df: pd.DataFrame, config: dict) -> dict:
        """
        Train a model on the provided stock data
        
        Args:
            df: DataFrame with columns [Date, Open, High, Low, Close, Volume]
            config: Configuration dict containing:
                - model_type: "lstm", "gru", or "bidirectional_lstm"
                - sequence_length: int (default: 60)
                - epochs: int (default: 50)
                - batch_size: int (default: 32)
                - learning_rate: float (default: 0.001)
        
        Returns:
            dict: {
                "model_id": str,
                "metrics": dict,
                "history": dict
            }
        """
        model_type = config.get('model_type', 'lstm')
        sequence_length = config.get('sequence_length', 60)
        epochs = config.get('epochs', 50)
        batch_size = config.get('batch_size', 32)
        learning_rate = config.get('learning_rate', 0.001)
        
        print(f"Training {model_type} model...")
        print(f"Config: seq_len={sequence_length}, epochs={epochs}, batch_size={batch_size}")
        
        X_train, y_train, X_val, y_val, scaler = self._prepare_data(
            df, sequence_length
        )
        
        model = self._build_model(
            model_type=model_type,
            sequence_length=sequence_length,
            learning_rate=learning_rate
        )
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-7
                )
            ]
        )
        
        model_id = f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        model_path = os.path.join(self.models_dir, f"{model_id}.h5")
        scaler_path = os.path.join(self.models_dir, f"{model_id}_scaler.json")
        
        model.save(model_path)
        
        with open(scaler_path, 'w') as f:
            json.dump({
                'min': scaler.data_min_.tolist(),
                'max': scaler.data_max_.tolist(),
                'scale': scaler.scale_.tolist()
            }, f)
        
        print(f"✓ Model saved: {model_id}")
        
        return {
            'model_id': model_id,
            'metrics': {
                'final_loss': float(history.history['loss'][-1]),
                'final_val_loss': float(history.history['val_loss'][-1]),
                'epochs_trained': len(history.history['loss']),
                'best_val_loss': float(min(history.history['val_loss']))
            },
            'history': {
                'loss': [float(x) for x in history.history['loss']],
                'val_loss': [float(x) for x in history.history['val_loss']]
            }
        }
    
    def _prepare_data(self, df: pd.DataFrame, sequence_length: int):
        """Prepare training data with proper scaling and sequencing"""
        
        if 'Close' not in df.columns:
            raise ValueError("DataFrame must contain 'Close' column")
        
        data = df[['Close']].values
        
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)
        
        X, y = [], []
        for i in range(sequence_length, len(scaled_data)):
            X.append(scaled_data[i-sequence_length:i, 0])
            y.append(scaled_data[i, 0])
        
        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        
        return X_train, y_train, X_val, y_val, scaler
    
    def _build_model(self, model_type: str, sequence_length: int, learning_rate: float):
        """Build the neural network architecture"""
        
        model = keras.Sequential()
        
        model.add(layers.Conv1D(
            filters=64,
            kernel_size=3,
            activation='relu',
            input_shape=(sequence_length, 1)
        ))
        model.add(layers.MaxPooling1D(pool_size=2))
        
        if model_type == 'lstm':
            model.add(layers.LSTM(units=100, return_sequences=True))
            model.add(layers.Dropout(0.2))
            model.add(layers.LSTM(units=100, return_sequences=False))
            model.add(layers.Dropout(0.2))
            
        elif model_type == 'gru':
            model.add(layers.GRU(units=100, return_sequences=True))
            model.add(layers.Dropout(0.2))
            model.add(layers.GRU(units=100, return_sequences=False))
            model.add(layers.Dropout(0.2))
            
        elif model_type == 'bidirectional_lstm':
            model.add(layers.Bidirectional(layers.LSTM(units=100, return_sequences=True)))
            model.add(layers.Dropout(0.2))
            model.add(layers.Bidirectional(layers.LSTM(units=100, return_sequences=False)))
            model.add(layers.Dropout(0.2))
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        model.add(layers.Dense(units=50, activation='relu'))
        model.add(layers.Dense(units=1))
        
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss='mean_squared_error')
        
        print(f"✓ Built {model_type} model with {model.count_params():,} parameters")
        
        return model
