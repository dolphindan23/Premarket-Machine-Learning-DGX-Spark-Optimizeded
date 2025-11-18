"""
Stock Price Predictor for Jetson Thor
Generates multi-day predictions with Monte Carlo uncertainty quantification
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
import os
import json


class JetsonPredictor:
    """
    Generate stock price predictions using trained models
    Supports Monte Carlo dropout for uncertainty estimation
    """
    
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        self.loaded_model = None
        self.loaded_scaler = None
        self.current_model_id = None
    
    def predict(self, df: pd.DataFrame, config: dict, model_id: str = None) -> dict:
        """
        Generate predictions for future stock prices
        
        Args:
            df: DataFrame with historical stock data
            config: Configuration dict containing:
                - days_ahead: int (number of days to predict)
                - mc_samples: int (Monte Carlo samples, default: 100)
                - sequence_length: int (default: 60)
            model_id: Optional ID of trained model to use
        
        Returns:
            dict: {
                "predictions": list[float],
                "dates": list[str]
            }
        """
        days_ahead = config.get('days_ahead', 7)
        mc_samples = config.get('mc_samples', 100)
        sequence_length = config.get('sequence_length', 60)
        
        if model_id and model_id != self.current_model_id:
            self._load_model(model_id)
        elif not self.loaded_model:
            model = self._build_default_model(sequence_length)
            scaler = MinMaxScaler(feature_range=(0, 1))
            data = df[['Close']].values
            scaler.fit(data)
            self.loaded_model = model
            self.loaded_scaler = scaler
        
        if 'Close' not in df.columns:
            raise ValueError("DataFrame must contain 'Close' column")
        
        data = df[['Close']].values
        scaled_data = self.loaded_scaler.transform(data)
        
        last_sequence = scaled_data[-sequence_length:].reshape(1, sequence_length, 1)
        
        predictions = []
        for _ in range(mc_samples):
            current_sequence = last_sequence.copy()
            day_predictions = []
            
            for _ in range(days_ahead):
                pred = self.loaded_model(current_sequence, training=True)
                pred_value = pred.numpy()[0, 0]
                day_predictions.append(pred_value)
                
                current_sequence = np.append(
                    current_sequence[:, 1:, :],
                    [[pred_value]],
                    axis=1
                ).reshape(1, sequence_length, 1)
            
            predictions.append(day_predictions)
        
        predictions = np.array(predictions)
        mean_predictions = np.mean(predictions, axis=0)
        
        mean_predictions_reshaped = mean_predictions.reshape(-1, 1)
        final_predictions = self.loaded_scaler.inverse_transform(mean_predictions_reshaped)
        
        last_date = pd.to_datetime(df['Date'].iloc[-1])
        future_dates = [(last_date + timedelta(days=i+1)).strftime('%Y-%m-%d') 
                       for i in range(days_ahead)]
        
        print(f"✓ Generated {days_ahead}-day predictions (MC samples: {mc_samples})")
        
        return {
            'predictions': final_predictions.flatten().tolist(),
            'dates': future_dates
        }
    
    def _load_model(self, model_id: str):
        """Load a previously trained model and its scaler"""
        model_path = os.path.join(self.models_dir, f"{model_id}.h5")
        scaler_path = os.path.join(self.models_dir, f"{model_id}_scaler.json")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_id}")
        
        self.loaded_model = keras.models.load_model(model_path)
        
        if os.path.exists(scaler_path):
            with open(scaler_path, 'r') as f:
                scaler_data = json.load(f)
            
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaler.data_min_ = np.array(scaler_data['min'])
            scaler.data_max_ = np.array(scaler_data['max'])
            scaler.scale_ = np.array(scaler_data['scale'])
            self.loaded_scaler = scaler
        else:
            print("⚠ Scaler not found, predictions may be inaccurate")
            self.loaded_scaler = MinMaxScaler(feature_range=(0, 1))
        
        self.current_model_id = model_id
        print(f"✓ Loaded model: {model_id}")
    
    def _build_default_model(self, sequence_length: int):
        """Build a default LSTM model for predictions when no model_id is provided"""
        from tensorflow.keras import layers
        
        model = keras.Sequential([
            layers.Conv1D(64, 3, activation='relu', input_shape=(sequence_length, 1)),
            layers.MaxPooling1D(2),
            layers.LSTM(100, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(100, return_sequences=False),
            layers.Dropout(0.2),
            layers.Dense(50, activation='relu'),
            layers.Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse')
        print("⚠ Using default model (not trained)")
        
        return model
