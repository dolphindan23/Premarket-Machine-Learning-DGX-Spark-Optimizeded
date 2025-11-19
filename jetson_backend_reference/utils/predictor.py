"""
Stock Price Predictor for Jetson Thor
Generates multi-day predictions with Monte Carlo uncertainty quantification using PyTorch
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
import os
import pickle
from .ml_trainer import StockLSTMModel


class JetsonPredictor:
    """
    Generate stock price predictions using trained PyTorch models
    Supports Monte Carlo dropout for uncertainty estimation
    """
    
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        self.loaded_model = None
        self.loaded_scaler = None
        self.current_model_id = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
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
            model = StockLSTMModel(sequence_length, 'lstm').to(self.device)
            scaler = MinMaxScaler(feature_range=(0, 1))
            data = df[['Close']].values
            scaler.fit(data)
            self.loaded_model = model
            self.loaded_scaler = scaler
            print("⚠ Using default model (not trained)")
        
        if 'Close' not in df.columns:
            raise ValueError("DataFrame must contain 'Close' column")
        
        data = df[['Close']].values
        scaled_data = self.loaded_scaler.transform(data)
        
        last_sequence = scaled_data[-sequence_length:].reshape(1, sequence_length, 1)
        last_sequence_tensor = torch.FloatTensor(last_sequence).to(self.device)
        
        self.loaded_model.train()
        
        predictions = []
        for _ in range(mc_samples):
            current_sequence = last_sequence_tensor.clone()
            day_predictions = []
            
            for _ in range(days_ahead):
                with torch.no_grad():
                    pred = self.loaded_model(current_sequence)
                
                pred_value = pred.cpu().numpy()[0, 0]
                day_predictions.append(pred_value)
                
                new_value = torch.FloatTensor([[pred_value]]).to(self.device)
                current_sequence = torch.cat([
                    current_sequence[:, 1:, :],
                    new_value.unsqueeze(1)
                ], dim=1)
            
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
        model_path = os.path.join(self.models_dir, f"{model_id}.pt")
        scaler_path = os.path.join(self.models_dir, f"{model_id}_scaler.pkl")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_id}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        
        model_type = checkpoint.get('model_type', 'lstm')
        sequence_length = checkpoint.get('sequence_length', 60)
        
        model = StockLSTMModel(sequence_length, model_type).to(self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        self.loaded_model = model
        
        if os.path.exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                self.loaded_scaler = pickle.load(f)
        else:
            print("⚠ Scaler not found, predictions may be inaccurate")
            self.loaded_scaler = MinMaxScaler(feature_range=(0, 1))
        
        self.current_model_id = model_id
        print(f"✓ Loaded model: {model_id}")
