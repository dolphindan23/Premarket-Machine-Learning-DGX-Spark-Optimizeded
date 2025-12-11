"""
ML Model Trainer for Jetson Thor
Trains LSTM/GRU models on GPU using PyTorch
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime
import os
import pickle


class StockLSTMModel(nn.Module):
    """PyTorch LSTM model for stock prediction"""
    
    def __init__(self, sequence_length, model_type='lstm'):
        super(StockLSTMModel, self).__init__()
        
        self.conv1d = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool1d(kernel_size=2)
        
        pooled_length = sequence_length // 2
        
        if model_type == 'lstm':
            self.rnn1 = nn.LSTM(input_size=64, hidden_size=100, batch_first=True)
            self.rnn2 = nn.LSTM(input_size=100, hidden_size=100, batch_first=True)
        elif model_type == 'gru':
            self.rnn1 = nn.GRU(input_size=64, hidden_size=100, batch_first=True)
            self.rnn2 = nn.GRU(input_size=100, hidden_size=100, batch_first=True)
        elif model_type == 'bidirectional_lstm':
            self.rnn1 = nn.LSTM(input_size=64, hidden_size=100, batch_first=True, bidirectional=True)
            self.rnn2 = nn.LSTM(input_size=200, hidden_size=100, batch_first=True, bidirectional=True)
            self.fc1 = nn.Linear(200, 50)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.dropout = nn.Dropout(0.2)
        
        if model_type != 'bidirectional_lstm':
            self.fc1 = nn.Linear(100, 50)
        
        self.fc2 = nn.Linear(50, 1)
        
        self.model_type = model_type
    
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv1d(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = x.permute(0, 2, 1)
        
        x, _ = self.rnn1(x)
        x = self.dropout(x)
        
        x, _ = self.rnn2(x)
        x = self.dropout(x)
        
        x = x[:, -1, :]
        
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        
        return x


class JetsonModelTrainer:
    """
    Trains stock prediction models on Jetson GPU
    Supports LSTM, GRU, and Bidirectional LSTM architectures
    """
    
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✓ Found GPU: {gpu_name}")
            print(f"  CUDA Version: {torch.version.cuda}")
            print(f"  Device: {self.device}")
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
        
        train_loader = DataLoader(
            TensorDataset(
                torch.FloatTensor(X_train),
                torch.FloatTensor(y_train)
            ),
            batch_size=batch_size,
            shuffle=True
        )
        
        val_loader = DataLoader(
            TensorDataset(
                torch.FloatTensor(X_val),
                torch.FloatTensor(y_val)
            ),
            batch_size=batch_size,
            shuffle=False
        )
        
        model = StockLSTMModel(sequence_length, model_type).to(self.device)
        
        total_params = sum(p.numel() for p in model.parameters())
        print(f"✓ Built {model_type} model with {total_params:,} parameters")
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-7
        )
        
        history = {'loss': [], 'val_loss': []}
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 10
        
        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs.squeeze(), batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    outputs = model(batch_X)
                    loss = criterion(outputs.squeeze(), batch_y)
                    val_loss += loss.item()
            
            val_loss /= len(val_loader)
            
            history['loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{epochs} - Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
            
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict()
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                model.load_state_dict(best_model_state)
                break
        
        model_id = f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        model_path = os.path.join(self.models_dir, f"{model_id}.pt")
        scaler_path = os.path.join(self.models_dir, f"{model_id}_scaler.pkl")
        
        torch.save({
            'model_state_dict': model.state_dict(),
            'model_type': model_type,
            'sequence_length': sequence_length
        }, model_path)
        
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        
        print(f"✓ Model saved: {model_id}")
        
        return {
            'model_id': model_id,
            'metrics': {
                'final_loss': float(history['loss'][-1]),
                'final_val_loss': float(history['val_loss'][-1]),
                'epochs_trained': len(history['loss']),
                'best_val_loss': float(best_val_loss)
            },
            'history': {
                'loss': [float(x) for x in history['loss']],
                'val_loss': [float(x) for x in history['val_loss']]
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
