"""
PreMarketML Remote Compute Server
Runs on your Ubuntu server with NVIDIA GPU to handle heavy ML workloads.
"""

import os
import json
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Header, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="PreMarketML Remote Compute Server",
    description="GPU-accelerated ML inference and training for PreMarketML",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_TOKEN = os.environ.get("PREMARKETML_API_TOKEN", "dev-token-change-me")

def verify_token(x_api_token: str = Header(None)):
    if x_api_token != API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid API token")
    return True


class TrainRequest(BaseModel):
    data: List[Dict[str, Any]]
    target_column: str = "Close"
    sequence_length: int = 60
    epochs: int = 50
    batch_size: int = 32
    model_type: str = "LSTM"
    hidden_units: int = 50
    dropout: float = 0.2


class PredictRequest(BaseModel):
    data: List[Dict[str, Any]]
    model_config_json: str
    scaler_params: Dict[str, Any]
    days_ahead: int = 30
    monte_carlo_runs: int = 100


class PatternDetectRequest(BaseModel):
    chart_image_base64: str
    timeframe: str = "daily"
    confidence_threshold: float = 0.5


class OllamaRequest(BaseModel):
    model: str = "qwen3:8b"
    messages: List[Dict[str, str]]
    temperature: float = 0.7
    max_tokens: int = 2048


class HealthResponse(BaseModel):
    status: str
    gpu_available: bool
    gpu_name: Optional[str]
    cuda_version: Optional[str]
    timestamp: str


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check server health and GPU availability."""
    gpu_available = False
    gpu_name = None
    cuda_version = None
    
    try:
        import torch
        gpu_available = torch.cuda.is_available()
        if gpu_available:
            gpu_name = torch.cuda.get_device_name(0)
            cuda_version = torch.version.cuda
    except Exception as e:
        logger.warning(f"GPU check failed: {e}")
    
    return HealthResponse(
        status="healthy",
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        cuda_version=cuda_version,
        timestamp=datetime.now().isoformat()
    )


@app.post("/train")
async def train_model(request: TrainRequest, x_api_token: str = Header(None)):
    """Train LSTM/GRU model on stock data."""
    verify_token(x_api_token)
    
    try:
        df = pd.DataFrame(request.data)
        
        from sklearn.preprocessing import MinMaxScaler
        import tensorflow as tf
        from tensorflow import keras
        
        tf.config.optimizer.set_jit(True)
        
        target_col = request.target_column
        if target_col not in df.columns:
            raise HTTPException(status_code=400, detail=f"Column {target_col} not found")
        
        values = df[target_col].values.reshape(-1, 1)
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(values)
        
        X, y = [], []
        seq_len = request.sequence_length
        for i in range(seq_len, len(scaled_data)):
            X.append(scaled_data[i-seq_len:i, 0])
            y.append(scaled_data[i, 0])
        
        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        
        split = int(len(X) * 0.8)
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]
        
        model = keras.Sequential()
        
        if request.model_type.upper() == "GRU":
            model.add(keras.layers.GRU(
                request.hidden_units,
                return_sequences=True,
                input_shape=(seq_len, 1)
            ))
            model.add(keras.layers.Dropout(request.dropout))
            model.add(keras.layers.GRU(request.hidden_units, return_sequences=False))
        else:
            model.add(keras.layers.LSTM(
                request.hidden_units,
                return_sequences=True,
                input_shape=(seq_len, 1)
            ))
            model.add(keras.layers.Dropout(request.dropout))
            model.add(keras.layers.LSTM(request.hidden_units, return_sequences=False))
        
        model.add(keras.layers.Dropout(request.dropout))
        model.add(keras.layers.Dense(25))
        model.add(keras.layers.Dense(1))
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        history = model.fit(
            X_train, y_train,
            batch_size=request.batch_size,
            epochs=request.epochs,
            validation_data=(X_val, y_val),
            callbacks=[early_stop],
            verbose=0
        )
        
        model_config = model.to_json()
        weights = [w.tolist() for w in model.get_weights()]
        
        scaler_params = {
            "min_": scaler.min_.tolist(),
            "scale_": scaler.scale_.tolist(),
            "data_min_": scaler.data_min_.tolist(),
            "data_max_": scaler.data_max_.tolist(),
            "data_range_": scaler.data_range_.tolist()
        }
        
        return {
            "status": "success",
            "model_config": model_config,
            "weights": weights,
            "scaler_params": scaler_params,
            "sequence_length": seq_len,
            "history": {
                "loss": history.history['loss'],
                "val_loss": history.history['val_loss']
            },
            "final_val_loss": float(history.history['val_loss'][-1])
        }
        
    except Exception as e:
        logger.error(f"Training error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict")
async def predict(request: PredictRequest, x_api_token: str = Header(None)):
    """Generate predictions using trained model."""
    verify_token(x_api_token)
    
    try:
        import tensorflow as tf
        from tensorflow import keras
        from sklearn.preprocessing import MinMaxScaler
        
        df = pd.DataFrame(request.data)
        
        model = keras.models.model_from_json(request.model_config_json)
        
        scaler = MinMaxScaler()
        scaler.min_ = np.array(request.scaler_params["min_"])
        scaler.scale_ = np.array(request.scaler_params["scale_"])
        scaler.data_min_ = np.array(request.scaler_params["data_min_"])
        scaler.data_max_ = np.array(request.scaler_params["data_max_"])
        scaler.data_range_ = np.array(request.scaler_params["data_range_"])
        
        close_prices = df['Close'].values.reshape(-1, 1)
        scaled_data = scaler.transform(close_prices)
        
        seq_len = 60
        last_sequence = scaled_data[-seq_len:].reshape(1, seq_len, 1)
        
        predictions = []
        prediction_ranges = []
        
        for day in range(request.days_ahead):
            mc_predictions = []
            
            for _ in range(request.monte_carlo_runs):
                pred = model.predict(last_sequence, verbose=0)[0, 0]
                noise = np.random.normal(0, 0.02)
                mc_predictions.append(pred + noise)
            
            mean_pred = np.mean(mc_predictions)
            std_pred = np.std(mc_predictions)
            
            actual_pred = scaler.inverse_transform([[mean_pred]])[0, 0]
            lower = scaler.inverse_transform([[mean_pred - 2*std_pred]])[0, 0]
            upper = scaler.inverse_transform([[mean_pred + 2*std_pred]])[0, 0]
            
            predictions.append(float(actual_pred))
            prediction_ranges.append({
                "lower": float(lower),
                "upper": float(upper),
                "confidence": 0.95
            })
            
            new_seq = np.append(last_sequence[0, 1:, 0], mean_pred)
            last_sequence = new_seq.reshape(1, seq_len, 1)
        
        return {
            "status": "success",
            "predictions": predictions,
            "prediction_ranges": prediction_ranges,
            "days_ahead": request.days_ahead
        }
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/pattern-detect")
async def detect_patterns(request: PatternDetectRequest, x_api_token: str = Header(None)):
    """Detect chart patterns using YOLOv8."""
    verify_token(x_api_token)
    
    try:
        import base64
        from io import BytesIO
        from PIL import Image
        
        image_data = base64.b64decode(request.chart_image_base64)
        image = Image.open(BytesIO(image_data))
        
        from ultralytics import YOLO
        
        model = YOLO('yolov8n.pt')
        
        results = model(image, conf=request.confidence_threshold)
        
        detections = []
        for r in results:
            for box in r.boxes:
                detections.append({
                    "class": r.names[int(box.cls)],
                    "confidence": float(box.conf),
                    "bbox": box.xyxy[0].tolist()
                })
        
        pattern_analysis = {
            "timeframe": request.timeframe,
            "patterns_found": len(detections),
            "detections": detections,
            "analysis": "Pattern detection completed. For stock-specific patterns, a custom-trained model would provide better results."
        }
        
        return {
            "status": "success",
            "patterns": pattern_analysis
        }
        
    except Exception as e:
        logger.error(f"Pattern detection error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ollama/chat")
async def ollama_chat(request: OllamaRequest, x_api_token: str = Header(None)):
    """Forward chat requests to local Ollama instance."""
    verify_token(x_api_token)
    
    try:
        import httpx
        
        ollama_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{ollama_url}/api/chat",
                json={
                    "model": request.model,
                    "messages": request.messages,
                    "stream": False,
                    "options": {
                        "temperature": request.temperature,
                        "num_predict": request.max_tokens
                    }
                }
            )
            
            if response.status_code != 200:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"Ollama error: {response.text}"
                )
            
            result = response.json()
            
            return {
                "status": "success",
                "message": result.get("message", {}),
                "model": request.model,
                "done": result.get("done", True)
            }
            
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Ollama request timed out")
    except Exception as e:
        logger.error(f"Ollama error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/ollama/models")
async def list_ollama_models(x_api_token: str = Header(None)):
    """List available Ollama models."""
    verify_token(x_api_token)
    
    try:
        import httpx
        
        ollama_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(f"{ollama_url}/api/tags")
            
            if response.status_code != 200:
                return {"status": "error", "models": [], "detail": "Ollama not available"}
            
            result = response.json()
            models = [m["name"] for m in result.get("models", [])]
            
            return {
                "status": "success",
                "models": models
            }
            
    except Exception as e:
        logger.error(f"Ollama list error: {e}")
        return {"status": "error", "models": [], "detail": str(e)}


if __name__ == "__main__":
    import uvicorn
    
    port = int(os.environ.get("PORT", 8080))
    
    logger.info(f"Starting PreMarketML Remote Compute Server on port {port}")
    logger.info("Make sure to set PREMARKETML_API_TOKEN environment variable!")
    
    uvicorn.run(app, host="0.0.0.0", port=port)
