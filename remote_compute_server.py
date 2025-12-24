"""
PreMarketML Remote Compute Server
================================
FastAPI server for GPU-accelerated ML workloads.
Deploy this on your GPU server (e.g., with RTX A4500, 5060 Ti).

Run with:
    uvicorn remote_compute_server:app --host 0.0.0.0 --port 8001

Expose via Cloudflare Tunnel:
    cloudflared tunnel --url http://localhost:8001
"""

import os
import base64
import logging
from io import BytesIO
from typing import Dict, List, Any, Optional
from datetime import datetime

import numpy as np
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="PreMarketML Remote Compute Server",
    description="GPU-accelerated ML training, predictions, and pattern detection",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_TOKEN = os.environ.get("REMOTE_COMPUTE_TOKEN", "your-secret-token-here")


def verify_token(x_api_token: str = Header(...)):
    """Verify API token from request header."""
    if x_api_token != API_TOKEN:
        raise HTTPException(status_code=403, detail="Invalid API token")
    return True


def get_gpu_info() -> Dict[str, Any]:
    """Get GPU information using pynvml."""
    try:
        import pynvml
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        
        gpus = []
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode('utf-8')
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpus.append({
                "index": i,
                "name": name,
                "memory_total_gb": round(memory.total / (1024**3), 2),
                "memory_used_gb": round(memory.used / (1024**3), 2),
                "memory_free_gb": round(memory.free / (1024**3), 2)
            })
        
        pynvml.nvmlShutdown()
        
        return {
            "gpu_available": True,
            "gpu_count": device_count,
            "gpus": gpus,
            "gpu_name": gpus[0]["name"] if gpus else "Unknown"
        }
    except Exception as e:
        logger.warning(f"GPU detection failed: {e}")
        return {
            "gpu_available": False,
            "gpu_count": 0,
            "gpus": [],
            "gpu_name": None
        }


def get_cuda_version() -> Optional[str]:
    """Get CUDA version."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.version.cuda
    except:
        pass
    
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            build_info = tf.sysconfig.get_build_info()
            return build_info.get('cuda_version', 'Available')
    except:
        pass
    
    return None


class HealthResponse(BaseModel):
    status: str
    gpu_available: bool
    gpu_name: Optional[str] = None
    gpu_count: int = 0
    cuda_version: Optional[str] = None
    timestamp: str


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint with GPU status."""
    gpu_info = get_gpu_info()
    cuda_version = get_cuda_version()
    
    return HealthResponse(
        status="healthy",
        gpu_available=gpu_info["gpu_available"],
        gpu_name=gpu_info.get("gpu_name"),
        gpu_count=gpu_info.get("gpu_count", 0),
        cuda_version=cuda_version,
        timestamp=datetime.utcnow().isoformat()
    )


class TrainRequest(BaseModel):
    data: List[Dict[str, Any]]
    target_column: str = "Close"
    sequence_length: int = 60
    epochs: int = 50
    batch_size: int = 32
    model_type: str = "LSTM"
    hidden_units: int = 50
    dropout: float = 0.2
    gpu_index: int = 0
    n_estimators: int = 100
    forecast_days: int = 5


class TrainResponse(BaseModel):
    success: bool
    model_config_json: str
    scaler_params: Dict[str, Any]
    model_weights: List[Any]
    training_history: Dict[str, List[float]]
    metrics: Dict[str, float]
    training_time_seconds: float
    model_bytes: Optional[str] = None
    ensemble_weights: Optional[Dict[str, float]] = None
    sub_model_bytes: Optional[Dict[str, str]] = None


def _build_keras_model(model_type: str, sequence_length: int, hidden_units: int, dropout: float):
    """Build a Keras neural network model."""
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Bidirectional
    
    model = Sequential()
    
    if model_type == "LSTM":
        model.add(LSTM(hidden_units, return_sequences=True, input_shape=(sequence_length, 1)))
        model.add(Dropout(dropout))
        model.add(LSTM(hidden_units, return_sequences=False))
        model.add(Dropout(dropout))
    elif model_type == "GRU":
        model.add(GRU(hidden_units, return_sequences=True, input_shape=(sequence_length, 1)))
        model.add(Dropout(dropout))
        model.add(GRU(hidden_units, return_sequences=False))
        model.add(Dropout(dropout))
    elif model_type == "BiLSTM":
        model.add(Bidirectional(LSTM(hidden_units, return_sequences=True), input_shape=(sequence_length, 1)))
        model.add(Dropout(dropout))
        model.add(Bidirectional(LSTM(hidden_units, return_sequences=False)))
        model.add(Dropout(dropout))
    else:
        model.add(LSTM(hidden_units, return_sequences=True, input_shape=(sequence_length, 1)))
        model.add(Dropout(dropout))
        model.add(LSTM(hidden_units, return_sequences=False))
        model.add(Dropout(dropout))
    
    model.add(Dense(25, activation='relu'))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    return model


def _serialize_model(model) -> str:
    """Serialize a sklearn/xgboost model to base64 string."""
    import pickle
    buffer = BytesIO()
    pickle.dump(model, buffer)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


def _train_xgboost(X_train_2d, y_train, X_val_2d, y_val, n_estimators: int):
    """Train XGBoost model."""
    import xgboost as xgb
    
    model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        tree_method='hist',
        n_jobs=-1
    )
    model.fit(X_train_2d, y_train, eval_set=[(X_val_2d, y_val)], verbose=False)
    
    val_preds = model.predict(X_val_2d)
    mse = float(np.mean((val_preds - y_val) ** 2))
    mae = float(np.mean(np.abs(val_preds - y_val)))
    
    return model, {'mse': mse, 'mae': mae}


def _train_random_forest(X_train_2d, y_train, X_val_2d, y_val, n_estimators: int):
    """Train Random Forest model."""
    from sklearn.ensemble import RandomForestRegressor
    
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_2d, y_train)
    
    val_preds = model.predict(X_val_2d)
    mse = float(np.mean((val_preds - y_val) ** 2))
    mae = float(np.mean(np.abs(val_preds - y_val)))
    
    return model, {'mse': mse, 'mae': mae}


@app.post("/train", response_model=TrainResponse, dependencies=[Depends(verify_token)])
async def train_model(request: TrainRequest):
    """Train LSTM/GRU/XGBoost/RandomForest/Ensemble model."""
    import time
    start_time = time.time()
    
    try:
        import pandas as pd
        from sklearn.preprocessing import MinMaxScaler
        from tensorflow.keras.callbacks import EarlyStopping
        import tensorflow as tf
        
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            gpu_index = min(request.gpu_index, len(gpus) - 1)
            if gpu_index >= 0 and gpu_index < len(gpus):
                tf.config.set_visible_devices(gpus[gpu_index], 'GPU')
                logger.info(f"Training on GPU {gpu_index}: {gpus[gpu_index].name}")
        
        df = pd.DataFrame(request.data)
        
        if request.target_column not in df.columns:
            raise HTTPException(status_code=400, detail=f"Target column '{request.target_column}' not found")
        
        target_data = df[request.target_column].values.reshape(-1, 1)
        
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(target_data)
        
        X, y = [], []
        for i in range(request.sequence_length, len(scaled_data)):
            X.append(scaled_data[i - request.sequence_length:i, 0])
            y.append(scaled_data[i, 0])
        
        X, y = np.array(X), np.array(y)
        
        split_idx = int(len(X) * 0.8)
        X_train_2d, X_val_2d = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        X_train_3d = X_train_2d.reshape((X_train_2d.shape[0], X_train_2d.shape[1], 1))
        X_val_3d = X_val_2d.reshape((X_val_2d.shape[0], X_val_2d.shape[1], 1))
        
        scaler_params = {
            "data_min": scaler.data_min_.tolist(),
            "data_max": scaler.data_max_.tolist(),
            "scale": scaler.scale_.tolist(),
            "min": scaler.min_.tolist(),
            "sequence_length": request.sequence_length
        }
        
        if request.model_type == "xgboost":
            logger.info(f"Training XGBoost model with {request.n_estimators} estimators")
            model, metrics = _train_xgboost(X_train_2d, y_train, X_val_2d, y_val, request.n_estimators)
            model_bytes = _serialize_model(model)
            training_time = time.time() - start_time
            
            return TrainResponse(
                success=True,
                model_config_json="xgboost",
                scaler_params=scaler_params,
                model_weights=[],
                training_history={"loss": [], "val_loss": []},
                metrics={"mse": metrics['mse'], "mae": metrics['mae'], "n_estimators": request.n_estimators},
                training_time_seconds=round(training_time, 2),
                model_bytes=model_bytes
            )
        
        elif request.model_type == "random_forest":
            logger.info(f"Training Random Forest model with {request.n_estimators} estimators")
            model, metrics = _train_random_forest(X_train_2d, y_train, X_val_2d, y_val, request.n_estimators)
            model_bytes = _serialize_model(model)
            training_time = time.time() - start_time
            
            return TrainResponse(
                success=True,
                model_config_json="random_forest",
                scaler_params=scaler_params,
                model_weights=[],
                training_history={"loss": [], "val_loss": []},
                metrics={"mse": metrics['mse'], "mae": metrics['mae'], "n_estimators": request.n_estimators},
                training_time_seconds=round(training_time, 2),
                model_bytes=model_bytes
            )
        
        elif request.model_type == "ensemble":
            logger.info("Training ensemble model (LSTM + GRU + XGBoost + Random Forest)")
            early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            
            sub_models = {}
            sub_model_bytes = {}
            sub_metrics = {}
            
            lstm_model = _build_keras_model("LSTM", request.sequence_length, request.hidden_units, request.dropout)
            lstm_model.fit(X_train_3d, y_train, epochs=request.epochs, batch_size=request.batch_size,
                          validation_data=(X_val_3d, y_val), callbacks=[early_stop], verbose=1)
            lstm_preds = lstm_model.predict(X_val_3d, verbose=0).flatten()
            sub_metrics['lstm'] = {'mse': float(np.mean((lstm_preds - y_val) ** 2))}
            sub_models['lstm'] = {'config': lstm_model.to_json(), 'weights': [w.tolist() for w in lstm_model.get_weights()]}
            logger.info("Ensemble: LSTM trained")
            
            gru_model = _build_keras_model("GRU", request.sequence_length, request.hidden_units, request.dropout)
            gru_model.fit(X_train_3d, y_train, epochs=request.epochs, batch_size=request.batch_size,
                         validation_data=(X_val_3d, y_val), callbacks=[early_stop], verbose=1)
            gru_preds = gru_model.predict(X_val_3d, verbose=0).flatten()
            sub_metrics['gru'] = {'mse': float(np.mean((gru_preds - y_val) ** 2))}
            sub_models['gru'] = {'config': gru_model.to_json(), 'weights': [w.tolist() for w in gru_model.get_weights()]}
            logger.info("Ensemble: GRU trained")
            
            xgb_model, xgb_metrics = _train_xgboost(X_train_2d, y_train, X_val_2d, y_val, request.n_estimators)
            xgb_preds = xgb_model.predict(X_val_2d)
            sub_metrics['xgboost'] = xgb_metrics
            sub_model_bytes['xgboost'] = _serialize_model(xgb_model)
            logger.info("Ensemble: XGBoost trained")
            
            rf_model, rf_metrics = _train_random_forest(X_train_2d, y_train, X_val_2d, y_val, request.n_estimators)
            rf_preds = rf_model.predict(X_val_2d)
            sub_metrics['random_forest'] = rf_metrics
            sub_model_bytes['random_forest'] = _serialize_model(rf_model)
            logger.info("Ensemble: Random Forest trained")
            
            all_mse = [sub_metrics[k]['mse'] for k in ['lstm', 'gru', 'xgboost', 'random_forest']]
            inv_mse = [1.0 / (m + 1e-10) for m in all_mse]
            total_inv = sum(inv_mse)
            weights = {k: inv_mse[i] / total_inv for i, k in enumerate(['lstm', 'gru', 'xgboost', 'random_forest'])}
            logger.info(f"Ensemble weights: {weights}")
            
            ensemble_preds = (
                weights['lstm'] * lstm_preds +
                weights['gru'] * gru_preds +
                weights['xgboost'] * xgb_preds +
                weights['random_forest'] * rf_preds
            )
            mse = float(np.mean((ensemble_preds - y_val) ** 2))
            mae = float(np.mean(np.abs(ensemble_preds - y_val)))
            
            training_time = time.time() - start_time
            
            import json
            sub_models_json = json.dumps(sub_models)
            
            return TrainResponse(
                success=True,
                model_config_json="ensemble",
                scaler_params=scaler_params,
                model_weights=[],
                training_history={"loss": [], "val_loss": []},
                metrics={"mse": mse, "mae": mae, "epochs_trained": request.epochs},
                training_time_seconds=round(training_time, 2),
                ensemble_weights=weights,
                sub_model_bytes=sub_model_bytes,
                model_bytes=base64.b64encode(sub_models_json.encode()).decode('utf-8')
            )
        
        else:
            logger.info(f"Training {request.model_type} neural network model")
            model = _build_keras_model(request.model_type, request.sequence_length, request.hidden_units, request.dropout)
            early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            
            history = model.fit(
                X_train_3d, y_train,
                epochs=request.epochs,
                batch_size=request.batch_size,
                validation_data=(X_val_3d, y_val),
                callbacks=[early_stop],
                verbose=1
            )
            
            model_config_json = model.to_json()
            weights_list = [w.tolist() for w in model.get_weights()]
            
            val_predictions = model.predict(X_val_3d)
            mse = float(np.mean((val_predictions.flatten() - y_val) ** 2))
            mae = float(np.mean(np.abs(val_predictions.flatten() - y_val)))
            
            training_time = time.time() - start_time
            
            return TrainResponse(
                success=True,
                model_config_json=model_config_json,
                scaler_params=scaler_params,
                model_weights=weights_list,
                training_history={
                    "loss": [float(x) for x in history.history['loss']],
                    "val_loss": [float(x) for x in history.history['val_loss']],
                    "mae": [float(x) for x in history.history.get('mae', [])],
                    "val_mae": [float(x) for x in history.history.get('val_mae', [])]
                },
                metrics={
                    "mse": mse,
                    "mae": mae,
                    "epochs_trained": len(history.history['loss'])
                },
                training_time_seconds=round(training_time, 2)
            )
        
    except Exception as e:
        logger.error(f"Training error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


class PredictRequest(BaseModel):
    data: List[Dict[str, Any]]
    model_config_json: str
    scaler_params: Dict[str, Any]
    model_weights: Optional[List[Any]] = None
    model_bytes: Optional[str] = None
    ensemble_weights: Optional[Dict[str, float]] = None
    sub_model_bytes: Optional[Dict[str, str]] = None
    days_ahead: int = 30
    monte_carlo_runs: int = 100
    gpu_index: int = 0


class PredictResponse(BaseModel):
    success: bool
    predictions: List[float]
    prediction_dates: List[str]
    confidence_intervals: Dict[str, List[float]]
    last_known_price: float


def _deserialize_model(model_bytes: str):
    """Deserialize a sklearn/xgboost model from base64 string."""
    import pickle
    buffer = BytesIO(base64.b64decode(model_bytes))
    return pickle.load(buffer)


def _predict_tree_model(model, scaled_data, sequence_length: int, days_ahead: int):
    """Generate predictions using tree-based model."""
    last_sequence = scaled_data[-sequence_length:].flatten()
    predictions = []
    
    for _ in range(days_ahead):
        pred = model.predict(last_sequence.reshape(1, -1))[0]
        predictions.append(pred)
        last_sequence = np.append(last_sequence[1:], pred)
    
    return predictions


def _predict_keras_model(model, scaled_data, sequence_length: int, days_ahead: int, monte_carlo_runs: int = 50):
    """Generate predictions using Keras model with Monte Carlo dropout."""
    last_sequence = scaled_data[-sequence_length:].reshape(1, sequence_length, 1)
    all_predictions = []
    
    for _ in range(monte_carlo_runs):
        current_sequence = last_sequence.copy()
        run_predictions = []
        
        for _ in range(days_ahead):
            pred = model.predict(current_sequence, verbose=0)[0, 0]
            noise = np.random.normal(0, 0.01)
            pred_with_noise = pred + noise
            run_predictions.append(pred_with_noise)
            
            current_sequence = np.roll(current_sequence, -1, axis=1)
            current_sequence[0, -1, 0] = pred_with_noise
        
        all_predictions.append(run_predictions)
    
    return np.mean(all_predictions, axis=0), np.std(all_predictions, axis=0)


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_token)])
async def predict(request: PredictRequest):
    """Generate predictions using trained model (neural network, tree, or ensemble)."""
    try:
        import pandas as pd
        from sklearn.preprocessing import MinMaxScaler
        
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.data_min_ = np.array(request.scaler_params["data_min"])
        scaler.data_max_ = np.array(request.scaler_params["data_max"])
        scaler.scale_ = np.array(request.scaler_params["scale"])
        scaler.min_ = np.array(request.scaler_params["min"])
        
        df = pd.DataFrame(request.data)
        close_prices = df['Close'].values.reshape(-1, 1)
        scaled_data = scaler.transform(close_prices)
        
        sequence_length = request.scaler_params.get("sequence_length", 60)
        
        if request.model_config_json in ["xgboost", "random_forest"]:
            logger.info(f"Predicting with {request.model_config_json} model")
            model = _deserialize_model(request.model_bytes)
            predictions = _predict_tree_model(model, scaled_data, sequence_length, request.days_ahead)
            mean_predictions = np.array(predictions)
            std_predictions = np.zeros_like(mean_predictions)
        
        elif request.model_config_json == "ensemble":
            logger.info("Predicting with ensemble model")
            os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
            import json
            import tensorflow as tf
            from tensorflow.keras.models import model_from_json
            
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
            
            sub_models_str = base64.b64decode(request.model_bytes).decode('utf-8')
            sub_models = json.loads(sub_models_str)
            
            weights = request.ensemble_weights or {'lstm': 0.25, 'gru': 0.25, 'xgboost': 0.25, 'random_forest': 0.25}
            
            all_preds = {}
            
            for name in ['lstm', 'gru']:
                if name in sub_models:
                    keras_model = model_from_json(sub_models[name]['config'])
                    keras_model.set_weights([np.array(w) for w in sub_models[name]['weights']])
                    keras_model.compile(optimizer='adam', loss='mse')
                    mean_preds, _ = _predict_keras_model(keras_model, scaled_data, sequence_length, request.days_ahead, 20)
                    all_preds[name] = mean_preds
            
            if request.sub_model_bytes:
                for name in ['xgboost', 'random_forest']:
                    if name in request.sub_model_bytes:
                        tree_model = _deserialize_model(request.sub_model_bytes[name])
                        all_preds[name] = np.array(_predict_tree_model(tree_model, scaled_data, sequence_length, request.days_ahead))
            
            weighted_sum = np.zeros(request.days_ahead)
            total_weight = 0.0
            for name, preds in all_preds.items():
                w = weights.get(name, 0.25)
                weighted_sum += w * preds
                total_weight += w
            
            if total_weight > 0:
                mean_predictions = weighted_sum / total_weight * total_weight
            else:
                mean_predictions = weighted_sum
            
            mean_predictions = weighted_sum
            std_predictions = np.zeros_like(mean_predictions)
        
        else:
            logger.info("Predicting with neural network model")
            os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
            import tensorflow as tf
            from tensorflow.keras.models import model_from_json
            
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                
                gpu_index = min(request.gpu_index, len(gpus) - 1)
                if gpu_index >= 0 and gpu_index < len(gpus):
                    tf.config.set_visible_devices(gpus[gpu_index], 'GPU')
                    logger.info(f"Predicting on GPU {gpu_index}")
            
            model = model_from_json(request.model_config_json)
            
            weights_list = request.model_weights or request.scaler_params.get("weights", [])
            if weights_list:
                model.set_weights([np.array(w) for w in weights_list])
            
            model.compile(optimizer='adam', loss='mse')
            
            mean_predictions, std_predictions = _predict_keras_model(
                model, scaled_data, sequence_length, request.days_ahead, request.monte_carlo_runs
            )
        
        mean_predictions_unscaled = scaler.inverse_transform(mean_predictions.reshape(-1, 1)).flatten()
        
        upper_bound = scaler.inverse_transform((mean_predictions + 1.96 * std_predictions).reshape(-1, 1)).flatten()
        lower_bound = scaler.inverse_transform((mean_predictions - 1.96 * std_predictions).reshape(-1, 1)).flatten()
        
        last_date = pd.to_datetime(df['Date'].iloc[-1]) if 'Date' in df.columns else pd.Timestamp.now()
        prediction_dates = []
        current_date = last_date
        for _ in range(request.days_ahead):
            current_date += pd.Timedelta(days=1)
            while current_date.weekday() >= 5:
                current_date += pd.Timedelta(days=1)
            prediction_dates.append(current_date.strftime('%Y-%m-%d'))
        
        return PredictResponse(
            success=True,
            predictions=mean_predictions_unscaled.tolist(),
            prediction_dates=prediction_dates,
            confidence_intervals={
                "upper_95": upper_bound.tolist(),
                "lower_95": lower_bound.tolist()
            },
            last_known_price=float(close_prices[-1][0])
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


class PatternDetectRequest(BaseModel):
    chart_image_base64: str
    timeframe: str = "daily"
    confidence_threshold: float = 0.5


class PatternDetection(BaseModel):
    pattern_name: str
    confidence: float
    bbox: List[float]
    implications: str


class PatternDetectResponse(BaseModel):
    success: bool
    patterns: List[PatternDetection]
    timeframe: str
    processing_time_ms: float


@app.post("/pattern-detect", response_model=PatternDetectResponse, dependencies=[Depends(verify_token)])
async def detect_patterns(request: PatternDetectRequest):
    """Detect chart patterns using YOLOv8."""
    import time
    start_time = time.time()
    
    try:
        from PIL import Image
        
        image_bytes = base64.b64decode(request.chart_image_base64)
        image = Image.open(BytesIO(image_bytes))
        
        if image.mode == 'RGBA':
            image = image.convert('RGB')
        
        patterns = []
        
        try:
            from ultralytics import YOLO
            
            model_path = os.environ.get("YOLO_MODEL_PATH", "yolov8n.pt")
            
            if os.path.exists(model_path):
                model = YOLO(model_path)
                results = model(image, conf=request.confidence_threshold)
                
                pattern_names = {
                    0: "Head and Shoulders",
                    1: "Double Top",
                    2: "Double Bottom",
                    3: "Triangle",
                    4: "Flag",
                    5: "Wedge",
                    6: "Channel",
                    7: "Cup and Handle"
                }
                
                pattern_implications = {
                    "Head and Shoulders": "Bearish reversal pattern - potential trend change",
                    "Double Top": "Bearish reversal - resistance level confirmed",
                    "Double Bottom": "Bullish reversal - support level confirmed",
                    "Triangle": "Continuation pattern - breakout expected",
                    "Flag": "Continuation pattern - trend likely to resume",
                    "Wedge": "Reversal or continuation depending on direction",
                    "Channel": "Trading range identified - trade between levels",
                    "Cup and Handle": "Bullish continuation - accumulation pattern"
                }
                
                for result in results:
                    if result.boxes is not None:
                        for box in result.boxes:
                            cls_id = int(box.cls[0])
                            conf = float(box.conf[0])
                            bbox = box.xyxy[0].tolist()
                            
                            pattern_name = pattern_names.get(cls_id, f"Pattern_{cls_id}")
                            
                            patterns.append(PatternDetection(
                                pattern_name=pattern_name,
                                confidence=round(conf, 3),
                                bbox=bbox,
                                implications=pattern_implications.get(pattern_name, "Analysis pending")
                            ))
            else:
                logger.warning(f"YOLOv8 model not found at {model_path}, using fallback analysis")
                
        except ImportError:
            logger.warning("ultralytics not installed, using basic pattern detection")
        except Exception as e:
            logger.warning(f"YOLOv8 detection failed: {e}, using fallback")
        
        if not patterns:
            patterns = await _fallback_pattern_detection(image, request.confidence_threshold)
        
        processing_time = (time.time() - start_time) * 1000
        
        return PatternDetectResponse(
            success=True,
            patterns=patterns,
            timeframe=request.timeframe,
            processing_time_ms=round(processing_time, 2)
        )
        
    except Exception as e:
        logger.error(f"Pattern detection error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


async def _fallback_pattern_detection(image, confidence_threshold: float) -> List[PatternDetection]:
    """Fallback pattern detection using basic image analysis."""
    try:
        import cv2
        
        img_array = np.array(image)
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array
        
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=50, maxLineGap=10)
        
        patterns = []
        
        if lines is not None and len(lines) > 5:
            horizontal_lines = []
            diagonal_lines = []
            
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                
                if angle < 10 or angle > 170:
                    horizontal_lines.append(line[0])
                elif 20 < angle < 70 or 110 < angle < 160:
                    diagonal_lines.append(line[0])
            
            if len(horizontal_lines) >= 2:
                patterns.append(PatternDetection(
                    pattern_name="Support/Resistance",
                    confidence=0.6,
                    bbox=[0, 0, image.width, image.height],
                    implications="Key price levels identified - watch for breakouts"
                ))
            
            if len(diagonal_lines) >= 2:
                patterns.append(PatternDetection(
                    pattern_name="Trend Lines",
                    confidence=0.55,
                    bbox=[0, 0, image.width, image.height],
                    implications="Trend channel detected - trade with the trend"
                ))
        
        return patterns
        
    except Exception as e:
        logger.warning(f"Fallback detection failed: {e}")
        return []


if __name__ == "__main__":
    import uvicorn
    
    port = int(os.environ.get("PORT", 8001))
    
    print(f"""
    ╔══════════════════════════════════════════════════════════╗
    ║     PreMarketML Remote Compute Server                    ║
    ╠══════════════════════════════════════════════════════════╣
    ║  Starting on port {port}                                   ║
    ║                                                          ║
    ║  Endpoints:                                              ║
    ║    GET  /health        - Server & GPU status             ║
    ║    POST /train         - Train LSTM/GRU models           ║
    ║    POST /predict       - Generate predictions            ║
    ║    POST /pattern-detect - YOLOv8 pattern detection       ║
    ║                                                          ║
    ║  Set REMOTE_COMPUTE_TOKEN for authentication             ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    uvicorn.run(app, host="0.0.0.0", port=port)
