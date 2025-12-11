"""
PreMarketML FastAPI Backend for Jetson Thor
GPU-accelerated stock market prediction and chart pattern detection

This API is designed to work with the Streamlit Stock Market AI Predictor app.
It provides three main services:
1. ML Training - Train LSTM/GRU models on GPU
2. Predictions - Generate multi-day forecasts with uncertainty
3. Vision - Detect chart patterns using YOLOv8

Run with: python -m uvicorn api:app --host 0.0.0.0 --port 8008
"""

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import pandas as pd
import json
import io
from typing import Optional
import os
import traceback

ml_available = False
vision_available = False
ml_import_error = None
vision_import_error = None

try:
    import torch
    from utils.ml_trainer import JetsonModelTrainer
    from utils.predictor import JetsonPredictor
    ml_available = True
    print("✓ ML backend loaded successfully (PyTorch)")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
except Exception as e:
    ml_import_error = str(e)
    print(f"✗ ML backend unavailable: {e}")

try:
    import cv2
    from ultralytics import YOLO
    from utils.pattern_detector import JetsonPatternDetector
    vision_available = True
    print("✓ Vision backend loaded successfully")
except Exception as e:
    vision_import_error = str(e)
    print(f"✗ Vision backend unavailable: {e}")

app = FastAPI(
    title="PreMarketML API",
    description="GPU-accelerated ML and Vision backend for stock market prediction",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

if ml_available:
    trainer = JetsonModelTrainer()
    predictor = JetsonPredictor()

if vision_available:
    pattern_detector = JetsonPatternDetector()


@app.get("/")
async def health_check():
    """
    Health check endpoint - Streamlit checks this to determine backend availability
    
    Returns:
        dict: Status information including ml_available and vision_available flags
    """
    return {
        "app": "PreMarketML backend",
        "ml_available": ml_available,
        "vision_available": vision_available,
        "ml_import_error": ml_import_error if not ml_available else None,
        "vision_import_error": vision_import_error if not vision_available else None,
        "status": "online"
    }


@app.get("/pytorch/status")
async def pytorch_status():
    """
    Check PyTorch installation and GPU readiness
    
    Returns detailed information about PyTorch, CUDA, and model dependencies
    for both ML and Vision backends.
    """
    status = {
        "pytorch_installed": False,
        "cuda_available": False,
        "gpu_name": None,
        "pytorch_version": None,
        "cuda_version": None,
        "vision_dependencies": {
            "cv2": False,
            "ultralytics": False,
        },
        "ml_dependencies": {
            "torch": False,
            "sklearn": False,
            "pandas": False,
        }
    }
    
    try:
        import torch
        status["pytorch_installed"] = True
        status["pytorch_version"] = torch.__version__
        status["cuda_available"] = torch.cuda.is_available()
        status["ml_dependencies"]["torch"] = True
        
        if torch.cuda.is_available():
            status["gpu_name"] = torch.cuda.get_device_name(0)
            status["cuda_version"] = torch.version.cuda
    except Exception as e:
        status["pytorch_error"] = str(e)
    
    try:
        import cv2
        status["vision_dependencies"]["cv2"] = True
    except:
        pass
    
    try:
        from ultralytics import YOLO
        status["vision_dependencies"]["ultralytics"] = True
    except:
        pass
    
    try:
        import sklearn
        status["ml_dependencies"]["sklearn"] = True
    except:
        pass
    
    try:
        import pandas
        status["ml_dependencies"]["pandas"] = True
    except:
        pass
    
    # Overall readiness
    status["ml_ready"] = (
        status["pytorch_installed"] and 
        status["ml_dependencies"]["sklearn"] and 
        status["ml_dependencies"]["pandas"]
    )
    
    status["vision_ready"] = (
        status["pytorch_installed"] and 
        status["vision_dependencies"]["cv2"] and 
        status["vision_dependencies"]["ultralytics"]
    )
    
    return status


@app.post("/ml/train")
async def train_model(
    file: UploadFile = File(...),
    config: str = Form(...)
):
    """
    Train LSTM/GRU model on Jetson GPU
    
    Args:
        file: CSV file with stock data (columns: Date, Open, High, Low, Close, Volume)
        config: JSON string containing:
            - model_type: "lstm", "gru", or "bidirectional_lstm"
            - sequence_length: int (default: 60)
            - epochs: int (default: 50)
            - batch_size: int (default: 32)
            - learning_rate: float (default: 0.001)
    
    Returns:
        dict: {
            "success": bool,
            "model_id": str,
            "metrics": dict (final_loss, final_val_loss, etc.),
            "history": dict (loss and val_loss arrays)
        }
    """
    if not ml_available:
        raise HTTPException(
            status_code=503, 
            detail=f"ML backend unavailable: {ml_import_error}"
        )
    
    try:
        config_dict = json.loads(config)
        
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        print(f"Training {config_dict.get('model_type', 'lstm')} model on {len(df)} rows...")
        
        result = trainer.train(df, config_dict)
        
        return {
            "success": True,
            "model_id": result['model_id'],
            "metrics": result['metrics'],
            "history": result['history']
        }
        
    except Exception as e:
        print(f"Training error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ml/predict")
async def predict(
    file: UploadFile = File(...),
    config: str = Form(...),
    model_id: Optional[str] = Form(None)
):
    """
    Generate stock price predictions using Jetson GPU
    
    Args:
        file: CSV file with historical stock data
        config: JSON string containing:
            - days_ahead: int (number of days to predict)
            - mc_samples: int (Monte Carlo samples for uncertainty)
        model_id: Optional ID of previously trained model
    
    Returns:
        dict: {
            "success": bool,
            "predictions": list[float],
            "dates": list[str] (optional)
        }
    """
    if not ml_available:
        raise HTTPException(
            status_code=503,
            detail=f"ML backend unavailable: {ml_import_error}"
        )
    
    try:
        config_dict = json.loads(config)
        
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        days_ahead = config_dict.get('days_ahead', 7)
        print(f"Generating {days_ahead}-day predictions...")
        
        result = predictor.predict(df, config_dict, model_id)
        
        return {
            "success": True,
            "predictions": result['predictions'],
            "dates": result.get('dates', [])
        }
        
    except Exception as e:
        print(f"Prediction error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/vision/detect")
async def detect_patterns(file: UploadFile = File(...)):
    """
    Detect chart patterns using YOLOv8 on Jetson GPU
    
    Args:
        file: PNG/JPG image of stock chart
    
    Returns:
        dict: {
            "success": bool,
            "annotated_image_url": str (path to annotated image),
            "detections": list[dict] (pattern detections with confidence scores)
        }
    """
    if not vision_available:
        raise HTTPException(
            status_code=503,
            detail=f"Vision backend unavailable: {vision_import_error}"
        )
    
    try:
        contents = await file.read()
        
        print(f"Detecting patterns in {file.filename}...")
        
        result = pattern_detector.detect(contents, filename=file.filename)
        
        return {
            "success": True,
            "annotated_image_url": result['annotated_image_url'],
            "detections": result['detections']
        }
        
    except Exception as e:
        print(f"Vision error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print("PreMarketML API Server")
    print("="*60)
    print(f"ML Backend: {'✓ Available' if ml_available else '✗ Unavailable'}")
    print(f"Vision Backend: {'✓ Available' if vision_available else '✗ Unavailable'}")
    print("="*60 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8008)
