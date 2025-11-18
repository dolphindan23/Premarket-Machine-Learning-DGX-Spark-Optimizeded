# Streamlit App Integration Guide

This document explains exactly what the Streamlit Stock Market AI Predictor app expects from the Jetson backend API.

## 🔗 Connection Flow

1. **Startup**: Streamlit app checks `PREMARKETML_API_URL` environment variable (default: `https://api.premarketml.com`)
2. **Health Check**: App calls `GET /` to check backend availability
3. **Status Display**: Sidebar shows green/red indicators based on `ml_available` and `vision_available` flags
4. **User Actions**: When user selects Jetson backend, requests are sent to respective endpoints

## 📡 API Endpoints Required

### 1. Health Check: `GET /`

**Called by:** Sidebar initialization on every app load

**Expected Response:**
```json
{
  "app": "PreMarketML backend",
  "ml_available": true,
  "vision_available": true,
  "ml_import_error": null,
  "vision_import_error": null
}
```

**Used for:**
- Displaying backend status in sidebar
- Enabling/disabling Jetson options in UI
- Error messaging when backend offline

---

### 2. ML Training: `POST /ml/train`

**Called by:** ML Training tab when user selects "Jetson Thor (Remote GPU)" backend

**Request Format:**
- **Method**: POST
- **Content-Type**: multipart/form-data
- **Fields**:
  - `file`: CSV file (serialized DataFrame with columns: Date, Open, High, Low, Close, Volume)
  - `config`: JSON string containing:
    ```json
    {
      "model_type": "lstm",
      "sequence_length": 60,
      "epochs": 50,
      "batch_size": 32,
      "learning_rate": 0.001
    }
    ```

**Expected Response:**
```json
{
  "success": true,
  "model_id": "lstm_20241118_153022",
  "metrics": {
    "final_loss": 0.0023,
    "final_val_loss": 0.0035,
    "epochs_trained": 50,
    "best_val_loss": 0.0031
  },
  "history": {
    "loss": [0.05, 0.04, 0.03, ...],
    "val_loss": [0.06, 0.05, 0.04, ...]
  }
}
```

**Used for:**
- Training progress display
- Model metrics visualization
- Storing `model_id` in session state for predictions
- Displaying training history chart

---

### 3. Predictions: `POST /ml/predict`

**Called by:** Predictions tab when user selects "Jetson Thor (Remote GPU)" backend

**Request Format:**
- **Method**: POST
- **Content-Type**: multipart/form-data
- **Fields**:
  - `file`: CSV file (serialized DataFrame with historical stock data)
  - `config`: JSON string containing:
    ```json
    {
      "days_ahead": 7,
      "mc_samples": 100,
      "sequence_length": 60
    }
    ```
  - `model_id`: (optional) Previously trained model ID from training endpoint

**Expected Response:**
```json
{
  "success": true,
  "predictions": [251.5, 252.3, 253.1, 254.0, 254.8, 255.2, 255.9],
  "dates": ["2024-05-18", "2024-05-19", "2024-05-20", "2024-05-21", "2024-05-22", "2024-05-23", "2024-05-24"]
}
```

**Used for:**
- Creating prediction chart with future dates
- Displaying predictions table
- Calculating prediction statistics
- Showing confidence intervals (if you add std dev)

---

### 4. Vision Detection: `POST /vision/detect`

**Called by:** Vision Prediction Tools tab when user clicks "Detect Patterns"

**Request Format:**
- **Method**: POST
- **Content-Type**: multipart/form-data
- **Fields**:
  - `file`: PNG/JPG image (chart screenshot from Plotly)

**Expected Response:**
```json
{
  "success": true,
  "annotated_image_url": "/static/annotated/chart_123.png",
  "detections": [
    {
      "pattern": "Head and Shoulders",
      "confidence": 0.92,
      "bbox": [100, 150, 400, 300]
    },
    {
      "pattern": "Support Line",
      "confidence": 0.87,
      "bbox": [50, 400, 450, 420]
    }
  ]
}
```

**Alternative Response Format (also supported):**
- If you can't serve static files, you can return base64 encoded image:
```json
{
  "success": true,
  "annotated_image": "data:image/png;base64,iVBORw0KGgoAAAANS...",
  "detections": [...]
}
```

**Used for:**
- Displaying annotated chart with detected patterns
- Showing detection results table
- Generating trading signals based on patterns

---

## 🔄 Data Serialization

### CSV Serialization (Training & Predictions)

The Streamlit app serializes DataFrames like this:
```python
import io
csv_buffer = io.StringIO()
df.to_csv(csv_buffer, index=False)
csv_bytes = csv_buffer.getvalue().encode('utf-8')
```

Your FastAPI backend receives this and deserializes:
```python
import io
import pandas as pd

contents = await file.read()
df = pd.read_csv(io.BytesIO(contents))
```

### Image Serialization (Vision)

The Streamlit app converts Plotly charts to PNG:
```python
import plotly.io as pio
image_bytes = pio.to_image(fig, format='png')
```

Your FastAPI backend receives this and processes:
```python
import cv2
import numpy as np

nparr = np.frombuffer(image_bytes, np.uint8)
image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
```

---

## 🎯 Session State Management

The Streamlit app stores these values in `st.session_state`:

- `jetson_model_id`: Model ID returned from training
- `model_config`: Configuration dict used for training
- `training_backend`: "Local (Your Computer)" or "Jetson Thor (Remote GPU)"
- `cleaned_df`: DataFrame with cleaned stock data

When making predictions, the app passes `jetson_model_id` to use the previously trained model.

---

## 🚨 Error Handling

### Expected Error Responses

All endpoints should return errors in this format:
```json
{
  "detail": "Error message here"
}
```

With appropriate HTTP status codes:
- `503 Service Unavailable`: Backend/service not available
- `500 Internal Server Error`: Processing error
- `422 Unprocessable Entity`: Invalid input data

### Timeout Handling

The Streamlit app uses these timeouts:
- Health check: 15 seconds
- Vision detection: 30 seconds
- Predictions: 60 seconds
- Training: 300 seconds (5 minutes)

Make sure your endpoints respond within these limits or the app will show a timeout error.

---

## 🔐 CORS Configuration

The Streamlit app runs on Replit (various domains), so your FastAPI backend needs permissive CORS:

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For production, restrict to your Replit domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

---

## 🧪 Testing Integration

### Manual Testing

1. **Health Check:**
   ```bash
   curl https://api.premarketml.com/
   ```

2. **Training:**
   ```bash
   curl -X POST https://api.premarketml.com/ml/train \
     -F "file=@stock_data.csv" \
     -F 'config={"model_type":"lstm","epochs":10}'
   ```

3. **Predictions:**
   ```bash
   curl -X POST https://api.premarketml.com/ml/predict \
     -F "file=@stock_data.csv" \
     -F 'config={"days_ahead":7}'
   ```

4. **Vision:**
   ```bash
   curl -X POST https://api.premarketml.com/vision/detect \
     -F "file=@chart.png"
   ```

### From Streamlit App

Once your DNS is propagated and backend is running:

1. Load sample data in the app
2. Clean the data
3. Go to ML Training tab → Select "Jetson Thor (Remote GPU)"
4. Train a model → Should see green indicators and successful training
5. Go to Predictions tab → Select "Jetson Thor (Remote GPU)"
6. Generate predictions → Should see predictions chart
7. Go to Vision Tools → Click "Detect Patterns"
8. Should see annotated chart with detected patterns

---

## 📝 Notes

- The app expects JSON responses, not HTML error pages
- All numeric values should be JSON-serializable (use `float()` for numpy values)
- Dates should be in `YYYY-MM-DD` format
- Confidence scores should be between 0 and 1
- File uploads use `multipart/form-data`, not `application/json`

---

## 🆘 Common Issues

**Issue**: "Backend Offline" in sidebar
- **Check**: `curl https://api.premarketml.com/` returns 200 OK
- **Fix**: Ensure Cloudflare tunnel is running and DNS is propagated

**Issue**: Training/Prediction fails with "invalid data format"
- **Check**: CSV serialization is correct
- **Fix**: Ensure DataFrame is serialized to CSV bytes, not JSON

**Issue**: Vision detection returns 503
- **Check**: YOLO model is loaded correctly
- **Fix**: Verify opencv-python and ultralytics are installed

**Issue**: CORS errors in browser console
- **Check**: CORS middleware is configured
- **Fix**: Add `CORSMiddleware` with permissive origins
