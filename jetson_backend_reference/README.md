# PreMarketML Jetson Backend

GPU-accelerated FastAPI backend for stock market prediction and chart pattern detection, designed to work with the Streamlit Stock Market AI Predictor dashboard.

## 🎯 Features

- **ML Training** - Train LSTM/GRU models on Jetson GPU
- **Predictions** - Generate multi-day forecasts with Monte Carlo uncertainty
- **Vision** - Detect chart patterns using YOLOv8

## 📋 Prerequisites

- NVIDIA Jetson device (Xavier NX, AGX Xavier, Thor, Orin, etc.)
- Python 3.8 or higher
- CUDA and cuDNN properly configured
- Cloudflare Tunnel (for remote access)

## 🚀 Installation

### 1. Clone/Copy this directory to your Jetson

```bash
# On your Jetson
cd ~
mkdir -p PreMarketMLai
# Copy all files from jetson_backend_reference/ to ~/PreMarketMLai/
```

### 2. Create a Conda environment (recommended)

```bash
conda create -n premarketml-api python=3.10
conda activate premarketml-api
```

### 3. Install PyTorch for Jetson (GPU-optimized)

```bash
# Install PyTorch for Jetson (NVIDIA-optimized build)
# For CUDA 11.8 compatible Jetson devices:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Or use NVIDIA's pre-built PyTorch wheel for Jetson:
# See: https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
# Download the appropriate .whl file and install:
# pip install torch-*.whl
```

### 4. Install Python dependencies

```bash
cd ~/PreMarketMLai
pip install -r requirements.txt
```

### 5. Install Ultralytics YOLO

```bash
pip install ultralytics
```

## 🔧 Configuration

### Directory Structure

Ensure these directories exist:
```bash
mkdir -p models temp static/annotated
```

### Environment Variables (optional)

Create a `.env` file:
```bash
JETSON_DEVICE=cuda  # or 'cpu' for testing
MODEL_DIR=./models
STATIC_DIR=./static
```

## 🏃 Running the Server

### Start the API server

```bash
cd ~/PreMarketMLai
conda activate premarketml-api
python -m uvicorn api:app --host 0.0.0.0 --port 8008
```

The server will start on `http://localhost:8008`

### Test locally

```bash
curl http://localhost:8008/
```

Expected response:
```json
{
  "app": "PreMarketML backend",
  "ml_available": true,
  "vision_available": true,
  "status": "online"
}
```

## 🌐 Cloudflare Tunnel Setup

### 1. Install Cloudflare Tunnel

```bash
# Download cloudflared
wget https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64
sudo mv cloudflared-linux-arm64 /usr/local/bin/cloudflared
sudo chmod +x /usr/local/bin/cloudflared
```

### 2. Authenticate

```bash
cloudflared tunnel login
```

### 3. Create tunnel

```bash
cloudflared tunnel create premarketml-api
```

### 4. Configure tunnel

Create `/etc/cloudflared/config.yml`:
```yaml
tunnel: YOUR_TUNNEL_ID
credentials-file: /home/YOUR_USER/.cloudflared/YOUR_TUNNEL_ID.json

ingress:
  - hostname: api.croptech.ai
    service: http://localhost:8008
  - service: http_status:404
```

### 5. Route DNS

```bash
cloudflared tunnel route dns premarketml-api api.croptech.ai
```

### 6. Run as systemd service

```bash
sudo cloudflared service install
sudo systemctl start cloudflared
sudo systemctl enable cloudflared
```

### 7. Check status

```bash
sudo systemctl status cloudflared
```

## 🧪 Testing the API

### Health Check
```bash
curl https://api.croptech.ai/
```

### Test Vision Detection
```bash
curl -X POST https://api.croptech.ai/vision/detect \
  -F "file=@test_chart.png"
```

### Test ML Training
```bash
curl -X POST https://api.croptech.ai/ml/train \
  -F "file=@stock_data.csv" \
  -F 'config={"model_type":"lstm","sequence_length":60,"epochs":10,"batch_size":32}'
```

### Test Predictions
```bash
curl -X POST https://api.croptech.ai/ml/predict \
  -F "file=@stock_data.csv" \
  -F 'config={"days_ahead":7,"mc_samples":100}'
```

## 📊 API Endpoints

### `GET /`
Health check and status

**Response:**
```json
{
  "app": "PreMarketML backend",
  "ml_available": true,
  "vision_available": true
}
```

### `POST /ml/train`
Train a model on GPU

**Request:**
- `file`: CSV file (Date, Open, High, Low, Close, Volume)
- `config`: JSON string with model configuration

**Response:**
```json
{
  "success": true,
  "model_id": "lstm_20241118_153022",
  "metrics": {...},
  "history": {...}
}
```

### `POST /ml/predict`
Generate predictions

**Request:**
- `file`: CSV file with historical data
- `config`: JSON string with prediction settings
- `model_id`: (optional) Previously trained model ID

**Response:**
```json
{
  "success": true,
  "predictions": [251.5, 252.3, ...],
  "dates": ["2024-05-18", "2024-05-19", ...]
}
```

### `POST /vision/detect`
Detect chart patterns

**Request:**
- `file`: Image file (PNG/JPG)

**Response:**
```json
{
  "success": true,
  "annotated_image_url": "/static/annotated/chart_123.png",
  "detections": [
    {"pattern": "Head and Shoulders", "confidence": 0.92}
  ]
}
```

## 🔍 Troubleshooting

### PyTorch not using GPU
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

### CUDA errors
```bash
nvidia-smi
# Check CUDA version matches TensorFlow requirements
```

### Vision model not loading
```bash
# Download model manually
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

### Port already in use
```bash
# Find what's using port 8008
sudo lsof -i :8008
# Kill the process or use a different port
```

## 🔐 Security Notes

1. **Production Deployment**: Update CORS origins in `api.py` to restrict access
2. **API Keys**: Add authentication middleware if needed
3. **Rate Limiting**: Consider adding rate limiting for production
4. **HTTPS**: Cloudflare Tunnel provides HTTPS automatically

## 📝 Logs

View server logs:
```bash
tail -f /var/log/syslog | grep uvicorn
```

View Cloudflare Tunnel logs:
```bash
sudo journalctl -u cloudflared -f
```

## 🆘 Support

For issues with:
- **Jetson setup**: NVIDIA Jetson forums
- **Cloudflare Tunnel**: Cloudflare documentation
- **API integration**: Check Streamlit app connection settings

## 📄 License

This reference implementation is provided as-is for use with the Stock Market AI Predictor dashboard.
