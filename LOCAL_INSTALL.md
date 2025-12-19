# PreMarketML Local Installation Guide

Run PreMarketML locally on your machine with full admin access - no database or account setup required.

---

## Quick Start (Recommended)

```bash
# Clone the repository
git clone https://github.com/your-repo/premarketml.git
cd premarketml

# Run setup script
chmod +x setup_local.sh
./setup_local.sh

# Activate environment and start
source venv/bin/activate
streamlit run app.py --server.port 5000
```

That's it! The app runs at `http://localhost:5000`

---

## Prerequisites

- **Python 3.11+** (required)
- **NVIDIA GPU** (optional - enables faster training)

---

## Manual Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r local_requirements.txt

# Create directories
mkdir -p models saved_models data_cache reports bundles

# Start the app
streamlit run app.py --server.port 5000
```

---

## Environment Variables (Optional)

Create a `.env` file for API keys:

```bash
# Alpha Vantage - Free stock data API
# Get key at: https://www.alphavantage.co/support/#api-key
ALPHAVANTAGE_API_KEY=your_key_here

# Kaggle - For downloading datasets
# Get credentials at: https://www.kaggle.com/account
KAGGLE_USERNAME=your_username
KAGGLE_KEY=your_kaggle_api_key

# OpenAI - For AI-powered features
OPENAI_API_KEY=sk-...

# Ollama - For local LLM analysis
OLLAMA_THOR_URL=http://localhost:11434
OLLAMA_GPU_SERV_URL=http://localhost:11434
```

---

## Running Services

### Start Everything

```bash
python start_all.py
```

This launches:
- **Streamlit App** (port 5000) - Main web interface
- **Batch Worker** - Background job processor

### Start Individually

```bash
# Terminal 1: Main App
streamlit run app.py --server.port 5000

# Terminal 2: Batch Worker (optional)
python batch_worker.py --poll-interval 30
```

---

## Local Data Storage

PreMarketML uses local SQLite databases (auto-created):

| File | Purpose |
|------|---------|
| `batch_jobs.db` | Batch job history and status |
| `model_registry.db` | Trained model metadata |
| `prediction_history.db` | Prediction history |

No external database required!

---

## GPU Setup (Optional)

For GPU-accelerated training:

```bash
# PyTorch with CUDA (match your GPU driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# YOLOv8 for pattern detection
pip install ultralytics

# NVIDIA monitoring
pip install pynvml
```

### DGX Spark / ARM Setup

```bash
# RAPIDS Stack
conda install -c rapidsai -c nvidia rapids=25.10 python=3.11 cuda-version=12.0

# TensorFlow GPU
pip install tensorflow[and-cuda]
```

---

## Verification

### Test GPU Detection

```bash
python -c "from utils.dgx_optimizer import GPU_AVAILABLE, GPU_NAME; print(f'GPU: {GPU_NAME}' if GPU_AVAILABLE else 'CPU mode')"
```

### Test App Imports

```bash
python -c "import streamlit, tensorflow, xgboost, yfinance; print('All imports OK')"
```

---

## Remote Compute (Optional)

If you have a separate GPU server:

### On GPU Server

```bash
export REMOTE_COMPUTE_TOKEN=your_secret_token
python remote_compute_server.py
```

### Expose via Cloudflare Tunnel

```bash
cloudflared tunnel --url http://localhost:8001
```

Add to `.env`:
```bash
REMOTE_COMPUTE_URL=https://your-tunnel.trycloudflare.com
REMOTE_COMPUTE_TOKEN=your_secret_token
```

---

## Troubleshooting

### Module not found

```bash
source venv/bin/activate
pip install -r local_requirements.txt
```

### GPU not detected

```bash
nvidia-smi  # Check driver
nvcc --version  # Check CUDA
```

### WeasyPrint issues (PDF generation)

```bash
# Ubuntu/Debian
sudo apt install libpango-1.0-0 libpangocairo-1.0-0

# macOS
brew install pango
```

---

## Architecture

```
┌─────────────────┐     ┌─────────────────┐
│   Streamlit     │────▶│  Batch Worker   │
│   App (5000)    │     │  (Background)   │
└────────┬────────┘     └────────┬────────┘
         │                       │
         ▼                       ▼
┌─────────────────┐     ┌─────────────────┐
│  Local SQLite   │     │   GPU Server    │
│  (batch_jobs,   │     │   (Optional)    │
│   models, etc)  │     │                 │
└─────────────────┘     └─────────────────┘
```

---

*Last updated: December 2024*
