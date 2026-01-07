# PreMarketML - Local Installation Guide

This guide covers everything needed to run PreMarketML locally on your DGX Spark GB10 or any Linux machine with GPU support.

## Quick Start

```bash
# 1. Clone and setup
git clone <your-repo-url> premarketml
cd premarketml

# 2. Create virtual environment (optional but recommended)
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy and configure environment
cp .env.example .env
# Edit .env with your API keys (see below)

# 5. Start all services
python start_all.py
```

---

## Environment Variables

Create a `.env` file in the project root with the following variables:

### Required Variables

```bash
# =============================================================================
# DATABASE (PostgreSQL)
# =============================================================================
# For local PostgreSQL installation
DATABASE_URL=postgresql://username:password@localhost:5432/premarketml

# =============================================================================
# SESSION & SECURITY
# =============================================================================
# Secret key for JWT tokens and sessions (generate a secure random string)
SESSION_SECRET=your-secure-random-string-here-minimum-32-chars

# =============================================================================
# STOCK DATA API
# =============================================================================
# Alpha Vantage - Get free key at https://www.alphavantage.co/support/#api-key
ALPHAVANTAGE_API_KEY=your_alphavantage_key

# =============================================================================
# KAGGLE DATASETS
# =============================================================================
# Get credentials from https://www.kaggle.com/settings -> API -> Create New Token
KAGGLE_USERNAME=your_kaggle_username
KAGGLE_KEY=your_kaggle_key

# =============================================================================
# OPENAI AI INTEGRATION (for CSV cleaner and smart features)
# =============================================================================
# Get from https://platform.openai.com/api-keys
AI_INTEGRATIONS_OPENAI_API_KEY=your_openai_api_key
AI_INTEGRATIONS_OPENAI_BASE_URL=https://api.openai.com/v1
```

### Optional Variables - Remote Compute

```bash
# =============================================================================
# OLLAMA LLM SERVERS
# =============================================================================
# Main Ollama server for LLM inference
OLLAMA_BASE_URL=https://ollama.gpu.server.base.url
OLLAMA_MODEL=qwen3:8b

# GPU Server Ollama (x86 RTX A4500 for heavy LLMs)
OLLAMA_GPU_SERV_URL=https://ollama.gpu.compute.server.api

# Thor Jetson (Vision models, chart analysis)
OLLAMA_THOR_URL=https://ollama.your.own.service.api
OLLAMA_THOR_DEFAULT_MODEL=qwen3:8b

# Local Ollama (if running locally)
OLLAMA_LOCAL_URL=http://127.0.0.1:11434

# =============================================================================
# REMOTE COMPUTE SERVER
# =============================================================================
# Remote GPU server for ML training offloading 
REMOTE_COMPUTE_URL=https://compute.your.own.server
REMOTE_COMPUTE_TOKEN=your_remote_compute_token
```

### Optional Variables - Payments & Admin

```bash
# =============================================================================
# STRIPE INTEGRATION
# =============================================================================
# Get from https://dashboard.stripe.com/apikeys
STRIPE_SECRET_KEY=sk_test_xxxxx
STRIPE_PUBLISHABLE_KEY=pk_test_xxxxx
STRIPE_WEBHOOK_SECRET=whsec_xxxxx

# =============================================================================
# ADMIN ACCESS
# =============================================================================
# Email address that gets automatic admin privileges
ADMIN_EMAIL=admin@yourdomain.com

# Tester secret for premium feature access during testing
TESTER_SECRET=enter-if-needed
```

### Optional Variables - Batch Scheduler

```bash
# =============================================================================
# BATCH SCHEDULER CONFIGURATION
# =============================================================================
SCHEDULE_MODE=daily
DATA_SOURCE=kaggle
KAGGLE_DATASET=sp100
LOOKBACK_DAYS=365
FORECAST_DAYS=5
EPOCHS=10
MODEL_TYPE=lstm
N_ESTIMATORS=100
PROMPT_VERSION=agents_v1
ENGINE=multi_agent_orchestrator

# Custom ticker list (comma-separated)
SCHEDULER_TICKERS_CSV=AAPL,GOOGL,MSFT,AMZN,NVDA
```

### Optional Variables - Server Ports

```bash
# =============================================================================
# SERVER CONFIGURATION
# =============================================================================
STREAMLIT_PORT=5000
COMPUTE_PORT=8001
BATCH_POLL_INTERVAL=30
```

---

## Complete .env.example Template

Copy this entire block to `.env.example`:

```bash
# =============================================================================
# PreMarketML Environment Configuration
# =============================================================================
# Copy this file to .env and fill in your values
# Required variables are marked with [REQUIRED]
# =============================================================================

# -----------------------------------------------------------------------------
# DATABASE [REQUIRED]
# -----------------------------------------------------------------------------
# PostgreSQL connection string
# Local: postgresql://user:pass@localhost:5432/premarketml
# Or use SQLite for simpler setup (batch jobs, model registry use SQLite by default)
DATABASE_URL=postgresql://postgres:password@localhost:5432/premarketml

# -----------------------------------------------------------------------------
# SECURITY [REQUIRED]
# -----------------------------------------------------------------------------
# Generate with: python -c "import secrets; print(secrets.token_urlsafe(32))"
SESSION_SECRET=

# -----------------------------------------------------------------------------
# STOCK DATA [REQUIRED - at least one]
# -----------------------------------------------------------------------------
# Alpha Vantage API key - https://www.alphavantage.co/support/#api-key
ALPHAVANTAGE_API_KEY=

# Kaggle credentials - https://www.kaggle.com/settings -> API
KAGGLE_USERNAME=
KAGGLE_KEY=

# -----------------------------------------------------------------------------
# OPENAI AI INTEGRATION (for CSV cleaner and smart features)
# -----------------------------------------------------------------------------
# Get from https://platform.openai.com/api-keys
AI_INTEGRATIONS_OPENAI_API_KEY=
AI_INTEGRATIONS_OPENAI_BASE_URL=https://api.openai.com/v1

# -----------------------------------------------------------------------------
# OLLAMA LLM SERVERS
# -----------------------------------------------------------------------------
# Your remote Ollama servers
OLLAMA_BASE_URL=https://gpuserv.croptech.ai
OLLAMA_MODEL=qwen3:8b
OLLAMA_GPU_SERV_URL=https://gpuserv.croptech.ai
OLLAMA_THOR_URL=https://ollama.croptech.ai
OLLAMA_THOR_DEFAULT_MODEL=qwen3:8b

# Local Ollama (for fully local inference)
OLLAMA_LOCAL_URL=http://127.0.0.1:11434

# -----------------------------------------------------------------------------
# REMOTE COMPUTE
# -----------------------------------------------------------------------------
# GPU compute server for training offloading
REMOTE_COMPUTE_URL=https://gpuserv-compute.croptech.ai
REMOTE_COMPUTE_TOKEN=

# -----------------------------------------------------------------------------
# STRIPE PAYMENTS (Optional)
# -----------------------------------------------------------------------------
# https://dashboard.stripe.com/apikeys
STRIPE_SECRET_KEY=
STRIPE_PUBLISHABLE_KEY=
STRIPE_WEBHOOK_SECRET=

# -----------------------------------------------------------------------------
# ADMIN & TESTING
# -----------------------------------------------------------------------------
ADMIN_EMAIL=
TESTER_SECRET=premarketml2025

# -----------------------------------------------------------------------------
# BATCH SCHEDULER
# -----------------------------------------------------------------------------
SCHEDULE_MODE=daily
DATA_SOURCE=kaggle
KAGGLE_DATASET=sp100
LOOKBACK_DAYS=365
FORECAST_DAYS=5
EPOCHS=10
MODEL_TYPE=lstm

# -----------------------------------------------------------------------------
# SERVER PORTS
# -----------------------------------------------------------------------------
STREAMLIT_PORT=5000
COMPUTE_PORT=8001
BATCH_POLL_INTERVAL=30
```

---

## Installation Steps

### 1. System Requirements

- **OS**: Linux (Ubuntu 20.04+ recommended) or Windows WSL2
- **Python**: 3.10 or 3.11
- **GPU**: NVIDIA GPU with CUDA support (optional but recommended)
- **RAM**: 16GB minimum, 32GB+ recommended
- **Storage**: 10GB for application, additional for datasets

### 2. Install System Dependencies

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install -y python3-pip python3-venv postgresql postgresql-contrib \
    libpq-dev build-essential git curl
```

**For GPU support (NVIDIA):**
```bash
# Install CUDA toolkit (check NVIDIA documentation for your GPU)
# TensorFlow requires CUDA 11.x or 12.x depending on version
```

### 3. PostgreSQL Setup

```bash
# Start PostgreSQL
sudo systemctl start postgresql
sudo systemctl enable postgresql

# Create database and user
sudo -u postgres psql <<EOF
CREATE USER premarketml WITH PASSWORD 'your_password';
CREATE DATABASE premarketml OWNER premarketml;
GRANT ALL PRIVILEGES ON DATABASE premarketml TO premarketml;
EOF

# Update .env with connection string
# DATABASE_URL=postgresql://premarketml:your_password@localhost:5432/premarketml
```

### 4. Install Python Dependencies

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install requirements
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Install Ollama (Optional - for local LLM)

```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Pull models
ollama pull qwen3:8b
ollama pull llava:latest  # For vision/chart analysis

# Start Ollama service
ollama serve
```

---

## Running the Application

### Option 1: All-in-One Launcher (Recommended)

```bash
python start_all.py
```

This starts:
- Streamlit App on port 5000
- Remote Compute Server on port 8001 (if configured)
- Batch Worker with 30s poll interval

### Option 2: Individual Services

```bash
# Terminal 1 - Streamlit App
streamlit run app.py --server.port 5000

# Terminal 2 - API Server
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000

# Terminal 3 - Batch Worker
python batch_worker.py --poll-interval 30
```

### Option 3: Using systemd (Production)

Create service files in `/etc/systemd/system/`:

**premarketml-streamlit.service:**
```ini
[Unit]
Description=PreMarketML Streamlit App
After=network.target postgresql.service

[Service]
Type=simple
User=your_user
WorkingDirectory=/path/to/premarketml
Environment=PATH=/path/to/premarketml/venv/bin
EnvironmentFile=/path/to/premarketml/.env
ExecStart=/path/to/premarketml/venv/bin/streamlit run app.py --server.port 5000
Restart=always

[Install]
WantedBy=multi-user.target
```

**premarketml-api.service:**
```ini
[Unit]
Description=PreMarketML API Server
After=network.target postgresql.service

[Service]
Type=simple
User=your_user
WorkingDirectory=/path/to/premarketml
Environment=PATH=/path/to/premarketml/venv/bin
EnvironmentFile=/path/to/premarketml/.env
ExecStart=/path/to/premarketml/venv/bin/python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
```

**premarketml-batch.service:**
```ini
[Unit]
Description=PreMarketML Batch Worker
After=network.target postgresql.service

[Service]
Type=simple
User=your_user
WorkingDirectory=/path/to/premarketml
Environment=PATH=/path/to/premarketml/venv/bin
EnvironmentFile=/path/to/premarketml/.env
ExecStart=/path/to/premarketml/venv/bin/python batch_worker.py --poll-interval 30
Restart=always

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable premarketml-streamlit premarketml-api premarketml-batch
sudo systemctl start premarketml-streamlit premarketml-api premarketml-batch
```

---

## DGX Spark GB10 Optimization

PreMarketML automatically detects and optimizes for DGX Spark hardware:

### Automatic Optimizations
- **Batch Size**: Auto-tuned for 128GB unified memory
- **GPU Compute**: LSTM training uses CUDA acceleration
- **Memory**: Efficient data loading with smart caching

### Manual GPU Configuration

Edit `utils/dgx_optimizer.py` for custom settings:
```python
# Default batch sizes for DGX Spark
DGX_BATCH_SIZES = {
    'lstm': 512,
    'gru': 512,
    'transformer': 256
}
```

### Environment Detection

The system automatically detects:
- DGX Spark via `nvidia-smi` output
- Replit environment via `REPL_ID`
- Remote servers via configured URLs

---

## Troubleshooting

### Database Connection Failed
```bash
# Check PostgreSQL is running
sudo systemctl status postgresql

# Test connection
psql -h localhost -U premarketml -d premarketml

# Check .env DATABASE_URL format
```

### GPU Not Detected
```bash
# Check NVIDIA driver
nvidia-smi

# Check CUDA
nvcc --version

# Check TensorFlow GPU
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### Ollama Connection Failed
```bash
# Check Ollama is running
curl http://localhost:11434/api/tags

# Start Ollama
ollama serve

# Check remote connection
curl https://gpuserv.croptech.ai/api/tags
```

### Port Already in Use
```bash
# Find process using port
sudo lsof -i :5000
sudo lsof -i :8000

# Kill process
kill -9 <PID>
```

---

## API Keys Quick Reference

| Service | Get Key At | Environment Variable |
|---------|------------|---------------------|
| Alpha Vantage | https://www.alphavantage.co/support/#api-key | `ALPHAVANTAGE_API_KEY` |
| Kaggle | https://www.kaggle.com/settings | `KAGGLE_USERNAME`, `KAGGLE_KEY` |
| OpenAI | https://platform.openai.com/api-keys | `AI_INTEGRATIONS_OPENAI_API_KEY` |
| Stripe | https://dashboard.stripe.com/apikeys | `STRIPE_SECRET_KEY`, `STRIPE_PUBLISHABLE_KEY` |

---

## File Structure

```
premarketml/
├── app.py                 # Main Streamlit application
├── api/                   # FastAPI REST API
│   ├── main.py           # API entry point
│   ├── db.py             # Database operations
│   └── auth.py           # Authentication
├── batch_worker.py        # Background job processor
├── batch_scheduler.py     # Scheduled batch jobs
├── start_all.py          # All-in-one launcher
├── remote_compute_server.py  # GPU compute server
├── utils/                 # Utility modules
│   ├── compute_orchestrator.py  # Backend routing
│   ├── dgx_optimizer.py   # DGX Spark optimization
│   └── ...
├── tradingagents_integration/  # Multi-agent AI
├── .env                   # Your configuration (create this)
├── .env.example          # Template configuration
└── LOCAL_INSTALL.md      # This file
```

---

## Support

- DGXApps.com resources: https://dgxapps.com
- Discord community: https://discord.gg/gswqZbWW
