# PreMarketML Local Installation Guide

This guide walks you through setting up PreMarketML on your local machine, including the DGX Spark, remote compute server, and batch worker.

---

## Prerequisites

- **Python 3.11+** 
- **PostgreSQL 14+** (for database)
- **NVIDIA GPU** (optional but recommended for local training)
- **Conda** (recommended) or **pip**

---

## Quick Start

### 1. Clone and Setup Environment

```bash
# Clone the repository
git clone https://github.com/your-repo/premarketml.git
cd premarketml

# Run the automated setup script
chmod +x local_install.sh
./local_install.sh
```

The script will:
- Create a Conda environment with all dependencies
- Set up the PostgreSQL database
- Create a `.env` file template for your API keys

---

## Manual Installation

### Option A: Conda (Recommended)

```bash
# Create conda environment from environment.yml
conda env create -f environment.yml

# Activate the environment
conda activate premarketml
```

### Option B: pip

```bash
# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r local_requirements.txt
```

---

## Database Setup

PreMarketML requires PostgreSQL for user authentication, prediction history, and batch jobs.

```bash
# Start PostgreSQL (if not running)
sudo systemctl start postgresql

# Create database and user
sudo -u postgres psql
```

In the PostgreSQL shell:

```sql
CREATE DATABASE premarketml;
CREATE USER premarketml_user WITH PASSWORD 'your_secure_password';
GRANT ALL PRIVILEGES ON DATABASE premarketml TO premarketml_user;
\c premarketml
GRANT ALL ON SCHEMA public TO premarketml_user;
\q
```

---

## Environment Variables

Create a `.env` file in the project root:

```bash
cp .env.example .env
# Edit .env with your API keys
```

### Required Environment Variables

```bash
# Database
DATABASE_URL=postgresql://premarketml_user:your_password@localhost:5432/premarketml

# API Keys (get from respective services)
ALPHAVANTAGE_API_KEY=your_key_here
KAGGLE_USERNAME=your_username
KAGGLE_KEY=your_kaggle_api_key

# Session/Auth
SESSION_SECRET=your_random_secret_string_here

# Stripe (for payments - optional)
STRIPE_SECRET_KEY=sk_test_...
STRIPE_WEBHOOK_SECRET=whsec_...
```

### Optional Environment Variables

```bash
# OpenAI (for AI-powered CSV mapping)
OPENAI_API_KEY=sk-...

# Remote Compute Server
REMOTE_COMPUTE_URL=https://your-tunnel.trycloudflare.com
REMOTE_COMPUTE_TOKEN=your_secret_token

# Thor Jetson (AI Analysis)
OLLAMA_THOR_URL=http://thor.local:11434
OLLAMA_THOR_TOKEN=optional_token

# GPU Server (Heavy LLMs)
OLLAMA_GPU_SERV_URL=http://gpuserver.local:11434
OLLAMA_GPU_SERV_TOKEN=optional_token
```

---

## Running the Application

### Start All Services (Recommended)

Use the unified startup script to launch all services:

```bash
python start_all.py
```

This starts:
- **Streamlit App** (port 5000) - Main web interface
- **Remote Compute Server** (port 8001) - GPU-accelerated ML workloads
- **Batch Worker** - Background job processor

### Start Services Individually

```bash
# Terminal 1: Streamlit App
streamlit run app.py --server.port 5000

# Terminal 2: Remote Compute Server (on GPU machine)
python remote_compute_server.py

# Terminal 3: Batch Worker
python batch_worker.py --poll-interval 30
```

---

## Remote Compute Setup

If you have a separate GPU server (e.g., RTX A4500, RTX 5060 Ti):

### On the GPU Server

```bash
# Install dependencies
pip install -r local_requirements.txt

# Set the API token
export REMOTE_COMPUTE_TOKEN=your_secret_token

# Start the server
python remote_compute_server.py
```

### Expose via Cloudflare Tunnel

```bash
# Install cloudflared
# https://developers.cloudflare.com/cloudflare-one/connections/connect-apps/install-and-setup/

# Create a tunnel
cloudflared tunnel --url http://localhost:8001
```

Copy the tunnel URL and add to your `.env`:

```bash
REMOTE_COMPUTE_URL=https://your-tunnel.trycloudflare.com
REMOTE_COMPUTE_TOKEN=your_secret_token
```

---

## Batch Worker

The batch worker processes queued jobs for batch stock analysis.

### Configuration

```bash
# Poll interval (seconds between job checks)
python batch_worker.py --poll-interval 30

# With GPU index (for multi-GPU systems)
python batch_worker.py --gpu-index 0
```

### Batch Job Database

The batch worker uses `batch_jobs.db` (SQLite) to track job status.

---

## GPU-Specific Dependencies (Optional)

For local GPU acceleration:

```bash
# NVIDIA CUDA Toolkit (match your GPU driver version)
# Install from: https://developer.nvidia.com/cuda-downloads

# PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# YOLOv8 for pattern detection
pip install ultralytics

# NVIDIA Management Library
pip install pynvml
```

---

## DGX Spark Specific Setup

For NVIDIA DGX Spark GB10 (ARM Grace + Blackwell GPU):

```bash
# RAPIDS Stack (cuDF, cuML, cuGraph)
conda install -c rapidsai -c nvidia rapids=25.10 python=3.11 cuda-version=12.0

# TensorFlow with GPU support
pip install tensorflow[and-cuda]
```

---

## Verification

### Test Database Connection

```bash
python -c "from api.db import get_db_connection; print('DB OK' if get_db_connection() else 'DB FAIL')"
```

### Test GPU Detection

```bash
python -c "from utils.dgx_optimizer import GPU_AVAILABLE, GPU_NAME; print(f'GPU: {GPU_NAME}' if GPU_AVAILABLE else 'No GPU')"
```

### Test Remote Compute

```bash
curl -H "X-Api-Token: your_token" https://your-tunnel.trycloudflare.com/health
```

---

## Troubleshooting

### "Module not found" errors

```bash
# Ensure you're in the correct environment
conda activate premarketml
# or: source venv/bin/activate
```

### Database connection errors

```bash
# Check PostgreSQL is running
sudo systemctl status postgresql

# Verify credentials
psql -U premarketml_user -d premarketml -h localhost
```

### GPU not detected

```bash
# Check NVIDIA driver
nvidia-smi

# Verify CUDA
nvcc --version
```

---

## Architecture Overview

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Streamlit     │────▶│  Remote Compute  │────▶│   GPU Server    │
│   App (5000)    │     │  Server (8001)   │     │  (A4500/5060Ti) │
└────────┬────────┘     └──────────────────┘     └─────────────────┘
         │
         │              ┌──────────────────┐     ┌─────────────────┐
         └─────────────▶│   Batch Worker   │────▶│   Thor Jetson   │
                        │   (Background)   │     │  (AI Analysis)  │
                        └──────────────────┘     └─────────────────┘
```

---

## Support

- GitHub Issues: [Report a bug](https://github.com/your-repo/premarketml/issues)
- Documentation: See `replit.md` for technical architecture

---

*Last updated: December 2024*
