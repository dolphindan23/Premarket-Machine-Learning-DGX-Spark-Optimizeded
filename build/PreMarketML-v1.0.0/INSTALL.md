# PreMarketML Installation Guide

## System Requirements

- **Python**: 3.11 or higher
- **RAM**: 8GB minimum (16GB recommended for training)
- **GPU** (Optional): NVIDIA GPU with CUDA for accelerated training

## Quick Start

### 1. Extract the Package

```bash
unzip PreMarketML-v1.0.zip
cd PreMarketML
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# Linux/Mac
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy the example environment file:
```bash
cp .env.example .env
```

Edit `.env` with your settings:
- `ALPHAVANTAGE_API_KEY` - For real-time stock data (get free key at alphavantage.co)
- `KAGGLE_USERNAME` / `KAGGLE_KEY` - For Kaggle datasets (optional)
- `REMOTE_COMPUTE_URL` / `REMOTE_COMPUTE_TOKEN` - For remote GPU compute (optional)
- `OLLAMA_THOR_URL` / `OLLAMA_GPU_SERV_URL` - For AI agent analysis (optional)

### 5. Run the Application

```bash
# Linux/Mac
./run_app.sh

# Windows
run_app.bat

# Or directly:
streamlit run app.py --server.port 5000
```

### 6. Open in Browser

Navigate to: http://localhost:5000

---

## GPU Acceleration (Optional)

### For NVIDIA DGX Spark / Local GPU

Install PyTorch with CUDA support:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics pynvml
```

### For Remote GPU Compute

1. Deploy `remote_compute_server.py` to your GPU server
2. Set up Cloudflare tunnel or expose port 8001
3. Configure in `.env`:
   ```
   REMOTE_COMPUTE_URL=https://your-gpu-server.com
   REMOTE_COMPUTE_TOKEN=your-secret-token
   ```

---

## AI Agents (Optional)

For AI-powered market analysis, configure Ollama servers:

```env
OLLAMA_THOR_URL=https://your-ollama-server.com
OLLAMA_GPU_SERV_URL=https://your-gpu-ollama-server.com
```

Or run Ollama locally:
```bash
# Install Ollama from ollama.ai
ollama pull qwen3:8b
ollama pull gemma3:4b
```

---

## Troubleshooting

### Port Already in Use
```bash
streamlit run app.py --server.port 5001
```

### TensorFlow GPU Issues
```bash
pip install tensorflow[and-cuda]
```

### Missing Dependencies
```bash
pip install --upgrade -r requirements.txt
```

---

## Support

- **Website**: https://dgxapps.com
- **Email**: support@dgxapps.com

---

## License

PreMarketML is proprietary software. All rights reserved.
