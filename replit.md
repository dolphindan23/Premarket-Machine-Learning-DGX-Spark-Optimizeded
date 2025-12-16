# PreMarketML - Stock Market AI Predictor

## Overview
PreMarketML is a Streamlit-based stock market prediction application designed for high-performance, local GPU-accelerated analysis, specifically optimized for NVIDIA DGX Spark GB10. It integrates LSTM neural networks for stock price prediction, leveraging the Grace Blackwell architecture for speed and data privacy. The project aims to provide a comprehensive, local tool for stock market analysis, offering features like live market data, AI-powered insights, options pricing, and multi-agent market analysis.

## User Preferences
Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend
The application utilizes Streamlit for its reactive web interface, supporting both dark and light themes. It is organized into 11 main workspaces (e.g., Quick Start, Market Overview, Technical Charts, Predictions, Market Insights, Options Lab, AI Agents, Settings), each with sub-tabs and interactive Plotly visualizations, including candlestick charts with various technical indicators. `st.session_state` is used for managing application state.

### Backend - 100% Local Processing
All machine learning tasks, including LSTM/GRU model training, are executed locally on DGX Spark using TensorFlow/Keras. Data preprocessing uses `StandardScaler` (default, better for neural networks) or `MinMaxScaler` (fallback) with a sliding window approach. Multi-agent market analysis is facilitated by local Ollama LLMs through an OpenAI-compatible API. The `utils/dgx_optimizer.py` module optimizes processing for NVIDIA DGX Spark GB10, incorporating `ThreadPoolExecutor` for parallel I/O and optional CuPy/cuDF for GPU acceleration.

### LSTM Improvements (December 2025)
**Enhanced uncertainty quantification and training:**
- **MCDropout**: Custom Dropout layer that stays active during inference for Monte Carlo uncertainty estimation
- **mc_dropout_predict()**: Runs multiple forward passes to quantify prediction uncertainty
- **Conv1D+LSTM+MC Architecture**: New `conv1d_lstm_mc` model type with BatchNormalization for improved training stability
- **Time-Weighted Training**: Exponential decay gives more weight to recent market data (configurable via `use_time_weights` and `time_decay`)
- **DGX Spark Batch Optimization**: `get_optimal_batch_size()` automatically selects batch sizes for 128GB unified memory
- **Scaler-Aware Uncertainty**: `_convert_uncertainty_to_price()` correctly handles uncertainty conversion for both StandardScaler and MinMaxScaler

### Access Control (December 2025 Update)
**Triple authentication system with subscription tiers:**

1. **Google OAuth (Primary)** - Sign in with Google via Streamlit's native `st.login()`
   - Uses `st.user` to access authenticated user info (email, name)
   - `utils/auth.py` injects OAuth config from environment variables into `st.secrets`
   - Users are auto-created in the database on first login via `sync_google_user_to_db()`
   - Redirect URI: `https://premarketml.com/oauth2callback`
   - Required secrets: `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_COOKIE_SECRET`, `GOOGLE_REDIRECT_URI`

2. **Replit Auth (Fallback)** - Sign in with Google via Replit's built-in auth
   - Uses `st.context.headers` to read `X-Replit-User-Id` and `X-Replit-User-Name`
   - `utils/replit_auth.py` handles header parsing and user sync
   - Users are auto-created in the database on first login
   - Admin users defined in `ADMIN_USERNAMES` or `ADMIN_EMAILS` lists get auto-elevated

3. **Email/Password (Fallback)** - Traditional login with bcrypt-hashed passwords
   - `utils/auth.py` handles registration, login, and session management

**User Tiers:**
- **Free**: Market Overview, Charts, Data Fetching, Options Calculator, Full Reports
- **Premium ($29.99/month)**: All free features + Model Training, Predictions, AI Agents, Batch Processing
- **Admin**: Full access bypass for testing (tier='admin' and is_paid=true in database)

**Admin Configuration:**
- Edit `ADMIN_USERNAMES` in `utils/replit_auth.py` to add Replit usernames
- Edit `ADMIN_EMAILS` in `utils/replit_auth.py` to add email addresses

Premium features are gated in the UI with upgrade prompts. Admin accounts bypass all premium checks via `is_premium_user()` which checks for `is_paid=true` or `tier in ('premium', 'pro', 'paid', 'admin')`.

### Stripe Subscription Integration (December 2025)
**Secure checkout flow for premium subscriptions:**
- `utils/stripe_client.py` handles all Stripe API interactions
- Creates checkout sessions with user email in metadata
- On return from Stripe, verifies session with Stripe API:
  - Checks `payment_status == 'paid'` and `status == 'complete'`
  - Verifies session's customer email matches logged-in user (prevents session replay attacks)
- Only upgrades user tier after both verifications pass
- Stores `stripe_customer_id` and `stripe_subscription_id` in users table

### Data Management
Live market data is sourced from Alpha Vantage and Kaggle datasets (S&P 500, MAANNG, NASDAQ), with support for CSV uploads. `KaggleFetcher` provides daily-updated stock data with auto-refresh and smart caching. `utils/market_intelligence.py` fetches real-time market data and sentiment, while `utils/trending_stocks.py` uses a Hugging Face dataset for trending stocks with local caching. Prediction history is stored in a local SQLite database (`prediction_history.db`).

### Features & Analysis
Key features include:
- **Market Overview**: Dashboard with trending stocks, gainers/losers, sector heatmaps, and sentiment.
- **Prediction System**: Utilizes LSTM/GRU/XGBoost/Random Forest/Ensemble models with Monte Carlo uncertainty quantification.
- **Market Insights**: AI-driven analysis, narrative generation, and technical summaries.
- **Options Lab**: Black-Scholes-Merton pricing, Greeks analysis, and strategy building with optional CuPy acceleration.
- **Batch Lab**: A queue-based system for batch analysis of multiple stocks, with persistence via `batch_jobs.db` and a background worker. Supports 6 model types.
- **Full Report**: Generates investor-friendly PDF/HTML/Markdown reports with jargon-free summaries. Aggregates data from all sources (prices, models, patterns, AI agents) into clear sections.
- **Model Registry System**: SQLite-based storage for trained model metadata and versioning, allowing users to select and compare models. Supports LSTM, GRU, BiLSTM, XGBoost, Random Forest, and Ensemble models.
- **Remote Compute Offloading**: Supports offloading heavy ML workloads to a personal FastAPI backend server for development, reducing Replit resource usage.

## External Dependencies

### Machine Learning Frameworks
-   **TensorFlow/Keras**: For LSTM model training and prediction.
-   **PyTorch**: For YOLOv8 pattern detection.
-   **ultralytics**: YOLOv8 implementation.
-   **CuPy**: Optional GPU acceleration for options pricing.

### Data Processing
-   **Pandas**: Data manipulation.
-   **NumPy**: Numerical operations.
-   **scikit-learn**: Data normalization.

### Technical Analysis
-   **ta (Technical Analysis Library)**: For technical indicators.

### Visualization & Web Framework
-   **Plotly**: Interactive charts.
-   **Kaleido**: PNG conversion of Plotly charts.
-   **Streamlit**: Frontend and application server.

### GPU Monitoring
-   **pynvml**: NVIDIA GPU monitoring.

### AI Services
-   **Dual Ollama Backend**: Two remote Ollama servers via Cloudflare tunnels:
    -   **Thor (Jetson)**: `OLLAMA_THOR_URL` = https://ollama.croptech.ai - Vision models, chart analysis, image processing
    -   **GPU Server (x86 RTX A4500)**: `OLLAMA_GPU_SERV_URL` = https://gpuserv.croptech.ai - Heavy LLMs, multi-agent analysis, long-context tasks
    -   Automatic routing: Vision/chart models → Thor, text LLMs → GPU Server
    -   Default Deep Model: `qwen3:8b`
    -   Default Thinking Model: `phi4-mini-reasoning:3.8b`
-   **OpenAI API**: Optional intelligent CSV column mapping (via Replit's AI Integrations).

### API Services
-   **Alpha Vantage API**: Real-time and historical stock market data.

### Data Sources
-   **Kaggle**: S&P 500, MAANNG (incl. NVIDIA), and NASDAQ datasets.
-   **CSV file uploads**: Manual data import.

## Remote Compute Server Deployment

The app can offload heavy ML workloads (training, predictions, pattern detection) to a personal GPU server via `remote_compute_server.py`.

### GPU Server Requirements
- Python 3.10+
- NVIDIA GPU with CUDA support (RTX A4500, 5060 Ti, etc.)
- TensorFlow 2.x with GPU support
- ultralytics (YOLOv8) - optional for pattern detection

### Installation on GPU Server

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install fastapi uvicorn pydantic httpx
pip install numpy pandas scikit-learn
pip install tensorflow  # or tensorflow-gpu
pip install pynvml  # GPU monitoring
pip install pillow opencv-python-headless  # Image processing
pip install ultralytics  # Optional: YOLOv8 pattern detection

# Set environment variables
export REMOTE_COMPUTE_TOKEN="your-secret-token-here"
export YOLO_MODEL_PATH="/path/to/your/yolov8-patterns.pt"  # Optional
```

### Running the Server

```bash
# Copy remote_compute_server.py to your GPU server, then run:
uvicorn remote_compute_server:app --host 0.0.0.0 --port 8001

# Or run directly:
python remote_compute_server.py
```

### Cloudflare Tunnel Setup

```bash
# Expose via Cloudflare Tunnel
cloudflared tunnel --hostname gpuserv-compute.croptech.ai --url http://localhost:8001
```

### Environment Variables (Replit Side)

Set these in Replit Secrets:
- `REMOTE_COMPUTE_URL` = `https://gpuserv-compute.croptech.ai`
- `REMOTE_COMPUTE_TOKEN` = `your-secret-token-here` (must match server)

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Server status + GPU info |
| `/train` | POST | Train LSTM/GRU/BiLSTM models |
| `/predict` | POST | Generate price predictions |
| `/pattern-detect` | POST | YOLOv8 chart pattern detection |

All POST endpoints require `X-API-Token` header for authentication.

## Compute Orchestrator (December 2025)

The app now features a hierarchical compute selection system via `utils/compute_orchestrator.py` that routes tasks to the best available backend.

### Compute Backends

| Backend | Purpose | Capabilities |
|---------|---------|--------------|
| **DGX Spark (Local)** | Primary when running locally | Training, Predictions, Pattern Detection, LLM Agents, Vision |
| **GPU Server (Remote)** | Remote ML compute via Cloudflare tunnel | Training, Predictions, Pattern Detection, LLM Agents |
| **Thor Jetson (Remote)** | Remote Ollama for vision/agents | LLM Agents, Vision Analysis |
| **RTX 5060 Ti (Fallback)** | Primary fallback GPU | Training, Predictions, LLM Agents |
| **RTX A4500 (Fallback)** | Secondary fallback GPU | Training, Predictions, LLM Agents |

### Environment Detection

At startup, the orchestrator detects the environment:
- **DGX Local**: `torch.cuda.is_available()` with Grace/Blackwell GPU
- **Local GPU**: Any other CUDA GPU available
- **Replit**: Detected via `REPL_ID` or `REPLIT_DEV_DOMAIN` env vars
- **Unknown**: Fallback to CPU mode

### Task Routing

Default routing when running on Replit:
- Training/Predictions/Pattern Detection → GPU Server (gpuserv-compute.croptech.ai)
- LLM Agents/Vision Analysis → Thor Jetson (ollama.croptech.ai)

### Dual-GPU Batch Processing (December 2025)

The batch worker supports parallel job distribution across multiple GPUs:

**GPU Priority:**
- **RTX 5060 Ti (GPU 0)**: Priority 1 - Primary GPU for training
- **RTX A4500 (GPU 1)**: Priority 2 - Secondary GPU, used for parallel batches

**Parallel Processing Logic:**
- For 1-2 queued jobs: Uses best available GPU (5060 Ti preferred)
- For 3+ queued jobs: Distributes across both GPUs using ThreadPoolExecutor
- Jobs alternate between GPUs (e.g., jobs [0,1,2,3] → GPUs [0,1,0,1])

**Key Methods:**
- `compute_orchestrator.get_available_gpus()` - Returns GPUs ordered by priority with availability status
- `compute_orchestrator.select_gpu_for_training()` - Returns best single GPU index
- `compute_orchestrator.get_gpus_for_parallel_batch(job_count)` - Returns GPU index assignments for parallel processing

**Remote Server GPU Selection:**
- TrainRequest and PredictRequest accept `gpu_index` parameter
- Server uses `tf.config.set_visible_devices()` to target specific GPU

### Settings UI

Users can configure compute backends via **Settings → Compute Backends**:
- View health status of all backends
- Set per-task compute preferences
- See configured URLs and token status

### Environment Variables

| Variable | Purpose |
|----------|---------|
| `REMOTE_COMPUTE_URL` | GPU Server FastAPI endpoint |
| `REMOTE_COMPUTE_TOKEN` | Authentication token for GPU Server |
| `OLLAMA_THOR_URL` | Thor Jetson Ollama URL |
| `OLLAMA_GPU_SERV_URL` | GPU Server Ollama URL |
| `OLLAMA_BASE_URL` | Default Ollama URL |