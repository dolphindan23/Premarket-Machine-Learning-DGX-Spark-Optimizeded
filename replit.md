# PreMarketML - Local Stock Market AI Predictor

## Overview
PreMarketML is a local-only stock market prediction application designed for high-performance, dual-GPU analysis. It integrates ensemble ML models (LSTM, GRU, XGBoost, Random Forest, Transformer) for stock price prediction and utilizes multi-agent trading analysis through Ollama LLMs. The project prioritizes core functionality: ML training, charting, and AI trading agents, optimized for local GPU deployment, ensuring data privacy and performance without external cloud dependencies.

## User Preferences
Preferred communication style: Simple, everyday language.

## System Architecture

### UI/UX Decisions
The application uses Streamlit for its reactive web interface, supporting dark and light themes. It is organized into 10 main workspaces with sub-tabs and interactive Plotly visualizations. `st.session_state` is used for managing application state.

### Technical Implementations
All machine learning tasks are executed locally using TensorFlow/Keras. Data preprocessing uses `StandardScaler` or `MinMaxScaler` with a sliding window approach. Multi-agent market analysis is facilitated by local Ollama LLMs through an OpenAI-compatible API. Key LSTM improvements include MCDropout, Conv1D+LSTM+MC Architecture, time-weighted training, and automatic batch optimization.

### Feature Specifications
- **Data Management**: Live market data from Alpha Vantage and Kaggle datasets, with CSV upload support, auto-refresh, and smart caching. Prediction history is stored in SQLite.
- **Prediction System**: Utilizes LSTM/GRU/XGBoost/Random Forest/Ensemble models with Monte Carlo uncertainty.
- **Market Insights**: AI-driven analysis, narrative generation, and technical summaries.
- **Options Lab**: Black-Scholes-Merton pricing, Greeks analysis, and strategy building.
- **Batch Lab**: A queue-based system for batch analysis of multiple stocks with persistence via `batch_jobs.db` and a background worker supporting 6 model types.
- **Full Report**: Generates investor-friendly PDF/HTML/Markdown reports.
- **Model Registry System**: SQLite-based storage for trained model metadata and versioning.
- **Remote Compute Offloading**: Supports offloading heavy ML workloads to a personal FastAPI backend server.
- **Compute Orchestrator**: Hierarchical compute selection system routing tasks to the best available backend.
- **Dual-GPU Batch Processing**: The batch worker supports parallel job distribution across multiple GPUs.
- **Dual-Worker GPU Architecture**: Separate PyTorch and TensorFlow worker containers for optimal GPU utilization:
    - `batch_worker_torch`: Uses NGC PyTorch container for XGBoost, RandomForest, Transformer, Ensemble models
    - `batch_worker_tf`: Uses NGC TensorFlow container for LSTM, GRU, BiLSTM models
    - Jobs are automatically routed via `backend` column based on model type
    - Each worker asserts GPU availability at startup to catch misconfigurations
- **Background Job System**: Implements a "Run in background" toggle for predictions, queuing jobs to SQLite and processing them with a background worker for real-time progress tracking.
- **AI Debate Optimizations**: Features an OllamaClient wrapper, evidence pack builder, phase-parallel debate runner, and debate caching.
- **DGX Spark Optimizations**: Includes `tf.data` pipeline, batch autotune, mixed precision, resource-aware concurrency, structured logging, and unified job specifications.

### System Design Choices
The application is 100% local-only, prioritizing data privacy and performance. There are no external authentication, payment processing, or cloud dependencies. The compute orchestrator manages task distribution across local GPU resources. The system also includes advanced optimizations for DGX Spark, such as pipeline versioning, Parquet-first data format, hybrid cuDF preprocessing, and XLA toggling for training stability.

## External Dependencies

### Machine Learning Frameworks
- **TensorFlow/Keras**: LSTM, GRU, BiLSTM model training (runs in NGC TF container).
- **PyTorch**: Transformer models (runs in NGC PyTorch container).
- **XGBoost**: Gradient boosting models.
- **scikit-learn**: Random Forest and data normalization.

### Data Processing
- **Pandas**: Data manipulation.
- **NumPy**: Numerical operations.

### Technical Analysis
- **ta (Technical Analysis Library)**: Technical indicators.

### Visualization & Web Framework
- **Plotly**: Interactive charts.
- **Kaleido**: PNG conversion of Plotly charts.
- **Streamlit**: Frontend and application server.

### AI Services
- **Dual Ollama Backend**:
    - **Thor (Jetson)**: Vision models, chart analysis.
    - **GPU Server (x86 RTX A4500)**: Heavy LLMs, multi-agent analysis.
- **OpenAI API**: Optional intelligent CSV column mapping.

### API Services
- **Alpha Vantage API**: Real-time and historical stock market data.

### Data Sources
- **Kaggle**: S&P 500, MAANNG, and NASDAQ datasets.
- **CSV file uploads**: Manual data import.

## GB10 / Blackwell GPU Compatibility (TensorFlow Workers)

If running on NVIDIA GB10 (Blackwell), TensorFlow RNN layers may crash with cuDNN fused kernels.
Use these environment variables for the TF batch worker:

### Required (GB10)
- `DISABLE_CUDNN_RNN=1` — forces fallback RNN implementation

### Recommended (GB10)
- `TF_XLA_FLAGS=--tf_xla_auto_jit=0` — avoids XLA/PTX compilation issues on newer GPUs
- `TF_FORCE_GPU_ALLOW_GROWTH=true` — reduces OOM risk from pre-allocation

### Optional
- `TF_CPP_MIN_LOG_LEVEL=2` — reduces TensorFlow log noise

### Worker Backend Configuration
- `WORKER_BACKEND=tf` — TensorFlow worker (LSTM, GRU, BiLSTM models)
- `WORKER_BACKEND=torch` — PyTorch worker (XGBoost, RandomForest, Transformer, Ensemble models)

### Validation
Run self-test before starting workers:
```bash
python batch_worker.py --self-test
```
- Exit code 0 = ready
- Exit code 1 = fix configuration/import/DB issues first

### Smoke Test Checklist (recommended after deploy)

1. Verify worker config:
```bash
WORKER_BACKEND=tf DISABLE_CUDNN_RNN=1 python batch_worker.py --self-test
```

2. Confirm queue health:
```bash
python scripts/queue_status.py
```
(Expect NULL backend count = 0)

3. Run a minimal batch:
- Run 1 ticker with `technical_analysis` only (fast, no RNN)
- Then run 1 ticker with `lstm_prediction` (validates RNN path)
- Only after those succeed, run multi-ticker / overnight batches