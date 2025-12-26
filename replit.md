# PreMarketML - Local Stock Market AI Predictor

## Overview
PreMarketML is a streamlined, local-only stock market prediction application designed for high-performance, dual-GPU analysis. It integrates ensemble ML models (LSTM, GRU, XGBoost, Random Forest, Transformer) for stock price prediction, with multi-agent trading analysis through Ollama LLMs. The project focuses on core functionality: ML training, charting, and AI trading agents, optimized for local GPU deployment.

## User Preferences
Preferred communication style: Simple, everyday language.

## System Architecture

### Core Focus (Local-Only)
- **ML Training**: Ensemble models (LSTM, GRU, XGBoost, Random Forest, Transformer)
- **Technical Charting**: Interactive candlestick charts with indicators
- **AI Trading Agents**: Multi-agent analysis via Ollama

### UI/UX Decisions
The application uses Streamlit for its reactive web interface, supporting dark and light themes. It is organized into 10 main workspaces with sub-tabs and interactive Plotly visualizations. `st.session_state` is used for managing application state.

### Technical Implementations
All machine learning tasks are executed locally using TensorFlow/Keras. Data preprocessing uses `StandardScaler` or `MinMaxScaler` with a sliding window approach. Multi-agent market analysis is facilitated by local Ollama LLMs through an OpenAI-compatible API.

Key LSTM improvements include:
- **MCDropout**: Custom Dropout layer for Monte Carlo uncertainty estimation.
- **Conv1D+LSTM+MC Architecture**: New model type with BatchNormalization.
- **Time-Weighted Training**: Exponential decay for recent market data.
- **Automatic Batch Optimization**: Batch size selection optimized for GPU memory.

### Feature Specifications
- **Data Management**: Live market data from Alpha Vantage and Kaggle datasets, with CSV upload support, auto-refresh, and smart caching. Prediction history stored in SQLite.
- **Prediction System**: Utilizes LSTM/GRU/XGBoost/Random Forest/Ensemble models with Monte Carlo uncertainty.
- **Market Insights**: AI-driven analysis, narrative generation, and technical summaries.
- **Options Lab**: Black-Scholes-Merton pricing, Greeks analysis, and strategy building.
- **Batch Lab**: A queue-based system for batch analysis of multiple stocks, with persistence via `batch_jobs.db` and a background worker supporting 6 model types.
- **Full Report**: Generates investor-friendly PDF/HTML/Markdown reports.
- **Model Registry System**: SQLite-based storage for trained model metadata and versioning.
- **Remote Compute Offloading**: Supports offloading heavy ML workloads to a personal FastAPI backend server.
- **Compute Orchestrator**: Hierarchical compute selection system routing tasks to the best available backend.
- **Dual-GPU Batch Processing**: The batch worker supports parallel job distribution across multiple GPUs (e.g., RTX 5060 Ti and RTX A4500).

### System Design Choices
The application is 100% local-only, prioritizing data privacy and performance. No external authentication, payment processing, or cloud dependencies. The compute orchestrator manages task distribution across local GPU resources.

## External Dependencies

### Machine Learning Frameworks
-   **TensorFlow/Keras**: LSTM model training and prediction.
-   **XGBoost**: Gradient boosting models.
-   **scikit-learn**: Random Forest and data normalization.

### Data Processing
-   **Pandas**: Data manipulation.
-   **NumPy**: Numerical operations.

### Technical Analysis
-   **ta (Technical Analysis Library)**: Technical indicators.

### Visualization & Web Framework
-   **Plotly**: Interactive charts.
-   **Kaleido**: PNG conversion of Plotly charts.
-   **Streamlit**: Frontend and application server.

### AI Services
-   **Dual Ollama Backend**:
    -   **Thor (Jetson)**: Vision models, chart analysis (via `OLLAMA_THOR_URL`).
    -   **GPU Server (x86 RTX A4500)**: Heavy LLMs, multi-agent analysis (via `OLLAMA_GPU_SERV_URL`).
-   **OpenAI API**: Optional intelligent CSV column mapping.

### API Services
-   **Alpha Vantage API**: Real-time and historical stock market data.

### Data Sources
-   **Kaggle**: S&P 500, MAANNG, and NASDAQ datasets.
-   **CSV file uploads**: Manual data import.

## Recent Changes (December 2024)
- Removed Stripe integration and payment processing
- Removed credit-based API system
- Removed Support/Donation tab
- Simplified to local-only architecture
- API now operates without credit checks (LOCAL_MODE=True)
- Fixed GPU scheduling for 2-job parallel distribution
- Enhanced remote compute client with TTL health caching (5-second interval)
- Added /gpus endpoint to remote compute server for GPU discovery
- Implemented per-GPU async locks in remote server for true parallel training
- Fixed GPU lock to use effective (clamped) index preventing concurrent job collisions
- Token verification now uses timing-safe comparison (secrets.compare_digest)
- **DGX-Only Mode** - Set `PREMARKETML_DGX_ONLY=1` in .env to:
  - Force all compute to run locally on DGX Spark
  - Disable remote compute server in startup script
  - Hide remote backend options in UI
  - Skip remote health checks
- **PRICE_OFFLINE Mode** - Set `PRICE_OFFLINE=1` in .env to:
  - Only use cache and Kaggle for price data (no network fetches)
  - Eliminates Alpha Vantage and yfinance network flakiness
- **Kaggle Ticker Normalization** - Handles exchange prefixes/suffixes (NYSE:IBM → IBM)
- **yfinance Retry Logic** - Added retry with alternate path fallback for empty history

## Recent Changes (December 2025)
- **Background Job System** - Implemented "Run in background" toggle in Predictions tab
  - Jobs are queued to SQLite (`prediction_jobs.db`) and processed by `batch_worker.py`
  - Real-time progress tracking at epoch-level with cancel support
  - Jobs sidebar panel shows running/queued jobs with progress bars
  - Uses existing `JobControlKerasCallback` for training loop control
- **Backend Policy Enforcement** - Centralized DGX-only mode logic in `dgx_config.py`
  - `get_allowed_backends()`: Returns list of backends based on DGX_ONLY mode
  - `enforce_backend_policy()`: Validates and normalizes backend selection
  - `normalize_backend_name()`: Maps aliases (dgx_spark → dgx_local, thor → jetson_thor)
- **Extended Batch Worker** - Now processes both batch analysis and prediction training jobs
  - Polls `prediction_jobs.db` every 30 seconds for queued jobs
  - Updates progress via `PredictionJobRepository.update_progress()`
  - Respects cancel flags checked at epoch boundaries

### Phase 1 DGX Spark Optimizations (December 2025)
- **tf.data Pipeline** (`USE_TFDATA=1`): GPU-optimized data pipeline with prefetching, windowing, and caching
- **Batch Autotune** (`BATCH_AUTOTUNE=1`): Probes batch sizes [256,512,1024,2048] for optimal GPU throughput
- **Mixed Precision Toggle** (`MIXED_PRECISION=auto|fp16|bf16|off`): Auto-detects BF16 support, falls back to FP16
- **Resource-Aware Concurrency**: GPU training semaphore (`TRAIN_MAX_CONCURRENCY=1`) prevents concurrent training conflicts
- **Pipeline Stage Heartbeat**: Fine-grained stage tracking (queued→fetching_data→preparing_data→training→saving_model→completed)
- **Structured Logging**: run_id, backend, precision_policy, batch_size, stage timings (fetch_s, prep_s, train_s, save_s, total_s)
- **Unified Job Spec** (`utils/job_spec.py`): Canonical schema for job_id, task_type, backend_preference, config_hash
- **Indicator Caching** (`utils/indicator_cache.py`): Per-ticker/run caching with TTL for technical indicators
- **Profiling Harness** (`PROFILE_MODE=1`): tf.profiler traces for first 5 epochs, saved per job
- **Error Classifier** (`utils/error_classifier.py`): OOM→reduce batch, numeric instability→disable mixed precision, remote failure→use local
- **UMA Memory Guard** (`utils/spark_memory_budget.py`): Pre-flight memory check, job waits if below `MEMORY_THRESHOLD_GB`

### New Environment Variables
| Variable | Default | Description |
|----------|---------|-------------|
| `USE_TFDATA` | 1 | Enable tf.data pipeline for GPU-optimized training |
| `BATCH_AUTOTUNE` | 0 | Enable batch size autotuning (probes 256-2048) |
| `MIXED_PRECISION` | auto | Mixed precision mode: auto, fp16, bf16, off |
| `TRAIN_MAX_CONCURRENCY` | 1 | Max concurrent GPU training jobs |
| `PREDICT_MAX_CONCURRENCY` | 4 | Max concurrent prediction inference jobs |
| `AGENT_MAX_CONCURRENCY` | 4 | Max concurrent LLM agent jobs |
| `PROFILE_MODE` | 0 | Enable TensorFlow profiler traces |
| `USE_CUDF` | 0 | Enable cuDF for GPU-accelerated preprocessing |
| `MEMORY_THRESHOLD_GB` | 8.0 | Minimum available memory to start training |

### New Utility Modules
- `utils/job_spec.py`: JobSpec dataclass with TaskType, BackendPreference, OutputPaths
- `utils/indicator_cache.py`: Memory+disk caching with TTL for technical indicators
- `utils/spark_memory_budget.py`: UMA memory monitoring and wait_for_memory()
- `utils/error_classifier.py`: ErrorType classification and recovery strategies
