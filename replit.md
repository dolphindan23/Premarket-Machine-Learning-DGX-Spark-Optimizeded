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

### New Utility Modules (Phase 1)
- `utils/job_spec.py`: JobSpec dataclass with TaskType, BackendPreference, OutputPaths
- `utils/indicator_cache.py`: Memory+disk caching with TTL for technical indicators
- `utils/spark_memory_budget.py`: UMA memory monitoring and wait_for_memory()
- `utils/error_classifier.py`: ErrorType classification and recovery strategies

### Phase 2 DGX Spark Advanced Optimizations (December 2025)

#### Phase 2A - Data Pipeline (UMA + cuDF + Parquet)
- **Canonical Artifact Layout** (`utils/artifact_layout.py`): Unified runs/{run_id}/ structure with raw/, features/, datasets/, models/, metrics/ directories and manifest.json
- **Pipeline Versioning** (`utils/pipeline_versions.py`): FEATURE_PIPELINE_VERSION, INDICATOR_VERSION, SCALER_VERSION, MODEL_SCHEMA_VERSION for cache invalidation
- **Parquet-First Data Format** (`utils/data_format.py`): DATA_FORMAT=csv|parquet (default parquet on DGX), automatic CSV to Parquet conversion
- **Hybrid cuDF Preprocessing** (`utils/cudf_handler.py`): USE_CUDF=0|1 for GPU-accelerated DataFrame operations, falls back to pandas gracefully
- **Zero-Copy Device Handoff** (`to_device_array()`): Direct cuDF→CuPy transfer avoiding .to_pandas(), COPY_DETECT=1 for debugging
- **Indicator Parquet Cache** (`IndicatorParquetCache`): Precomputed indicators stored as tickers/{TICKER}/indicators.parquet with version-aware manifests
- **tf.data Disk Caching** (`utils/dataset_cache.py`): DATASET_CACHE=none|disk|ram, caches pre-windowed sequences by ticker+lookback+feature_set_hash

#### Phase 2B - Training Stability + Resume
- **XLA Toggle** (`utils/training_config.py`): ENABLE_XLA=0|1 (default 0), sets TF XLA flags before model build
- **Gradient Accumulation**: GRAD_ACCUM_STEPS=N (default 1), custom optimizer wrapper for large effective batch sizes
- **Learning Rate Scheduling**: LR_SCHEDULE=none|cosine|warmup_decay with model-specific defaults
- **Checkpointing + Resume**: ENABLE_CHECKPOINTING=1, RESUME=1 for training continuation from last checkpoint

#### Phase 2C - Monitoring & Observability
- **GPU Metrics Sampler** (`utils/gpu_metrics.py`): Real-time GPU utilization, memory, temperature, power via nvidia-smi
- **Thermal Throttle Detection**: Automatic detection of GPU clock drops and temperature spikes
- **System Metrics Integration**: Combined GPU + UMA memory monitoring with MetricsSampler class

#### Phase 2D - Reliability & Recovery
- **Job State Machine** (`utils/job_state_machine.py`): Standardized states (queued, admitted, running, retrying, paused, canceled, failed, succeeded, stalled)
- **Admission Control** (`utils/admission_control.py`): Pre-flight checks (UMA memory → GPU token → disk space) before job launch
- **Retry Executor** (`RetryExecutor`): Automatic retry with config fallback (OOM→reduce batch, numeric→disable mixed precision, remote→use local)
- **Stalled Job Detection**: Heartbeat-based detection with configurable STALL_TIMEOUT

#### Phase 2 Environment Variables
| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_FORMAT` | parquet | Data storage format: csv or parquet |
| `USE_CUDF` | 0 | Enable cuDF GPU preprocessing |
| `COPY_DETECT` | 0 | Debug mode: log CPU materializations |
| `CUDF_MIN_ROWS` | 10000 | Minimum rows to use cuDF |
| `DATASET_CACHE` | none | Dataset caching: none, disk, or ram |
| `DATASET_CACHE_TTL` | 86400 | Dataset cache TTL in seconds |
| `ENABLE_XLA` | 0 | Enable TensorFlow XLA JIT |
| `GRAD_ACCUM_STEPS` | 1 | Gradient accumulation steps |
| `LR_SCHEDULE` | none | LR schedule: none, cosine, warmup_decay |
| `ENABLE_CHECKPOINTING` | 1 | Enable model checkpointing |
| `RESUME` | 0 | Resume training from checkpoint |
| `GPU_SAMPLE_INTERVAL` | 2.0 | GPU metrics sampling interval |
| `ENABLE_GPU_METRICS` | 1 | Enable GPU metrics collection |
| `STALL_TIMEOUT` | 300 | Seconds before job marked stalled |
| `MIN_DISK_SPACE_GB` | 5.0 | Minimum disk space for admission |

#### Phase 2 Utility Modules
- `utils/pipeline_versions.py`: Version constants for cache invalidation
- `utils/artifact_layout.py`: RunArtifacts, TickerCache, manifest management
- `utils/data_format.py`: Parquet-first data handling
- `utils/cudf_handler.py`: Hybrid cuDF/pandas preprocessing
- `utils/dataset_cache.py`: tf.data disk/RAM caching
- `utils/training_config.py`: XLA, LR schedules, gradient accumulation, checkpointing
- `utils/job_state_machine.py`: Job lifecycle state machine
- `utils/admission_control.py`: Pre-flight resource checks
- `utils/gpu_metrics.py`: Real-time GPU/UMA metrics sampler

#### Golden Test Harness
- `tests/test_golden_data.py`: Verification of data pipeline correctness
  - CSV/Parquet parity testing
  - Indicator computation reproducibility
  - Preprocessing shape validation
  - cuDF/pandas roundtrip verification
