# PreMarketML - Stock Market AI Predictor

## Overview
PreMarketML is a Streamlit-based stock market prediction application optimized for NVIDIA DGX Spark GB10. It integrates LSTM neural networks for price prediction with YOLOv8 for chart pattern detection. The project leverages the Grace Blackwell architecture for high performance, data privacy, and zero-latency processing, providing a local, GPU-accelerated stock market analysis tool. Key capabilities include live market data fetching, multi-timeframe pattern detection, AI-powered market insights, options pricing, and multi-agent market analysis.

## User Preferences
Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend
The application uses Streamlit for a reactive web interface, supporting dark/light themes. Navigation is streamlined into 11 main workspaces, each with internal sub-tabs: Quick Start (guide and tips), Market Overview (trending stocks, winners/losers, market metrics), Get Data, Technical Charts, Predictions, Market Insights, Options Lab, AI Agents, Batch Lab, Settings, and Support. Each workspace includes educational content and interactive Plotly visualizations, such as candlestick charts with technical indicators (SMA, EMA, MACD, RSI, Bollinger Bands). `st.session_state` manages application state.

### Backend - 100% Local Processing
All machine learning, including LSTM/GRU model training and YOLOv8 chart pattern detection, runs locally on DGX Spark using TensorFlow/Keras and PyTorch. Data preprocessing uses `MinMaxScaler` and a sliding window. The `PatternDetector` class utilizes YOLOv8 for local chart pattern detection with multi-timeframe analysis across 8 trading horizons. Multi-agent market analysis is provided via the `tradingagents_integration/` module, leveraging local Ollama LLMs for inference through an OpenAI-compatible API. The `utils/dgx_optimizer.py` module provides optimized processing for NVIDIA DGX Spark GB10, including `ThreadPoolExecutor` for parallel I/O and optional CuPy/cuDF GPU acceleration.

### Authentication & Access Control
Access is managed via Replit's built-in authentication combined with tiered access levels. The `utils/access_control.py` module provides:

**Access Levels:**
- **Admin**: Full access, no limits. Configured via email allowlist (`danquevas@gmail.com`, `danielac95@gmail.com`)
- **Paid**: Full access with high limits, priority job processing
- **Free**: Limited access - can explore Market Overview, Get Data, Technical Charts, Settings, Support
- **None**: Unauthenticated - sees landing page with login option

**Admin Dashboard (Settings > Admin Dashboard):**
- Subscriber statistics from Stripe (active subscribers, MRR)
- User activity metrics (24h/7d/30d active users)
- Access level breakdown
- Feature usage charts and daily activity trends

**Free Tier Limits:**
- Restricted tabs: Predictions, Market Insights, Options Lab, AI Agents, Batch Lab
- Upgrade prompts with subscription options
- Designed to minimize server resource usage while allowing feature exploration

**Stripe Integration:**
The `utils/stripe_manager.py` module handles Stripe subscriptions:
- Customer lookup by email, customer metadata, or subscription metadata
- Stores `replit_username` in customer/subscription metadata for reliable identification
- Subscription management in Settings > Subscription tab

**Batch Job Priority Queue:**
- Admin jobs: priority 100 (processed first)
- Paid user jobs: priority 50
- Free user jobs: priority 0 (not allowed for Batch Lab)

### Data Management
Live data is fetched via the Alpha Vantage API and Kaggle datasets, with CSV file uploads also supported. `CSVCleaner` provides intelligent column mapping, with optional OpenAI integration. The `KaggleFetcher` module provides daily-updated stock data with auto-refresh and smart caching:
- **S&P 500 dataset**: Top 500 S&P companies ([joebeachcapital/s-and-p500-index-stocks-daily-updated](https://www.kaggle.com/datasets/joebeachcapital/s-and-p500-index-stocks-daily-updated))
- **MAANNG dataset**: Meta, Amazon, Apple, **NVIDIA**, Netflix, Google
  - Base dataset: [nikhil1e9/netflix-stock-price](https://www.kaggle.com/datasets/nikhil1e9/netflix-stock-price) (Meta, Amazon, Apple, Netflix, Google)
  - NVIDIA dataset: [isaaclopgu/nvidia-stock-data-daily-updated](https://www.kaggle.com/datasets/isaaclopgu/nvidia-stock-data-daily-updated) (dedicated NVIDIA data from IPO to present)
- **NASDAQ dataset**: 3,300+ stocks ([svaningelgem/nasdaq-daily-stock-prices](https://www.kaggle.com/datasets/svaningelgem/nasdaq-daily-stock-prices))

The `utils/market_intelligence.py` module uses Alpha Vantage for real-time top gainers/losers and market sentiment. The `utils/trending_stocks.py` module fetches trending stock data from Hugging Face dataset (ronantakizawa/trending-stocks-yahoo-finance) with 24-hour local caching. Prediction history is stored in a local SQLite database (`prediction_history.db`).

### Features & Analysis
- **Market Overview**: Unified market dashboard with trending stocks (Hugging Face dataset), daily winners/losers (Alpha Vantage), sector heatmaps, and market sentiment scoring. Includes stock search and sector breakdown.
- **Prediction System**: Includes `CSVCleaner`, `StockVisualizer`, `ModelTrainer` (LSTM/GRU), and `StockPredictor` with Monte Carlo uncertainty quantification.
- **Pattern Detection**: `PatternDetector` uses YOLOv8 for chart pattern detection across multiple timeframes, optimized for DGX Spark.
- **Market Insights**: AI Market Analysis for signal strength scoring, narrative generation, and technical summaries.
- **Options Lab**: A unified interface for Black-Scholes-Merton options pricing, Greeks analysis, implied volatility solving, scenario analysis, and multi-leg strategy building, with optional CuPy GPU acceleration.
- **Data Explorer**: Offers multi-graph dashboards, single-chart views with indicators, and raw data tables.
- **Advanced Analysis**: Includes multi-panel technical charts, performance analysis (Sharpe, Sortino, drawdown), and monthly returns heatmaps.
- **Settings Manager**: A user-friendly interface with three sections:
  - **API Keys**: Configure Alpha Vantage, Kaggle, and OpenAI API keys (stored in session memory)
  - **Subscription**: View and manage Stripe subscription status, access billing portal
  - **System Status**: Monitor DGX Spark hardware capabilities and GPU acceleration
- **Batch Lab**: Queue-based batch analysis system for processing multiple stocks overnight. Create portfolios, select analysis types (LSTM, Technical, Pattern Detection, AI Agent), and view completed reports. Uses SQLite (`batch_jobs.db`) for persistence and a background worker (`batch_worker.py`) for processing.
- **AI Report Export**: Export multi-agent analysis reports to JSON or Markdown format. Includes prediction influence tracking that documents whether ML predictions (LSTM) were used to inform the AI agents' analysis. Export available in AI Agents > Agent Reports section via `utils/ai_report_exporter.py`.

## External Dependencies

### Machine Learning Frameworks
-   **TensorFlow/Keras**: LSTM model training and prediction.
-   **PyTorch**: YOLOv8 pattern detection.
-   **ultralytics**: YOLOv8 implementation.
-   **CuPy**: Optional GPU acceleration for options pricing.

### Data Processing
-   **Pandas**: Data manipulation.
-   **NumPy**: Numerical operations.
-   **scikit-learn**: Data normalization.

### Technical Analysis
-   **ta (Technical Analysis Library)**: Technical indicators.

### Visualization & Web Framework
-   **Plotly**: Interactive charts.
-   **Kaleido**: PNG conversion of Plotly charts.
-   **Streamlit**: Frontend and application server.

### GPU Monitoring
-   **pynvml**: NVIDIA GPU monitoring.

### AI Services
-   **Ollama**: Local LLM inference for multi-agent market analysis.
    - **Default Deep Model**: `qwen3:8b` - Reliable, high-quality analysis
    - **Default Thinking Model**: `phi4-mini-reasoning:3.8b` - Reasoning/chain-of-thought LLM
    - **Fallback Cascade**: qwen3:8b → phi4-mini-reasoning:3.8b → qwen2.5:7b → gemma3:4b → mistral:7b → llama3.2:latest → phi3:mini
    - **Emergency Fallback**: llama3.2:latest (lightweight, always loads)
-   **OpenAI API**: Optional intelligent CSV column mapping (via Replit's AI Integrations).

### API Services
-   **Alpha Vantage API**: Real-time and historical stock market data.

### Data Sources
-   **Kaggle**: S&P 500, MAANNG (incl. NVIDIA), and NASDAQ datasets (all updated daily).
-   **CSV file uploads**: Manual data import.

## Performance Optimizations

### Caching Strategy (December 2025 Update)
- **Lazy Loading**: Heavy ML modules (`ModelTrainer`, `StockPredictor`, `PatternDetector`) are loaded lazily via `@st.cache_resource` - only imported when first used, not at startup
- **Cached Singletons**: `get_cached_trainer()`, `get_cached_predictor()`, `get_cached_pattern_detector()`, `get_cached_visualizer()` functions return cached instances
- **Deferred Imports**: TensorFlow/Keras and PyTorch/YOLOv8 are imported inside cached factory functions, not at module level
- **Market Data Caching**: `@st.cache_data(ttl=...)` on market intelligence functions (5-60 min TTL depending on data freshness needs)
- **Session State Caching**: Date ranges, user preferences, and loaded data stored in `st.session_state` to persist across tab switches
- **Tab Switch Speed**: Optimized to ~450ms per tab switch by deferring heavy module loading

### DGX Spark Software Stack Optimization
Based on [NVIDIA DGX Spark Porting Guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/software-requirements.html):

**Target Hardware (DGX Spark GB10):**
- **CPU**: 20-core ARM Grace (10 Cortex-X925 P-cores @ 4.175GHz + 10 Cortex-A725 E-cores @ 2.8GHz)
- **GPU**: Blackwell architecture iGPU (compute capability 12.1)
- **Memory**: 128GB LPDDR5x unified memory (273GB/s bandwidth, 256-bit interface)
- **CUDA**: Version 13.0 with cuDNN 9.11+ and TensorRT-LLM
- **OS**: Ubuntu 24.04 (DGX OS) with Linux v6.11 kernel

**Implementation in `utils/dgx_optimizer.py`:**
- **Architecture Detection**: `IS_ARM64`, `IS_DGX_SPARK` flags detect ARM Grace CPU
- **GPU Generation Detection**: `IS_BLACKWELL`, `IS_HOPPER`, `IS_AMPERE` flags for compute capability
- **Unified Memory**: 128GB shared memory pool for large dataset processing
- **Parallel CSV Processing**: `ThreadPoolExecutor` for concurrent file I/O operations
- **GPU Acceleration**: Optional CuPy/cuDF for RAPIDS-compatible operations
- **get_gpu_info()**: Returns detailed GPU and system configuration

**Implementation in `utils/pattern_detector.py`:**
- **TensorFloat-32**: Enabled for Ampere+ GPUs (compute capability 8.x+)
- **BFloat16**: Available on Blackwell for enhanced precision
- **cuDNN Benchmark**: Auto-tuning for optimal convolution algorithms
- **Mixed Precision**: FP16 inference for faster YOLOv8 pattern detection

**RAPIDS Stack Support:**
- cuDF for GPU-accelerated DataFrames
- cuML for GPU machine learning
- XGBoost with `tree_method='gpu_hist'` when CUDA available

### Tab Navigation
- **Scroll Reset**: JavaScript injection resets scroll position when switching between tabs for consistent user experience.
- **Subtab Persistence**: All subtab selections (Market Overview, Get Data, Technical Charts, Predictions, Market Insights, AI Agents, Settings, Support) persist when navigating between main tabs. Uses session-state-backed radios without widget keys to avoid Streamlit's internal state conflicts.

### Sidebar Optimization (December 2025)
- **Consolidated Status Display**: Single-line system status showing mode icon + text + API count (e.g., "🚀 DGX Spark Active | 2/2 APIs")
- **Collapsible Sections**: Three expanders (all collapsed by default):
  - **System Details**: Hardware info, API connection status, processing mode
  - **About & Features**: Application capabilities summary
  - **Disclaimer**: Legal/educational use notice
- **Reduced Visual Noise**: Eliminated stacked status banners in favor of compact summary with expandable details

### Model Registry System (December 2025)
- **Model Registry Database**: SQLite-based storage for trained model metadata, configurations, and file paths (`model_registry.db`)
- **Model Versioning**: Each trained model gets a unique ID and is persisted to `saved_models/` directory
- **Model Selection**: Users can switch between trained models in the Saved Models subtab
- **Active Model Tracking**: `is_active` flag indicates which model is used for predictions
- **Batch Integration**: Models trained via batch jobs are saved to registry with `source='batch'` and linked to `batch_job_id`
- **Model Comparison**: Compare multiple models side-by-side using validation loss and MAE metrics
- **Key Files**:
  - `utils/model_registry.py`: Model registry database and repository class
  - `saved_models/`: Directory for persisted model artifacts (Keras models, scalers, history)
  - `model_registry.db`: SQLite database for model metadata