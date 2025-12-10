# PreMarketML - Stock Market AI Predictor

## Overview
PreMarketML is a Streamlit-based stock market prediction application designed for high-performance, local GPU-accelerated analysis, specifically optimized for NVIDIA DGX Spark GB10. It integrates LSTM neural networks for stock price prediction and YOLOv8 for chart pattern detection, leveraging the Grace Blackwell architecture for speed and data privacy. The project aims to provide a comprehensive, local tool for stock market analysis, offering features like live market data, multi-timeframe pattern detection, AI-powered insights, options pricing, and multi-agent market analysis.

## User Preferences
Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend
The application utilizes Streamlit for its reactive web interface, supporting both dark and light themes. It is organized into 11 main workspaces (e.g., Quick Start, Market Overview, Technical Charts, Predictions, Market Insights, Options Lab, AI Agents, Settings), each with sub-tabs and interactive Plotly visualizations, including candlestick charts with various technical indicators. `st.session_state` is used for managing application state.

### Backend - Hybrid Local + Remote Processing
The app supports hybrid processing with automatic failover:
- **Local Processing**: Default for simple tasks when no remote servers configured
- **Remote GPU Servers**: For heavy ML training, YOLOv8 pattern detection, and LLM inference

#### Multi-Server Compute Architecture (December 2025)
The new `ComputeServerRegistry` (`utils/compute_server_registry.py`) manages multiple remote compute servers:
- **Automatic Health Checks**: Background thread monitors server availability
- **Capability Detection**: Servers declare what they can do (ML Training, Prediction, Pattern Detection, LLM)
- **Intelligent Routing**: `TaskRouter` (`utils/task_router.py`) routes tasks to optimal servers based on:
  - Server availability and response time
  - GPU memory utilization
  - Priority settings
  - Automatic failover if primary server offline

#### Supported Compute Servers
1. **Ollama LLM Server** (Cloudflare Tunnel) - For AI agent analysis
   - Environment: `OLLAMA_TUNNEL_URL`
2. **Thor API** (Jetson/ARM) - ML training, pattern detection, LLM
   - Environment: `THOR_API_URL`
3. **x86 GPU Server** (i7-14700K + RTX 4500/5060 Ti) - Heavy ML workloads
   - Environment: `COMPUTE_SERVER_1_URL`, `COMPUTE_SERVER_1_TOKEN`
4. **Additional Servers** - Up to 5 configurable via environment or Settings UI

#### Configuration
Servers can be configured via:
- Environment variables (for persistent config)
- Settings > Compute Servers UI (for dynamic management)
- Stored in `compute_servers.json`

Data preprocessing involves `MinMaxScaler` and a sliding window approach. The `PatternDetector` class performs multi-timeframe chart pattern analysis. Multi-agent market analysis is facilitated by Ollama LLMs through an OpenAI-compatible API. The `utils/dgx_optimizer.py` module optimizes local processing for NVIDIA DGX Spark GB10.

### Access Control (December 2025 Update)
**The app is now completely open and free.** Authentication and token systems have been removed to ensure all users can access all features without login or restrictions. Previously used tiered access (Admin, Paid, Free) and Stripe subscriptions have been deprecated. All ML predictions, pattern detection, AI agent analysis, and exports are accessible to everyone immediately.

### Data Management
Live market data is sourced from Alpha Vantage and Kaggle datasets (S&P 500, MAANNG, NASDAQ), with support for CSV uploads. `KaggleFetcher` provides daily-updated stock data with auto-refresh and smart caching. `utils/market_intelligence.py` fetches real-time market data and sentiment, while `utils/trending_stocks.py` uses a Hugging Face dataset for trending stocks with local caching. Prediction history is stored in a local SQLite database (`prediction_history.db`).

### Features & Analysis
Key features include:
- **Market Overview**: Dashboard with trending stocks, gainers/losers, sector heatmaps, and sentiment.
- **Prediction System**: Utilizes LSTM/GRU/XGBoost/Random Forest/Ensemble models with Monte Carlo uncertainty quantification.
- **Pattern Detection**: YOLOv8-based chart pattern detection across multiple timeframes. Supports remote compute via Cloudflare Tunnel to Jetson Thor with local fallback.
- **Market Insights**: AI-driven analysis, narrative generation, and technical summaries.
- **Options Lab**: Black-Scholes-Merton pricing, Greeks analysis, and strategy building with optional CuPy acceleration.
- **Batch Lab**: A queue-based system for batch analysis of multiple stocks, with persistence via `batch_jobs.db` and a background worker. Supports 6 model types.
- **Full Report**: Generates investor-friendly PDF/HTML/Markdown reports with jargon-free summaries. Aggregates data from all sources (prices, models, patterns, AI agents) into clear sections.
- **Model Registry System**: SQLite-based storage for trained model metadata and versioning, allowing users to select and compare models. Supports LSTM, GRU, BiLSTM, XGBoost, Random Forest, and Ensemble models.
- **Remote Compute Offloading**: Supports offloading heavy ML workloads to a personal FastAPI backend server via Cloudflare Tunnel for development, reducing Replit resource usage.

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
-   **Ollama**: Local LLM inference for multi-agent market analysis.
    -   Default Deep Model: `qwen3:8b`
    -   Default Thinking Model: `phi4-mini-reasoning:3.8b`
    -   Fallback Cascade: Configured list of LLMs for robustness.
-   **OpenAI API**: Optional intelligent CSV column mapping (via Replit's AI Integrations).

### API Services
-   **Alpha Vantage API**: Real-time and historical stock market data.

### Data Sources
-   **Kaggle**: S&P 500, MAANNG (incl. NVIDIA), and NASDAQ datasets.
-   **CSV file uploads**: Manual data import.