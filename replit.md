# PreMarketML - Stock Market AI Predictor

## Overview
PreMarketML is a Streamlit-based stock market prediction application designed for high-performance, local GPU-accelerated analysis, specifically optimized for NVIDIA DGX Spark GB10. It integrates LSTM neural networks for stock price prediction and YOLOv8 for chart pattern detection, leveraging the Grace Blackwell architecture for speed and data privacy. The project aims to provide a comprehensive, local tool for stock market analysis, offering features like live market data, multi-timeframe pattern detection, AI-powered insights, options pricing, and multi-agent market analysis.

## User Preferences
Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend
The application utilizes Streamlit for its reactive web interface, supporting both dark and light themes. It is organized into 11 main workspaces (e.g., Quick Start, Market Overview, Technical Charts, Predictions, Market Insights, Options Lab, AI Agents, Settings), each with sub-tabs and interactive Plotly visualizations, including candlestick charts with various technical indicators. `st.session_state` is used for managing application state.

### Backend - 100% Local Processing
All machine learning tasks, including LSTM/GRU model training and YOLOv8 chart pattern detection, are executed locally on DGX Spark using TensorFlow/Keras and PyTorch. Data preprocessing involves `MinMaxScaler` and a sliding window approach. The `PatternDetector` class performs multi-timeframe chart pattern analysis. Multi-agent market analysis is facilitated by local Ollama LLMs through an OpenAI-compatible API.

### DGX Spark Optimization (`utils/dgx_optimizer.py`)
Optimized for NVIDIA DGX Spark GB10's unified memory architecture (128GB LPDDR5x, 273GB/s bandwidth):
- **Parallel I/O**: `ThreadPoolExecutor` with optimal worker count for hybrid P-core/E-core architecture
- **GPU Acceleration**: Optional cuDF for GPU-accelerated DataFrame operations, CuPy for numerical computing
- **Unified Memory**: Zero-copy CPU/GPU data sharing leveraging UMA architecture
- **Smart Caching**: Parquet-based caching for fast subsequent data loads (1-hour TTL)
- **Heatmap Loader**: `HeatmapOptimizedLoader` class for parallel CSV processing with GPU acceleration
- **Architecture Detection**: Auto-detects ARM64 Grace CPU, Blackwell GPU (CC 12.1), and unified memory availability

### Authentication & Access Control
Access is managed via Replit's authentication and tiered access levels (Admin, Paid, Free, None), with an Admin Dashboard for subscriber and user activity metrics. Stripe integration (`utils/stripe_manager.py`) handles subscriptions. A batch job priority queue prioritizes tasks based on user access levels.

### Data Management
Live market data is sourced from Alpha Vantage and Kaggle datasets (S&P 500, MAANNG, NASDAQ), with support for CSV uploads. `KaggleFetcher` provides daily-updated stock data with auto-refresh and smart caching. `utils/market_intelligence.py` fetches real-time market data and sentiment, while `utils/trending_stocks.py` uses a Hugging Face dataset for trending stocks with local caching. Prediction history is stored in a local SQLite database (`prediction_history.db`).

### Features & Analysis
Key features include:
- **Market Overview**: Dashboard with trending stocks, gainers/losers, interactive stock heatmap, and sentiment.
  - **Stock Heatmap** (`utils/stock_heatmap.py`): Interactive Plotly treemap visualization of stock performance. Features sector/industry grouping, performance-based coloring (green=gains, red=losses), market cap sizing, and drill-down navigation. Supports S&P 500 and NASDAQ data from Kaggle with demo data fallback for instant loading.
- **Prediction System**: Utilizes LSTM/GRU models with Monte Carlo uncertainty quantification.
- **Pattern Detection**: YOLOv8-based chart pattern detection across multiple timeframes.
- **Market Insights**: AI-driven analysis, narrative generation, and technical summaries.
- **Options Lab**: Black-Scholes-Merton pricing, Greeks analysis, and strategy building with optional CuPy acceleration.
- **Batch Lab**: A queue-based system for batch analysis of multiple stocks, with persistence via `batch_jobs.db` and a background worker.
- **Model Registry System**: SQLite-based storage for trained model metadata and versioning, allowing users to select and compare models.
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