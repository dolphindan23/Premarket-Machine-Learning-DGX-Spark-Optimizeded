# PreMarketML - Stock Market AI Predictor

## Overview
PreMarketML is a Streamlit-based stock market prediction application optimized for NVIDIA DGX Spark GB10. It integrates LSTM neural networks for price prediction with YOLOv8 for chart pattern detection. The project leverages the Grace Blackwell architecture for high performance, data privacy, and zero-latency processing, providing a local, GPU-accelerated stock market analysis tool. Key capabilities include live market data fetching, multi-timeframe pattern detection, AI-powered market insights, options pricing, and multi-agent market analysis.

## User Preferences
Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend
The application uses Streamlit for a reactive web interface, supporting dark/light themes. Navigation is streamlined into 9 main workspaces, each with internal sub-tabs: Quick Start (with Live Market Sentiment Dashboard), Get Data, Technical Charts, Predictions, Market Insights, Options Lab, AI Agents, Settings, and Support. Each workspace includes educational content and interactive Plotly visualizations, such as candlestick charts with technical indicators (SMA, EMA, MACD, RSI, Bollinger Bands). `st.session_state` manages application state.

### Backend - Local and Remote Processing
Machine learning runs either locally on DGX Spark or remotely on Jetson Thor GPU service. LSTM/GRU model training uses TensorFlow/Keras. YOLOv8 chart pattern detection can use local PyTorch (optimized for DGX Spark) or remote inference via the Jetson Thor API. Data preprocessing uses `MinMaxScaler` and a sliding window. The `PatternDetector` class supports both local and remote modes with automatic fallback. Multi-agent market analysis is provided via the `tradingagents_integration/` module, leveraging local Ollama LLMs. The `utils/dgx_optimizer.py` module provides optimized processing including `ThreadPoolExecutor` for parallel I/O and optional CuPy/cuDF GPU acceleration.

### Remote GPU Service
The `utils/remote_yolo_client.py` module provides a client for remote YOLO inference on Jetson Thor. Users without local GPU can purchase GPU credits for remote pattern detection. Settings are stored in `st.session_state` for session persistence. API keys are stored securely via Replit Secrets (`REMOTE_YOLO_API_KEY`). The `utils/gpu_credits_db.py` module manages user credits with SQLite (`gpu_credits.db`), tracking purchases, usage, and transaction history. Stripe integration for automated purchases is planned.

### Authentication & Access Control
Access is managed via Replit's built-in authentication, displaying a marketing landing page for unauthenticated users. The `utils/app_gate.py` module controls access, currently limiting full functionality to the repository owner.

### Data Management
Live data is fetched via the Alpha Vantage API and Kaggle datasets, with CSV file uploads also supported. `CSVCleaner` provides intelligent column mapping, with optional OpenAI integration. The `KaggleFetcher` module provides daily-updated stock data with auto-refresh and smart caching:
- **S&P 100 dataset**: Top 100 S&P companies ([isaaclopgu/s-and-p-100-stocks-index-companies-daily-updated](https://www.kaggle.com/datasets/isaaclopgu/s-and-p-100-stocks-index-companies-daily-updated))
- **MAANG dataset**: Meta, Amazon, Apple, Netflix, Google ([nikhil1e9/netflix-stock-price](https://www.kaggle.com/datasets/nikhil1e9/netflix-stock-price))
- **NASDAQ dataset**: 3,300+ stocks ([svaningelgem/nasdaq-daily-stock-prices](https://www.kaggle.com/datasets/svaningelgem/nasdaq-daily-stock-prices))

The `utils/market_intelligence.py` module uses Alpha Vantage for real-time top gainers/losers and market sentiment. Prediction history is stored in a local SQLite database (`prediction_history.db`).

### Features & Analysis
- **Prediction System**: Includes `CSVCleaner`, `StockVisualizer`, `ModelTrainer` (LSTM/GRU), and `StockPredictor` with Monte Carlo uncertainty quantification.
- **Pattern Detection**: `PatternDetector` uses YOLOv8 for chart pattern detection across multiple timeframes, optimized for DGX Spark.
- **Market Insights**: AI Market Analysis for signal strength scoring, narrative generation, and technical summaries.
- **Options Lab**: A unified interface for Black-Scholes-Merton options pricing, Greeks analysis, implied volatility solving, scenario analysis, and multi-leg strategy building, with optional CuPy GPU acceleration.
- **Data Explorer**: Offers multi-graph dashboards, single-chart views with indicators, and raw data tables.
- **Advanced Analysis**: Includes multi-panel technical charts, performance analysis (Sharpe, Sortino, drawdown), and monthly returns heatmaps.
- **Settings Manager**: A user-friendly interface for configuring API keys (Alpha Vantage, Kaggle, OpenAI) which are stored in session memory and set as environment variables.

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
-   **OpenAI API**: Optional intelligent CSV column mapping (via Replit's AI Integrations).

### API Services
-   **Alpha Vantage API**: Real-time and historical stock market data.

### Data Sources
-   **Kaggle**: S&P 100, MAANG, and NASDAQ datasets (all updated daily).
-   **CSV file uploads**: Manual data import.

## Performance Optimizations

### Caching Strategy
- **Treemap Chart Caching**: The Live Market Sentiment treemap uses `@st.cache_data` with normalized JSON keys. The `_normalize_stock_data()` function converts all numeric values to native Python floats before JSON serialization, ensuring cache keys are consistent and invalidate properly when data changes.
- **Stateful Objects**: `ModelTrainer`, `StockPredictor`, `PatternDetector`, and `StockVisualizer` are NOT cached with `@st.cache_resource` as they contain session-specific mutable state.
- **Session State Caching**: Date ranges and user preferences are stored in `st.session_state` to persist within a session without repeated computation.

### DGX Spark Optimization
- **Parallel CSV Processing**: `NASDAQOptimizedProcessor` in `utils/dgx_optimizer.py` uses `ThreadPoolExecutor` for parallel file I/O operations.
- **Optional GPU Acceleration**: CuPy/cuDF can be enabled for DataFrame operations when running on NVIDIA hardware.

### Tab Navigation
- **Scroll Reset**: JavaScript injection resets scroll position when switching between tabs for consistent user experience.