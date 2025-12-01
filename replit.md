# Stock Market AI Predictor - DGX Spark GB10 Edition

## Overview
This project is a premium Streamlit-based stock market prediction application exclusively optimized for NVIDIA DGX Spark GB10 superchip. It integrates LSTM neural networks for price prediction with YOLOv8 for chart pattern detection, all running 100% locally on DGX Spark hardware. The application leverages the Grace Blackwell architecture for maximum performance, complete data privacy, and zero-latency processing. It targets DGX Spark GB10 owners seeking a high-performance stock market analysis tool with local GPU acceleration and complete data privacy.

## User Preferences
Preferred communication style: Simple, everyday language.

## System Architecture

### Target Hardware
The application is specifically optimized for NVIDIA DGX Spark GB10, utilizing the ARM Grace CPU, NVIDIA Blackwell GPU, and unified Grace Blackwell memory architecture. It takes full advantage of unified memory access, mixed-precision inference (FP16), and CUDA streams.

### Frontend
The application uses Streamlit for a reactive, single-page web interface with dark and light theme support. Navigation is organized into 12 horizontal tabs: "How to Use", "Live Data Fetch", "Data Upload & Cleaning", "Data Explorer", "ML Training", "Predictions", "Prediction History", "Models", "Vision Prediction Tools", "Options Trading", "Support the Project", and "Community". Interactive visualizations, including candlestick charts with technical indicators (SMA, EMA, MACD, RSI, Bollinger Bands), are powered by Plotly. `st.session_state` manages application state and user preferences.

### Backend - 100% Local Processing

**ML Training & Predictions (TensorFlow/Keras on DGX Spark)**
All machine learning training and predictions run locally on DGX Spark using TensorFlow/Keras. The modular pipeline includes `CSVCleaner` for data ingestion, `StockVisualizer` for charting, `ModelTrainer` for building LSTM/GRU models, and `StockPredictor` for price forecasting with Monte Carlo uncertainty quantification. Supported deep learning architectures include LSTM, GRU, and Bidirectional LSTM models, combining CNNs for pattern detection with recurrent layers for temporal dependencies. Data preprocessing involves `MinMaxScaler` for normalization and a sliding window for sequence creation.

**Interactive Neural Network Visualizations**
Both the ML Training and Predictions tabs feature stunning bio-mech style neural network visualizations implemented with HTML/CSS/JavaScript. The `NeuralNetworkVisualizer` class creates animated displays showing:
- **Training visualization**: Green-themed (#00ff88) with pulsing neurons and flashing connections showing model training in real-time
- **Prediction visualization**: Cyan/green-themed (#00ccff, #00ff88) with data flowing through connections during inference
- **Dynamic features**: Pulsing neurons with glow effects, animated connection lines, responsive progress indicators
- **Adaptive displays**: Title and status update based on prediction horizon (e.g., "Predicting Next 7 Days" or "Next-Day Prediction")
- **Auto-cleanup**: Animations clear after completion to prevent DOM artifacts

The prediction system includes robust error handling with automatic fallback from Monte Carlo dropout (`training=True`) to standard inference if TensorFlow errors occur. Progress bars update smoothly for both single-day (0-100%) and multi-day predictions (0-50% for historical validation, 50-100% for future forecasting).

**Local Vision Processing (YOLOv8 on Blackwell GPU) with Multi-Timeframe Analysis**
The `PatternDetector` class utilizes YOLOv8 for local chart pattern detection, optimized for DGX Spark GB10. It uses the `foduucom/stockmarket-pattern-detection-yolov8` model (93.2% mAP@0.5) with CUDA acceleration and mixed precision (FP16) for Blackwell GPUs. Optimizations include unified Grace Blackwell memory access, real-time performance metrics, and GPU utilization monitoring via `pynvml`. Detected patterns include Head and Shoulders, M_Head/W_Bottom, Triangle, and StockLine. Processing involves converting Plotly charts to PNG via Kaleido, running local YOLOv8 inference, and saving annotated images.

The Vision Prediction Tools tab now features **Multi-Timeframe Pattern Detection** with 5 trading horizons:
- **Intraday (5-15 min)**: Day trading patterns using 5-minute candles over 5 trading days. Detects patterns that form over hours with same-day action windows.
- **Swing (1-4 hours)**: Swing trading patterns using 1-hour candles over 30 days. Detects patterns forming over days with 2-10 day hold periods.
- **Weekly (Daily candles)**: Position trading patterns using daily candles over 3 months. Detects patterns forming over weeks with 2-8 week hold periods.
- **Monthly (Weekly candles)**: Investment patterns using weekly candles over 12 months. Detects patterns forming over months with 2-6 month hold periods.
- **Macro (Monthly candles)**: Long-term trends using monthly candles over 5 years. Detects patterns forming over quarters/years.

Each timeframe provides contextual analysis showing pattern horizon, trading style, and bullish/bearish signal interpretation. The system fetches live data from Yahoo Finance at the appropriate interval, generates zoomed charts focused on the selected timeframe, and runs YOLOv8 detection to find patterns at the relevant scale.

**AI Integration Strategy**
`CSVCleaner` includes optional OpenAI integration (via Replit's AI Integrations) for intelligent column mapping in CSV files. If OpenAI credentials are not available, it gracefully falls back to rule-based column mapping.

**Live Data Fetching (Dual Source: Yahoo Finance + Alpha Vantage)**
The application offers two data sources for maximum flexibility:

1. **Yahoo Finance (Default - Free, No API Key)**: The `YahooFinanceFetcher` class in `utils/yahoo_finance.py` provides free, unlimited stock data access. Perfect for local DGX Spark deployment and distributed applications where users shouldn't need paid API subscriptions. Features include historical data (1mo to max), real-time quotes, and company fundamentals.

2. **Alpha Vantage (Optional - API Key Required)**: The `AlphaVantageFetcher` class provides real-time and historical stock market data via the Alpha Vantage API. Features include symbol search, daily/intraday data retrieval, real-time quotes, and company fundamentals. Rate limiting is enforced via a singleton `_RateLimiter` class that persists across Streamlit reruns, ensuring compliance with the free tier limits (5 requests/min, 12-second intervals). The API key is stored securely in the ALPHAVANTAGE_API_KEY environment variable.

Users can switch between data sources using a radio button selector in the "Live Data Fetch" tab. Yahoo Finance is the default choice for cost-free local deployment.

**Unified Data Persistence System**: Fetched data is stored in a unified `st.session_state.alpha_data` bundle containing symbol, company name, historical DataFrame, quote data, overview data, and metadata. This ensures seamless data persistence across all tabs and sub-tabs. Key features:
- **Auto-population**: When users search and select a company, ticker symbols auto-fill in all input fields (one-time initialization)
- **User freedom**: Users can freely modify ticker inputs; the system doesn't force values on subsequent reruns
- **Cross-tab persistence**: Data remains accessible in Data Explorer, ML Training, and Predictions tabs
- **Data indicator**: Visual banner displays currently loaded symbol, data size, and last price across relevant tabs
- **Clear Data**: Reset button clears all data and widget states for a fresh start
- **Free tier default**: Data range defaults to "Compact (100 days)" for free tier compatibility; "Full (20+ years)" requires premium subscription

**IMPORTANT**: The free tier has a strict limit of 25 requests per day and only supports compact data (100 days). Users are advised to fetch data once, download it as CSV, and reuse it via the "Data Upload & Cleaning" tab to conserve API quota.

**Options Trading Engine (Black-Scholes with GPU Acceleration)**
The `options/` module provides a comprehensive Black-Scholes-Merton options pricing engine with optional GPU acceleration via CuPy. The modular architecture includes:
- **options/core.py**: CPU-based vectorized Black-Scholes implementation using NumPy with support for call/put pricing, full Greeks (Delta, Gamma, Vega, Theta, Rho, Vanna), and implied volatility solver
- **options/gpu.py**: CuPy-accelerated GPU backend for batch operations with automatic fallback to CPU if CuPy is unavailable
- **options/service.py**: Unified facade that abstracts CPU/GPU backends and provides high-level API for pricing, Greeks analysis, multi-leg strategies, scenario analysis, and time decay curves

The Options Trading dashboard (11th tab) features 5 sub-tabs:
1. **Pricing Calculator**: Single-option pricing with full Greeks display and interpretation
2. **Greeks Analysis**: Sensitivity charts (Delta, Gamma, Vega, Theta) vs spot price and time
3. **IV Solver**: Reverse-engineer implied volatility from market prices
4. **Strategy Builder**: Design multi-leg strategies (spreads, straddles, butterflies) with P&L payoff diagrams and breakeven analysis
5. **Scenario Analysis**: Generate 3D price surfaces (spot × volatility) and time decay curves

The options engine auto-populates ticker symbols and spot prices from Alpha Vantage data while allowing manual overrides. GPU acceleration (when enabled) leverages Grace Blackwell unified memory for seamless CPU↔GPU data transfers without explicit memory management.

**Ticker Symbol Database**
A comprehensive local `ticker_database.json` maps 300+ ticker symbols to company names, used by `CSVCleaner` for automatic company identification.

**Prediction History System**
The Prediction History tab (7th tab) provides comprehensive tracking of all stock predictions made in the application. Features include:
- **Automatic Logging**: Every prediction generated in the Predictions tab is automatically logged with full details
- **SQLite Persistence**: Predictions are stored in a local SQLite database (`prediction_history.db`) for permanent storage across sessions - zero external dependencies, perfect for DGX Spark local deployment
- **Session Fallback**: If database is unavailable, predictions are stored in `st.session_state.prediction_history` for the current session
- **Rich Data Capture**: Each prediction entry stores symbol, company name, timestamp, prediction settings (data range, horizon, MC samples, model), results (current/target price, uncertainty, signal, probability), and metrics (MAE, RMSE, MAPE, R², direction accuracy, confidence)
- **Future Forecasts**: Multi-day forecast data (predictions and uncertainties for each day) is stored when applicable
- **Three Sub-tabs**:
  1. **Summary Table**: Sortable/filterable table view with key metrics
  2. **Detailed Cards**: Expandable cards with full prediction details, charts for future forecasts
  3. **Export**: Download history as CSV or JSON, with statistics summary
- **Filtering & Sorting**: Filter by symbol, sort by timestamp/confidence/symbol
- **Delete Controls**: Individual prediction deletion and bulk clear option

The database module (`utils/prediction_history_db.py`) uses Python's built-in sqlite3 module for zero-dependency local storage.

**Data Storage**
The application primarily uses in-memory processing with Pandas DataFrames and NumPy arrays. TensorFlow/Keras models can be saved and loaded for persistence. Annotated images from pattern detection are saved to the `annotated_charts/` directory. Prediction history is persisted in a local SQLite database (`prediction_history.db`) via the `utils/prediction_history_db.py` module - zero external dependencies required.

## External Dependencies

### Machine Learning Frameworks
- **TensorFlow/Keras**: For LSTM model training and prediction with ARM optimizations (XLA JIT, mixed precision FP16).
- **PyTorch**: Used for YOLOv8 pattern detection with TensorFloat-32 (TF32) matmul on Blackwell GPU.
- **ultralytics**: YOLOv8 implementation with CUDA acceleration.
- **CuPy**: Optional GPU-accelerated NumPy backend for options pricing (Grace Blackwell unified memory).

### Data Processing
- **Pandas**: Data manipulation and time-series handling.
- **NumPy**: Numerical operations (leverages ARM NEON SIMD automatically).
- **scikit-learn**: Data normalization (`MinMaxScaler`).

### Technical Analysis
- **ta (Technical Analysis Library)**: For various technical indicators.

### Visualization & Web Framework
- **Plotly**: Interactive charts and technical indicator overlays.
- **Kaleido**: PNG conversion of Plotly charts.
- **Streamlit**: Frontend and application server.
- **OpenCV**: Image processing in pattern detection.

### GPU Monitoring
- **pynvml**: NVIDIA GPU monitoring.

### AI Services (Optional)
- **OpenAI API**: For intelligent CSV column mapping (accessed via Replit's AI Integrations).

### API Services
- **Alpha Vantage API**: Real-time and historical stock market data, company fundamentals, symbol search. Free tier provides 5 requests/min and **25 requests/day** (2025 limits).

### Data Sources
- **Alpha Vantage API**: Live stock data fetching with 20+ years of historical data.
- **CSV file uploads**: Manual data import for offline analysis.
- **Manual chart uploads**: PNG/JPG screenshots for pattern detection.