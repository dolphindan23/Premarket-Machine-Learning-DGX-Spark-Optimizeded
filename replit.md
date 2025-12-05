# PreMarketML - Stock Market AI Predictor
## DGX Spark GB10 Edition

## Overview
This project is a Streamlit-based stock market prediction application optimized for NVIDIA DGX Spark GB10. It integrates LSTM neural networks for price prediction with YOLOv8 for chart pattern detection, leveraging the Grace Blackwell architecture for performance, data privacy, and zero-latency processing. It provides a high-performance, local stock market analysis tool with GPU acceleration.

## User Preferences
Preferred communication style: Simple, everyday language.

## Authentication & Access Control

### Landing Page
The app displays a marketing landing page (`utils/landing_page.py`) for unauthenticated visitors featuring:
- Hero section with PreMarketML branding
- Stats bar (100% Local Processing, 0ms Cloud Latency, 8+ Timeframes)
- Feature cards (LSTM, YOLOv8, Options Pricing, AI Agents, etc.)
- Tech stack showcase (TensorFlow, PyTorch, Plotly, etc.)
- Login with Replit button

### Replit Authentication
Access is controlled via Replit's built-in authentication headers:
- `X-Replit-User-Id`: Unique user identifier
- `X-Replit-User-Name`: Username
- `X-Replit-User-Profile-Image`: Avatar URL

The app gate (`utils/app_gate.py`) checks:
1. If not authenticated → Show landing page with login button
2. If authenticated but not owner → Show "Access Restricted" message
3. If authenticated as owner → Show full app

Currently, only the repo owner (via `REPL_OWNER` env var) has access. Future expansion planned for additional authorized users and paid subscription tiers.

### Key Auth Files
- `utils/auth.py` - Authentication utilities (get user, check authorization)
- `utils/app_gate.py` - Access gate that controls page rendering
- `utils/landing_page.py` - Marketing landing page component

## System Architecture

### Frontend
The application uses Streamlit for a reactive web interface with dark/light themes. **Navigation has been consolidated to 9 main workspaces** with internal sub-tabs for reduced clutter:

1. **🚀 Quick Start** - Simplified getting started guide with Live Market Sentiment Dashboard (treemap visualization)
2. **📥 Get Data** - Sub-tabs: Fetch Live Data, Upload CSV File, Kaggle Datasets
3. **📊 Technical Charts** - Sub-tabs: Data Explorer, Pattern Detection
4. **🎯 Predictions** - Sub-tabs: Train Model, Make Predictions, History, Saved Models
5. **📈 Market Insights** - Sub-tabs: AI Analysis, Performance
6. **💹 Options Lab** - Black-Scholes pricing, Greeks analysis, strategy builder
7. **🤖 AI Agents** - Multi-agent market analysis powered by local Ollama LLMs
8. **⚙️ Settings** - API keys and system status
9. **💡 Support** - Sub-tabs: Support Project, Community

Each workspace includes educational "Learn More" sections for new investors with definitions, chart interpretations, and technical terms. Interactive visualizations powered by Plotly include candlestick charts with technical indicators (SMA, EMA, MACD, RSI, Bollinger Bands). `st.session_state` manages application state.

### Backend - 100% Local Processing

**ML Training & Predictions**
All machine learning runs locally on DGX Spark using TensorFlow/Keras. The pipeline includes `CSVCleaner`, `StockVisualizer`, `ModelTrainer` (for LSTM/GRU models), and `StockPredictor` (for price forecasting with Monte Carlo uncertainty quantification). Data preprocessing uses `MinMaxScaler` and a sliding window. Interactive bio-mech style neural network visualizations with HTML/CSS/JavaScript animate training and prediction processes.

**Local Vision Processing with Multi-Timeframe Analysis**
The `PatternDetector` class utilizes YOLOv8 for local chart pattern detection, optimized for DGX Spark GB10 with CUDA and FP16. It uses the `foduucom/stockmarket-pattern-detection-yolov8` model. Multi-Timeframe Pattern Detection features 8 trading horizons (Micro, Intraday, Swing, Weekly, Monthly, Macro) and 3 data source options (Session Data, Alpha Vantage). `pynvml` monitors GPU utilization.

**AI Integration Strategy**
`CSVCleaner` includes optional OpenAI integration (via Replit's AI Integrations) for intelligent CSV column mapping, with graceful fallback to rule-based mapping if unavailable.

**Live Data Fetching**
The application provides data through:
1.  **Alpha Vantage API**: Real-time and historical data via `AlphaVantageFetcher`, enforcing rate limits (5 req/min, 25 requests/day for free tier). Requires ALPHAVANTAGE_API_KEY secret.
2.  **CSV File Upload**: Manual data import with intelligent column mapping via `CSVCleaner`.
3.  **Kaggle Datasets** (NEW): Daily-updated S&P 500 and NASDAQ data via `KaggleFetcher`. Auto-refreshes every 6 hours with smart caching. No API rate limits. Requires KAGGLE_USERNAME and KAGGLE_KEY secrets.

**Kaggle Data Integration**
The `utils/kaggle_fetcher.py` module provides:
- `KaggleFetcher` class with auto-refresh scheduler (6-hour TTL)
- S&P 500 dataset: 500+ stocks with company info, index data, and historical prices
- NASDAQ dataset: 3,300+ individual stock CSV files with OHLCV data
- Market intelligence functions for top gainers/losers and index summaries
- Smart caching using `st.cache_data` and `st.cache_resource`

**Market Intelligence Header (Alpha Vantage Live Data)**
The `utils/market_intelligence.py` module uses Alpha Vantage's TOP_GAINERS_LOSERS endpoint for real-time market data:
- Live top 20 gainers and losers from US stock market (NYSE, NASDAQ, and other US exchanges)
- Market sentiment score (0-100) based on gainer/loser momentum
- Compact header format: 🏆 SYMBOL +X.X%, 📉 SYMBOL -X.X% with CSS color classes (green for gainers, red for losers)
- 5-minute cache to respect API rate limits (5 calls/min, 25/day free tier)
- Single API call provides all header data
- Header displays "US Markets Live" to clarify data source covers all US exchanges (not just S&P 500 or NASDAQ)

Market sentiment calculation:
- Starts at 50 (neutral), adjusts based on average gains/losses
- Compares number of gainers vs losers for market breadth
- Final score clamped 0-100, labeled as Bullish (70+), Neutral (40-60), or Bearish (30-)

**Live Market Sentiment Dashboard (Quick Start Page)**
The Quick Start tab features an interactive sentiment dashboard inspired by SaloniJhalani/Stock-Market-Live-Sentiment:
- Simplified 2-column layout: Getting Started steps (left) + Tips for Best Results (right)
- Interactive Plotly treemap visualization with sector hierarchy:
  - Uses `utils/sector_fetcher.py` with ~350 stock static sector database
  - Known stocks grouped by: US Markets → Sector → Industry → Symbol
  - Unknown stocks fall back to: Gainers/Losers → Symbol grouping
  - Size based on percentage change magnitude
  - Color scale: red (#FF0000) → black (#000000) → green (#00FF00) - matches original repo
  - Hover data shows symbol, price, change %, and sector
- Three data tabs below treemap: Top Gainers, Top Losers, Most Active
  - Each table includes Symbol, Sector, Price, Change, Volume columns
- Graceful fallback when API key not configured

Note: Unlike the original repo which used a fixed portfolio of ~30 stocks, this dashboard works with live Alpha Vantage data which can include any US-traded stock. Sector coverage is best for major companies in the database.

Note: Replaced Kaggle datasets (daily snapshots) with Alpha Vantage for true real-time intraday data. A unified `st.session_state.alpha_data` bundle stores fetched data for cross-tab persistence.

**Multi-Agent Market Analysis (NEW)**
The `tradingagents_integration/` module provides a multi-agent trading analysis system inspired by TauricResearch/TradingAgents. It uses local Ollama LLMs for inference, avoiding OpenAI API costs:

- **Architecture**: 8 specialized AI agents work in a pipeline:
  1. Analyst Team (parallel): Fundamentals, Sentiment, News, Technical analysts
  2. Research Team: Bull and Bear researchers engage in structured debates
  3. Trader: Makes trading decisions based on research
  4. Risk Manager: Approves or rejects trades

- **Ollama Integration**: Connects to any Ollama server (local or remote) via OpenAI-compatible API
  - Configurable deep/quick thinking models
  - Recommended models: llama3.1:8b (deep), llama3.2:3b (quick)
  - Supports any model available on the Ollama server

- **Key Files**:
  - `tradingagents_integration/config.py` - Configuration and agent system prompts
  - `tradingagents_integration/llm_client.py` - OpenAI-compatible Ollama client
  - `tradingagents_integration/agents/` - Agent implementations
  - `tradingagents_integration/orchestrator.py` - Pipeline orchestration

**DGX Spark Optimization Module**
The `utils/dgx_optimizer.py` module provides optimized processing for NVIDIA DGX Spark GB10:
- `ThreadPoolExecutor` for parallel file I/O (auto-scales to 2x CPU cores)
- NumPy vectorized operations using `argpartition` for O(n) top-N selection
- Optional CuPy GPU acceleration when CUDA is available
- Optional cuDF GPU-accelerated DataFrames when available
- Fallback to sequential processing if parallel fails
- Processing stats tracking (files/second, process time)

The System Status tab (Settings > System Status) displays real-time performance metrics.

**Settings Manager**
The `utils/settings_manager.py` module provides a user-friendly interface for API key configuration:
- API Keys tab: Configure Alpha Vantage, Kaggle credentials, and OpenAI API keys without editing code
- Keys are stored in session memory only (not persisted to files) for security
- Keys are also set as environment variables for the current process
- Provides validation/test buttons for each API
- Includes instructions and signup links for each service
- For permanent configuration, users can set environment variables in their shell profile

**Options Trading Engine**
The `options/` module provides a Black-Scholes-Merton options pricing engine with optional CuPy GPU acceleration. It includes modules for CPU-based vectorized Black-Scholes, CuPy-accelerated GPU backend, and a unified facade for pricing, Greeks analysis, multi-leg strategies, and scenario analysis.

**Options Lab Unified Interface**
The Options Lab has been consolidated from 5 separate tabs into a single unified interface:
- **Unified Input Panel** - Enter option parameters once at the top (spot, strike, days, volatility, rate, dividend yield, option type)
- **Calculate All Button** - Single button computes pricing and all Greeks
- **Results Dashboard** - Displays Option Price, Delta, Gamma, Theta, Vega, Rho, Vanna, and Moneyness
- **Analysis Tools** - Four expandable sections that all use the shared inputs:
  1. Greeks Sensitivity Charts - Delta/Gamma vs spot price, Theta decay
  2. Implied Volatility Solver - Calculate IV from market price
  3. Scenario Analysis - 3D price surfaces or time decay curves
  4. Multi-Leg Strategy Builder - Build complex strategies with payoff diagrams

**Ticker Symbol Database**
A local `ticker_database.json` maps 300+ ticker symbols to company names.

**Prediction History System**
The Prediction History tab automatically logs predictions to a local SQLite database (`prediction_history.db`) for persistence across sessions. It captures detailed prediction settings, results, metrics, and future forecasts. Features include sortable/filterable tables, detailed cards with charts, and export options (CSV/JSON).

**Advanced Analysis Tabs (NEW)**
Three new analysis tabs after Predictions, adapted from ErikThiart/ai-stock-dashboard:
- **AI Market Analysis** - Signal strength scoring (0-100), AI-generated market narrative, technical indicator summaries, and Bollinger Bands analysis
- **Advanced Technical** - Multi-panel charts with candlestick + volume + MACD + RSI/Stochastic panels, downloadable indicator data
- **Performance Analysis** - Key metrics (Sharpe, Sortino, max drawdown), cumulative returns, drawdown analysis, volatility charts, and monthly returns heatmap

The `utils/advanced_analysis.py` module provides:
- `StockAnalyzer` class for indicator calculations and market analysis generation
- `create_advanced_chart()` for multi-panel technical charts
- `create_performance_charts()` for cumulative returns, drawdown, and volatility visualizations
- `create_returns_heatmap()` for monthly performance color-coded by year

**Enhanced Data Explorer**
The Data Explorer tab now offers three view modes:
1. **Multi-Graph Dashboard** - Advanced charts with cumulative returns, drawdown, volatility, and heatmap panels
2. **Single Chart View** - Traditional candlestick/line/OHLC with technical indicators
3. **Data Table** - Raw data with optional technical indicator columns

**Data Storage**
The application primarily uses in-memory processing. TensorFlow/Keras models can be saved/loaded. Annotated images are saved to `annotated_charts/`. Prediction history is stored in a local SQLite database.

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
-   **OpenCV**: Image processing.

### GPU Monitoring
-   **pynvml**: NVIDIA GPU monitoring.

### AI Services (Optional)
-   **OpenAI API**: Intelligent CSV column mapping (via Replit's AI Integrations).

### API Services
-   **Alpha Vantage API**: Real-time and historical stock market data.

### Data Sources
-   **Alpha Vantage API**: Live stock data.
-   **CSV file uploads**: Manual data import.