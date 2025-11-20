# Stock Market AI Predictor

## Overview
This project is a Streamlit-based web application designed for stock market prediction using LSTM neural networks. It enables users to upload stock data, visualize historical trends with technical indicators, train custom machine learning models, and generate price predictions with uncertainty estimates. The application integrates data preprocessing, interactive visualization, deep learning, and predictive analytics to provide a comprehensive tool for stock market analysis, focusing on user-uploaded data and potentially external data sources for real-time analysis.

## User Preferences
Preferred communication style: Simple, everyday language.

## Recent Changes

### November 20, 2025

**Backend Architecture Split - Simplified ML/Vision Separation**
- **Split backend architecture**: Vision backend (Thor) handles ONLY YOLOv8 pattern detection, ML runs locally on DGX Spark
- Created dedicated `VisionClient` class in `utils/vision_client.py` for vision-only endpoints
- Removed ML backend selection from UI - all training and predictions now run locally
- Removed API URL display from sidebar for security (Thor API URL now hidden)
- Removed "Check PyTorch Status" button (no longer checking remote PyTorch status)
- Updated sidebar to show only "Vision Backend" status (ML status removed)
- ML Training and Predictions tabs now show "Running on DGX Spark (Local GPU/CPU)" info message
- Updated Vision Prediction Tools to reference "vision backend" instead of "Jetson Thor"
- Added `VISION_API_URL` environment variable support for vision backend configuration

**Technical Changes:**
- `utils/vision_client.py`: New lightweight client for vision detection only
- `app.py`: Replaced `PreMarketMLClient` import with `VisionClient` for vision operations
- Removed all backend selection radio buttons from ML Training and Predictions tabs
- Removed conditional logic for Jetson ML training/prediction (kept only local code paths)
- Simplified sidebar status display: Vision backend + Local ML info only
- All references to "Jetson Thor" in Vision tab changed to "vision backend" for clarity

### November 19, 2025

**PyTorch Backend Conversion Complete**
- **Converted entire Jetson backend from TensorFlow to PyTorch** for optimal Jetson Thor hardware compatibility
- Updated ml_trainer.py and predictor.py with PyTorch implementations of LSTM/GRU/Bidirectional LSTM
- Fixed critical scaler serialization bug by switching from JSON to pickle (preserves all MinMaxScaler attributes)
- Models now saved as `.pt` files with `.pkl` scaler files
- Updated API to use `import torch` and detect CUDA GPU availability
- Updated requirements.txt with PyTorch installation instructions for Jetson
- Added new `/pytorch/status` API endpoint for detailed PyTorch and GPU diagnostics
- Documentation updated (README.md, QUICK_START.md, replit.md) with PyTorch installation steps

**Navigation Redesign - Back to Horizontal Tabs**
- **Converted sidebar radio navigation back to horizontal tabs (st.tabs)** for improved user experience
- User feedback indicated sidebar navigation made it difficult to see all available sections at once
- Horizontal tabs provide immediate visibility of all 9 navigation options at the top of the page
- Removed `st.session_state.active_tab` session management (no longer needed with native tabs)
- All navigation sections converted from `if/elif` conditional blocks to `with tab#:` context managers
- Successfully tested tab switching, content rendering, and widget interactions across all sections

**Technical Details:**
- Navigation structure: 9 horizontal tabs using `st.tabs()` API
- Tabs: "📚 How to Use", "📤 Data Upload & Cleaning", "📊 Data Explorer", "🧠 ML Training", "🎯 Predictions", "💾 Models", "👁️ Vision Prediction Tools", "💝 Support the Project", "👥 Community"
- Each tab maintains its own context with proper scoping of widgets and state

**Company Name Extraction Fix**
- Created comprehensive ticker symbol database (`utils/ticker_database.json`) with 300+ ticker-to-company mappings
- Fixed issue where all companies displayed as "Visa Inc." regardless of actual ticker
- CSV cleaner now correctly looks up company names from ticker symbols in uploaded files
- Supports both `ticker` and `symbol` column names, with filename fallback

**Security Updates**
- Updated `fastapi` and `python-multipart` dependencies in response to security scan
- Verified application functionality after dependency updates
- No compatibility issues detected

## System Architecture

### Frontend Architecture
The application uses Streamlit as its web framework, providing a reactive single-page experience with support for both dark and light themes. The interface is organized into 8 main tabs:

1. **How to Use** - Interactive guide with screenshots demonstrating the complete workflow
2. **Data Upload & Cleaning** - CSV file upload with AI-powered column mapping
3. **Data Explorer** - Interactive candlestick charts with technical indicators
4. **ML Training** - Neural network configuration and training interface
5. **Predictions** - Price forecasting with uncertainty quantification
6. **Models** - Saved model management
7. **Vision Prediction Tools** - Chart pattern detection (beta)
8. **Support the Project** - Developer information and donation options

Plotly is utilized for interactive visualizations, including candlestick charts with technical indicators (SMA, EMA, MACD, RSI, Bollinger Bands). `st.session_state` manages user preferences and application state. Streamlit was chosen for rapid development and built-in reactivity suitable for data science applications.

The "How to Use" tab serves as an onboarding guide featuring real application screenshots that demonstrate data cleaning, visualization, and prediction workflows, helping new users understand the application's capabilities.

### Backend Architecture

**Local ML Training (DGX Spark)**
The application runs all ML training and predictions locally on DGX Spark using TensorFlow/Keras. The modular pipeline includes: `CSVCleaner` for data ingestion, `StockVisualizer` for charting, `ModelTrainer` for model building, and `StockPredictor` for generating predictions.

**Deep Learning Architecture (TensorFlow/Keras)**: The system supports hybrid CNN-RNN models including:
- **LSTM**: Features Conv1D, MaxPooling, two stacked LSTM layers, Dropout, and a Dense output layer.
- **GRU**: Similar to LSTM but uses GRU layers for improved computational efficiency.
- **Bidirectional LSTM**: Processes sequences in both directions for enhanced pattern recognition.

These architectures combine CNNs for local pattern detection with recurrent layers for long-term temporal dependencies. All training and prediction runs locally on DGX Spark (ARM Grace Blackwell architecture).

**Data Preprocessing**: `MinMaxScaler` normalizes price data. A sliding window approach creates sequences for LSTM input.

**Uncertainty Quantification**: Monte Carlo dropout sampling generates probabilistic predictions with confidence intervals.

### Vision Backend Integration (Jetson Thor)
The application integrates with a remote Jetson Thor GPU backend accessible via Cloudflare Tunnel for **vision-only** capabilities. The backend uses **PyTorch + YOLOv8** for optimal pattern detection performance.

**Vision Tools - YOLOv8 Pattern Detection**
- Endpoint: `/vision/detect`
- Converts Plotly charts to PNG images and sends to Thor for GPU-accelerated pattern recognition
- Detects classic chart patterns: Head & Shoulders, Double Tops/Bottoms, Triangles, Trendlines
- Returns annotated images with bounding boxes and pattern classifications
- Model: YOLOv8 (93.2% mAP@0.5) from Hugging Face's foduucom/stockmarket-pattern-detection

**VisionClient Architecture:**
- Lightweight client class (`utils/vision_client.py`) handles vision-only endpoints
- Status endpoint (`GET /`) checks `vision_available` flag
- Sidebar displays real-time vision backend status with ✅/⚠️ indicators
- Timeout handling: 15s (status), 30s (vision/detect)
- All API responses use defensive `.get()` access to prevent KeyErrors

**Data Serialization:**
Chart images are converted to PNG bytes using Kaleido and sent via multipart/form-data:
```python
chart_img = pattern_detector.plotly_to_image(fig, width, height)
files = {'file': ('chart.png', io.BytesIO(chart_img), 'image/png')}
```

**Configuration:**
- Backend URL: Environment variable `VISION_API_URL` (defaults to https://api.croptech.ai)
- Managed via Replit Secrets
- Cloudflare Tunnel provides secure, reliable connection to on-premise Thor hardware
- API URL hidden from public UI for security

### AI Integration Strategy
The `CSVCleaner` includes optional OpenAI integration via Replit's AI Integrations service for intelligent column mapping in CSV files. This provides automatic identification of stock data columns. If AI credentials are unavailable, the system gracefully falls back to rule-based column mapping, ensuring functionality without external AI services.

### Ticker Symbol Database
The application maintains a comprehensive ticker-to-company name mapping database (`utils/ticker_database.json`) containing 300+ stock ticker symbols and their corresponding company names. This database is used by the `CSVCleaner` to automatically identify company names from ticker symbols found in CSV files:

**Extraction Priority:**
1. First checks if CSV has a `ticker` or `symbol` column
2. Looks up the company name in the ticker database
3. Falls back to checking the filename for ticker symbols
4. Defaults to "Unknown Company" for unrecognized tickers

This ensures accurate company identification when uploading stock data files, eliminating the previous issue where all companies displayed as "Visa Inc." regardless of the actual ticker symbol.

### Data Storage
The application primarily operates using in-memory processing with Pandas DataFrames and NumPy arrays. There is no persistent database, simplifying the architecture for single-user analytical use. TensorFlow/Keras models can be saved and loaded for persistence.

## External Dependencies

### Machine Learning Framework
- **TensorFlow/Keras**: Core deep learning framework for building and training LSTM models locally on DGX Spark.
- **PyTorch**: Used on remote Jetson Thor backend for vision/pattern detection only (not for ML training).

### Data Processing Libraries
- **Pandas**: For data manipulation and handling time-series data.
- **NumPy**: For numerical operations, especially for preparing LSTM input sequences.
- **scikit-learn**: Specifically `MinMaxScaler` for data normalization.

### Technical Analysis
- **ta (Technical Analysis Library)**: Provides implementations of various technical indicators.

### Visualization & Web Framework
- **Plotly**: For interactive charting and technical indicator overlays.
- **Streamlit**: Serves as both the frontend and application server.

### AI Services (Optional)
- **OpenAI API**: Accessed via Replit's AI Integrations for intelligent CSV column mapping.

### Data Sources
- **CSV file uploads**: The primary data input method.
- **Yahoo Finance API (yfinance)**: Referenced for potential future integration to fetch real-time data.

### Deployment Platform
- **Replit**: The application is designed to run on Replit's infrastructure, utilizing its environment variables and AI Integrations service.