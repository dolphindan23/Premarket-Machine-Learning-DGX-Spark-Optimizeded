# Stock Market AI Predictor

## Overview
This project is a Streamlit-based web application designed for stock market prediction using LSTM neural networks. It enables users to upload stock data, visualize historical trends with technical indicators, train custom machine learning models, and generate price predictions with uncertainty estimates. The application integrates data preprocessing, interactive visualization, deep learning, and predictive analytics to provide a comprehensive tool for stock market analysis, focusing on user-uploaded data and potentially external data sources for real-time analysis.

## User Preferences
Preferred communication style: Simple, everyday language.

## Recent Changes

### November 19, 2025

**PyTorch Backend Conversion Complete**
- **Converted entire Jetson backend from TensorFlow to PyTorch** for optimal Jetson Thor hardware compatibility
- Updated ml_trainer.py and predictor.py with PyTorch implementations of LSTM/GRU/Bidirectional LSTM
- Fixed critical scaler serialization bug by switching from JSON to pickle (preserves all MinMaxScaler attributes)
- Models now saved as `.pt` files with `.pkl` scaler files
- Updated API to use `import torch` and detect CUDA GPU availability
- Updated requirements.txt with PyTorch installation instructions for Jetson
- Added new `/pytorch/status` API endpoint for detailed PyTorch and GPU diagnostics
- Added "Check PyTorch Status" button in sidebar to verify backend readiness and dependencies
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
- Shared resources (jetson status, session data, training/prediction helpers) remain accessible across all tabs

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
The backend employs a modular pipeline: `CSVCleaner` for data ingestion, `StockVisualizer` for charting, `ModelTrainer` for model building, and `StockPredictor` for generating predictions.

**Deep Learning Architecture (PyTorch)**: The system supports hybrid CNN-RNN models including:
- **LSTM**: Features Conv1D, MaxPooling, two stacked LSTM layers, Dropout, and a Dense output layer.
- **GRU**: Similar to LSTM but uses GRU layers for improved computational efficiency.
- **Bidirectional LSTM**: Processes sequences in both directions for enhanced pattern recognition.
These architectures combine CNNs for local pattern detection with recurrent layers for long-term temporal dependencies. The backend uses **PyTorch** instead of TensorFlow for optimal performance on Jetson Thor hardware.

**Data Preprocessing**: `MinMaxScaler` normalizes price data. A sliding window approach creates sequences for LSTM input.

**Uncertainty Quantification**: Monte Carlo dropout sampling generates probabilistic predictions with confidence intervals.

### Jetson Thor Backend Integration (PyTorch)
The application features comprehensive integration with a remote Jetson Thor GPU backend accessible via Cloudflare Tunnel at `api.croptech.ai`. The backend uses **PyTorch** for optimal Jetson hardware compatibility and performance. This provides hardware-accelerated capabilities for three core functions:

**1. Vision Tools - YOLOv8 Pattern Detection**
- Endpoint: `/vision/detect`
- Converts Plotly charts to PNG images and sends to Jetson for GPU-accelerated pattern recognition
- Detects classic chart patterns: Head & Shoulders, Double Tops/Bottoms, Triangles, Trendlines
- Returns annotated images with bounding boxes and pattern classifications
- Model: YOLOv8 (93.2% mAP@0.5) from Hugging Face's foduucom/stockmarket-pattern-detection
- Replaces previous non-functional HuggingFace API integration

**2. ML Training - Remote GPU Training**
- Endpoint: `/ml/train`
- Serializes DataFrames to CSV bytes for HTTP transmission
- Supports LSTM, GRU, and Bidirectional LSTM architectures
- Returns model_id for later use in predictions, plus training history and metrics
- Significantly faster than local CPU training on Replit
- User can choose between local and Jetson training via UI radio button

**3. Predictions - GPU-Accelerated Forecasting**
- Endpoint: `/ml/predict`
- Accepts historical data (as CSV bytes) and optional model_id from prior training
- Performs multi-day predictions with Monte Carlo uncertainty quantification
- Returns predictions array that integrates seamlessly with existing visualization pipeline
- User can choose between local and Jetson prediction backends

**PreMarketMLClient Architecture:**
- Shared client instance created in sidebar and aliased for all tabs
- Status endpoint (`GET /`) checks `ml_available` and `vision_available` flags
- Health widget displays real-time backend status with green/red indicators
- Timeout handling: 15s (status), 30s (vision), 60s (predict), 300s (train)
- Automatic fallback to local operations when Jetson backend is offline
- All API responses use defensive `.get()` access to prevent KeyErrors

**Data Serialization:**
DataFrames are serialized to CSV bytes using `io.StringIO()` before transmission:
```python
csv_buffer = io.StringIO()
df.to_csv(csv_buffer, index=False)
csv_bytes = csv_buffer.getvalue().encode('utf-8')
```

**Configuration:**
- Backend URL: Environment variable `PREMARKETML_API_URL` (defaults to https://api.croptech.ai)
- Managed via Replit Secrets
- Cloudflare Tunnel provides secure, reliable connection to on-premise Jetson hardware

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
- **PyTorch**: Core deep learning framework for building and training LSTM models on Jetson backend. Optimized for NVIDIA Jetson hardware.
- **TensorFlow/Keras**: Used in the local Streamlit app for CPU-based training and predictions.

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