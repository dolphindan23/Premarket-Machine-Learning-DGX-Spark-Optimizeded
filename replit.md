# Stock Market AI Predictor

## Overview

This project is a Streamlit-based web application that uses LSTM (Long Short-Term Memory) neural networks to predict stock market prices. The application allows users to upload CSV files containing stock data, visualize historical price movements with technical indicators, train custom machine learning models, and generate price predictions with uncertainty estimates using Monte Carlo dropout sampling.

The system combines data preprocessing, interactive visualization, deep learning model training, and predictive analytics into a cohesive interface for stock market analysis.

## Recent Updates (November 2025)

**Latest Enhancements:**

1. **Ticker Information Header**: Persistent header displayed across all tabs showing:
   - Ticker symbol extracted from CSV filename (supports 20+ common tickers like AAPL, MSFT, GOOGL, NVDA, TSLA, etc.)
   - Company name mapping for known tickers
   - Last closing price with dollar formatting
   - Most recent date from the dataset
   - Graceful N/A fallbacks when data is unavailable
   - Styled with blue gradient background for visual prominence

2. **Prediction Confidence Level**: Enhanced prediction results with confidence scoring:
   - Confidence percentage (0-100%) based on Monte Carlo uncertainty estimates
   - Formula: 100 - (relative_uncertainty × 2), clamped to valid range
   - Color-coded display: Green (≥70%), Orange (≥50%), Red (<50%)
   - Explicit "Unavailable" state with warning when data quality is insufficient
   - Robust handling of zero/NaN values in price and uncertainty data

3. **HuggingFace API Integration**: Successfully configured cloud-based pattern detection:
   - API token stored securely in Replit Secrets
   - Zero local dependencies required
   - GPU-accelerated inference on HuggingFace's cloud infrastructure
   - Real-time connection status in System Status dashboard

## Previous Updates

1. **Multi-Day Predictions (1-30 Days)**: Extended forecasting capabilities from single-day to 1-30 day horizons:
   - Recursive forecasting where each prediction feeds into the next
   - Uncertainty propagation grows 10% per day to reflect increasing uncertainty
   - Dedicated forecast visualization with confidence bands
   - Future price targets table showing day-by-day predictions
   - Forecast summary with percentage change from current price

2. **AI Pattern Detection (YOLOv8)**: Cloud-powered pattern recognition using HuggingFace Inference API:
   - **Cloud-Based Architecture**: No local installation required - uses HuggingFace's GPU-accelerated API
   - **Zero Dependencies**: Eliminated ultralytics compatibility issues by using API-based inference
   - **System Status Dashboard**: Real-time HuggingFace API connection status with visual indicators
   - **Simple Setup**: Only requires HuggingFace API token (free tier available, PRO $9/mo)
   - **Dual Analysis Modes**: Two tabs for analyzing YOUR data and external chart screenshots
   - **Your Data Analysis**: 
     - Region Selection: Choose time ranges (30/60/90 days, 6 months, 1 year, all data)
     - Resolution Control: Adjustable chart resolution (Standard 1200x800 / High 1600x1000 / Ultra 2000x1200)
     - Technical Indicators: Add SMA, EMA, RSI, MACD, Bollinger Bands to charts before analysis
     - Console Output Window: Terminal-style live logging showing cloud API interaction
     - Cloud GPU Acceleration: ~20ms inference time per image vs slower local CPU
   - **External Image Analysis**: Upload screenshots from TradingView, Yahoo Finance, etc.
   - **Pattern Detection Model**: Identifies 6 classic patterns (Head & Shoulders, Double Top/Bottom, Triangle, StockLine) with 93.2% mAP@0.5
   - **Automatic Trading Signals**: Shows bearish/bullish/continuation signals based on detected patterns
   - **Cost Effective**: Free tier for testing, ~$0.0000024 per detection on PRO plan
   - **Platform Independent**: Works reliably on all Replit environments without dependency conflicts

3. **Expanded Technical Indicators**: Data Explorer now includes 9 indicator options:
   - Simple Moving Averages: SMA(20), SMA(50), SMA(100), SMA(200)
   - Exponential Moving Averages: EMA(20), EMA(50)
   - RSI, MACD, Bollinger Bands

4. **Multiple ML Algorithms**: Implemented three neural network architectures for stock prediction:
   - **LSTM (Long Short-Term Memory)**: Hybrid CNN-LSTM architecture for capturing long-term dependencies
   - **GRU (Gated Recurrent Unit)**: Faster alternative to LSTM with simpler architecture
   - **Bidirectional LSTM**: Processes sequences in both directions for enhanced pattern recognition
   - Future: XGBoost and Transformer models planned

5. **Enhanced Data Range Selection**: Expanded prediction data range options with 11 choices including Last Week, Last 2 Weeks, Year to Date, 1 Year, 2 Years, 5 Years, and All Data options.

6. **Configurable Prediction Speed**: Added Monte Carlo samples slider (5-50 samples) allowing users to balance speed vs accuracy, with visual speed estimates.

7. **Live Progress Tracking**: Real-time progress bar with status updates during prediction generation showing completion percentage.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture

**Technology Stack**: Streamlit with Plotly for interactive visualizations

The application uses Streamlit as the web framework, providing a reactive single-page application experience. The UI supports both dark and light themes with custom CSS styling applied dynamically through `st.session_state`. The interface is organized into a wide layout with an expandable sidebar for navigation and controls.

**Visualization Strategy**: Plotly is used instead of static matplotlib charts to provide interactive features like hover tooltips, zooming, and panning. The `StockVisualizer` class creates candlestick charts with configurable technical indicators (SMA, EMA, MACD, RSI, Bollinger Bands) overlaid on price data.

**State Management**: Session state (`st.session_state`) is used to persist user preferences like theme selection across reruns, which is crucial in Streamlit's reactive programming model.

**Design Decision**: Streamlit was chosen for rapid development and built-in reactivity, eliminating the need for explicit frontend-backend separation. This is appropriate for a data science application where the primary users are analysts rather than general consumers.

### Backend Architecture

**Data Processing Pipeline**: The architecture follows a modular pipeline approach with distinct utility classes:

1. **CSVCleaner**: Handles data ingestion and normalization
2. **StockVisualizer**: Creates interactive charts and applies technical indicators
3. **ModelTrainer**: Prepares training data and builds/trains LSTM models
4. **StockPredictor**: Generates predictions with uncertainty quantification

**Deep Learning Architecture**: The system supports multiple neural network architectures:

**LSTM (Long Short-Term Memory) - Default**:
- Conv1D layer (64 filters) for pattern recognition in price sequences
- MaxPooling for dimensionality reduction
- Two stacked LSTM layers (128 and 64 units) for capturing long-term dependencies
- Dropout layers (configurable rate, default 0.2) for regularization
- Dense output layer for single-step price prediction

**GRU (Gated Recurrent Unit)**:
- Same hybrid CNN-RNN architecture but replaces LSTM layers with GRU layers
- GRU is computationally more efficient than LSTM while maintaining similar performance
- Faster training times, especially beneficial for large datasets

**Bidirectional LSTM**:
- Processes sequences in both forward and backward directions
- Wraps LSTM layers with Bidirectional wrapper
- Captures context from both past and future time steps
- Best for complex temporal patterns where future context helps prediction

**Rationale**: The hybrid CNN-RNN approach was chosen because CNNs detect local patterns in price sequences while recurrent layers (LSTM/GRU) excel at capturing long-term temporal dependencies. Multiple architecture options allow users to experiment with speed-accuracy tradeoffs.

**Data Preprocessing**: MinMaxScaler normalizes price data to [0,1] range before training, which is essential for LSTM convergence. A sliding window approach creates sequences of `lookback` days (default 60) to predict the next day's closing price.

**Uncertainty Quantification**: The predictor uses Monte Carlo dropout sampling (30 samples by default) during inference to generate probabilistic predictions. This technique keeps dropout active during prediction to approximate Bayesian inference, providing confidence intervals around predictions.

**Alternative Considered**: Simple LSTM-only architecture was considered but rejected in favor of the hybrid CNN-LSTM approach to better capture both local patterns and long-term trends.

### AI Integration Strategy

**OpenAI Integration**: The `CSVCleaner` class includes optional OpenAI integration for intelligent column mapping using Replit's AI Integrations service. This allows the system to automatically identify stock data columns (date, open, high, low, close, volume) from CSV files with non-standard column names.

**Fallback Mechanism**: The system implements a graceful degradation pattern. If AI integration credentials are unavailable, it falls back to rule-based column mapping using common naming variations. This ensures the application remains functional even without AI services.

**Design Decision**: The AI integration is treated as an enhancement rather than a core dependency, following the principle of progressive enhancement. This makes the system more robust and reduces external dependencies.

### Data Storage

**In-Memory Processing**: The application operates entirely in-memory using Pandas DataFrames and NumPy arrays. No persistent database is used. Data flows from CSV upload through processing to visualization and prediction without intermediate storage.

**Model Persistence**: While not explicitly shown in the provided code, TensorFlow/Keras models can be saved and loaded, likely stored as HDF5 files or SavedModel format. The `ModelTrainer` configuration is JSON-serializable for reproducibility.

**Rationale**: For a single-user analytical application, in-memory processing provides simplicity and speed. There's no need for multi-user data sharing or historical analysis aggregation that would justify database overhead.

**Trade-off**: This architecture means users must re-upload data each session, but it eliminates complexity around data persistence, user management, and privacy concerns when handling financial data.

## External Dependencies

### Machine Learning Framework

- **TensorFlow/Keras**: Core deep learning framework for building and training LSTM models. Chosen for its high-level Keras API which simplifies neural network construction while providing flexibility for custom architectures.

### Data Processing Libraries

- **Pandas**: Primary data manipulation library for handling time-series stock data in tabular format
- **NumPy**: Numerical computing for array operations, especially in preparing windowed sequences for LSTM input
- **scikit-learn**: Specifically `MinMaxScaler` for data normalization preprocessing

### Technical Analysis

- **ta (Technical Analysis Library)**: Provides implementations of technical indicators (SMA, EMA, MACD, RSI, Bollinger Bands) for chart visualization. This eliminates the need to implement complex financial calculations manually.

### Visualization

- **Plotly**: Interactive charting library for creating candlestick charts and technical indicator overlays with zoom, pan, and hover capabilities
- **Streamlit**: Web application framework that serves as both the frontend and application server

### AI Services (Optional)

- **OpenAI API**: Used through Replit's AI Integrations service for intelligent CSV column mapping. The integration uses environment variables `AI_INTEGRATIONS_OPENAI_API_KEY` and `AI_INTEGRATIONS_OPENAI_BASE_URL` to connect without requiring user API keys.

**Billing Model**: OpenAI usage is billed to Replit credits rather than requiring separate API key management.

### Data Sources

The current implementation expects CSV file uploads containing historical stock data with columns for date, open, high, low, close, and volume prices. Based on documentation references in attached assets, the system is designed to potentially integrate with:

- **Yahoo Finance API (yfinance)**: For fetching real-time and historical stock data by ticker symbol (referenced for future enhancement)
- This would eliminate manual CSV uploads and enable live predictions on current market data

### Deployment Platform

The application is designed to run on Replit's infrastructure, leveraging:
- Replit's environment variable system for configuration
- Replit's AI Integrations service for accessing OpenAI without separate billing
- Standard Python runtime with pip-installable dependencies