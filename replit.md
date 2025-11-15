# Stock Market AI Predictor

## Overview

This project is a Streamlit-based web application that uses LSTM (Long Short-Term Memory) neural networks to predict stock market prices. The application allows users to upload CSV files containing stock data, visualize historical price movements with technical indicators, train custom machine learning models, and generate price predictions with uncertainty estimates using Monte Carlo dropout sampling.

The system combines data preprocessing, interactive visualization, deep learning model training, and predictive analytics into a cohesive interface for stock market analysis.

## Recent Updates (November 2025)

1. **ML Method Selection System**: Added future-proof dropdown in ML Training tab allowing selection between different ML algorithms (LSTM currently implemented, with GRU, Transformer, and Random Forest as placeholders for future development).

2. **Enhanced Predictions Output**: Predictions now display a clear price range (min-max based on uncertainty), main price target with percentage change, and confidence intervals for better decision-making.

3. **Volume Chart Error Handling**: Implemented graceful degradation when volume data is missing from CSV files - displays informative message instead of crashing.

4. **Streamlit Deprecation Fixes**: Updated all `use_container_width` parameters to new `width='stretch'` syntax for future compatibility.

5. **API Key Management**: Integrated Alpha Vantage API key through Replit Secrets for future live data integration.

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

**Deep Learning Architecture**: The system uses a hybrid CNN-LSTM architecture combining convolutional layers for feature extraction with LSTM layers for temporal sequence learning. The model architecture includes:

- Conv1D layer (64 filters) for pattern recognition in price sequences
- MaxPooling for dimensionality reduction
- Two stacked LSTM layers (128 and 64 units) for capturing long-term dependencies
- Dropout layers (configurable rate, default 0.2) for regularization
- Dense output layer for single-step price prediction

**Rationale**: This hybrid approach was chosen because CNNs can detect local patterns in price sequences while LSTMs excel at capturing long-term temporal dependencies. The architecture is deeper than a simple LSTM to capture hierarchical features in stock price movements.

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