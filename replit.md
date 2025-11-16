# Stock Market AI Predictor

## Overview
This project is a Streamlit-based web application designed for stock market prediction using LSTM neural networks. It enables users to upload stock data, visualize historical trends with technical indicators, train custom machine learning models, and generate price predictions with uncertainty estimates. The application integrates data preprocessing, interactive visualization, deep learning, and predictive analytics to provide a comprehensive tool for stock market analysis, focusing on user-uploaded data and potentially external data sources for real-time analysis.

## User Preferences
Preferred communication style: Simple, everyday language.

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

**Deep Learning Architecture**: The system supports hybrid CNN-RNN models including:
- **LSTM**: Features Conv1D, MaxPooling, two stacked LSTM layers, Dropout, and a Dense output layer.
- **GRU**: Similar to LSTM but uses GRU layers for improved computational efficiency.
- **Bidirectional LSTM**: Processes sequences in both directions for enhanced pattern recognition.
These architectures combine CNNs for local pattern detection with recurrent layers for long-term temporal dependencies.

**Data Preprocessing**: `MinMaxScaler` normalizes price data. A sliding window approach creates sequences for LSTM input.

**Uncertainty Quantification**: Monte Carlo dropout sampling generates probabilistic predictions with confidence intervals.

### AI Integration Strategy
The `CSVCleaner` includes optional OpenAI integration via Replit's AI Integrations service for intelligent column mapping in CSV files. This provides automatic identification of stock data columns. If AI credentials are unavailable, the system gracefully falls back to rule-based column mapping, ensuring functionality without external AI services.

### Data Storage
The application primarily operates using in-memory processing with Pandas DataFrames and NumPy arrays. There is no persistent database, simplifying the architecture for single-user analytical use. TensorFlow/Keras models can be saved and loaded for persistence.

## External Dependencies

### Machine Learning Framework
- **TensorFlow/Keras**: Core deep learning framework for building and training LSTM models.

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