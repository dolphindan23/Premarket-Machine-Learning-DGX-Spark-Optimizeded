# PreMarketML - Stock Market AI Predictor

## Overview
PreMarketML is a Streamlit-based stock market prediction application designed for high-performance, local GPU-accelerated analysis, optimized for NVIDIA DGX Spark GB10. It integrates LSTM neural networks for stock price prediction, leveraging advanced architectures for speed and data privacy. The project aims to provide a comprehensive, local tool for stock market analysis, offering live market data, AI-powered insights, options pricing, multi-agent market analysis, and a credit-based API for mobile and programmatic access.

## User Preferences
Preferred communication style: Simple, everyday language.

## System Architecture

### UI/UX Decisions
The application uses Streamlit for its reactive web interface, supporting dark and light themes. It is organized into 11 main workspaces with sub-tabs and interactive Plotly visualizations, including candlestick charts with technical indicators. `st.session_state` is used for managing application state.

### Technical Implementations
All machine learning tasks, including LSTM/GRU model training, are executed locally on DGX Spark using TensorFlow/Keras. Data preprocessing uses `StandardScaler` or `MinMaxScaler` with a sliding window approach. Multi-agent market analysis is facilitated by local Ollama LLMs through an OpenAI-compatible API. The `utils/dgx_optimizer.py` module optimizes processing for NVIDIA DGX Spark GB10.

Key LSTM improvements include:
- **MCDropout**: Custom Dropout layer for Monte Carlo uncertainty estimation.
- **Conv1D+LSTM+MC Architecture**: New model type with BatchNormalization.
- **Time-Weighted Training**: Exponential decay for recent market data.
- **DGX Spark Batch Optimization**: Automatic batch size selection for 128GB unified memory.

### Feature Specifications
- **Access Control**: Dual authentication (Replit Auth primary, Email/Password fallback) with Free, Premium, and Admin subscription tiers. Premium features are gated. Set `ADMIN_EMAIL` environment variable to auto-grant admin privileges to matching email on registration/login.
- **Stripe Integration**: Secure checkout flow for premium subscriptions, verifying payment status and user email.
- **Data Management**: Live market data from Alpha Vantage and Kaggle datasets, with CSV upload support, auto-refresh, and smart caching. Prediction history stored in SQLite.
- **Prediction System**: Utilizes LSTM/GRU/XGBoost/Random Forest/Ensemble models with Monte Carlo uncertainty.
- **Market Insights**: AI-driven analysis, narrative generation, and technical summaries.
- **Options Lab**: Black-Scholes-Merton pricing, Greeks analysis, and strategy building with optional CuPy acceleration.
- **Batch Lab**: A queue-based system for batch analysis of multiple stocks, with persistence via `batch_jobs.db` and a background worker supporting 6 model types.
- **Batch Lab Scheduler**: Admin-only scheduling system with 4 run templates (daily_top25, daily_debate, hourly_hotlist, weekly_sample). Generates polished PDF/HTML/JSON report packages to `reports/{schedule_name}/{run_key}/{TICKER}/` with deterministic file paths. Includes approval workflow (admin-only `approved_at`/`approved_by` gating), retention controls per template, and stable ZIP bundle export format.
- **Export Bundle System**: Generates versioned ZIP bundles (`bundles/{schedule_name}_{run_key}.zip`) with `manifest.json`, `run_summary.json`, and ticker folders containing `report.json`, `report.html`, `report.pdf`. Bundles are only available for admin-approved runs.
- **Full Report**: Generates investor-friendly PDF/HTML/Markdown reports.
- **Model Registry System**: SQLite-based storage for trained model metadata and versioning.
- **Remote Compute Offloading**: Supports offloading heavy ML workloads to a personal FastAPI backend server.
- **Compute Orchestrator**: Hierarchical compute selection system routing tasks to the best available backend (DGX Spark, Remote GPU Server, Thor Jetson, etc.) based on environment detection.
- **Dual-GPU Batch Processing**: The batch worker supports parallel job distribution across multiple GPUs (e.g., RTX 5060 Ti and RTX A4500).
- **Credit-Based API Service**: FastAPI-based REST API for mobile app backends and programmatic access with JWT/API Key authentication, credit packages, and per-operation credit consumption.

### System Design Choices
The application prioritizes 100% local processing for data privacy and performance. A credit-based API runs alongside the Streamlit app, offering programmatic access to predictions and analyses. The compute orchestrator intelligently manages task distribution across local and remote GPU resources.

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
-   **Dual Ollama Backend**:
    -   **Thor (Jetson)**: Vision models, chart analysis (via `OLLAMA_THOR_URL`).
    -   **GPU Server (x86 RTX A4500)**: Heavy LLMs, multi-agent analysis (via `OLLAMA_GPU_SERV_URL`).
-   **OpenAI API**: Optional intelligent CSV column mapping (via Replit's AI Integrations).

### API Services
-   **Alpha Vantage API**: Real-time and historical stock market data.
-   **Stripe**: Payment processing for subscriptions and credit packages.

### Data Sources
-   **Kaggle**: S&P 500, MAANNG, and NASDAQ datasets.
-   **CSV file uploads**: Manual data import.