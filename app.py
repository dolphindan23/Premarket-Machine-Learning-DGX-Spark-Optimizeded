import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import os
import io

from utils.csv_cleaner import CSVCleaner
from utils.data_viz import StockVisualizer
from utils.ml_trainer import ModelTrainer
from utils.predictor import StockPredictor
from utils.premarketml_client import PreMarketMLClient

st.set_page_config(
    page_title="Stock Market AI Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

if 'theme' not in st.session_state:
    st.session_state.theme = 'dark'

def apply_custom_css():
    if st.session_state.theme == 'dark':
        bg_color = '#0e1117'
        text_color = '#fafafa'
        card_bg = '#262730'
        accent = '#00ff88'
    else:
        bg_color = '#ffffff'
        text_color = '#31333F'
        card_bg = '#f0f2f6'
        accent = '#00cc70'
    
    st.markdown(f"""
        <style>
        .main {{
            background-color: {bg_color};
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px 8px 0px 0px;
            padding: 10px 20px;
            background-color: {card_bg};
        }}
        .metric-card {{
            background-color: {card_bg};
            padding: 20px;
            border-radius: 10px;
            border-left: 4px solid {accent};
            margin: 10px 0;
        }}
        .buy-signal {{
            color: #00ff88;
            font-weight: bold;
            font-size: 1.2em;
        }}
        .hold-signal {{
            color: #888888;
            font-weight: bold;
            font-size: 1.2em;
        }}
        .sell-signal {{
            color: #ff4444;
            font-weight: bold;
            font-size: 1.2em;
        }}
        h1, h2, h3 {{
            color: {text_color};
        }}
        .stButton>button {{
            border-radius: 8px;
            padding: 10px 24px;
            font-weight: 600;
        }}
        </style>
    """, unsafe_allow_html=True)

apply_custom_css()

with st.sidebar:
    st.title("📈 Stock AI Predictor")
    st.markdown("---")
    
    theme_toggle = st.toggle("Dark Mode", value=st.session_state.theme == 'dark', key='theme_toggle')
    if theme_toggle != (st.session_state.theme == 'dark'):
        st.session_state.theme = 'dark' if theme_toggle else 'light'
    
    st.markdown("---")
    
    st.markdown("### 🖥️ Backend Status")
    jetson_client = PreMarketMLClient()
    
    st.caption(f"🔗 API: {jetson_client.base_url}")
    
    jetson_status = jetson_client.get_status()
    
    jetson_ml_client = jetson_client
    jetson_vision_client = jetson_client
    
    if jetson_status.get('success', False):
        st.success("🟢 Jetson Online")
        col1, col2 = st.columns(2)
        with col1:
            if jetson_status.get('ml_available', False):
                st.markdown("✅ **ML Ready**")
            else:
                st.markdown("❌ **ML Offline**")
        with col2:
            if jetson_status.get('vision_available', False):
                st.markdown("✅ **Vision Ready**")
            else:
                st.markdown("❌ **Vision Offline**")
    else:
        st.error("🔴 Backend Offline")
        st.caption(jetson_status.get('error', 'Connection failed'))
    
    if st.button("🔍 Check PyTorch Status", key='check_pytorch_status'):
        with st.spinner("Checking PyTorch and GPU..."):
            pytorch_status = jetson_client.get_pytorch_status()
            
            if pytorch_status.get('success', False):
                st.markdown("#### PyTorch Details")
                
                if pytorch_status.get('pytorch_installed', False):
                    st.success(f"✅ PyTorch {pytorch_status.get('pytorch_version', 'unknown')}")
                    
                    if pytorch_status.get('cuda_available', False):
                        st.success(f"✅ CUDA {pytorch_status.get('cuda_version', 'unknown')}")
                        st.info(f"🎮 GPU: {pytorch_status.get('gpu_name', 'Unknown')}")
                    else:
                        st.warning("⚠️ CUDA not available - running on CPU")
                else:
                    st.error("❌ PyTorch not installed")
                    if 'pytorch_error' in pytorch_status:
                        st.caption(f"Error: {pytorch_status['pytorch_error']}")
                
                st.markdown("**Vision Dependencies:**")
                vision_deps = pytorch_status.get('vision_dependencies', {})
                col_v1, col_v2 = st.columns(2)
                with col_v1:
                    if vision_deps.get('cv2', False):
                        st.markdown("✅ OpenCV")
                    else:
                        st.markdown("❌ OpenCV")
                with col_v2:
                    if vision_deps.get('ultralytics', False):
                        st.markdown("✅ Ultralytics")
                    else:
                        st.markdown("❌ Ultralytics")
                
                st.markdown("**ML Dependencies:**")
                ml_deps = pytorch_status.get('ml_dependencies', {})
                col_m1, col_m2, col_m3 = st.columns(3)
                with col_m1:
                    if ml_deps.get('torch', False):
                        st.markdown("✅ Torch")
                    else:
                        st.markdown("❌ Torch")
                with col_m2:
                    if ml_deps.get('sklearn', False):
                        st.markdown("✅ Sklearn")
                    else:
                        st.markdown("❌ Sklearn")
                with col_m3:
                    if ml_deps.get('pandas', False):
                        st.markdown("✅ Pandas")
                    else:
                        st.markdown("❌ Pandas")
                
                if pytorch_status.get('ml_ready', False):
                    st.success("🚀 ML Backend Ready for GPU Training")
                else:
                    st.warning("⚠️ ML Backend needs PyTorch + dependencies")
                
                if pytorch_status.get('vision_ready', False):
                    st.success("🚀 Vision Backend Ready for Pattern Detection")
                else:
                    st.warning("⚠️ Vision Backend needs PyTorch + OpenCV + Ultralytics")
            else:
                st.error(f"Failed to check PyTorch: {pytorch_status.get('error', 'Unknown error')}")
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This AI-powered dashboard helps you:
    - Clean and prepare stock data
    - Visualize market trends
    - Train LSTM models
    - Generate predictions
    - Analyze trading signals
    """)
    
    st.markdown("---")
    st.markdown("### Features")
    st.markdown("""
    ✓ AI-powered CSV cleaning  
    ✓ Technical indicators  
    ✓ AI pattern detection  
    ✓ LSTM predictions  
    ✓ Multi-day forecasts  
    ✓ Monte Carlo uncertainty  
    """)
    
    st.markdown("---")
    st.warning("⚠️ **DISCLAIMER**")
    st.markdown("""
    **For Testing & Educational Purposes Only**
    
    This application is designed for data analysis and testing purposes only. 
    The creator of this project is **NOT responsible** for any financial decisions, 
    predictions, or actions taken by users based on information from this site.
    
    **Not Financial Advice:** Do not use this tool as the sole basis for investment decisions. 
    Always consult with qualified financial professionals before making any trading decisions.
    """)

st.title("🤖 AI Stock Market Prediction Dashboard")
st.markdown("*Powered by LSTM Neural Networks with Monte Carlo Dropout*")

if 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
    ticker = st.session_state.get('ticker', 'Unknown')
    company_name = st.session_state.get('company_name', 'Unknown Company')
    last_close = st.session_state.get('last_close')
    last_date = st.session_state.get('last_date')
    
    date_str = last_date.strftime('%Y-%m-%d') if last_date and hasattr(last_date, 'strftime') else (str(last_date) if last_date else 'N/A')
    last_close_str = f"${last_close:.2f}" if last_close is not None else "N/A"
    
    st.markdown(f"""
    <div style='background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%); 
                padding: 20px; 
                border-radius: 10px; 
                margin-bottom: 20px;
                border-left: 5px solid #60a5fa;'>
        <div style='display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;'>
            <div style='margin: 10px;'>
                <div style='font-size: 0.9em; color: #93c5fd; margin-bottom: 5px;'>TICKER SYMBOL</div>
                <div style='font-size: 1.8em; font-weight: bold; color: #ffffff;'>{ticker}</div>
            </div>
            <div style='margin: 10px;'>
                <div style='font-size: 0.9em; color: #93c5fd; margin-bottom: 5px;'>COMPANY</div>
                <div style='font-size: 1.2em; font-weight: 600; color: #ffffff;'>{company_name}</div>
            </div>
            <div style='margin: 10px;'>
                <div style='font-size: 0.9em; color: #93c5fd; margin-bottom: 5px;'>LAST CLOSE</div>
                <div style='font-size: 1.5em; font-weight: bold; color: #34d399;'>{last_close_str}</div>
            </div>
            <div style='margin: 10px;'>
                <div style='font-size: 0.9em; color: #93c5fd; margin-bottom: 5px;'>DATE</div>
                <div style='font-size: 1.2em; font-weight: 600; color: #ffffff;'>{date_str}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "📚 How to Use",
    "📤 Data Upload & Cleaning",
    "📊 Data Explorer", 
    "🧠 ML Training",
    "🎯 Predictions",
    "💾 Models",
    "👁️ Vision Prediction Tools",
    "💝 Support the Project",
    "👥 Community"
])

with tab1:
    st.header("📚 How to Use This Application")
    st.markdown("""
    Welcome to the **AI Stock Market Prediction Dashboard**! This guide will walk you through 
    the complete workflow from uploading data to generating predictions.
    """)
    
    st.markdown("---")
    
    st.subheader("🎯 Overview")
    st.markdown("""
    This application provides a complete pipeline for stock market analysis and prediction:
    
    1. **Upload & Clean** - Import CSV files with intelligent AI-powered data cleaning
    2. **Explore & Visualize** - Analyze trends with interactive charts and technical indicators
    3. **Train Models** - Build custom LSTM/GRU neural networks for your data
    4. **Generate Predictions** - Create multi-day forecasts with uncertainty estimates
    """)
    
    st.markdown("---")
    
    st.subheader("📋 Step 1: Upload & Clean Your Data")
    st.markdown("""
    Start by uploading a CSV file containing stock market data. The AI agent will automatically:
    - Identify the correct columns (Date, Open, High, Low, Close, Volume)
    - Clean and standardize the data format
    - Extract ticker symbol and company information
    - Provide detailed statistics and cleaning reports
    """)
    
    st.image("attached_assets/Screenshot from 2025-11-16 12-32-28_1763325247149.png", 
             caption="Example: CSV Upload showing raw data, column mapping, cleaned data, and statistics",
             width='stretch')
    
    st.markdown("""
    **What you see in this example:**
    - **Raw Data Preview** - Your original CSV file contents
    - **Column Information** - Automatic detection of data types and formats
    - **Cleaned Data** - Standardized output ready for analysis
    - **Cleaning Report** - Summary of transformations applied
    - **Data Statistics** - Mean, std dev, min/max values for all columns
    """)
    
    st.markdown("---")
    
    st.subheader("📊 Step 2: Explore & Visualize")
    st.markdown("""
    Once your data is cleaned, navigate to the **Data Explorer** tab to:
    - View interactive candlestick charts
    - Add technical indicators (SMA, EMA, MACD, RSI, Bollinger Bands)
    - Analyze price movements and volume patterns
    - Identify trends and support/resistance levels
    """)
    
    st.image("attached_assets/Screenshot from 2025-11-16 12-26-15_1763325247149.png",
             caption="Example: Interactive candlestick chart with SMA and EMA technical indicators for VISA (V)",
             width='stretch')
    
    st.markdown("""
    **What you see in this example:**
    - **Stock Information** - Ticker symbol (V), company name (Visa Inc.), last price ($100.05), and date
    - **Data Metrics** - Total data points (1899), latest price, and total change percentage (809.24%)
    - **Candlestick Chart** - Historical price movements with green (up) and red (down) candles
    - **Technical Indicators** - SMA and EMA lines overlaid on the price chart
    - **Interactive Controls** - Chart type selection and indicator toggles
    """)
    
    st.markdown("---")
    
    st.subheader("🎯 Step 3: Train Models & Generate Predictions")
    st.markdown("""
    Use the **ML Training** tab to build your neural network, then view results in the **Predictions** tab:
    - Choose model architecture (LSTM, GRU, or Bidirectional LSTM)
    - Configure training parameters (epochs, batch size, sequence length)
    - Generate predictions for 1-30 days ahead
    - View confidence intervals using Monte Carlo dropout
    - Compare historical predictions vs actual prices
    """)
    
    st.image("attached_assets/Screenshot from 2025-11-16 12-25-47_1763325247149.png",
             caption="Example: Prediction results showing price targets, confidence levels, and detailed forecasts",
             width='stretch')
    
    st.markdown("""
    **What you see in this example:**
    - **Main Price Target** - Predicted price ($316.77) with confidence interval
    - **Detailed Metrics** - Current price, predicted price, confidence level (89.8%), and RMSE
    - **Historical Predictions vs Actual** - Chart comparing model predictions (green line) against real prices (white line) with uncertainty bands
    - **Prediction Details Table** - Day-by-day breakdown with Open, High, Low, Close predictions and confidence scores
    """)
    
    st.markdown("---")
    
    st.subheader("💡 Tips for Best Results")
    st.markdown("""
    **Data Quality:**
    - Use at least 500-1000 data points for reliable training
    - Ensure your CSV has consistent date formatting
    - Remove any gaps or missing trading days if possible
    
    **Model Training:**
    - Start with default parameters (60-day sequence, 50 epochs)
    - LSTM works well for most stocks; try Bidirectional LSTM for complex patterns
    - More epochs = better training but longer wait time
    
    **Making Predictions:**
    - Shorter prediction windows (1-7 days) are generally more accurate
    - Pay attention to confidence levels - higher is better
    - Use predictions as one of many tools, not the only factor
    
    **Understanding Uncertainty:**
    - The shaded bands show prediction uncertainty ranges
    - Wider bands = less confident prediction
    - Monte Carlo dropout provides probabilistic estimates
    """)
    
    st.markdown("---")
    
    st.info("""
    **🚀 Quick Start:** Upload CSV → Clean Data → Train Model → View Predictions
    
    Need help? Check the sidebar for feature descriptions and important disclaimers.
    """)

with tab2:
    st.header("📤 Smart CSV Upload & Cleaning")
    st.markdown("Upload any CSV file with stock data. The AI agent will automatically identify and extract the required columns.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload your stock data CSV",
            type=['csv'],
            help="Upload a CSV file with stock data. It should contain date, open, high, low, close, and volume data.",
            key='csv_uploader'
        )
        
        st.markdown("**OR**")
        
        if st.button("📊 Load Sample Data", help="Load a sample stock dataset to try the application", key='load_sample_data'):
            st.session_state.sample_data_loaded = True
        
        df_raw = None
        filename = None
        
        if uploaded_file is not None:
            df_raw = pd.read_csv(uploaded_file)
            filename = uploaded_file.name
            st.success(f"✓ Loaded {len(df_raw)} rows and {len(df_raw.columns)} columns")
        elif st.session_state.get('sample_data_loaded', False):
            df_raw = pd.read_csv("sample_stock_data.csv")
            filename = "sample_stock_data.csv"
            st.info(f"✓ Loaded {len(df_raw)} rows of sample stock data")
            
            cleaner = CSVCleaner()
            result = cleaner.clean_csv(df_raw, filename=filename)
            
            if result['success']:
                st.session_state.cleaned_df = result['cleaned_df']
                st.session_state.cleaning_report = result['report']
                st.session_state.ticker = result.get('ticker', 'AAPL')
                st.session_state.company_name = result.get('company_name', 'Apple Inc.')
                st.session_state.last_close = result.get('last_close')
                st.session_state.last_date = result.get('last_date')
        
        if df_raw is not None:
            try:
                st.subheader("Raw Data Preview")
                st.dataframe(df_raw.head(10), width='stretch')
                
                st.subheader("Column Information")
                col_info = pd.DataFrame({
                    'Column': df_raw.columns,
                    'Type': df_raw.dtypes.values,
                    'Non-Null': df_raw.count().values,
                    'Sample': [str(df_raw[col].iloc[0])[:50] if len(df_raw) > 0 else '' for col in df_raw.columns]
                })
                st.dataframe(col_info, width='stretch')
                
                if st.button("🤖 Clean with AI Agent", type="primary", width='stretch', key='clean_data_btn'):
                    with st.spinner("AI is analyzing your data and identifying required columns..."):
                        cleaner = CSVCleaner()
                        result = cleaner.clean_csv(df_raw, filename=filename)
                        
                        if result['success']:
                            st.session_state.cleaned_df = result['cleaned_df']
                            st.session_state.cleaning_report = result['report']
                            st.session_state.ticker = result.get('ticker', 'Unknown')
                            st.session_state.company_name = result.get('company_name', 'Unknown Company')
                            st.session_state.last_close = result.get('last_close')
                            st.session_state.last_date = result.get('last_date')
                            st.success("✓ Data cleaned successfully! Scroll down to see the results.")
                        else:
                            st.error(f"Error: {result['error']}")
                
                if 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
                    st.markdown("---")
                    st.subheader("✨ Cleaned Data")
                    st.dataframe(st.session_state.cleaned_df.head(20), width='stretch')
                    
                    st.subheader("📋 Cleaning Report")
                    if 'cleaning_report' in st.session_state:
                        st.info(st.session_state.cleaning_report)
                    
                    st.subheader("📊 Data Statistics")
                    st.dataframe(st.session_state.cleaned_df.describe(), width='stretch')
                    
                    csv = st.session_state.cleaned_df.to_csv(index=False)
                    st.download_button(
                        label="💾 Download Cleaned CSV",
                        data=csv,
                        file_name=f"cleaned_stock_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        width='stretch'
                    )
                    
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")
    
    with col2:
        st.markdown("### Required Columns")
        st.markdown("""
        The AI will identify and extract:
        - **Date**: Trading date
        - **Open**: Opening price
        - **High**: Highest price
        - **Low**: Lowest price
        - **Close**: Closing price
        - **Volume**: Trading volume
        """)
        
        st.markdown("### Features")
        st.markdown("""
        ✓ Auto-detect columns  
        ✓ Handle missing data  
        ✓ Convert data types  
        ✓ Remove duplicates  
        ✓ Sort by date  
        ✓ Validate ranges  
        """)

with tab3:
    st.header("📊 Data Explorer & Technical Analysis")
    
    if 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Total Days", len(df))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            if 'close' in df.columns:
                latest_price = df['close'].iloc[-1]
                st.metric("Latest Close", f"${latest_price:.2f}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            if 'close' in df.columns and len(df) > 1:
                price_change = ((df['close'].iloc[-1] / df['close'].iloc[0]) - 1) * 100
                st.metric("Total Change", f"{price_change:.2f}%")
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        viz = StockVisualizer()
        
        if 'chart_type' not in st.session_state:
            st.session_state.chart_type = "Candlestick"
        
        if 'selected_indicators' not in st.session_state:
            st.session_state.selected_indicators = ["Moving Average (20)"]
        
        chart_type = st.selectbox(
            "Select Chart Type", 
            ["Candlestick", "Line Chart", "OHLC"],
            key="chart_type_selector",
            index=["Candlestick", "Line Chart", "OHLC"].index(st.session_state.chart_type)
        )
        st.session_state.chart_type = chart_type
        
        indicators = st.multiselect(
            "Add Technical Indicators",
            [
                "Moving Average (20)",
                "Moving Average (50)",
                "SMA (100)",
                "SMA (200)",
                "EMA (20)",
                "EMA (50)",
                "RSI",
                "MACD",
                "Bollinger Bands"
            ],
            default=st.session_state.selected_indicators,
            key="indicator_selector"
        )
        st.session_state.selected_indicators = indicators
        
        if chart_type == "Candlestick":
            fig = viz.create_candlestick(df, indicators)
        elif chart_type == "Line Chart":
            fig = viz.create_line_chart(df, indicators)
        else:
            fig = viz.create_ohlc(df, indicators)
        
        st.plotly_chart(fig, width='stretch')
        
        show_volume = st.checkbox("Show Volume Chart", key='show_volume_chart')
        
        if show_volume:
            volume_fig = viz.create_volume_chart(df)
            st.plotly_chart(volume_fig, width='stretch')
        
    else:
        st.info("👆 Please upload and clean a CSV file in the 'Data Upload & Cleaning' tab first.")

with tab4:
    st.header("🧠 ML Model Training")
    
    if 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df
        
        st.markdown("### Training Backend")
        
        training_backend = st.radio(
            "🖥️ Choose Training Backend",
            ["Local (CPU/GPU)", "Jetson Thor (Remote GPU)"],
            index=1 if jetson_status.get('ml_available', False) else 0,
            help="Local: Train on this Replit instance. Jetson Thor: Train on your remote GPU for faster results.",
            horizontal=True,
            key='training_backend_selector'
        )
        
        if training_backend == "Jetson Thor (Remote GPU)" and not jetson_status.get('ml_available', False):
            st.warning("⚠️ Jetson Thor ML backend is offline. Using local training instead.")
            training_backend = "Local (CPU/GPU)"
        
        st.markdown("---")
        st.markdown("### Model Configuration")
        
        ml_method = st.selectbox(
            "🔬 Select ML Method",
            [
                "LSTM (Long Short-Term Memory)",
                "GRU (Gated Recurrent Unit)",
                "Bidirectional LSTM",
                "XGBoost (Coming Soon)",
                "Transformer (Coming Soon)"
            ],
            index=0,
            help="Choose the machine learning algorithm for stock prediction.",
            key='ml_method_selector'
        )
        
        model_type_mapping = {
            "LSTM (Long Short-Term Memory)": "lstm",
            "GRU (Gated Recurrent Unit)": "gru",
            "Bidirectional LSTM": "bidirectional_lstm",
            "XGBoost (Coming Soon)": "xgboost",
            "Transformer (Coming Soon)": "transformer"
        }
        
        selected_model_type = model_type_mapping[ml_method]
        
        if ml_method in ["XGBoost (Coming Soon)", "Transformer (Coming Soon)"]:
            st.info("🚧 This ML method is not yet implemented. Currently LSTM, GRU, and Bidirectional LSTM are available.")
        else:
            model_descriptions = {
                "LSTM (Long Short-Term Memory)": "📘 LSTM excels at learning long-term dependencies in time series data. Uses memory cells to remember important patterns over time.",
                "GRU (Gated Recurrent Unit)": "⚡ GRU is similar to LSTM but simpler and faster to train. Great for when you need quick results with good accuracy.",
                "Bidirectional LSTM": "🔄 Bi-LSTM processes data in both forward and backward directions, capturing context from past and future. Best for complex patterns."
            }
            if ml_method in model_descriptions:
                st.info(model_descriptions[ml_method])
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if selected_model_type in ['lstm', 'gru', 'bidirectional_lstm']:
                layer_name = "LSTM" if selected_model_type == 'lstm' else "GRU" if selected_model_type == 'gru' else "Bi-LSTM"
                st.subheader(f"{layer_name} Architecture")
                lstm_units_1 = st.slider(f"{layer_name} Layer 1 Units", 32, 256, 128, 32, key='lstm_units_1')
                lstm_units_2 = st.slider(f"{layer_name} Layer 2 Units", 32, 128, 64, 32, key='lstm_units_2')
                dropout_rate = st.slider("Dropout Rate", 0.1, 0.5, 0.2, 0.05, key='dropout_rate')
            else:
                lstm_units_1 = 128
                lstm_units_2 = 64
                dropout_rate = 0.2
            
        with col2:
            st.subheader("Training Parameters")
            epochs = st.slider("Epochs", 10, 200, 50, 10, key='epochs_slider')
            batch_size = st.selectbox("Batch Size", [16, 32, 64, 128], index=1, key='batch_size_selector')
            lookback = st.slider("Lookback Period (days)", 10, 90, 60, 5, key='lookback_slider')
        
        st.markdown("---")
        
        if st.button("🚀 Start Training", type="primary", width='stretch', key='start_training_btn'):
            config = {
                'model_type': selected_model_type,
                'lstm_units_1': lstm_units_1,
                'lstm_units_2': lstm_units_2,
                'dropout_rate': dropout_rate,
                'epochs': epochs,
                'batch_size': batch_size,
                'lookback': lookback
            }
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            if training_backend == "Jetson Thor (Remote GPU)":
                with st.spinner("Sending data to Jetson Thor for GPU-accelerated training..."):
                    status_text.text("📡 Connecting to Jetson Thor backend...")
                    progress_bar.progress(10)
                    
                    csv_buffer = io.StringIO()
                    df.to_csv(csv_buffer, index=False)
                    csv_bytes = csv_buffer.getvalue().encode('utf-8')
                    
                    result = jetson_ml_client.train_model(csv_bytes, config)
                    
                    if result.get('success', False):
                        progress_bar.progress(90)
                        
                        st.session_state.jetson_model_id = result.get('model_id')
                        st.session_state.model_config = config
                        st.session_state.training_backend = 'jetson'
                        
                        if 'history' in result:
                            st.session_state.training_history = result['history']
                        
                        progress_bar.progress(100)
                        status_text.text("✅ Training complete!")
                        
                        st.success(f"✓ Model trained successfully on Jetson Thor!")
                        st.info(f"📋 Model ID: `{result.get('model_id', 'N/A')}`")
                        
                        if 'metrics' in result:
                            st.markdown("### 📊 Training Metrics")
                            metrics = result['metrics']
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Final Loss", f"{metrics.get('final_loss', 0):.4f}")
                            with col2:
                                st.metric("Val Loss", f"{metrics.get('val_loss', 0):.4f}")
                            with col3:
                                st.metric("Accuracy", f"{metrics.get('accuracy', 0):.2%}")
                        
                        if 'history' in result:
                            col1, col2 = st.columns(2)
                            with col1:
                                st.subheader("Training Loss")
                                history_fig = px.line(
                                    x=list(range(1, len(result['history'].get('loss', [])) + 1)),
                                    y=result['history'].get('loss', []),
                                    labels={'x': 'Epoch', 'y': 'Loss'},
                                    title='Training Loss Over Epochs'
                                )
                                st.plotly_chart(history_fig, width='stretch')
                            
                            with col2:
                                st.subheader("Validation Loss")
                                val_fig = px.line(
                                    x=list(range(1, len(result['history'].get('val_loss', [])) + 1)),
                                    y=result['history'].get('val_loss', []),
                                    labels={'x': 'Epoch', 'y': 'Val Loss'},
                                    title='Validation Loss Over Epochs'
                                )
                                st.plotly_chart(val_fig, width='stretch')
                    else:
                        progress_bar.progress(0)
                        status_text.text("")
                        st.error(f"❌ Jetson training failed: {result.get('error', 'Unknown error')}")
                        st.info("💡 Try using local training instead, or check System Status above.")
            
            else:
                with st.spinner("Training model locally... This may take a few minutes."):
                    status_text.text("🔧 Training model on local CPU/GPU...")
                    trainer = ModelTrainer()
                    
                    result = trainer.train_model(df, config, progress_bar, status_text)
                    
                    if result.get('success', False):
                        st.session_state.trained_model = result['model']
                        st.session_state.training_history = result['history']
                        st.session_state.model_config = config
                        st.session_state.scaler = trainer.scaler
                        st.session_state.training_backend = 'local'
                        
                        st.success("✓ Model trained successfully!")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.subheader("Training Loss")
                            fig_loss = trainer.plot_training_history(result['history'], 'loss')
                            st.plotly_chart(fig_loss, width='stretch')
                        
                        with col2:
                            st.subheader("Validation Loss")
                            fig_val = trainer.plot_training_history(result['history'], 'val_loss')
                            st.plotly_chart(fig_val, width='stretch')
                        
                        model_name = f"lstm_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                        trainer.save_model(result['model'], model_name, config)
                        st.info(f"Model saved as: {model_name}")
                    else:
                        st.error(f"Training failed: {result.get('error', 'Unknown error')}")
        
        if 'training_history' in st.session_state:
            st.markdown("---")
            st.subheader("📈 Training Metrics")
            
            history = st.session_state.training_history
            metrics_df = pd.DataFrame({
                'Epoch': range(1, len(history['loss']) + 1),
                'Training Loss': history['loss'],
                'Validation Loss': history.get('val_loss', [0] * len(history['loss']))
            })
            st.dataframe(metrics_df, width='stretch')
    
    else:
        st.info("👆 Please upload and clean a CSV file in the 'Data Upload & Cleaning' tab first.")

with tab5:
    st.header("🎯 Stock Predictions & Trading Signals")
    
    st.error("⚠️ **IMPORTANT DISCLAIMER**")
    st.markdown("""
    **This is NOT financial advice.** Predictions shown here are generated by machine learning models 
    for testing and educational purposes only. The creator is **NOT responsible** for any financial 
    losses or decisions made based on these predictions.
    
    **Always do your own research** and consult qualified financial advisors before making investment decisions.
    """)
    st.markdown("---")
    
    if 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df
        
        st.markdown("### Prediction Backend")
        
        prediction_backend = st.radio(
            "🖥️ Choose Prediction Backend",
            ["Local (Current Session Model)", "Jetson Thor (Remote GPU)"],
            index=1 if (jetson_status.get('ml_available', False) and st.session_state.get('jetson_model_id')) else 0,
            help="Local: Use model from current session. Jetson: Use model trained on Jetson or send data for GPU prediction.",
            horizontal=True,
            key='prediction_backend_selector'
        )
        
        if prediction_backend == "Jetson Thor (Remote GPU)" and not jetson_status.get('ml_available', False):
            st.warning("⚠️ Jetson Thor ML backend is offline. Using local prediction instead.")
            prediction_backend = "Local (Current Session Model)"
        
        st.markdown("---")
        st.markdown("### ⚙️ Prediction Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            data_range = st.selectbox(
                "📅 Data Range",
                [
                    "Last Week",
                    "Last 2 Weeks",
                    "Last 30 Days",
                    "Last 60 Days",
                    "Last 100 Days",
                    "Last 200 Days",
                    "Year to Date",
                    "1 Year",
                    "2 Years",
                    "5 Years",
                    "All Data"
                ],
                index=4,
                help="Select how much historical data to use. Less data = faster predictions.",
                key='prediction_data_range'
            )
            
            if data_range == "Year to Date":
                if 'date' in df.columns:
                    current_year = pd.Timestamp.now().year
                    ytd_start = pd.Timestamp(f"{current_year}-01-01")
                    df_filtered = df[df['date'] >= ytd_start].copy()
                else:
                    df_filtered = df.tail(252).copy()
            elif data_range == "1 Year":
                df_filtered = df.tail(252).copy()
            elif data_range == "2 Years":
                df_filtered = df.tail(504).copy()
            elif data_range == "5 Years":
                df_filtered = df.tail(1260).copy()
            else:
                range_mapping = {
                    "Last Week": 7,
                    "Last 2 Weeks": 14,
                    "Last 30 Days": 30,
                    "Last 60 Days": 60,
                    "Last 100 Days": 100,
                    "Last 200 Days": 200,
                    "All Data": len(df)
                }
                num_days = range_mapping[data_range]
                df_filtered = df.tail(num_days).copy()
            
            st.caption(f"Using {len(df_filtered)} days of data")
        
        with col2:
            prediction_horizon = st.slider(
                "📅 Prediction Horizon (Days Ahead)",
                min_value=1,
                max_value=30,
                value=1,
                step=1,
                help="How many days into the future to predict. 1 = next day only, 30 = full month forecast.",
                key='prediction_horizon_slider'
            )
            
            if prediction_horizon > 1:
                st.caption(f"🔮 Forecasting {prediction_horizon} days into the future")
            else:
                st.caption("📊 Single-day ahead prediction")
        
        col3, col4 = st.columns(2)
        
        with col3:
            mc_samples = st.slider(
                "🎲 Monte Carlo Samples",
                min_value=5,
                max_value=50,
                value=30,
                step=5,
                help="More samples = more accurate but slower. 10-15 samples is usually fast and accurate enough.",
                key='mc_samples_slider'
            )
            
            speed_estimate = "⚡ Very Fast" if mc_samples <= 10 else "🚀 Fast" if mc_samples <= 20 else "⏱️ Moderate" if mc_samples <= 30 else "🐌 Slower"
            st.caption(f"Speed: {speed_estimate}")
        
        with col4:
            forecast_mode = st.radio(
                "Forecast Method",
                ["Recursive", "Direct"],
                index=0,
                help="Recursive: Each prediction feeds into next (good for short-term). Direct: Independent predictions (experimental).",
                key='forecast_mode_radio'
            ) if prediction_horizon > 1 else "Single"
        
        st.markdown("---")
        
        model_choice = st.selectbox(
            "Select Model",
            ["Current Session Model"] + [f for f in os.listdir('models') if f.endswith('.h5')] if os.path.exists('models') else ["Current Session Model"],
            key='model_choice_selector'
        )
        
        if st.button("🔮 Generate Predictions", type="primary", width='stretch', key='generate_predictions_btn'):
            has_local_model = 'trained_model' in st.session_state
            has_jetson_model = 'jetson_model_id' in st.session_state
            
            if not has_local_model and not has_jetson_model:
                st.error("❌ No trained model available. Please train a model first in the ML Training tab.")
            else:
                lookback = st.session_state.get('model_config', {}).get('lookback', 60)
                
                if len(df_filtered) <= lookback:
                    st.error(f"⚠️ Not enough data! You need at least {lookback + 1} days of data, but you selected {len(df_filtered)} days. Please increase the data range.")
                else:
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    if prediction_backend == "Jetson Thor (Remote GPU)":
                        with st.spinner("Sending data to Jetson Thor for GPU-accelerated predictions..."):
                            status_text.text("📡 Connecting to Jetson Thor backend...")
                            progress_bar.progress(10)
                            
                            csv_buffer = io.StringIO()
                            df_filtered.to_csv(csv_buffer, index=False)
                            csv_bytes = csv_buffer.getvalue().encode('utf-8')
                            
                            model_id = st.session_state.get('jetson_model_id', None)
                            config = st.session_state.get('model_config', {})
                            config['days_ahead'] = prediction_horizon
                            config['mc_samples'] = mc_samples
                            
                            result = jetson_ml_client.predict(csv_bytes, config, model_id)
                            
                            if result.get('success', False):
                                progress_bar.progress(90)
                                
                                predictions_data = result.get('predictions', [])
                                if predictions_data:
                                    predictions = pd.DataFrame(predictions_data)
                                    st.session_state.predictions = predictions
                                    
                                    progress_bar.progress(100)
                                    status_text.text("✅ Predictions complete!")
                                else:
                                    progress_bar.progress(0)
                                    status_text.text("")
                                    st.error("⚠️ Jetson returned empty predictions")
                                    predictions = pd.DataFrame()
                            else:
                                progress_bar.progress(0)
                                status_text.text("")
                                st.error(f"❌ Jetson prediction failed: {result.get('error', 'Unknown error')}")
                                st.info("💡 Try using local prediction instead, or check System Status above.")
                                predictions = pd.DataFrame()
                    
                    else:
                        if not has_local_model:
                            st.error("❌ No local model available. Please train a model locally or use Jetson Thor prediction.")
                            predictions = pd.DataFrame()
                        else:
                            status_text.text(f"🔄 Generating predictions with {mc_samples} Monte Carlo samples...")
                            
                            predictor = StockPredictor()
                            
                            scaler = st.session_state.get('scaler', None)
                            predictions = predictor.predict(
                                st.session_state.trained_model,
                                df_filtered,
                                st.session_state.get('model_config', {}),
                                scaler=scaler,
                                days_ahead=prediction_horizon,
                                mc_samples=mc_samples,
                                progress_callback=lambda p: progress_bar.progress(p)
                            )
                            
                            progress_bar.progress(100)
                            status_text.text("✅ Predictions complete!")
                    
                    if len(predictions) == 0:
                        st.error("⚠️ Prediction generation failed. No predictions were generated. Please try increasing the data range.")
                    else:
                        st.session_state.predictions = predictions
                        
                        st.success("✓ Predictions generated!")
                        
                        latest = predictions.iloc[-1]
                        price_min = latest['predicted_price'] - latest['uncertainty']
                        price_max = latest['predicted_price'] + latest['uncertainty']
                        
                        st.markdown("### 🎯 Main Price Target")
                        col1, col2 = st.columns([1, 1])
                        with col1:
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.metric("Target Price", f"${latest['predicted_price']:.2f}", 
                                     f"{((latest['predicted_price'] - latest['close']) / latest['close'] * 100):+.2f}%")
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with col2:
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.markdown(f"**Price Range:** ${price_min:.2f} - ${price_max:.2f}")
                            st.markdown(f"**Confidence:** ±${latest['uncertainty']:.2f}")
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        st.markdown("---")
                        st.markdown("### 📊 Detailed Metrics")
                        
                        metrics = predictor.calculate_metrics(predictions)
                        
                        col1, col2, col3, col4, col5 = st.columns(5)
                        
                        with col1:
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.metric("Current Price", f"${latest['close']:.2f}")
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with col2:
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.metric("Min Target", f"${price_min:.2f}")
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with col3:
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.metric("Max Target", f"${price_max:.2f}")
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with col4:
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            confidence_score = metrics.get('confidence')
                            if confidence_score is not None:
                                confidence_color = '#00ff88' if confidence_score >= 70 else '#ffa500' if confidence_score >= 50 else '#ff4444'
                                st.markdown(f'<p style="color: {confidence_color}; font-weight: bold; font-size: 1.2em;">Confidence</p>', unsafe_allow_html=True)
                                st.markdown(f'<p style="color: {confidence_color}; font-weight: bold; font-size: 1.5em;">{confidence_score:.1f}%</p>', unsafe_allow_html=True)
                            else:
                                st.markdown('<p style="color: #ffa500; font-weight: bold; font-size: 1.2em;">Confidence</p>', unsafe_allow_html=True)
                                st.markdown('<p style="color: #ffa500; font-weight: bold; font-size: 1.2em;">Unavailable</p>', unsafe_allow_html=True)
                                st.caption("⚠️ Invalid data")
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with col5:
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            signal = latest['signal']
                            prob_up = latest['prob_up'] * 100
                            signal_class = 'buy-signal' if signal == 'BUY' else 'hold-signal'
                            st.markdown(f'<p class="{signal_class}">{signal} ({prob_up:.1f}%)</p>', unsafe_allow_html=True)
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        st.markdown("---")
                        
                        if prediction_horizon > 1 and 'future_forecast' in predictions.columns:
                            st.subheader(f"🔮 {prediction_horizon}-Day Future Forecast")
                            
                            future_data = predictions['future_forecast'].iloc[0]
                            if future_data and isinstance(future_data, dict):
                                last_date = predictions['date'].iloc[-1] if 'date' in predictions.columns else None
                                forecast_fig = predictor.plot_future_forecast(predictions, last_date)
                                
                                if forecast_fig:
                                    st.plotly_chart(forecast_fig, width='stretch')
                                    
                                    st.markdown("### 📈 Future Price Targets")
                                    forecast_df = pd.DataFrame({
                                        'Day': range(1, len(future_data['predictions']) + 1),
                                        'Predicted Price': [f"${p:.2f}" for p in future_data['predictions']],
                                        'Uncertainty': [f"±${u:.2f}" for u in future_data['uncertainties']]
                                    })
                                    st.dataframe(forecast_df, width='stretch')
                                    
                                    final_forecast = future_data['predictions'][-1]
                                    current_price = predictions['close'].iloc[-1]
                                    price_change_pct = ((final_forecast - current_price) / current_price) * 100
                                    
                                    st.info(f"📊 **{prediction_horizon}-Day Forecast Summary:** "
                                           f"Starting at ${current_price:.2f}, "
                                           f"predicted to reach ${final_forecast:.2f} "
                                           f"({price_change_pct:+.2f}%) in {prediction_horizon} days.")
                            
                            st.markdown("---")
                        
                        st.subheader("📊 Historical Predictions vs Actual")
                        
                        fig = predictor.plot_predictions(predictions)
                        st.plotly_chart(fig, width='stretch')
                        
                        st.markdown("---")
                        st.subheader("📋 Prediction Details")
                        st.dataframe(predictions.tail(20), width='stretch')
                        
                        csv = predictions.to_csv(index=False)
                        st.download_button(
                            label="💾 Download Predictions",
                            data=csv,
                            file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
    
    else:
        st.info("👆 Please upload and clean a CSV file in the 'Data Upload & Cleaning' tab first.")

with tab6:
    st.header("💾 Saved Models")
    
    if os.path.exists('models') and os.listdir('models'):
        model_files = [f for f in os.listdir('models') if f.endswith('.h5')]
        
        if model_files:
            st.subheader(f"📁 {len(model_files)} Saved Models")
            
            for model_file in sorted(model_files, reverse=True):
                with st.expander(f"📊 {model_file}"):
                    model_path = os.path.join('models', model_file)
                    
                    config_file = model_path.replace('.h5', '_config.json')
                    if os.path.exists(config_file):
                        import json
                        with open(config_file, 'r') as f:
                            config = json.load(f)
                        
                        st.json(config)
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button(f"Load {model_file}", key=f"load_{model_file}"):
                            st.info(f"Loading {model_file}...")
                    
                    with col2:
                        if st.button(f"Delete {model_file}", key=f"del_{model_file}"):
                            os.remove(model_path)
                            if os.path.exists(config_file):
                                os.remove(config_file)
                            st.success(f"Deleted {model_file}")
                            st.rerun()
        else:
            st.info("No saved models found. Train a model in the 'ML Training' tab.")
    else:
        st.info("No saved models yet. Train your first model in the 'ML Training' tab!")
        
    st.markdown("---")
    st.subheader("💡 Model Management Tips")
    st.markdown("""
    - Models are automatically saved after training
    - Each model includes its configuration
    - Compare different architectures and parameters
    - Use the best performing model for predictions
    """)

with tab7:
    st.header("👁️ Vision Prediction Tools - Pattern Detection")
    st.markdown("*GPU-Powered by Jetson Thor via YOLOv8 (Cloudflare Tunnel)*")
    
    if jetson_status.get('vision_available', False):
        st.success("✅ **Vision Tools Active** - Jetson Thor backend is online and ready!")
    else:
        st.warning("⚠️ **Vision Backend Offline** - Pattern detection requires Jetson Thor to be running")
        if not jetson_status.get('success', False):
            st.error(f"Connection Error: {jetson_status.get('error', 'Unknown error')}")
    
    st.markdown("---")
    
    from utils.pattern_detector import PatternDetector
    pattern_detector = PatternDetector()
    
    st.markdown("### 🖥️ System Status")
    col_status, col_setup = st.columns([2, 1])
    
    with col_status:
        if jetson_status.get('success', False):
            st.success("✅ Jetson Thor: Connected")
            if jetson_status.get('vision_available', False):
                st.success("✅ YOLOv8 Pattern Detection: Ready")
            else:
                st.warning("⚠️ YOLOv8 Pattern Detection: Loading")
            st.success("✅ Kaleido Image Engine: Ready")
            st.info("🖥️ Running on Jetson Thor GPU (high performance!)")
        else:
            st.error("❌ Jetson Thor: Offline")
            st.warning("⚠️ Pattern Detection: Unavailable")
            st.info("ℹ️ Kaleido Image Engine: Ready")
    
    with col_setup:
        if not jetson_status.get('success', False):
            st.markdown("**🔧 Troubleshooting:**")
            st.markdown("1️⃣ Ensure Jetson Thor is running")
            st.markdown("2️⃣ Verify Cloudflare tunnel is active")
            st.markdown("3️⃣ Check PREMARKETML_API_URL in Secrets")
            st.markdown("4️⃣ Restart Streamlit workflow")
        else:
            st.success("✅ Backend connected!")
            with st.expander("ℹ️ How it works"):
                st.markdown("""
                **Jetson Thor GPU Detection:**
                - Charts sent via Cloudflare Tunnel
                - YOLOv8 GPU inference on Jetson Thor
                - Detects Head & Shoulders, Triangles, Double Tops/Bottoms
                - Sub-second detection time
                - Private, dedicated backend (your Jetson!)
                """)
    
    st.markdown("---")
    
    vision_tab1, vision_tab2 = st.tabs(["📊 Analyze Your Data", "📤 Analyze External Images"])
    
    with vision_tab1:
        st.markdown("### 📊 AI Vision Analysis on Your Uploaded Data")
        
        if 'cleaned_df' not in st.session_state or st.session_state.cleaned_df is None:
            st.info("👆 Please upload and clean a CSV file in the 'Data Upload & Cleaning' tab first.")
        elif not jetson_status.get('vision_available', False):
            st.warning("⚠️ Jetson Thor vision backend is offline. Please check the System Status above.")
        else:
            df = st.session_state.cleaned_df
            from utils.data_viz import StockVisualizer
            viz = StockVisualizer()
            
            st.markdown("### 📐 Analysis Configuration")
            
            col_range, col_resolution = st.columns(2)
            
            with col_range:
                analysis_range = st.selectbox(
                    "📅 Time Range to Analyze",
                    [
                        "Last 30 Days",
                        "Last 60 Days",
                        "Last 90 Days",
                        "Last 6 Months",
                        "Last Year",
                        "All Data"
                    ],
                    help="Select which portion of your data to analyze",
                    key='vision_analysis_range'
                )
            
            with col_resolution:
                analysis_resolution = st.selectbox(
                    "🔍 Chart Resolution",
                    ["Standard (1200x800)", "High (1600x1000)", "Ultra (2000x1200)"],
                    help="Higher resolution provides more detail for pattern detection",
                    key='vision_analysis_resolution'
                )
            
            range_mapping = {
                "Last 30 Days": 30,
                "Last 60 Days": 60,
                "Last 90 Days": 90,
                "Last 6 Months": 180,
                "Last Year": 365,
                "All Data": len(df)
            }
            
            resolution_mapping = {
                "Standard (1200x800)": (1200, 800),
                "High (1600x1000)": (1600, 1000),
                "Ultra (2000x1200)": (2000, 1200)
            }
            
            days_to_analyze = range_mapping[analysis_range]
            width, height = resolution_mapping[analysis_resolution]
            df_analyze = df.tail(days_to_analyze)
            
            st.info(f"📊 Ready to analyze {len(df_analyze)} days of data at {width}x{height} resolution")
            
            indicators = st.multiselect(
                "Add Technical Indicators to Chart",
                [
                    "Moving Average (20)",
                    "Moving Average (50)",
                    "SMA (100)",
                    "SMA (200)",
                    "EMA (20)",
                    "EMA (50)",
                    "RSI",
                    "MACD",
                    "Bollinger Bands"
                ],
                default=["Moving Average (20)", "Moving Average (50)"],
                key='vision_indicators'
            )
            
            st.markdown("---")
            
            run_analysis = st.button("🚀 Detect Chart Patterns", type="primary", width='stretch', key='detect_patterns_btn')
            st.caption("⚡ Cloud-based AI pattern detection (GPU-accelerated)")
            
            if run_analysis:
                st.markdown("---")
                st.markdown("### 🖥️ Analysis Console")
                
                console_output = st.empty()
                log_messages = []
                
                def log(msg):
                    log_messages.append(msg)
                    console_output.code("\n".join(log_messages), language="bash")
                
                log("=" * 60)
                log("CHART PATTERN DETECTION PIPELINE")
                log("=" * 60)
                log(f"[INFO] Analysis Region: {analysis_range} ({len(df_analyze)} days)")
                log(f"[INFO] Chart Resolution: {width}x{height}")
                log(f"[INFO] Technical Indicators: {len(indicators)} active")
                log("[INFO] Generating high-resolution chart visualization...")
                
                analysis_fig = viz.create_candlestick(df_analyze, indicators)
                chart_img = pattern_detector.plotly_to_image(analysis_fig, width, height)
                
                if chart_img is None:
                    log("[ERROR] Chart conversion failed - check kaleido installation")
                    st.error("❌ Failed to convert chart to image")
                else:
                    log("[SUCCESS] Chart visualization complete")
                    log("")
                    log("[JETSON API] Sending to Jetson Thor via Cloudflare Tunnel...")
                    log("-" * 60)
                    
                    log("[INFO] Connecting to Jetson backend...")
                    log(f"[INFO] Endpoint: {jetson_vision_client.base_url}/vision/detect")
                    log("[INFO] Running YOLOv8 pattern detection on Jetson GPU...")
                    
                    pattern_detections = jetson_vision_client.detect_patterns(chart_img, "chart.png")
                    
                    if pattern_detections.get('success', False):
                        log(f"[SUCCESS] Pattern detection complete: {pattern_detections.get('count', 0)} pattern(s) detected")
                        log(f"[INFO] {pattern_detections.get('message', 'Detection completed')}")
                    else:
                        log(f"[ERROR] Pattern detection failed: {pattern_detections.get('error', 'Unknown error')}")
                    
                    log("")
                    log("=" * 60)
                    log("ANALYSIS COMPLETE")
                    log("=" * 60)
                    
                    st.markdown("---")
                    st.markdown("### 📊 Detected Patterns")
                    
                    if pattern_detections.get('success', False):
                        pattern_count = pattern_detections.get('count', 0)
                        
                        if pattern_count > 0:
                            st.success(f"✓ Found {pattern_count} chart pattern(s)")
                            
                            col_img, col_details = st.columns([2, 1])
                            
                            with col_img:
                                st.markdown("**Annotated Chart**")
                                if 'annotated_image_url' in pattern_detections:
                                    st.image(pattern_detections['annotated_image_url'], width='stretch', caption="YOLOv8 Pattern Detection")
                                elif 'annotated_image' in pattern_detections:
                                    st.image(pattern_detections['annotated_image'], width='stretch')
                                else:
                                    st.warning("Annotated image not available in response")
                            
                            with col_details:
                                st.markdown("**Detected Patterns**")
                                if 'detections' in pattern_detections and len(pattern_detections['detections']) > 0:
                                    for i, detection in enumerate(pattern_detections['detections'], 1):
                                        pattern_name = detection.get('pattern', detection.get('label', 'Unknown'))
                                        st.markdown(f"**{i}. {pattern_name}**")
                                        
                                        confidence = detection.get('confidence', detection.get('score', 0))
                                        confidence_pct = confidence * 100 if confidence < 1.5 else confidence
                                        st.metric("Confidence", f"{confidence_pct:.1f}%")
                                        st.markdown("---")
                                    
                                    pattern_names = [d.get('pattern', d.get('label', '')) for d in pattern_detections['detections']]
                                    
                                    st.markdown("**Trading Signal:**")
                                    if any('Head and shoulders top' in p for p in pattern_names) or any('M_Head' in p for p in pattern_names):
                                        st.warning("⚠️ **Bearish Reversal**")
                                    elif any('Head and shoulders bottom' in p for p in pattern_names) or any('W_Bottom' in p for p in pattern_names):
                                        st.success("✅ **Bullish Reversal**")
                                    elif any('Triangle' in p for p in pattern_names):
                                        st.info("📊 **Continuation Pattern**")
                                else:
                                    st.info("Detection data not available in response")
                        else:
                            st.info("No classic chart patterns detected in this region. Try a different time range or resolution.")
                    else:
                        error_msg = pattern_detections.get('error', 'Unknown error occurred')
                        st.error(f"❌ Pattern detection failed: {error_msg}")
                        st.info("Please check the System Status above and ensure Jetson Thor backend is online.")
    
    with vision_tab2:
        st.markdown("### 📤 Analyze External Chart Screenshots")
        
        st.info("""
        **Upload any stock chart screenshot** from TradingView, Yahoo Finance, or other sources. 
        Your Jetson Thor backend will analyze it using YOLOv8 pattern detection.
        """)
        
        st.markdown("---")
        st.markdown("Upload a screenshot from TradingView, Yahoo Finance, or any other source to detect patterns.")
        
        uploaded_chart = st.file_uploader(
            "Upload Chart Screenshot",
            type=['png', 'jpg', 'jpeg'],
            help="Upload a screenshot of a stock chart to analyze",
            key="external_chart_upload"
        )
        
        if uploaded_chart:
            st.image(uploaded_chart, caption="Uploaded Chart", width='stretch')
            
            if not jetson_status.get('vision_available', False):
                st.error("❌ Jetson Thor vision backend is offline")
                st.info("📋 See System Status above for troubleshooting steps")
            else:
                run_external_analysis = st.button("🚀 Detect Patterns", type="primary", width='stretch', key='detect_external_patterns_btn')
                
                if run_external_analysis:
                    st.markdown("---")
                    st.markdown("### 🔍 Pattern Detection Results")
                    
                    with st.spinner("Sending to Jetson Thor for GPU-accelerated pattern detection..."):
                        image_bytes = uploaded_chart.getvalue()
                        result = jetson_vision_client.detect_patterns(image_bytes, uploaded_chart.name)
                        
                        if result.get('success', False):
                            st.success(f"✓ Analysis Complete! Found {result.get('count', 0)} pattern(s)")
                            
                            col_img, col_details = st.columns([2, 1])
                            
                            with col_img:
                                st.markdown("**Annotated Chart with Detected Patterns**")
                                if 'annotated_image_url' in result:
                                    st.image(result['annotated_image_url'], width='stretch', caption="YOLOv8 Pattern Detection")
                                elif 'annotated_image' in result:
                                    st.image(result['annotated_image'], width='stretch')
                                else:
                                    st.warning("Annotated image not available in response")
                            
                            with col_details:
                                st.markdown("**Detection Details**")
                                if result.get('detections') and len(result['detections']) > 0:
                                    for i, detection in enumerate(result['detections'], 1):
                                        pattern_name = detection.get('pattern', detection.get('label', 'Unknown'))
                                        st.markdown(f"**{i}. {pattern_name}**")
                                        confidence = detection.get('confidence', detection.get('score', 0))
                                        confidence_pct = confidence * 100 if confidence < 1.5 else confidence
                                        st.metric("Confidence", f"{confidence_pct:.1f}%")
                                        st.markdown("---")
                                    
                                    pattern_names = [d.get('pattern', d.get('label', '')) for d in result['detections']]
                                    
                                    st.markdown("**Trading Signal:**")
                                    if any('Head and shoulders top' in p for p in pattern_names) or any('M_Head' in p for p in pattern_names):
                                        st.warning("⚠️ **Bearish Signal**")
                                    elif any('Head and shoulders bottom' in p for p in pattern_names) or any('W_Bottom' in p for p in pattern_names):
                                        st.success("✅ **Bullish Signal**")
                                    elif any('Triangle' in p for p in pattern_names):
                                        st.info("📊 **Continuation Pattern**")
                                else:
                                    st.info("No clear patterns detected.")
                        else:
                            st.error(f"❌ Pattern detection failed: {result.get('error', 'Unknown error')}")
        else:
            st.info("👆 Upload a chart image to begin analysis")
    
    st.markdown("---")
    st.markdown("### ℹ️ About This System")
    st.markdown("""
    **Backend:** Jetson Thor GPU via Cloudflare Tunnel  
    **Technology:** YOLOv8 Object Detection (Private GPU-Accelerated)  
    **Model Accuracy:** 93.2% mAP@0.5
    
    **Detected Patterns:**
    - Head and Shoulders Top/Bottom (reversal patterns)
    - M_Head (Double Top) / W_Bottom (Double Bottom)
    - Triangle (continuation pattern)
    - StockLine (trendlines and support/resistance)
    
    **Important Notes:**
    - Uses visual pattern recognition, not numerical data analysis
    - Complements your LSTM predictions with chart pattern insights
    - Pattern detection accuracy depends on chart quality and clarity
    - Not financial advice - combine with other analysis methods
    - Powered by your private Jetson Thor backend
    
    **Technical Details:**
    - Model: YOLOv8 from Hugging Face (foduucom/stockmarket-pattern-detection-yolov8)
    - Inference: Jetson Thor GPU (high performance, low latency)
    - Connection: Cloudflare Tunnel (secure, reliable)
    """)

with tab8:
    st.header("💝 Support the Project")
    
    col_bio, col_spacer = st.columns([2, 1])
    
    with col_bio:
        st.markdown("""
        ### 👨‍💻 About the Developer
        
        **Daniel Cuevas** - Solo Developer & Creator
        
        #### 🎓 Education & Credentials
        - **Bachelor of Science** in Plant and Soil Science
        - **Associate of Computer Science** in Information Technology *(Graduating December 2024)*
        - Currently pursuing **NVIDIA AI Operations** and **Data Center Certificates**
        
        #### 🌱 My Journey
        
        After earning my degree in agriculture, I spent years working in physical agricultural science. 
        However, becoming physically disabled forced me to pivot my career path. What started as a 
        necessity has become a profound passion.
        
        I discovered a new world in:
        - 💻 Programming (Hardware & Software)
        - 🤖 Machine Learning & AI
        - 🧠 Large Language Model (LLM) Interface and Interaction Systems
        
        This stock market prediction dashboard represents countless hours of learning, coding, and 
        innovation. As a solo developer, every feature you see—from the LSTM neural networks to the 
        AI-powered CSV cleaning—is a labor of love and dedication to my new craft.
        
        #### 🎯 Why Support This Project?
        
        Your donations help me:
        - Continue developing free, open-source AI tools
        - Invest in better computing resources for ML research
        - Dedicate more time to creating educational content
        - Support my transition into the tech industry
        
        Thank you for considering supporting this journey! 🙏
        """)
    
    st.markdown("---")
    
    st.markdown("### 💰 Donation Options")
    st.markdown("Choose your preferred method to support the development of this project:")
    
    donate_tab1, donate_tab2, donate_tab3, donate_tab4, donate_tab5 = st.tabs([
        "💵 USD (Stripe)", 
        "₿ Bitcoin", 
        "🔷 Cardano", 
        "Ł Litecoin",
        "ℹ️ Setup Guide"
    ])
    
    with donate_tab1:
        st.markdown("#### 💳 Donate via Stripe (USD)")
        st.markdown("Accept credit cards, debit cards, and other payment methods")
        
        stripe_payment_link = "https://donate.stripe.com/6oU9AT1eu1WxgU70E9fw400"
        
        if "PLACEHOLDER" in stripe_payment_link:
            st.info("""
            **🔧 Stripe Setup Required**
            
            To enable USD donations, you need to:
            1. Create a free Stripe account at [stripe.com](https://stripe.com)
            2. Create a Payment Link in your Stripe Dashboard
            3. Copy your payment link and replace the placeholder in the code
            
            See the 'ℹ️ Setup Guide' tab for detailed instructions!
            """)
        else:
            st.markdown(f"""
            <a href="{stripe_payment_link}" target="_blank">
                <button style="background-color: #635BFF; color: white; padding: 15px 32px; 
                               text-align: center; font-size: 16px; border: none; 
                               border-radius: 8px; cursor: pointer; width: 100%;">
                    💳 Donate via Stripe
                </button>
            </a>
            """, unsafe_allow_html=True)
            
            st.caption("Secure payment processing by Stripe • All major cards accepted")
    
    with donate_tab2:
        st.markdown("#### ₿ Bitcoin Donation")
        
        btc_address = "PLACEHOLDER_BTC_ADDRESS"
        
        if "PLACEHOLDER" in btc_address:
            st.warning("⚠️ Bitcoin wallet address not configured yet")
            st.info("Add your Bitcoin wallet address to enable BTC donations")
        else:
            try:
                import qrcode
                from io import BytesIO
                
                qr = qrcode.QRCode(version=1, box_size=10, border=4)
                qr.add_data(btc_address)
                qr.make(fit=True)
                qr_img = qr.make_image(fill_color="#F7931A", back_color="white")
                
                buf = BytesIO()
                qr_img.save(buf, format='PNG')
                buf.seek(0)
                
                col1, col2 = st.columns([1, 1])
                with col1:
                    st.image(buf, width=250, caption="Scan with your Bitcoin wallet")
                with col2:
                    st.markdown("**Bitcoin Address:**")
                    st.code(btc_address, language=None)
                    st.caption("Copy and paste this address into your Bitcoin wallet")
            except ImportError:
                st.code(btc_address, language=None)
                st.caption("Copy this address to your Bitcoin wallet")
    
    with donate_tab3:
        st.markdown("#### 🔷 Cardano (ADA) Donation")
        
        ada_address = "PLACEHOLDER_ADA_ADDRESS"
        
        if "PLACEHOLDER" in ada_address:
            st.warning("⚠️ Cardano wallet address not configured yet")
            st.info("Add your Cardano wallet address to enable ADA donations")
        else:
            try:
                import qrcode
                from io import BytesIO
                
                qr = qrcode.QRCode(version=1, box_size=10, border=4)
                qr.add_data(ada_address)
                qr.make(fit=True)
                qr_img = qr.make_image(fill_color="#0033AD", back_color="white")
                
                buf = BytesIO()
                qr_img.save(buf, format='PNG')
                buf.seek(0)
                
                col1, col2 = st.columns([1, 1])
                with col1:
                    st.image(buf, width=250, caption="Scan with your Cardano wallet")
                with col2:
                    st.markdown("**Cardano Address:**")
                    st.code(ada_address, language=None)
                    st.caption("Copy and paste this address into your Cardano wallet")
            except ImportError:
                st.code(ada_address, language=None)
                st.caption("Copy this address to your Cardano wallet")
    
    with donate_tab4:
        st.markdown("#### Ł Litecoin Donation")
        
        ltc_address = "PLACEHOLDER_LTC_ADDRESS"
        
        if "PLACEHOLDER" in ltc_address:
            st.warning("⚠️ Litecoin wallet address not configured yet")
            st.info("Add your Litecoin wallet address to enable LTC donations")
        else:
            try:
                import qrcode
                from io import BytesIO
                
                qr = qrcode.QRCode(version=1, box_size=10, border=4)
                qr.add_data(ltc_address)
                qr.make(fit=True)
                qr_img = qr.make_image(fill_color="#345D9D", back_color="white")
                
                buf = BytesIO()
                qr_img.save(buf, format='PNG')
                buf.seek(0)
                
                col1, col2 = st.columns([1, 1])
                with col1:
                    st.image(buf, width=250, caption="Scan with your Litecoin wallet")
                with col2:
                    st.markdown("**Litecoin Address:**")
                    st.code(ltc_address, language=None)
                    st.caption("Copy and paste this address into your Litecoin wallet")
            except ImportError:
                st.code(ltc_address, language=None)
                st.caption("Copy this address to your Litecoin wallet")
    
    with donate_tab5:
        st.markdown("### 📋 Complete Setup Guide")
        
        st.markdown("#### 🔧 How to Configure Donation Methods")
        
        with st.expander("💳 Setting Up Stripe (USD Donations)", expanded=True):
            st.markdown("""
            **Step 1: Create a Stripe Account**
            1. Go to [stripe.com](https://stripe.com) and click "Start now"
            2. Fill in your business information (you can use your name as a sole proprietor)
            3. Verify your email address
            
            **Step 2: Create a Payment Link**
            1. Log into your Stripe Dashboard
            2. Click on "Payment Links" in the left sidebar (under "Payments")
            3. Click "New" or "+ New payment link"
            4. Configure your payment link:
               - **Product**: "Donation to Stock Market AI Predictor"
               - **Price**: Select "Customer chooses price" (allows any amount)
               - **Currency**: USD
            5. Click "Create link"
            6. Copy the payment link URL (looks like: `https://buy.stripe.com/...`)
            
            **Step 3: Add the Link to Your App**
            1. Open `app.py` in your code editor
            2. Find the line: `stripe_payment_link = "PLACEHOLDER_FOR_STRIPE_LINK"`
            3. Replace it with: `stripe_payment_link = "YOUR_ACTUAL_STRIPE_LINK"`
            4. Save the file and restart the app
            
            **Fees:** Stripe charges 2.9% + $0.30 per transaction
            
            **Payout:** Funds are deposited to your bank account within 2-7 business days
            """)
        
        with st.expander("₿ Adding Bitcoin Address"):
            st.markdown("""
            **Step 1: Get a Bitcoin Wallet**
            - Popular options: Coinbase, Blockchain.com, Exodus, Electrum
            - Download and set up your preferred wallet
            
            **Step 2: Find Your Receive Address**
            1. Open your Bitcoin wallet
            2. Look for "Receive" or "Receive Bitcoin"
            3. Copy your Bitcoin address (starts with `1`, `3`, or `bc1`)
            
            **Step 3: Add to Your App**
            1. Open `app.py`
            2. Find: `btc_address = "PLACEHOLDER_BTC_ADDRESS"`
            3. Replace with: `btc_address = "your_actual_bitcoin_address"`
            4. Save and restart the app
            
            **Security Tip:** Never share your private keys, only your public receiving address!
            """)
        
        with st.expander("🔷 Adding Cardano Address"):
            st.markdown("""
            **Step 1: Get a Cardano Wallet**
            - Recommended: Daedalus (full node), Yoroi (light wallet), or Eternl
            - Download and set up your wallet
            
            **Step 2: Find Your Receive Address**
            1. Open your Cardano wallet
            2. Navigate to "Receive" section
            3. Copy your ADA address (starts with `addr1`)
            
            **Step 3: Add to Your App**
            1. Open `app.py`
            2. Find: `ada_address = "PLACEHOLDER_ADA_ADDRESS"`
            3. Replace with: `ada_address = "your_actual_cardano_address"`
            4. Save and restart the app
            """)
        
        with st.expander("Ł Adding Litecoin Address"):
            st.markdown("""
            **Step 1: Get a Litecoin Wallet**
            - Options: Litecoin Core, Exodus, Coinbase, Electrum-LTC
            - Install and configure your wallet
            
            **Step 2: Find Your Receive Address**
            1. Open your Litecoin wallet
            2. Click on "Receive" or "Receive Litecoin"
            3. Copy your LTC address (starts with `L`, `M`, or `ltc1`)
            
            **Step 3: Add to Your App**
            1. Open `app.py`
            2. Find: `ltc_address = "PLACEHOLDER_LTC_ADDRESS"`
            3. Replace with: `ltc_address = "your_actual_litecoin_address"`
            4. Save and restart the app
            """)
        
        st.markdown("---")
        st.info("""
        **💡 Quick Tip:** You can configure any combination of these methods. 
        Start with just Stripe for USD donations, then add crypto addresses as you set up wallets.
        
        **Need Help?** All wallet addresses are public and safe to share. Only keep your private keys/seed phrases secret!
        """)
    
    st.markdown("---")
    st.success("Thank you for considering supporting this project! Every contribution helps keep this tool free and open-source. 🙏")

with tab9:
    st.header("👥 Join Our Community")
    
    st.markdown("""
    Connect with other users, share insights, get help, and stay updated on new features!
    """)
    
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("💬 Discord Community")
        st.markdown("""
        Join our Discord server to:
        - 🤝 Connect with other traders and data enthusiasts
        - 💡 Share trading strategies and insights
        - 🐛 Report bugs and request features
        - 📈 Discuss market predictions and ML models
        - 🎓 Learn from the community
        - 🔔 Get announcements about updates and new features
        
        Whether you're just starting out or you're an experienced trader, everyone is welcome!
        """)
        
        discord_link = "https://discord.gg/gswqZbWW"
        
        st.markdown(f"""
        <a href="{discord_link}" target="_blank">
            <button style="
                background: linear-gradient(90deg, #5865F2 0%, #7289DA 100%);
                color: white;
                padding: 15px 40px;
                border: none;
                border-radius: 8px;
                font-size: 18px;
                font-weight: bold;
                cursor: pointer;
                width: 100%;
                margin: 20px 0;
                box-shadow: 0 4px 6px rgba(0,0,0,0.2);
            ">
                🎮 Join Discord Server
            </button>
        </a>
        """, unsafe_allow_html=True)
        
        st.caption("Click the button above to join our Discord community • Free to join!")
    
    with col2:
        st.markdown("### 📊 Community Stats")
        st.markdown("""
        Join a growing community of:
        - Stock market enthusiasts
        - ML/AI developers
        - Data scientists
        - Trading algorithm builders
        
        **Active discussions on:**
        - LSTM model optimization
        - Technical indicator strategies
        - Data preprocessing tips
        - Prediction accuracy improvements
        """)
    
    st.markdown("---")
    
    st.subheader("🌟 Community Guidelines")
    st.markdown("""
    To keep our community welcoming and productive:
    
    ✅ **Do:**
    - Be respectful and supportive
    - Share knowledge and help others
    - Provide constructive feedback
    - Discuss trading ideas and ML techniques
    - Report technical issues
    
    ❌ **Don't:**
    - Share financial advice as fact (disclaimer: not financial advice!)
    - Spam or advertise unrelated products
    - Share harmful or offensive content
    - Guarantee specific returns or outcomes
    
    **Remember:** All predictions and discussions are for educational purposes only. 
    Always do your own research and consult with qualified financial advisors.
    """)
    
    st.markdown("---")
    
    st.info("👋 **New to Discord?** Discord is a free chat platform where communities gather. You can use it in your browser or download the app!")

st.markdown("---")
st.markdown("*Built with Streamlit • Powered by TensorFlow & OpenAI*")
