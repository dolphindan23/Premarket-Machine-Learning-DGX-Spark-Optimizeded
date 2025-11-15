import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime
import os

from utils.csv_cleaner import CSVCleaner
from utils.data_viz import StockVisualizer
from utils.ml_trainer import ModelTrainer
from utils.predictor import StockPredictor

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
    
    theme_toggle = st.toggle("Dark Mode", value=st.session_state.theme == 'dark')
    if theme_toggle != (st.session_state.theme == 'dark'):
        st.session_state.theme = 'dark' if theme_toggle else 'light'
        st.rerun()
    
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
    ✓ LSTM predictions  
    ✓ Monte Carlo uncertainty  
    ✓ Buy/Hold signals  
    """)

st.title("🤖 AI Stock Market Prediction Dashboard")
st.markdown("*Powered by LSTM Neural Networks with Monte Carlo Dropout*")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📤 Data Upload & Cleaning",
    "📊 Data Explorer", 
    "🧠 ML Training",
    "🎯 Predictions",
    "💾 Models",
    "👁️ Vision Prediction Tools"
])

with tab1:
    st.header("📤 Smart CSV Upload & Cleaning")
    st.markdown("Upload any CSV file with stock data. The AI agent will automatically identify and extract the required columns.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload your stock data CSV",
            type=['csv'],
            help="Upload a CSV file with stock data. It should contain date, open, high, low, close, and volume data."
        )
        
        if uploaded_file is not None:
            with st.spinner("Loading CSV file..."):
                try:
                    df_raw = pd.read_csv(uploaded_file)
                    st.success(f"✓ Loaded {len(df_raw)} rows and {len(df_raw.columns)} columns")
                    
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
                    
                    if st.button("🤖 Clean with AI Agent", type="primary", width='stretch'):
                        with st.spinner("AI is analyzing your data and identifying required columns..."):
                            cleaner = CSVCleaner()
                            result = cleaner.clean_csv(df_raw)
                            
                            if result['success']:
                                st.session_state.cleaned_df = result['cleaned_df']
                                st.session_state.cleaning_report = result['report']
                                st.success("✓ Data cleaned successfully!")
                                st.rerun()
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

with tab2:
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
        
        chart_type = st.selectbox("Select Chart Type", ["Candlestick", "Line Chart", "OHLC"])
        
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
            default=["Moving Average (20)"]
        )
        
        if chart_type == "Candlestick":
            fig = viz.create_candlestick(df, indicators)
        elif chart_type == "Line Chart":
            fig = viz.create_line_chart(df, indicators)
        else:
            fig = viz.create_ohlc(df, indicators)
        
        st.plotly_chart(fig, width='stretch')
        
        if st.checkbox("Show Volume Chart"):
            volume_fig = viz.create_volume_chart(df)
            st.plotly_chart(volume_fig, width='stretch')
        
    else:
        st.info("👆 Please upload and clean a CSV file in the 'Data Upload & Cleaning' tab first.")

with tab3:
    st.header("🧠 ML Model Training")
    
    if 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df
        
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
            help="Choose the machine learning algorithm for stock prediction."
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
                lstm_units_1 = st.slider(f"{layer_name} Layer 1 Units", 32, 256, 128, 32)
                lstm_units_2 = st.slider(f"{layer_name} Layer 2 Units", 32, 128, 64, 32)
                dropout_rate = st.slider("Dropout Rate", 0.1, 0.5, 0.2, 0.05)
            else:
                lstm_units_1 = 128
                lstm_units_2 = 64
                dropout_rate = 0.2
            
        with col2:
            st.subheader("Training Parameters")
            epochs = st.slider("Epochs", 10, 200, 50, 10)
            batch_size = st.selectbox("Batch Size", [16, 32, 64, 128], index=1)
            lookback = st.slider("Lookback Period (days)", 10, 90, 60, 5)
        
        st.markdown("---")
        
        if st.button("🚀 Start Training", type="primary", width='stretch'):
            with st.spinner("Training model... This may take a few minutes."):
                trainer = ModelTrainer()
                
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
                
                result = trainer.train_model(df, config, progress_bar, status_text)
                
                if result['success']:
                    st.session_state.trained_model = result['model']
                    st.session_state.training_history = result['history']
                    st.session_state.model_config = config
                    st.session_state.scaler = trainer.scaler
                    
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

with tab4:
    st.header("🎯 Stock Predictions & Trading Signals")
    
    if 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df
        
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
                help="Select how much historical data to use. Less data = faster predictions."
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
                help="How many days into the future to predict. 1 = next day only, 30 = full month forecast."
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
                help="More samples = more accurate but slower. 10-15 samples is usually fast and accurate enough."
            )
            
            speed_estimate = "⚡ Very Fast" if mc_samples <= 10 else "🚀 Fast" if mc_samples <= 20 else "⏱️ Moderate" if mc_samples <= 30 else "🐌 Slower"
            st.caption(f"Speed: {speed_estimate}")
        
        with col4:
            forecast_mode = st.radio(
                "Forecast Method",
                ["Recursive", "Direct"],
                index=0,
                help="Recursive: Each prediction feeds into next (good for short-term). Direct: Independent predictions (experimental)."
            ) if prediction_horizon > 1 else "Single"
        
        st.markdown("---")
        
        model_choice = st.selectbox(
            "Select Model",
            ["Current Session Model"] + [f for f in os.listdir('models') if f.endswith('.h5')] if os.path.exists('models') else ["Current Session Model"]
        )
        
        if st.button("🔮 Generate Predictions", type="primary", width='stretch'):
            if 'trained_model' in st.session_state:
                lookback = st.session_state.get('model_config', {}).get('lookback', 60)
                
                if len(df_filtered) <= lookback:
                    st.error(f"⚠️ Not enough data! You need at least {lookback + 1} days of data, but you selected {len(df_filtered)} days. Please increase the data range.")
                else:
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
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
                        
                        col1, col2, col3, col4 = st.columns(4)
                        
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
                            mime="text/csv",
                            width='stretch'
                        )
            else:
                st.warning("⚠️ Please train a model first in the 'ML Training' tab.")
    
    else:
        st.info("👆 Please upload and clean a CSV file in the 'Data Upload & Cleaning' tab first.")

with tab5:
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

with tab6:
    st.header("👁️ Vision Prediction Tools - AI Pattern Detection")
    st.markdown("*Powered by YOLOv8 Computer Vision Models from Hugging Face*")
    
    st.info("🎯 **What is Vision Prediction?** These AI models analyze chart images (not raw data) to detect visual patterns like humans do when reading charts. They can identify classic patterns (Head & Shoulders, Double Tops, etc.) and predict trend direction.")
    
    from utils.pattern_detector import PatternDetector
    
    vision_model = "Pattern Detection (6 Patterns)"
    run_analysis = False
    chart_fig = None
    uploaded_chart = None
    
    if 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df
        
        st.success(f"✓ Data Loaded: {len(df)} rows of stock data available for analysis")
        
        st.markdown("### 📊 Your Stock Data Charts")
        st.markdown("Here are the charts generated from your uploaded data. You can analyze these for patterns.")
        
        col1, col2 = st.columns(2)
        with col1:
            chart_days = st.slider("Days to Display", 30, min(365, len(df)), min(100, len(df)), 10, 
                                  key="vision_chart_days")
        with col2:
            chart_type_vision = st.selectbox("Chart Type", ["Candlestick", "Line Chart"], 
                                            key="vision_chart_type")
        
        df_chart = df.tail(chart_days)
        
        from utils.data_viz import StockVisualizer
        viz = StockVisualizer()
        
        if chart_type_vision == "Candlestick":
            chart_fig = viz.create_candlestick(df_chart, [])
        else:
            chart_fig = viz.create_line_chart(df_chart, [])
        
        st.plotly_chart(chart_fig, use_container_width=True)
        
        st.markdown("---")
        st.markdown("### 🔍 Pattern Detection Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            vision_model = st.selectbox(
                "Select Vision Model",
                [
                    "Pattern Detection (6 Patterns)",
                    "Trend Prediction (Up/Down)"
                ],
                help="Choose which type of visual analysis to perform"
            )
        
        with col2:
            run_analysis = st.button("🚀 Analyze Chart for Patterns", type="primary", 
                                    use_container_width=True)
    else:
        st.warning("👆 Please upload and clean data in the 'Data Upload & Cleaning' tab first to see your charts here.")
        
        st.markdown("### 📤 Or Upload a Chart Image")
        uploaded_chart = st.file_uploader(
            "Upload Chart Screenshot",
            type=['png', 'jpg', 'jpeg'],
            help="Upload a screenshot of a stock chart to analyze"
        )
        
        if uploaded_chart:
            st.image(uploaded_chart, caption="Uploaded Chart", use_container_width=True)
            
            vision_model = st.selectbox(
                "Select Vision Model",
                [
                    "Pattern Detection (6 Patterns)",
                    "Trend Prediction (Up/Down)"
                ],
                help="Choose which type of visual analysis to perform"
            )
            
            run_analysis = st.button("🚀 Analyze Uploaded Image", type="primary", 
                                    use_container_width=True)
        else:
            run_analysis = False
    
    st.markdown("---")
    
    pattern_detector = PatternDetector()
    
    if vision_model == "Pattern Detection (6 Patterns)":
        with st.expander("📊 About Pattern Detection Model", expanded=False):
            st.markdown("""
            This model detects 6 classic chart patterns:
            - **Head and Shoulders Top** - Bearish reversal pattern
            - **Head and Shoulders Bottom** - Bullish reversal pattern
            - **M_Head (Double Top)** - Bearish reversal pattern
            - **W_Bottom (Double Bottom)** - Bullish reversal pattern
            - **Triangle** - Continuation pattern (can be bullish or bearish)
            - **StockLine** - Trendlines and support/resistance levels
            
            **Accuracy:** 93.2% mAP@0.5
            """)
    else:
        with st.expander("📈 About Trend Prediction Model", expanded=False):
            st.markdown("""
            This model detects visual patterns that predict price direction:
            - **Up Pattern** - Visual signals suggesting upward price movement
            - **Down Pattern** - Visual signals suggesting downward price movement
            
            This model analyzes chart formations similar to how experienced traders read charts.
            """)
    
    if not pattern_detector.model_available:
        st.error("⚠️ **Ultralytics Package Not Installed**")
        st.markdown("""
        To use Vision Prediction Tools, you need to install the ultralytics package:
        
        **Installation Instructions:**
        1. Open the Shell
        2. Run: `pip install ultralytics==8.0.43`
        3. Restart this application
        
        **Why is this needed?**
        The YOLOv8 models require the ultralytics library to run pattern detection on your charts.
        
        **Learn More:**
        - [Pattern Detection Model](https://huggingface.co/foduucom/stockmarket-pattern-detection-yolov8)
        - [Trend Prediction Model](https://huggingface.co/foduucom/stockmarket-future-prediction)
        """)
        
    else:
        if run_analysis:
            st.markdown("---")
            st.markdown("### 🔍 Pattern Detection Results")
            
            with st.spinner(f"Loading {vision_model} model and analyzing chart..."):
                if vision_model == "Pattern Detection (6 Patterns)":
                    load_result = pattern_detector.load_pattern_detection_model()
                else:
                    load_result = pattern_detector.load_future_prediction_model()
                
                if not load_result['success']:
                    st.error(f"❌ Failed to load model: {load_result['error']}")
                else:
                    if 'cleaned_df' in st.session_state and st.session_state.cleaned_df is not None:
                        chart_img = pattern_detector.plotly_to_image(chart_fig, 1200, 800)
                        
                        if chart_img is None:
                            st.error("Failed to convert chart to image. Make sure kaleido is installed.")
                        else:
                            result = pattern_detector.detect_patterns(chart_img)
                            
                            if result['success']:
                                st.success(f"✓ Analysis Complete! Found {result['count']} pattern(s)!")
                                
                                st.subheader("📊 Annotated Chart with Detected Patterns")
                                st.image(result['annotated_image'], caption="Pattern Detection Results", use_container_width=True)
                                
                                if result['detections'] and len(result['detections']) > 0:
                                    st.subheader("📋 Detected Patterns")
                                    
                                    for i, detection in enumerate(result['detections'], 1):
                                        with st.container():
                                            col_a, col_b = st.columns([3, 1])
                                            with col_a:
                                                st.markdown(f"**{i}. {detection['pattern']}**")
                                            with col_b:
                                                confidence_pct = detection['confidence'] * 100
                                                st.metric("Confidence", f"{confidence_pct:.1f}%")
                                        st.markdown("---")
                                    
                                    st.success("💡 **Trading Insight:** Use these patterns along with your ML predictions for better decision-making!")
                                else:
                                    st.info("No patterns detected in this chart. Try adjusting the time range or chart type.")
                            else:
                                st.error(f"❌ Pattern detection failed: {result['error']}")
                    
                    elif uploaded_chart:
                        image_bytes = uploaded_chart.read()
                        result = pattern_detector.detect_patterns(image_bytes)
                        
                        if result['success']:
                            st.success(f"✓ Analysis Complete! Found {result['count']} pattern(s)!")
                            
                            st.subheader("📊 Annotated Chart with Detected Patterns")
                            st.image(result['annotated_image'], caption="Pattern Detection Results", use_container_width=True)
                            
                            if result['detections'] and len(result['detections']) > 0:
                                st.subheader("📋 Detected Patterns")
                                
                                for i, detection in enumerate(result['detections'], 1):
                                    with st.container():
                                        col_a, col_b = st.columns([3, 1])
                                        with col_a:
                                            st.markdown(f"**{i}. {detection['pattern']}**")
                                        with col_b:
                                            confidence_pct = detection['confidence'] * 100
                                            st.metric("Confidence", f"{confidence_pct:.1f}%")
                                    st.markdown("---")
                            else:
                                st.info("No patterns detected in this chart.")
                        else:
                            st.error(f"❌ Pattern detection failed: {result['error']}")
    
    st.markdown("---")
    st.markdown("### ℹ️ About These Models")
    st.markdown("""
    **Data Source:** Hugging Face - foduucom  
    **Technology:** YOLOv8 (You Only Look Once) Object Detection  
    **Use Case:** Visual chart pattern recognition for stock analysis
    
    **Important Notes:**
    - These models work on visual patterns, not raw numerical data
    - Results should be combined with other analysis methods
    - Pattern detection accuracy depends on chart quality and clarity
    - Not financial advice - always do your own research
    
    **Learn More:**
    - [Pattern Detection Model](https://huggingface.co/foduucom/stockmarket-pattern-detection-yolov8)
    - [Future Prediction Model](https://huggingface.co/foduucom/stockmarket-future-prediction)
    """)

st.markdown("---")
st.markdown("*Built with Streamlit • Powered by TensorFlow & OpenAI*")
