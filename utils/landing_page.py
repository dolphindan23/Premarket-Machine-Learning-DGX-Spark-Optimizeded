"""
Landing page for PreMarketML - marketing and features showcase.
"""

import streamlit as st


def render_landing_page():
    """Render the marketing landing page."""
    
    landing_css = """
    <style>
        .landing-hero {
            text-align: center;
            padding: 3rem 1rem;
            background: linear-gradient(135deg, #0a0a0a 0%, #1a1a2e 50%, #0a0a0a 100%);
            border-radius: 20px;
            margin-bottom: 2rem;
            border: 1px solid #ff00ff40;
        }
        
        .landing-hero h1 {
            font-size: 3.5rem;
            font-weight: 800;
            background: linear-gradient(135deg, #ff00ff, #00ffff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 1rem;
        }
        
        .landing-hero p {
            font-size: 1.3rem;
            color: #e0e0e0;
            margin-bottom: 1.5rem;
        }
        
        .landing-badge {
            display: inline-block;
            background: linear-gradient(135deg, #1a1a1a, #2a2a2a);
            border: 1px solid #ff00ff;
            padding: 0.5rem 1rem;
            border-radius: 20px;
            font-size: 0.9rem;
            color: #ff00ff;
            margin: 0.25rem;
        }
        
        .landing-stats {
            display: flex;
            justify-content: center;
            gap: 3rem;
            padding: 2rem;
            background: linear-gradient(90deg, #0a0a0a, #1a1a1a, #0a0a0a);
            border-radius: 12px;
            margin: 2rem 0;
            flex-wrap: wrap;
        }
        
        .landing-stats .stat {
            text-align: center;
        }
        
        .landing-stats .stat-value {
            font-size: 2rem;
            font-weight: 700;
            color: #00ffff;
        }
        
        .landing-stats .stat-label {
            color: #888;
            font-size: 0.9rem;
        }
        
        .landing-tech {
            text-align: center;
            padding: 2rem;
            background: linear-gradient(135deg, #0a0a0a, #1a1a1a);
            border-radius: 16px;
            border: 1px solid #333;
            margin: 2rem 0;
        }
        
        .landing-tech h3 {
            color: #ff00ff;
            font-size: 1.5rem;
            margin-bottom: 1rem;
        }
        
        .landing-tech-icons {
            display: flex;
            justify-content: center;
            gap: 1rem;
            flex-wrap: wrap;
            margin-top: 1rem;
        }
        
        .landing-tech-item {
            background: #1a1a1a;
            padding: 0.75rem 1.5rem;
            border-radius: 8px;
            border: 1px solid #333;
            color: #e0e0e0;
            font-size: 0.9rem;
        }
        
        .landing-cta {
            text-align: center;
            padding: 3rem;
            background: linear-gradient(135deg, #1a0a2e, #0a1a2e);
            border-radius: 20px;
            border: 2px solid #ff00ff40;
            margin: 2rem 0;
        }
        
        .landing-cta h2 {
            color: #e0e0e0;
            font-size: 1.8rem;
            margin-bottom: 1rem;
        }
        
        .landing-footer {
            text-align: center;
            padding: 2rem;
            color: #666;
            font-size: 0.85rem;
        }
    </style>
    """
    st.markdown(landing_css, unsafe_allow_html=True)
    
    hero_html = """
    <div class="landing-hero">
        <h1>PreMarketML</h1>
        <p>
            AI-Powered Stock Market Predictions<br>
            Built for NVIDIA DGX Spark GB10
        </p>
        <div>
            <span class="landing-badge">LSTM Neural Networks</span>
            <span class="landing-badge">YOLOv8 Pattern Detection</span>
            <span class="landing-badge">GPU Accelerated</span>
        </div>
    </div>
    """
    st.markdown(hero_html, unsafe_allow_html=True)
    
    stats_html = """
    <div class="landing-stats">
        <div class="stat">
            <div class="stat-value">100%</div>
            <div class="stat-label">Local Processing</div>
        </div>
        <div class="stat">
            <div class="stat-value">0ms</div>
            <div class="stat-label">Cloud Latency</div>
        </div>
        <div class="stat">
            <div class="stat-value">8+</div>
            <div class="stat-label">Timeframes</div>
        </div>
        <div class="stat">
            <div class="stat-value">Private</div>
            <div class="stat-label">Data Privacy</div>
        </div>
    </div>
    """
    st.markdown(stats_html, unsafe_allow_html=True)
    
    st.markdown("### Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **LSTM Neural Networks**  
        Deep learning models trained on your data for accurate price predictions with Monte Carlo uncertainty quantification.
        
        **Chart Pattern Detection**  
        YOLOv8 computer vision identifies head & shoulders, double tops, triangles, and 15+ chart patterns automatically.
        
        **Multi-Timeframe Analysis**  
        Analyze patterns across 8 trading horizons from micro (1-min) to macro (monthly) for comprehensive market views.
        """)
    
    with col2:
        st.markdown("""
        **Options Pricing Engine**  
        Black-Scholes-Merton pricing with Greeks analysis, IV solver, and multi-leg strategy builder with GPU acceleration.
        
        **AI Trading Agents**  
        8 specialized AI agents analyze markets: fundamentals, sentiment, news, technicals with bull/bear debate framework.
        
        **Technical Indicators**  
        Full suite: SMA, EMA, MACD, RSI, Bollinger Bands, Stochastic, and more with interactive Plotly visualizations.
        """)
    
    tech_html = """
    <div class="landing-tech">
        <h3>Powered By</h3>
        <div class="landing-tech-icons">
            <span class="landing-tech-item">TensorFlow/Keras</span>
            <span class="landing-tech-item">PyTorch</span>
            <span class="landing-tech-item">YOLOv8</span>
            <span class="landing-tech-item">Plotly</span>
            <span class="landing-tech-item">Pandas</span>
            <span class="landing-tech-item">NumPy</span>
        </div>
        <p style="margin-top: 1.5rem; color: #888;">
            Optimized for NVIDIA Grace Blackwell Architecture
        </p>
    </div>
    """
    st.markdown(tech_html, unsafe_allow_html=True)
    
    cta_html = """
    <div class="landing-cta">
        <h2>Ready to Trade Smarter?</h2>
        <p style="color: #aaa; margin-bottom: 1.5rem;">
            Login with your Replit account to access the full application.
        </p>
    </div>
    """
    st.markdown(cta_html, unsafe_allow_html=True)
    
    footer_html = """
    <div class="landing-footer">
        <p><strong>Disclaimer:</strong> For educational and testing purposes only. 
        Not financial advice. Always consult qualified professionals before trading.</p>
        <p style="margin-top: 1rem;">2024 PreMarketML - Built for DGX Spark GB10</p>
    </div>
    """
    st.markdown(footer_html, unsafe_allow_html=True)
