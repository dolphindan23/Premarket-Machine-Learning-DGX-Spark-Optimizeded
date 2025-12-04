"""
Landing page for PreMarketML - marketing and features showcase.
"""

import streamlit as st


def render_landing_page():
    """Render the marketing landing page."""
    
    st.markdown("""
    <style>
        .hero-section {
            text-align: center;
            padding: 3rem 1rem;
            background: linear-gradient(135deg, #0a0a0a 0%, #1a1a2e 50%, #0a0a0a 100%);
            border-radius: 20px;
            margin-bottom: 2rem;
            border: 1px solid #ff00ff40;
        }
        
        .hero-title {
            font-size: 3.5rem;
            font-weight: 800;
            background: linear-gradient(135deg, #ff00ff, #00ffff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 1rem;
        }
        
        .hero-subtitle {
            font-size: 1.3rem;
            color: #e0e0e0;
            margin-bottom: 1.5rem;
        }
        
        .badge {
            display: inline-block;
            background: linear-gradient(135deg, #1a1a1a, #2a2a2a);
            border: 1px solid #ff00ff;
            padding: 0.5rem 1rem;
            border-radius: 20px;
            font-size: 0.9rem;
            color: #ff00ff;
            margin: 0.25rem;
        }
        
        .feature-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 1.5rem;
            margin: 2rem 0;
        }
        
        .feature-card {
            background: linear-gradient(145deg, #1a1a1a, #0a0a0a);
            border: 1px solid #333;
            border-radius: 16px;
            padding: 1.5rem;
            transition: all 0.3s ease;
        }
        
        .feature-card:hover {
            border-color: #ff00ff;
            box-shadow: 0 0 20px #ff00ff20;
            transform: translateY(-2px);
        }
        
        .feature-icon {
            font-size: 2.5rem;
            margin-bottom: 1rem;
        }
        
        .feature-title {
            color: #ff00ff;
            font-size: 1.2rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }
        
        .feature-desc {
            color: #aaa;
            font-size: 0.95rem;
            line-height: 1.5;
        }
        
        .stats-bar {
            display: flex;
            justify-content: center;
            gap: 3rem;
            padding: 2rem;
            background: linear-gradient(90deg, #0a0a0a, #1a1a1a, #0a0a0a);
            border-radius: 12px;
            margin: 2rem 0;
            flex-wrap: wrap;
        }
        
        .stat-item {
            text-align: center;
        }
        
        .stat-value {
            font-size: 2rem;
            font-weight: 700;
            color: #00ffff;
        }
        
        .stat-label {
            color: #888;
            font-size: 0.9rem;
        }
        
        .tech-stack {
            text-align: center;
            padding: 2rem;
            background: linear-gradient(135deg, #0a0a0a, #1a1a1a);
            border-radius: 16px;
            border: 1px solid #333;
            margin: 2rem 0;
        }
        
        .tech-title {
            color: #ff00ff;
            font-size: 1.5rem;
            margin-bottom: 1rem;
        }
        
        .tech-icons {
            display: flex;
            justify-content: center;
            gap: 2rem;
            flex-wrap: wrap;
            margin-top: 1rem;
        }
        
        .tech-item {
            background: #1a1a1a;
            padding: 0.75rem 1.5rem;
            border-radius: 8px;
            border: 1px solid #333;
            color: #e0e0e0;
            font-size: 0.9rem;
        }
        
        .cta-section {
            text-align: center;
            padding: 3rem;
            background: linear-gradient(135deg, #1a0a2e, #0a1a2e);
            border-radius: 20px;
            border: 2px solid #ff00ff40;
            margin: 2rem 0;
        }
        
        .cta-title {
            color: #e0e0e0;
            font-size: 1.8rem;
            margin-bottom: 1rem;
        }
        
        .footer {
            text-align: center;
            padding: 2rem;
            color: #666;
            font-size: 0.85rem;
        }
    </style>
    
    <!-- Hero Section -->
    <div class="hero-section">
        <h1 class="hero-title">PreMarketML</h1>
        <p class="hero-subtitle">
            AI-Powered Stock Market Predictions<br>
            Built for NVIDIA DGX Spark GB10
        </p>
        <div>
            <span class="badge">🧠 LSTM Neural Networks</span>
            <span class="badge">👁️ YOLOv8 Pattern Detection</span>
            <span class="badge">⚡ GPU Accelerated</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <!-- Stats Bar -->
    <div class="stats-bar">
        <div class="stat-item">
            <div class="stat-value">100%</div>
            <div class="stat-label">Local Processing</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">0ms</div>
            <div class="stat-label">Cloud Latency</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">8+</div>
            <div class="stat-label">Timeframes</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">🔒</div>
            <div class="stat-label">Data Privacy</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <!-- Features Grid -->
    <div class="feature-grid">
        <div class="feature-card">
            <div class="feature-icon">🤖</div>
            <div class="feature-title">LSTM Neural Networks</div>
            <div class="feature-desc">
                Deep learning models trained on your data for accurate price predictions 
                with Monte Carlo uncertainty quantification.
            </div>
        </div>
        
        <div class="feature-card">
            <div class="feature-icon">👁️</div>
            <div class="feature-title">Chart Pattern Detection</div>
            <div class="feature-desc">
                YOLOv8 computer vision identifies head & shoulders, double tops, 
                triangles, and 15+ chart patterns automatically.
            </div>
        </div>
        
        <div class="feature-card">
            <div class="feature-icon">📊</div>
            <div class="feature-title">Multi-Timeframe Analysis</div>
            <div class="feature-desc">
                Analyze patterns across 8 trading horizons from micro (1-min) 
                to macro (monthly) for comprehensive market views.
            </div>
        </div>
        
        <div class="feature-card">
            <div class="feature-icon">💹</div>
            <div class="feature-title">Options Pricing Engine</div>
            <div class="feature-desc">
                Black-Scholes-Merton pricing with Greeks analysis, IV solver, 
                and multi-leg strategy builder with GPU acceleration.
            </div>
        </div>
        
        <div class="feature-card">
            <div class="feature-icon">🤖</div>
            <div class="feature-title">AI Trading Agents</div>
            <div class="feature-desc">
                8 specialized AI agents analyze markets: fundamentals, sentiment, 
                news, technicals with bull/bear debate framework.
            </div>
        </div>
        
        <div class="feature-card">
            <div class="feature-icon">📈</div>
            <div class="feature-title">Technical Indicators</div>
            <div class="feature-desc">
                Full suite: SMA, EMA, MACD, RSI, Bollinger Bands, Stochastic, 
                and more with interactive Plotly visualizations.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <!-- Tech Stack -->
    <div class="tech-stack">
        <div class="tech-title">⚡ Powered By</div>
        <div class="tech-icons">
            <span class="tech-item">🟢 TensorFlow/Keras</span>
            <span class="tech-item">🔥 PyTorch</span>
            <span class="tech-item">🎯 YOLOv8</span>
            <span class="tech-item">📊 Plotly</span>
            <span class="tech-item">🐼 Pandas</span>
            <span class="tech-item">⚡ NumPy</span>
        </div>
        <div style="margin-top: 1.5rem; color: #888;">
            Optimized for NVIDIA Grace Blackwell Architecture
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <!-- CTA Section -->
    <div class="cta-section">
        <h2 class="cta-title">🚀 Ready to Trade Smarter?</h2>
        <p style="color: #aaa; margin-bottom: 1.5rem;">
            Login with your Replit account to access the full application.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <!-- Footer -->
    <div class="footer">
        <p>⚠️ <strong>Disclaimer:</strong> For educational and testing purposes only. 
        Not financial advice. Always consult qualified professionals before trading.</p>
        <p style="margin-top: 1rem;">© 2024 PreMarketML • Built for DGX Spark GB10</p>
    </div>
    """, unsafe_allow_html=True)
