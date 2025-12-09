"""
Landing page for PreMarketML - marketing and features showcase with sign-in options.
"""

import streamlit as st


def render_landing_page():
    """Render the marketing landing page with Google/GitHub sign-in options."""
    
    landing_css = """
    <style>
        .landing-hero {
            text-align: center;
            padding: 3rem 1rem;
            background: linear-gradient(135deg, #0a0a0a 0%, #1a1a2e 50%, #0a0a0a 100%);
            border-radius: 20px;
            margin-bottom: 2rem;
            border: 1px solid #333;
        }
        .hero-badge {
            display: inline-block;
            background: linear-gradient(135deg, #ff00ff, #00ffff);
            color: black;
            padding: 0.4rem 1.2rem;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: bold;
            margin-bottom: 1.5rem;
        }
        .landing-hero h1 {
            font-size: 3.5rem;
            font-weight: 800;
            background: linear-gradient(135deg, #00ff88, #00ffff, #ff00ff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 1rem;
        }
        .landing-hero p {
            font-size: 1.3rem;
            color: #b0b0b0;
            margin-bottom: 1.5rem;
        }
        .landing-badge {
            display: inline-block;
            background: linear-gradient(135deg, #1a1a1a, #2a2a2a);
            border: 1px solid #00ff88;
            padding: 0.5rem 1rem;
            border-radius: 20px;
            font-size: 0.9rem;
            color: #00ff88;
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
            font-size: 2.5rem;
            font-weight: 700;
            color: #00ff88;
        }
        .landing-stats .stat-label {
            color: #888;
            font-size: 0.9rem;
        }
        .feature-card {
            background: linear-gradient(135deg, #1a1a2e, #2a2a4e);
            border: 1px solid #333;
            border-radius: 16px;
            padding: 1.5rem;
            text-align: center;
            height: 100%;
            margin-bottom: 1rem;
        }
        .feature-icon {
            font-size: 2.5rem;
            margin-bottom: 1rem;
        }
        .feature-title {
            color: #00ff88;
            font-size: 1.2rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }
        .feature-desc {
            color: #b0b0b0;
            font-size: 0.95rem;
        }
        .landing-cta {
            text-align: center;
            padding: 2.5rem;
            background: linear-gradient(135deg, #1a1a2e, #0a1a2e);
            border-radius: 20px;
            border: 2px solid #00ff88;
            margin: 2rem 0;
        }
        .landing-cta h2 {
            color: #00ff88;
            font-size: 1.8rem;
            margin-bottom: 1rem;
        }
        .login-btn {
            display: inline-block;
            padding: 1rem 2.5rem;
            font-size: 1.1rem;
            font-weight: bold;
            border-radius: 12px;
            text-decoration: none !important;
            margin: 0.5rem;
            transition: all 0.3s ease;
            cursor: pointer;
        }
        .google-btn {
            background: linear-gradient(135deg, #4285f4, #34a853);
            color: white !important;
            border: none;
        }
        .google-btn:hover {
            transform: scale(1.05);
            box-shadow: 0 0 30px rgba(66, 133, 244, 0.5);
        }
        .github-btn {
            background: linear-gradient(135deg, #333, #24292e);
            color: white !important;
            border: 2px solid #666;
        }
        .github-btn:hover {
            transform: scale(1.05);
            box-shadow: 0 0 30px rgba(255, 255, 255, 0.2);
        }
        .testimonial {
            background: #1a1a2e;
            border-left: 4px solid #ff00ff;
            padding: 1.5rem;
            margin: 1rem 0;
            border-radius: 8px;
        }
        .pricing-section {
            text-align: center;
            padding: 2.5rem;
            margin: 2rem 0;
        }
        .pricing-card {
            background: linear-gradient(135deg, #1a1a2e, #0a1a3e);
            border: 2px solid #00ff88;
            border-radius: 20px;
            padding: 2.5rem;
            max-width: 450px;
            margin: 0 auto;
            position: relative;
            overflow: hidden;
        }
        .pricing-badge {
            position: absolute;
            top: 20px;
            right: -35px;
            background: linear-gradient(135deg, #ff00ff, #ff6600);
            color: white;
            padding: 8px 50px;
            font-size: 0.8rem;
            font-weight: bold;
            transform: rotate(45deg);
        }
        .pricing-title {
            color: #00ff88;
            font-size: 1.5rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }
        .pricing-subtitle {
            color: #888;
            font-size: 0.95rem;
            margin-bottom: 1.5rem;
        }
        .pricing-price {
            display: flex;
            align-items: baseline;
            justify-content: center;
            gap: 0.5rem;
            margin-bottom: 0.5rem;
        }
        .pricing-amount {
            font-size: 3.5rem;
            font-weight: 800;
            color: #ffffff;
        }
        .pricing-period {
            color: #888;
            font-size: 1.1rem;
        }
        .pricing-original {
            color: #666;
            text-decoration: line-through;
            font-size: 1.2rem;
            margin-bottom: 1.5rem;
        }
        .pricing-features {
            text-align: left;
            margin: 1.5rem 0;
        }
        .pricing-feature {
            color: #e0e0e0;
            padding: 0.5rem 0;
            border-bottom: 1px solid #333;
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }
        .pricing-feature:last-child {
            border-bottom: none;
        }
        .pricing-check {
            color: #00ff88;
            font-size: 1.2rem;
        }
        .pricing-note {
            color: #888;
            font-size: 0.85rem;
            margin-top: 1.5rem;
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
        .landing-footer {
            text-align: center;
            padding: 2rem;
            color: #666;
            font-size: 0.85rem;
            border-top: 1px solid #333;
            margin-top: 2rem;
        }
    </style>
    """
    st.markdown(landing_css, unsafe_allow_html=True)
    
    hero_html = """
    <div class="landing-hero">
        <div class="hero-badge">AI-POWERED STOCK ANALYSIS</div>
        <h1>PreMarketML</h1>
        <p>
            Professional-grade stock market predictions powered by LSTM neural networks,<br>
            YOLOv8 pattern detection, and multi-agent AI analysis.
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
            <div class="stat-value">8+</div>
            <div class="stat-label">AI Agents</div>
        </div>
        <div class="stat">
            <div class="stat-value">100%</div>
            <div class="stat-label">Local GPU Processing</div>
        </div>
        <div class="stat">
            <div class="stat-value">24/7</div>
            <div class="stat-label">Market Analysis</div>
        </div>
        <div class="stat">
            <div class="stat-value">Private</div>
            <div class="stat-label">Data Security</div>
        </div>
    </div>
    """
    st.markdown(stats_html, unsafe_allow_html=True)
    
    st.markdown("### Powerful Features for Serious Traders")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🧠</div>
            <div class="feature-title">LSTM Predictions</div>
            <div class="feature-desc">
                Deep learning models analyze historical patterns to predict future price movements with confidence intervals.
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📊</div>
            <div class="feature-title">Pattern Detection</div>
            <div class="feature-desc">
                YOLOv8-powered chart pattern recognition identifies head & shoulders, triangles, wedges, and more.
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🤖</div>
            <div class="feature-title">Multi-Agent AI</div>
            <div class="feature-desc">
                8 specialized AI agents provide comprehensive analysis: fundamentals, technicals, sentiment, and risk.
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    col4, col5, col6 = st.columns(3)
    
    with col4:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">⚡</div>
            <div class="feature-title">DGX Spark Optimized</div>
            <div class="feature-desc">
                Built for NVIDIA Grace Blackwell architecture with 128GB unified memory for lightning-fast analysis.
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col5:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📈</div>
            <div class="feature-title">Options Lab</div>
            <div class="feature-desc">
                Black-Scholes-Merton pricing, Greeks analysis, and strategy building with GPU acceleration.
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col6:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🔒</div>
            <div class="feature-title">100% Private</div>
            <div class="feature-desc">
                All processing happens locally on your hardware. Your data never leaves your machine.
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### Choose Your Plan")
    
    pricing_css = """
    <style>
        .pricing-grid {
            display: flex;
            justify-content: center;
            gap: 2rem;
            flex-wrap: wrap;
            padding: 1rem;
        }
        .pricing-card-wrapper {
            flex: 1;
            max-width: 400px;
            min-width: 300px;
        }
        .pricing-card.featured {
            border-color: #00ff88;
            transform: scale(1.02);
        }
        .pricing-card.coming-soon {
            border-color: #666;
            opacity: 0.85;
        }
        .coming-soon-overlay {
            background: linear-gradient(135deg, #ff6600, #ff00ff);
            color: white;
            padding: 4px 12px;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: bold;
            display: inline-block;
            margin-bottom: 0.5rem;
        }
        .local-install-notice {
            background: linear-gradient(135deg, #1a2a1a, #0a1a0a);
            border: 1px solid #00ff88;
            border-radius: 8px;
            padding: 1rem;
            margin-top: 1rem;
            text-align: left;
        }
        .local-install-notice h4 {
            color: #00ff88;
            margin: 0 0 0.5rem 0;
            font-size: 0.9rem;
        }
        .local-install-notice p {
            color: #b0b0b0;
            font-size: 0.85rem;
            margin: 0;
        }
    </style>
    """
    st.markdown(pricing_css, unsafe_allow_html=True)
    
    pricing_html = """
    <div class="pricing-grid">
        <div class="pricing-card-wrapper">
            <div class="pricing-card featured">
                <div class="pricing-badge">BETA</div>
                <div class="pricing-title">Local Pro</div>
                <div class="pricing-subtitle">Run on your own GPU hardware</div>
                <div class="pricing-price">
                    <span class="pricing-amount">$29</span>
                    <span class="pricing-period">/month</span>
                </div>
                <div class="pricing-original">Regular price: $79/month</div>
                <div class="pricing-features">
                    <div class="pricing-feature">
                        <span class="pricing-check">✓</span>
                        <span>Unlimited LSTM/GRU/XGBoost Predictions</span>
                    </div>
                    <div class="pricing-feature">
                        <span class="pricing-check">✓</span>
                        <span>YOLOv8 Chart Pattern Detection</span>
                    </div>
                    <div class="pricing-feature">
                        <span class="pricing-check">✓</span>
                        <span>8 AI Agent Multi-Analysis (Ollama)</span>
                    </div>
                    <div class="pricing-feature">
                        <span class="pricing-check">✓</span>
                        <span>Options Pricing & Greeks Lab</span>
                    </div>
                    <div class="pricing-feature">
                        <span class="pricing-check">✓</span>
                        <span>Batch Portfolio Processing</span>
                    </div>
                    <div class="pricing-feature">
                        <span class="pricing-check">✓</span>
                        <span>Full Dataset Access (S&P 500, NASDAQ, MAANG)</span>
                    </div>
                    <div class="pricing-feature">
                        <span class="pricing-check">✓</span>
                        <span>Priority Support & Feature Requests</span>
                    </div>
                </div>
                <div class="local-install-notice">
                    <h4>Local Installation Required</h4>
                    <p>Download and run on your own hardware (NVIDIA GPU recommended). 
                    After signup, you'll get setup instructions for DGX Spark, gaming PCs, or any CUDA-capable system.</p>
                </div>
                <p class="pricing-note">
                    Lock in this price forever. Cancel anytime.
                </p>
            </div>
        </div>
        <div class="pricing-card-wrapper">
            <div class="pricing-card coming-soon">
                <div class="coming-soon-overlay">COMING SOON</div>
                <div class="pricing-title">Cloud Compute</div>
                <div class="pricing-subtitle">We handle all the computing</div>
                <div class="pricing-price">
                    <span class="pricing-amount">$299</span>
                    <span class="pricing-period">/month</span>
                </div>
                <div class="pricing-original">No hardware required</div>
                <div class="pricing-features">
                    <div class="pricing-feature">
                        <span class="pricing-check">✓</span>
                        <span>Everything in Local Pro</span>
                    </div>
                    <div class="pricing-feature">
                        <span class="pricing-check">✓</span>
                        <span>Cloud-hosted GPU compute</span>
                    </div>
                    <div class="pricing-feature">
                        <span class="pricing-check">✓</span>
                        <span>No local installation needed</span>
                    </div>
                    <div class="pricing-feature">
                        <span class="pricing-check">✓</span>
                        <span>Run from any browser</span>
                    </div>
                    <div class="pricing-feature">
                        <span class="pricing-check">✓</span>
                        <span>Dedicated GPU resources</span>
                    </div>
                    <div class="pricing-feature">
                        <span class="pricing-check">✓</span>
                        <span>Automatic updates & maintenance</span>
                    </div>
                    <div class="pricing-feature">
                        <span class="pricing-check">✓</span>
                        <span>White-glove onboarding</span>
                    </div>
                </div>
                <p class="pricing-note" style="color: #ff6600;">
                    Join the waitlist to be notified when available.
                </p>
            </div>
        </div>
    </div>
    """
    st.markdown(pricing_html, unsafe_allow_html=True)
    
    cta_html = """
    <div class="landing-cta">
        <h2>Ready to Transform Your Trading?</h2>
        <p style="color: #b0b0b0; margin-bottom: 1.5rem;">
            Sign in to get started with Local Pro. 14-day free trial, then $29/month.
        </p>
    </div>
    """
    st.markdown(cta_html, unsafe_allow_html=True)
    
    st.markdown("### What Traders Are Saying")
    
    col_t1, col_t2 = st.columns(2)
    
    with col_t1:
        st.markdown("""
        <div class="testimonial">
            <p style="color: #e0e0e0; font-style: italic;">
                "The multi-agent AI analysis gives me perspectives I never considered. 
                It's like having a team of analysts working for me 24/7."
            </p>
            <p style="color: #888; margin-top: 0.5rem;">— Active Day Trader</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_t2:
        st.markdown("""
        <div class="testimonial">
            <p style="color: #e0e0e0; font-style: italic;">
                "The pattern detection catches setups I would have missed. 
                Combined with LSTM predictions, it's a game-changer."
            </p>
            <p style="color: #888; margin-top: 0.5rem;">— Swing Trader</p>
        </div>
        """, unsafe_allow_html=True)
    
    tech_html = """
    <div class="landing-tech">
        <h3>Powered By</h3>
        <div class="landing-tech-icons">
            <span class="landing-tech-item">TensorFlow/Keras</span>
            <span class="landing-tech-item">PyTorch</span>
            <span class="landing-tech-item">YOLOv8</span>
            <span class="landing-tech-item">Plotly</span>
            <span class="landing-tech-item">Ollama LLMs</span>
            <span class="landing-tech-item">NumPy/Pandas</span>
        </div>
        <p style="margin-top: 1.5rem; color: #888;">
            Optimized for NVIDIA Grace Blackwell Architecture
        </p>
    </div>
    """
    st.markdown(tech_html, unsafe_allow_html=True)
    
    footer_html = """
    <div class="landing-footer">
        <p><strong>Disclaimer:</strong> For educational and research purposes only. 
        Not financial advice. Always do your own research before making investment decisions.</p>
        <p style="margin-top: 1rem;">© 2024 PreMarketML - Built for DGX Spark GB10</p>
    </div>
    """
    st.markdown(footer_html, unsafe_allow_html=True)


def render_signin_buttons():
    """Render Google and GitHub sign-in buttons."""
    
    st.markdown("""
    <style>
        .signin-container {
            text-align: center;
            padding: 2rem 1rem;
            margin: 1rem 0;
        }
        .signin-btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 12px;
            padding: 1rem 2.5rem;
            font-size: 1.1rem;
            font-weight: 600;
            border-radius: 12px;
            text-decoration: none !important;
            margin: 0.75rem;
            transition: all 0.3s ease;
            cursor: pointer;
            min-width: 250px;
        }
        .google-signin {
            background: linear-gradient(135deg, #4285f4, #34a853);
            color: white !important;
            border: none;
            box-shadow: 0 4px 15px rgba(66, 133, 244, 0.3);
        }
        .google-signin:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 25px rgba(66, 133, 244, 0.5);
        }
        .github-signin {
            background: linear-gradient(135deg, #24292e, #1a1e22);
            color: white !important;
            border: 2px solid #444;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        }
        .github-signin:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.5);
            border-color: #666;
        }
        .signin-divider {
            color: #666;
            margin: 1rem 0;
            font-size: 0.9rem;
        }
        .signin-note {
            color: #888;
            font-size: 0.85rem;
            margin-top: 1.5rem;
        }
    </style>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div class="signin-container">
            <a href="/__replauthcallback" class="signin-btn google-signin">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="white">
                    <path d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"/>
                    <path d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"/>
                    <path d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"/>
                    <path d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"/>
                </svg>
                Sign in with Google
            </a>
            <div class="signin-divider">or</div>
            <a href="/__replauthcallback" class="signin-btn github-signin">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="white">
                    <path d="M12 0c-6.626 0-12 5.373-12 12 0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23.957-.266 1.983-.399 3.003-.404 1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v3.293c0 .319.192.694.801.576 4.765-1.589 8.199-6.086 8.199-11.386 0-6.627-5.373-12-12-12z"/>
                </svg>
                Sign in with GitHub
            </a>
            <p class="signin-note">
                Sign in securely with your existing account.<br>
                We never store your passwords.
            </p>
        </div>
        """, unsafe_allow_html=True)
