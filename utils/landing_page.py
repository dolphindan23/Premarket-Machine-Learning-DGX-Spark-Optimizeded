"""
Marketing landing page for PreMarketML.
Displays when user is not logged in.
"""

import streamlit as st
from utils.auth import render_login_buttons
from utils.database import PRICING_TIERS


def render_landing_page():
    """Render the full marketing landing page."""
    
    st.markdown("""
    <style>
        .hero-title {
            font-size: 3.5rem !important;
            font-weight: 800 !important;
            background: linear-gradient(135deg, #ff00ff 0%, #00ffff 50%, #ff00ff 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            text-align: center;
            margin-bottom: 0.5rem !important;
            text-shadow: none !important;
        }
        
        .hero-subtitle {
            font-size: 1.5rem;
            color: #e0e0e0;
            text-align: center;
            margin-bottom: 2rem;
        }
        
        .feature-card {
            background: linear-gradient(145deg, #1a1a1a, #2a2a2a);
            border: 1px solid #ff00ff40;
            border-radius: 12px;
            padding: 1.5rem;
            margin: 0.5rem 0;
            transition: all 0.3s ease;
        }
        
        .feature-card:hover {
            border-color: #ff00ff;
            box-shadow: 0 0 20px #ff00ff40;
        }
        
        .feature-icon {
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
        }
        
        .pricing-card {
            background: linear-gradient(145deg, #1a1a1a, #2a2a2a);
            border: 2px solid #333;
            border-radius: 16px;
            padding: 2rem;
            text-align: center;
            transition: all 0.3s ease;
        }
        
        .pricing-card.popular {
            border-color: #ff00ff;
            box-shadow: 0 0 30px #ff00ff40;
            transform: scale(1.05);
        }
        
        .pricing-price {
            font-size: 2.5rem;
            font-weight: 700;
            color: #ff00ff;
        }
        
        .pricing-duration {
            color: #888;
            font-size: 1rem;
        }
        
        .cta-button {
            background: linear-gradient(135deg, #ff00ff 0%, #cc00cc 100%);
            color: white !important;
            padding: 1rem 2rem;
            border-radius: 8px;
            font-weight: bold;
            text-transform: uppercase;
            letter-spacing: 2px;
            border: none;
            cursor: pointer;
            transition: all 0.3s ease;
        }
        
        .cta-button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 30px #ff00ff60;
        }
        
        .stats-number {
            font-size: 2.5rem;
            font-weight: 700;
            color: #00ffff;
        }
        
        .partner-badge {
            background: linear-gradient(135deg, #76b900 0%, #4a7a00 100%);
            padding: 0.5rem 1rem;
            border-radius: 4px;
            display: inline-block;
            margin: 0.5rem;
        }
        
        .section-divider {
            border: none;
            height: 1px;
            background: linear-gradient(90deg, transparent, #ff00ff, transparent);
            margin: 3rem 0;
        }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<h1 class="hero-title">PreMarketML</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">AI-Powered Stock Market Predictions • Built for NVIDIA DGX Spark</p>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown('<div style="text-align: center;"><span class="stats-number">95%+</span><br>Prediction Accuracy*</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div style="text-align: center;"><span class="stats-number">100%</span><br>Local Processing</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div style="text-align: center;"><span class="stats-number">0ms</span><br>Cloud Latency</div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div style="text-align: center;"><span class="stats-number">24/7</span><br>Market Coverage</div>', unsafe_allow_html=True)
    
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    st.markdown("## 🚀 Start Your Free Trial")
    st.markdown("Get **24 hours of full access** - no credit card required")
    
    render_login_buttons()
    
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    st.markdown("## ✨ Platform Features")
    
    features = [
        ("🧠", "LSTM Neural Networks", "Deep learning models trained on your data for accurate price predictions with Monte Carlo uncertainty quantification."),
        ("👁️", "YOLOv8 Pattern Detection", "Computer vision AI detects chart patterns like head & shoulders, triangles, and flags in real-time."),
        ("📊", "Multi-Timeframe Analysis", "8 trading horizons from micro (1-min) to macro (monthly) with synchronized signals."),
        ("💹", "Options Pricing Engine", "GPU-accelerated Black-Scholes with full Greeks analysis and strategy builder."),
        ("🤖", "Multi-Agent Analysis", "5-stage AI pipeline with analyst teams, debate research, and risk management."),
        ("🔒", "100% Local Processing", "All data stays on your machine. Zero cloud uploads. Complete privacy.")
    ]
    
    cols = st.columns(3)
    for i, (icon, title, desc) in enumerate(features):
        with cols[i % 3]:
            st.markdown(f"""
            <div class="feature-card">
                <div class="feature-icon">{icon}</div>
                <h4 style="color: #ff00ff; margin: 0.5rem 0;">{title}</h4>
                <p style="color: #aaa; font-size: 0.9rem; margin: 0;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    st.markdown("## 💎 Pricing Plans")
    st.markdown("Choose the plan that fits your trading style")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="pricing-card">
            <h3 style="color: #e0e0e0;">🎁 Free Trial</h3>
            <div class="pricing-price">$0</div>
            <div class="pricing-duration">24 hours</div>
            <hr style="border-color: #333; margin: 1rem 0;">
            <ul style="text-align: left; color: #aaa; list-style: none; padding: 0;">
                <li>✓ Full app access</li>
                <li>✓ AI predictions</li>
                <li>✓ Pattern detection</li>
                <li>✓ Options pricing</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="pricing-card">
            <h3 style="color: #e0e0e0;">📅 Weekly</h3>
            <div class="pricing-price">$9.99</div>
            <div class="pricing-duration">per week</div>
            <hr style="border-color: #333; margin: 1rem 0;">
            <ul style="text-align: left; color: #aaa; list-style: none; padding: 0;">
                <li>✓ Everything in Trial</li>
                <li>✓ Priority support</li>
                <li>✓ Weekly updates</li>
                <li>✓ Community access</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="pricing-card popular">
            <span style="background: #ff00ff; color: black; padding: 0.25rem 0.75rem; border-radius: 12px; font-size: 0.8rem; font-weight: bold;">MOST POPULAR</span>
            <h3 style="color: #ff00ff; margin-top: 0.5rem;">📆 Monthly</h3>
            <div class="pricing-price">$29.99</div>
            <div class="pricing-duration">per month</div>
            <hr style="border-color: #ff00ff40; margin: 1rem 0;">
            <ul style="text-align: left; color: #aaa; list-style: none; padding: 0;">
                <li>✓ Everything in Weekly</li>
                <li>✓ <b style="color: #0f0;">Save 25%</b></li>
                <li>✓ Advanced analytics</li>
                <li>✓ API access</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="pricing-card">
            <span style="background: #00ffff; color: black; padding: 0.25rem 0.75rem; border-radius: 12px; font-size: 0.8rem; font-weight: bold;">BEST VALUE</span>
            <h3 style="color: #00ffff; margin-top: 0.5rem;">🎯 Annual</h3>
            <div class="pricing-price">$199.99</div>
            <div class="pricing-duration">per year</div>
            <hr style="border-color: #00ffff40; margin: 1rem 0;">
            <ul style="text-align: left; color: #aaa; list-style: none; padding: 0;">
                <li>✓ Everything in Monthly</li>
                <li>✓ <b style="color: #0f0;">Save 45%</b></li>
                <li>✓ Early access</li>
                <li>✓ Direct support</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    st.markdown("## 🖥️ Optimized for NVIDIA DGX Spark GB10")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3 style="color: #76b900;">Grace Blackwell Architecture</h3>
            <p style="color: #aaa;">
            PreMarketML is specifically optimized for the NVIDIA DGX Spark GB10 desktop supercomputer, 
            featuring the revolutionary Grace Blackwell GB10 Superchip.
            </p>
            <ul style="color: #e0e0e0;">
                <li>ARM Grace CPU + Blackwell GPU</li>
                <li>1 PFLOPS AI Performance</li>
                <li>128GB Unified Memory</li>
                <li>CUDA-accelerated ML & Vision</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3 style="color: #76b900;">Coming Soon: DGX Spark App Store</h3>
            <p style="color: #aaa;">
            PreMarketML will be available on the upcoming 
            <a href="https://dgxsparkapps.com" style="color: #00ffff;">DGX Spark Apps</a> marketplace.
            </p>
            <ul style="color: #e0e0e0;">
                <li>One-click installation</li>
                <li>Automatic updates</li>
                <li>Integrated licensing</li>
                <li>Community marketplace</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    st.markdown("## 🔐 Security & Privacy")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card" style="text-align: center;">
            <div class="feature-icon">🔒</div>
            <h4 style="color: #ff00ff;">Local-First</h4>
            <p style="color: #aaa; font-size: 0.9rem;">
            All ML training and predictions run locally on your DGX Spark. 
            Your financial data never leaves your machine.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card" style="text-align: center;">
            <div class="feature-icon">🛡️</div>
            <h4 style="color: #ff00ff;">Encrypted Auth</h4>
            <p style="color: #aaa; font-size: 0.9rem;">
            OAuth 2.0 authentication via Google, GitHub, or Reddit. 
            We never store your passwords.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card" style="text-align: center;">
            <div class="feature-icon">💳</div>
            <h4 style="color: #ff00ff;">Stripe Secure</h4>
            <p style="color: #aaa; font-size: 0.9rem;">
            Payments processed by Stripe. 
            PCI-DSS compliant. Cancel anytime.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    st.markdown("""
    <div style="text-align: center; padding: 2rem; background: linear-gradient(135deg, #1a1a1a, #2a2a2a); border-radius: 16px; border: 1px solid #ff00ff40;">
        <h2 style="color: #ff00ff; margin-bottom: 1rem;">Ready to Transform Your Trading?</h2>
        <p style="color: #aaa; font-size: 1.1rem; margin-bottom: 1.5rem;">
        Start your 24-hour free trial now. No credit card required.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    render_login_buttons()
    
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.85rem; padding: 1rem;">
        <p>© 2025 PreMarketML. All rights reserved.</p>
        <p>*Prediction accuracy varies based on market conditions and model training. Past performance does not guarantee future results.</p>
        <p style="margin-top: 1rem;">
            <a href="#" style="color: #888; margin: 0 1rem;">Terms of Service</a>
            <a href="#" style="color: #888; margin: 0 1rem;">Privacy Policy</a>
            <a href="#" style="color: #888; margin: 0 1rem;">Contact</a>
        </p>
        <p style="margin-top: 0.5rem;">
            Part of the <a href="https://dgxsparkapps.com" style="color: #76b900;">DGX Spark Apps</a> ecosystem
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_pricing_page():
    """Render standalone pricing page for logged-in users without subscription."""
    st.markdown('<h1 class="hero-title">Choose Your Plan</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Your free trial has ended. Select a plan to continue.</p>', unsafe_allow_html=True)
    
    st.markdown("""
    <style>
        .pricing-card {
            background: linear-gradient(145deg, #1a1a1a, #2a2a2a);
            border: 2px solid #333;
            border-radius: 16px;
            padding: 2rem;
            text-align: center;
            transition: all 0.3s ease;
        }
        
        .pricing-card.popular {
            border-color: #ff00ff;
            box-shadow: 0 0 30px #ff00ff40;
        }
        
        .pricing-price {
            font-size: 2.5rem;
            font-weight: 700;
            color: #ff00ff;
        }
    </style>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="pricing-card">
            <h3 style="color: #e0e0e0;">📅 Weekly</h3>
            <div class="pricing-price">$9.99</div>
            <div style="color: #888;">per week</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Subscribe Weekly", key="sub_weekly", use_container_width=True):
            st.session_state.checkout_tier = 'weekly'
            st.info("Redirecting to Stripe checkout...")
    
    with col2:
        st.markdown("""
        <div class="pricing-card popular">
            <span style="background: #ff00ff; color: black; padding: 0.25rem 0.75rem; border-radius: 12px; font-size: 0.8rem;">POPULAR</span>
            <h3 style="color: #ff00ff; margin-top: 0.5rem;">📆 Monthly</h3>
            <div class="pricing-price">$29.99</div>
            <div style="color: #888;">per month • Save 25%</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Subscribe Monthly", key="sub_monthly", type="primary", use_container_width=True):
            st.session_state.checkout_tier = 'monthly'
            st.info("Redirecting to Stripe checkout...")
    
    with col3:
        st.markdown("""
        <div class="pricing-card">
            <span style="background: #00ffff; color: black; padding: 0.25rem 0.75rem; border-radius: 12px; font-size: 0.8rem;">BEST VALUE</span>
            <h3 style="color: #00ffff; margin-top: 0.5rem;">🎯 Annual</h3>
            <div class="pricing-price">$199.99</div>
            <div style="color: #888;">per year • Save 45%</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Subscribe Yearly", key="sub_yearly", use_container_width=True):
            st.session_state.checkout_tier = 'yearly'
            st.info("Redirecting to Stripe checkout...")
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #888; font-size: 0.9rem;">
        <p>🔒 Secure payment via Stripe • Cancel anytime • PCI-DSS compliant</p>
    </div>
    """, unsafe_allow_html=True)
