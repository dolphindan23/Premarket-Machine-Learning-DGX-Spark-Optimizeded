"""
Application gate - controls access based on authentication and subscription status.
Wraps the main app content and shows landing page or pricing as needed.
"""

import streamlit as st
from utils.auth import init_session_state, is_logged_in, get_current_user, render_user_menu
from utils.database import check_subscription_access, get_user_subscription
from utils.landing_page import render_landing_page, render_pricing_page
from utils.stripe_payments import render_checkout_button, sync_subscription_status


def check_access() -> dict:
    """
    Check if user has access to the app.
    Returns dict with:
        - show_app: bool - whether to show main app
        - show_landing: bool - whether to show landing page
        - show_pricing: bool - whether to show pricing page
        - user: dict or None - current user
        - subscription: dict or None - subscription info
        - access_info: dict - access check result
    """
    init_session_state()
    
    if not is_logged_in():
        return {
            'show_app': False,
            'show_landing': True,
            'show_pricing': False,
            'user': None,
            'subscription': None,
            'access_info': {'has_access': False, 'reason': 'not_logged_in'}
        }
    
    user = get_current_user()
    
    if 'subscription_synced' not in st.session_state:
        st.session_state.subscription_synced = False
    
    if not st.session_state.subscription_synced:
        try:
            sync_subscription_status(user['id'])
            st.session_state.subscription_synced = True
        except Exception:
            pass
    
    subscription = get_user_subscription(user['id'])
    st.session_state.subscription = subscription
    
    access = check_subscription_access(user['id'])
    
    if access['has_access']:
        return {
            'show_app': True,
            'show_landing': False,
            'show_pricing': False,
            'user': user,
            'subscription': subscription,
            'access_info': access
        }
    else:
        return {
            'show_app': False,
            'show_landing': False,
            'show_pricing': True,
            'user': user,
            'subscription': subscription,
            'access_info': access
        }


def render_trial_banner(access_info: dict):
    """Render a trial status banner if user is on trial."""
    if access_info.get('tier') == 'free_trial' and access_info.get('has_access'):
        remaining = access_info.get('time_remaining')
        if remaining:
            hours = int(remaining.total_seconds() // 3600)
            minutes = int((remaining.total_seconds() % 3600) // 60)
            
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #1a1a1a, #2a2a2a);
                border: 1px solid #ff00ff;
                border-radius: 8px;
                padding: 10px 20px;
                margin-bottom: 20px;
                display: flex;
                justify-content: space-between;
                align-items: center;
            ">
                <span style="color: #e0e0e0;">
                    🎁 <strong>Free Trial</strong> - {hours}h {minutes}m remaining
                </span>
                <span style="color: #ff00ff;">
                    <a href="#pricing" style="color: #ff00ff;">Upgrade Now</a>
                </span>
            </div>
            """, unsafe_allow_html=True)


def render_expired_trial_page(user: dict):
    """Render page for expired trial users."""
    st.markdown("""
    <style>
        .expired-banner {
            background: linear-gradient(135deg, #1a1a1a, #2a2a2a);
            border: 2px solid #ff00ff;
            border-radius: 16px;
            padding: 2rem;
            text-align: center;
            margin-bottom: 2rem;
        }
        .expired-title {
            color: #ff00ff;
            font-size: 2rem;
            margin-bottom: 1rem;
        }
        .pricing-card {
            background: linear-gradient(145deg, #1a1a1a, #2a2a2a);
            border: 2px solid #333;
            border-radius: 16px;
            padding: 1.5rem;
            text-align: center;
            transition: all 0.3s ease;
        }
        .pricing-card.popular {
            border-color: #ff00ff;
            box-shadow: 0 0 30px #ff00ff40;
        }
        .pricing-price {
            font-size: 2rem;
            font-weight: 700;
            color: #ff00ff;
        }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="expired-banner">
        <h1 class="expired-title">⏰ Your Free Trial Has Ended</h1>
        <p style="color: #e0e0e0; font-size: 1.2rem;">
            Subscribe now to continue using PreMarketML's powerful AI predictions.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="pricing-card">
            <h3 style="color: #e0e0e0;">📅 Weekly</h3>
            <div class="pricing-price">$9.99</div>
            <div style="color: #888;">per week</div>
            <hr style="border-color: #333; margin: 1rem 0;">
            <ul style="text-align: left; color: #aaa; list-style: none; padding: 0; font-size: 0.9rem;">
                <li>✓ Full app access</li>
                <li>✓ AI predictions</li>
                <li>✓ Priority support</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        render_checkout_button(user['id'], user['email'], 'weekly')
    
    with col2:
        st.markdown("""
        <div class="pricing-card popular">
            <span style="background: #ff00ff; color: black; padding: 0.25rem 0.75rem; border-radius: 12px; font-size: 0.8rem;">POPULAR</span>
            <h3 style="color: #ff00ff; margin-top: 0.5rem;">📆 Monthly</h3>
            <div class="pricing-price">$29.99</div>
            <div style="color: #888;">per month • Save 25%</div>
            <hr style="border-color: #ff00ff40; margin: 1rem 0;">
            <ul style="text-align: left; color: #aaa; list-style: none; padding: 0; font-size: 0.9rem;">
                <li>✓ Everything in Weekly</li>
                <li>✓ Advanced analytics</li>
                <li>✓ API access</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        render_checkout_button(user['id'], user['email'], 'monthly')
    
    with col3:
        st.markdown("""
        <div class="pricing-card">
            <span style="background: #00ffff; color: black; padding: 0.25rem 0.75rem; border-radius: 12px; font-size: 0.8rem;">BEST VALUE</span>
            <h3 style="color: #00ffff; margin-top: 0.5rem;">🎯 Annual</h3>
            <div class="pricing-price">$199.99</div>
            <div style="color: #888;">per year • Save 45%</div>
            <hr style="border-color: #00ffff40; margin: 1rem 0;">
            <ul style="text-align: left; color: #aaa; list-style: none; padding: 0; font-size: 0.9rem;">
                <li>✓ Everything in Monthly</li>
                <li>✓ Early access</li>
                <li>✓ Direct support</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        render_checkout_button(user['id'], user['email'], 'yearly')
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #888; font-size: 0.9rem;">
        <p>🔒 Secure payment via Stripe • Cancel anytime • PCI-DSS compliant</p>
    </div>
    """, unsafe_allow_html=True)


def handle_checkout_callback():
    """Handle Stripe checkout callback parameters."""
    query_params = st.query_params
    
    if 'checkout' in query_params:
        checkout_status = query_params.get('checkout')
        
        if checkout_status == 'success':
            st.success("🎉 Payment successful! Your subscription is now active.")
            st.session_state.subscription_synced = False
            st.query_params.clear()
            st.rerun()
        
        elif checkout_status == 'cancel':
            st.warning("Payment was canceled. You can try again when you're ready.")
            st.query_params.clear()
