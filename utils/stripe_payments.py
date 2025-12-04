"""
Stripe payment integration for PreMarketML.
Handles checkout sessions and subscription management.
"""

import os
import stripe
import streamlit as st
from datetime import datetime
from typing import Optional, Dict, Any
from utils.database import (
    update_subscription_from_stripe, 
    record_payment, 
    get_user_subscription,
    PRICING_TIERS
)


def get_stripe_keys() -> tuple:
    """Get Stripe API keys from environment."""
    publishable_key = os.getenv('STRIPE_PUBLISHABLE_KEY', '')
    secret_key = os.getenv('STRIPE_SECRET_KEY', '')
    return publishable_key, secret_key


def init_stripe() -> bool:
    """Initialize Stripe with secret key."""
    _, secret_key = get_stripe_keys()
    if not secret_key:
        return False
    stripe.api_key = secret_key
    return True


def get_or_create_stripe_customer(user_id: int, email: str, name: str = None) -> Optional[str]:
    """Get existing Stripe customer or create new one."""
    if not init_stripe():
        st.error("Stripe is not configured")
        return None
    
    from utils.database import get_user_subscription
    sub = get_user_subscription(user_id)
    
    if sub and sub.get('stripe_customer_id'):
        return sub['stripe_customer_id']
    
    try:
        customer = stripe.Customer.create(
            email=email,
            name=name,
            metadata={'user_id': str(user_id)}
        )
        return customer.id
    except stripe.error.StripeError as e:
        st.error(f"Failed to create customer: {str(e)}")
        return None


def get_stripe_prices() -> Dict[str, str]:
    """
    Get or create Stripe prices for each tier.
    Returns dict mapping tier names to Stripe price IDs.
    """
    if not init_stripe():
        return {}
    
    prices = {}
    
    try:
        existing_products = stripe.Product.list(limit=100)
        product_map = {p.metadata.get('tier'): p for p in existing_products.data if p.metadata.get('tier')}
        
        for tier_key, tier_info in PRICING_TIERS.items():
            if tier_key == 'free_trial':
                continue
            
            if tier_key in product_map:
                product = product_map[tier_key]
            else:
                product = stripe.Product.create(
                    name=f"PreMarketML {tier_info['name']}",
                    description=f"PreMarketML subscription - {tier_info['duration']}",
                    metadata={'tier': tier_key}
                )
            
            existing_prices = stripe.Price.list(product=product.id, active=True, limit=10)
            
            matching_price = None
            for p in existing_prices.data:
                if p.unit_amount == tier_info['price_cents']:
                    matching_price = p
                    break
            
            if matching_price:
                prices[tier_key] = matching_price.id
            else:
                interval = 'week' if tier_key == 'weekly' else 'month' if tier_key == 'monthly' else 'year'
                new_price = stripe.Price.create(
                    product=product.id,
                    unit_amount=tier_info['price_cents'],
                    currency='usd',
                    recurring={'interval': interval}
                )
                prices[tier_key] = new_price.id
        
        return prices
        
    except stripe.error.StripeError as e:
        st.error(f"Failed to get prices: {str(e)}")
        return {}


def create_checkout_session(user_id: int, email: str, tier: str, 
                            success_url: str, cancel_url: str) -> Optional[str]:
    """
    Create a Stripe Checkout session for subscription.
    Returns the checkout URL.
    """
    if not init_stripe():
        st.error("Stripe is not configured")
        return None
    
    customer_id = get_or_create_stripe_customer(user_id, email)
    if not customer_id:
        return None
    
    prices = get_stripe_prices()
    if tier not in prices:
        st.error(f"Invalid tier: {tier}")
        return None
    
    try:
        session = stripe.checkout.Session.create(
            customer=customer_id,
            payment_method_types=['card'],
            line_items=[{
                'price': prices[tier],
                'quantity': 1
            }],
            mode='subscription',
            success_url=success_url,
            cancel_url=cancel_url,
            metadata={
                'user_id': str(user_id),
                'tier': tier
            }
        )
        return session.url
    except stripe.error.StripeError as e:
        st.error(f"Failed to create checkout: {str(e)}")
        return None


def create_customer_portal_session(user_id: int, return_url: str) -> Optional[str]:
    """
    Create a Stripe Customer Portal session for managing subscription.
    Returns the portal URL.
    """
    if not init_stripe():
        return None
    
    sub = get_user_subscription(user_id)
    if not sub or not sub.get('stripe_customer_id'):
        return None
    
    try:
        session = stripe.billing_portal.Session.create(
            customer=sub['stripe_customer_id'],
            return_url=return_url
        )
        return session.url
    except stripe.error.StripeError as e:
        st.error(f"Failed to create portal session: {str(e)}")
        return None


def sync_subscription_status(user_id: int) -> Optional[Dict[str, Any]]:
    """
    Sync subscription status from Stripe.
    Call this to update local database with current Stripe data.
    """
    if not init_stripe():
        return None
    
    sub = get_user_subscription(user_id)
    if not sub or not sub.get('stripe_customer_id'):
        return sub
    
    try:
        subscriptions = stripe.Subscription.list(
            customer=sub['stripe_customer_id'],
            status='all',
            limit=1
        )
        
        if subscriptions.data:
            stripe_sub = subscriptions.data[0]
            
            tier = 'monthly'
            if stripe_sub.items.data:
                price = stripe_sub.items.data[0].price
                if price.recurring:
                    interval = price.recurring.interval
                    if interval == 'week':
                        tier = 'weekly'
                    elif interval == 'year':
                        tier = 'yearly'
            
            updated = update_subscription_from_stripe(
                user_id=user_id,
                stripe_customer_id=sub['stripe_customer_id'],
                stripe_subscription_id=stripe_sub.id,
                tier=tier,
                status=stripe_sub.status,
                period_start=datetime.fromtimestamp(stripe_sub.current_period_start),
                period_end=datetime.fromtimestamp(stripe_sub.current_period_end)
            )
            return updated
        
        return sub
        
    except stripe.error.StripeError as e:
        st.error(f"Failed to sync subscription: {str(e)}")
        return sub


def render_checkout_button(user_id: int, email: str, tier: str):
    """Render a checkout button for a specific tier."""
    tier_info = PRICING_TIERS.get(tier)
    if not tier_info:
        return
    
    base_url = os.getenv('REPLIT_DEV_DOMAIN', 'localhost:5000')
    if not base_url.startswith('http'):
        base_url = f"https://{base_url}"
    
    success_url = f"{base_url}?checkout=success"
    cancel_url = f"{base_url}?checkout=cancel"
    
    button_key = f"checkout_{tier}_{user_id}"
    
    if st.button(f"Subscribe to {tier_info['name']} - ${tier_info['price']}", 
                 key=button_key, use_container_width=True):
        with st.spinner("Creating checkout session..."):
            checkout_url = create_checkout_session(
                user_id=user_id,
                email=email,
                tier=tier,
                success_url=success_url,
                cancel_url=cancel_url
            )
            
            if checkout_url:
                st.markdown(f"""
                <meta http-equiv="refresh" content="0; url={checkout_url}">
                <p>Redirecting to checkout... <a href="{checkout_url}">Click here</a> if not redirected.</p>
                """, unsafe_allow_html=True)
                st.stop()


def render_subscription_management(user_id: int):
    """Render subscription management UI."""
    sub = get_user_subscription(user_id)
    
    if not sub:
        st.warning("No subscription found")
        return
    
    st.markdown("### Current Subscription")
    
    tier = sub.get('tier', 'free_trial')
    status = sub.get('status', 'unknown')
    
    tier_labels = {
        'free_trial': '🎁 Free Trial',
        'weekly': '📅 Weekly ($9.99/week)',
        'monthly': '📆 Monthly ($29.99/month)',
        'yearly': '🎯 Annual ($199.99/year)'
    }
    
    status_colors = {
        'active': '🟢',
        'trialing': '🟡',
        'past_due': '🔴',
        'canceled': '⚫',
        'unpaid': '🔴'
    }
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Plan", tier_labels.get(tier, tier))
    with col2:
        st.metric("Status", f"{status_colors.get(status, '⚪')} {status.title()}")
    
    if tier == 'free_trial':
        if sub.get('trial_ends_at'):
            ends_at = sub['trial_ends_at']
            if hasattr(ends_at, 'replace'):
                ends_at = ends_at.replace(tzinfo=None)
            remaining = ends_at - datetime.utcnow()
            
            if remaining.total_seconds() > 0:
                hours = int(remaining.total_seconds() // 3600)
                minutes = int((remaining.total_seconds() % 3600) // 60)
                st.info(f"⏰ Trial ends in {hours}h {minutes}m")
            else:
                st.warning("⚠️ Trial has expired. Please upgrade to continue.")
    
    elif sub.get('current_period_end'):
        ends_at = sub['current_period_end']
        st.caption(f"Current period ends: {ends_at.strftime('%Y-%m-%d')}")
    
    if sub.get('stripe_customer_id'):
        base_url = os.getenv('REPLIT_DEV_DOMAIN', 'localhost:5000')
        if not base_url.startswith('http'):
            base_url = f"https://{base_url}"
        
        if st.button("📋 Manage Subscription", use_container_width=True):
            portal_url = create_customer_portal_session(user_id, base_url)
            if portal_url:
                st.markdown(f"""
                <meta http-equiv="refresh" content="0; url={portal_url}">
                <p>Redirecting to billing portal... <a href="{portal_url}">Click here</a> if not redirected.</p>
                """, unsafe_allow_html=True)
