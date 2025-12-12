"""
Stripe Payments integration for PreMarketML
Handles subscription checkout and webhook processing.
Uses Replit's connector API for credentials.
"""

import os
import logging
from typing import Optional, Dict, Any
from datetime import datetime, timedelta
import httpx

import stripe
import streamlit as st

logger = logging.getLogger(__name__)

_stripe_credentials = None


def get_stripe_credentials() -> Dict[str, str]:
    """Fetch Stripe credentials from Replit connector API."""
    global _stripe_credentials
    
    if _stripe_credentials:
        return _stripe_credentials
    
    hostname = os.environ.get('REPLIT_CONNECTORS_HOSTNAME')
    repl_identity = os.environ.get('REPL_IDENTITY')
    web_repl_renewal = os.environ.get('WEB_REPL_RENEWAL')
    
    if repl_identity:
        x_replit_token = f"repl {repl_identity}"
    elif web_repl_renewal:
        x_replit_token = f"depl {web_repl_renewal}"
    else:
        logger.warning("No Replit identity token found")
        return {}
    
    if not hostname:
        logger.warning("REPLIT_CONNECTORS_HOSTNAME not set")
        return {}
    
    is_production = os.environ.get('REPLIT_DEPLOYMENT') == '1'
    target_env = 'production' if is_production else 'development'
    
    try:
        url = f"https://{hostname}/api/v2/connection"
        params = {
            'include_secrets': 'true',
            'connector_names': 'stripe',
            'environment': target_env
        }
        
        with httpx.Client(timeout=10.0) as client:
            response = client.get(url, params=params, headers={
                'Accept': 'application/json',
                'X_REPLIT_TOKEN': x_replit_token
            })
            
            if response.status_code != 200:
                logger.warning(f"Failed to fetch Stripe credentials: {response.status_code}")
                return {}
            
            data = response.json()
            connection = data.get('items', [{}])[0]
            settings = connection.get('settings', {})
            
            if settings.get('publishable') and settings.get('secret'):
                _stripe_credentials = {
                    'publishable_key': settings['publishable'],
                    'secret_key': settings['secret']
                }
                return _stripe_credentials
            
            logger.warning("Stripe credentials not found in connection")
            return {}
    except Exception as e:
        logger.error(f"Failed to fetch Stripe credentials: {e}")
        return {}


def get_stripe_client() -> Optional[stripe.StripeClient]:
    """Get configured Stripe client."""
    creds = get_stripe_credentials()
    if not creds.get('secret_key'):
        return None
    
    stripe.api_key = creds['secret_key']
    return stripe


PREMIUM_PRICE_ID = os.environ.get('STRIPE_PREMIUM_PRICE_ID', '')


def is_stripe_configured() -> bool:
    """Check if Stripe is properly configured."""
    creds = get_stripe_credentials()
    return bool(creds.get('secret_key') and creds.get('publishable_key'))


def get_or_create_customer(user_id: str, email: str = None, name: str = None) -> Optional[str]:
    """Get existing Stripe customer or create new one."""
    stripe_client = get_stripe_client()
    if not stripe_client:
        logger.warning("Stripe not configured")
        return None
    
    try:
        from utils.user_db import get_db_connection, get_or_create_user
        from psycopg2.extras import RealDictCursor
        
        get_or_create_user(user_id, username=name)
        
        conn = get_db_connection()
        cur = conn.cursor(cursor_factory=RealDictCursor)
        
        cur.execute(
            "SELECT stripe_customer_id FROM users WHERE replit_user_id = %s",
            (user_id,)
        )
        result = cur.fetchone()
        
        if result and result.get('stripe_customer_id'):
            cur.close()
            conn.close()
            return result['stripe_customer_id']
        
        customer = stripe_client.Customer.create(
            email=email,
            name=name,
            metadata={'replit_user_id': user_id}
        )
        
        cur.execute("""
            INSERT INTO users (replit_user_id, stripe_customer_id, username)
            VALUES (%s, %s, %s)
            ON CONFLICT (replit_user_id) 
            DO UPDATE SET stripe_customer_id = EXCLUDED.stripe_customer_id
        """, (user_id, customer.id, name))
        conn.commit()
        cur.close()
        conn.close()
        
        return customer.id
    except Exception as e:
        logger.error(f"Failed to get/create Stripe customer: {e}")
        return None


def create_checkout_session(
    customer_id: str,
    price_id: str,
    success_url: str,
    cancel_url: str,
    mode: str = 'subscription'
) -> Optional[str]:
    """Create a Stripe checkout session and return the URL."""
    stripe_client = get_stripe_client()
    if not stripe_client:
        return None
    
    try:
        session = stripe_client.checkout.Session.create(
            customer=customer_id,
            payment_method_types=['card'],
            line_items=[{
                'price': price_id,
                'quantity': 1,
            }],
            mode=mode,
            success_url=success_url,
            cancel_url=cancel_url,
        )
        return session.url
    except Exception as e:
        logger.error(f"Failed to create checkout session: {e}")
        return None


def create_customer_portal_session(customer_id: str, return_url: str) -> Optional[str]:
    """Create a Stripe customer portal session for managing subscriptions."""
    stripe_client = get_stripe_client()
    if not stripe_client:
        return None
    
    try:
        session = stripe_client.billing_portal.Session.create(
            customer=customer_id,
            return_url=return_url,
        )
        return session.url
    except Exception as e:
        logger.error(f"Failed to create portal session: {e}")
        return None


def get_subscription_status(customer_id: str) -> Dict[str, Any]:
    """Get the current subscription status for a customer."""
    stripe_client = get_stripe_client()
    if not stripe_client or not customer_id:
        return {'status': 'none', 'is_active': False}
    
    try:
        subscriptions = stripe_client.Subscription.list(
            customer=customer_id,
            status='active',
            limit=1
        )
        
        if subscriptions.data:
            sub = subscriptions.data[0]
            return {
                'status': sub.status,
                'is_active': sub.status in ['active', 'trialing'],
                'subscription_id': sub.id,
                'current_period_end': datetime.fromtimestamp(sub.current_period_end),
                'cancel_at_period_end': sub.cancel_at_period_end,
                'plan_name': sub.items.data[0].price.nickname if sub.items.data else 'Premium'
            }
        
        return {'status': 'none', 'is_active': False}
    except Exception as e:
        logger.error(f"Failed to get subscription status: {e}")
        return {'status': 'error', 'is_active': False}


def process_webhook(payload: bytes, sig_header: str) -> bool:
    """Process Stripe webhook events."""
    if not STRIPE_WEBHOOK_SECRET:
        logger.warning("Stripe webhook secret not configured")
        return False
    
    try:
        event = stripe.Webhook.construct_event(
            payload, sig_header, STRIPE_WEBHOOK_SECRET
        )
    except ValueError:
        logger.error("Invalid webhook payload")
        return False
    except stripe.error.SignatureVerificationError:
        logger.error("Invalid webhook signature")
        return False
    
    event_type = event['type']
    data = event['data']['object']
    
    try:
        if event_type == 'checkout.session.completed':
            handle_checkout_completed(data)
        elif event_type == 'customer.subscription.created':
            handle_subscription_created(data)
        elif event_type == 'customer.subscription.updated':
            handle_subscription_updated(data)
        elif event_type == 'customer.subscription.deleted':
            handle_subscription_deleted(data)
        elif event_type == 'invoice.paid':
            handle_invoice_paid(data)
        elif event_type == 'invoice.payment_failed':
            handle_invoice_payment_failed(data)
        
        return True
    except Exception as e:
        logger.error(f"Error processing webhook event {event_type}: {e}")
        return False


def handle_checkout_completed(session: Dict[str, Any]) -> None:
    """Handle successful checkout completion."""
    customer_id = session.get('customer')
    subscription_id = session.get('subscription')
    
    if customer_id and subscription_id:
        update_user_subscription(customer_id, subscription_id, 'active')


def handle_subscription_created(subscription: Dict[str, Any]) -> None:
    """Handle new subscription creation."""
    customer_id = subscription.get('customer')
    subscription_id = subscription.get('id')
    status = subscription.get('status')
    
    update_user_subscription(customer_id, subscription_id, status)


def handle_subscription_updated(subscription: Dict[str, Any]) -> None:
    """Handle subscription updates."""
    customer_id = subscription.get('customer')
    subscription_id = subscription.get('id')
    status = subscription.get('status')
    
    update_user_subscription(customer_id, subscription_id, status)


def handle_subscription_deleted(subscription: Dict[str, Any]) -> None:
    """Handle subscription cancellation."""
    customer_id = subscription.get('customer')
    update_user_subscription(customer_id, None, 'canceled')


def handle_invoice_paid(invoice: Dict[str, Any]) -> None:
    """Handle successful invoice payment."""
    pass


def handle_invoice_payment_failed(invoice: Dict[str, Any]) -> None:
    """Handle failed invoice payment."""
    customer_id = invoice.get('customer')
    logger.warning(f"Payment failed for customer {customer_id}")


def update_user_subscription(
    stripe_customer_id: str,
    subscription_id: Optional[str],
    status: str
) -> None:
    """Update user subscription in database."""
    try:
        from utils.user_db import get_db_connection
        
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            UPDATE users
            SET subscription_id = %s,
                subscription_status = %s,
                updated_at = CURRENT_TIMESTAMP
            WHERE stripe_customer_id = %s
        """, (subscription_id, status, stripe_customer_id))
        
        conn.commit()
        cur.close()
        conn.close()
        
        logger.info(f"Updated subscription for customer {stripe_customer_id}: {status}")
    except Exception as e:
        logger.error(f"Failed to update user subscription: {e}")


def render_upgrade_section() -> None:
    """Render the upgrade/subscription section in the app."""
    from utils.auth import get_current_user, is_authenticated, is_paid_user, is_auth_available
    
    st.subheader("⭐ Premium Subscription")
    
    if not is_auth_available():
        st.info("🚧 Premium subscriptions coming soon!")
        st.markdown("""
        We're setting up our subscription system. In the meantime, **all features are free**!
        
        **Coming Premium Benefits:**
        - 🚀 Unlimited ML Predictions
        - 🔍 Advanced Pattern Detection
        - 🤖 AI Agent Analysis
        - 📊 Batch Processing
        - 📄 Full Reports
        - ⚡ Priority Compute
        
        Check back soon or follow us for updates.
        """)
        return
    
    if not is_stripe_configured():
        st.warning("Payment system is being configured. Please check back later.")
        return
    
    if not is_authenticated():
        st.info("Please log in to subscribe to Premium.")
        from utils.auth import render_login_button
        render_login_button()
        return
    
    user = get_current_user()
    
    if is_paid_user():
        st.success("🎉 You have an active Premium subscription!")
        
        from utils.user_db import get_user_subscription_status
        sub_status = get_user_subscription_status(user['id'])
        
        if sub_status and sub_status.get('end_date'):
            st.caption(f"Renews: {sub_status['end_date'].strftime('%B %d, %Y')}")
        
        if sub_status and sub_status.get('stripe_customer_id'):
            app_url = os.environ.get('REPLIT_DOMAINS', '').split(',')[0]
            if app_url:
                portal_url = create_customer_portal_session(
                    sub_status['stripe_customer_id'],
                    f"https://{app_url}"
                )
                if portal_url:
                    st.markdown(f"[Manage Subscription]({portal_url})")
    else:
        st.markdown("""
        ### Premium Benefits
        
        - 🚀 **Unlimited ML Predictions** - Train as many models as you want
        - 🔍 **Advanced Pattern Detection** - YOLOv8 chart pattern analysis
        - 🤖 **AI Agent Analysis** - Multi-agent trading recommendations  
        - 📊 **Batch Processing** - Analyze multiple stocks at once
        - 📄 **Full Reports** - Export comprehensive PDF reports
        - ⚡ **Priority Compute** - GPU-accelerated processing
        """)
        
        st.markdown("### Pricing")
        st.markdown("**$29/month** - Cancel anytime")
        
        if PREMIUM_PRICE_ID:
            if st.button("⭐ Subscribe to Premium", type="primary"):
                customer_id = get_or_create_customer(
                    user['id'],
                    email=user.get('email'),
                    name=user.get('name')
                )
                
                if customer_id:
                    app_url = os.environ.get('REPLIT_DOMAINS', '').split(',')[0]
                    if app_url:
                        checkout_url = create_checkout_session(
                            customer_id,
                            PREMIUM_PRICE_ID,
                            f"https://{app_url}?subscription=success",
                            f"https://{app_url}?subscription=canceled"
                        )
                        
                        if checkout_url:
                            st.markdown(f"""
                            <script>
                                window.location.href = "{checkout_url}";
                            </script>
                            <p>Redirecting to checkout... <a href="{checkout_url}">Click here</a> if not redirected.</p>
                            """, unsafe_allow_html=True)
                        else:
                            st.error("Failed to create checkout session. Please try again.")
                else:
                    st.error("Failed to set up customer. Please try again.")
        else:
            st.info("Premium subscription coming soon!")
