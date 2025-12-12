"""
Stripe integration for PreMarketML subscriptions.
Uses Replit's connection API to fetch Stripe credentials.
"""

import os
import stripe
import httpx
from typing import Optional, Dict, Any
from functools import lru_cache

PREMIUM_PRICE_MONTHLY = 4999  # $49.99 in cents
PREMIUM_PRODUCT_NAME = "PreMarketML Premium"
PREMIUM_PRODUCT_DESCRIPTION = "Unlimited GPU access for AI model training, predictions, and multi-agent analysis"


async def get_stripe_credentials() -> Dict[str, str]:
    """Fetch Stripe credentials from Replit connection API."""
    hostname = os.environ.get('REPLIT_CONNECTORS_HOSTNAME')
    
    repl_identity = os.environ.get('REPL_IDENTITY')
    web_repl_renewal = os.environ.get('WEB_REPL_RENEWAL')
    
    if repl_identity:
        x_replit_token = f'repl {repl_identity}'
    elif web_repl_renewal:
        x_replit_token = f'depl {web_repl_renewal}'
    else:
        raise ValueError("No Replit token found")
    
    is_production = os.environ.get('REPLIT_DEPLOYMENT') == '1'
    target_environment = 'production' if is_production else 'development'
    
    url = f"https://{hostname}/api/v2/connection"
    params = {
        'include_secrets': 'true',
        'connector_names': 'stripe',
        'environment': target_environment
    }
    
    async with httpx.AsyncClient() as client:
        response = await client.get(
            url,
            params=params,
            headers={
                'Accept': 'application/json',
                'X_REPLIT_TOKEN': x_replit_token
            }
        )
        data = response.json()
    
    items = data.get('items', [])
    if not items:
        raise ValueError(f"Stripe {target_environment} connection not found")
    
    settings = items[0].get('settings', {})
    publishable = settings.get('publishable')
    secret = settings.get('secret')
    
    if not publishable or not secret:
        raise ValueError("Stripe credentials not found in connection")
    
    return {
        'publishable_key': publishable,
        'secret_key': secret
    }


def get_stripe_credentials_sync() -> Dict[str, str]:
    """Synchronous version of get_stripe_credentials."""
    import asyncio
    
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    
    return loop.run_until_complete(get_stripe_credentials())


def init_stripe() -> bool:
    """Initialize Stripe with credentials from Replit connection."""
    try:
        creds = get_stripe_credentials_sync()
        stripe.api_key = creds['secret_key']
        return True
    except Exception as e:
        print(f"Failed to initialize Stripe: {e}")
        return False


def get_or_create_premium_product() -> Optional[Dict[str, str]]:
    """Get or create the PreMarketML Premium subscription product."""
    if not stripe.api_key:
        if not init_stripe():
            return None
    
    try:
        products = stripe.Product.search(query=f"name:'{PREMIUM_PRODUCT_NAME}'")
        
        if products.data:
            product = products.data[0]
        else:
            product = stripe.Product.create(
                name=PREMIUM_PRODUCT_NAME,
                description=PREMIUM_PRODUCT_DESCRIPTION,
                metadata={
                    'tier': 'premium',
                    'app': 'premarketml'
                }
            )
        
        prices = stripe.Price.list(product=product.id, active=True)
        
        monthly_price = None
        for price in prices.data:
            if (price.unit_amount == PREMIUM_PRICE_MONTHLY and 
                price.recurring and 
                price.recurring.interval == 'month'):
                monthly_price = price
                break
        
        if not monthly_price:
            monthly_price = stripe.Price.create(
                product=product.id,
                unit_amount=PREMIUM_PRICE_MONTHLY,
                currency='usd',
                recurring={'interval': 'month'},
                metadata={'plan': 'monthly'}
            )
        
        return {
            'product_id': product.id,
            'price_id': monthly_price.id,
            'amount': PREMIUM_PRICE_MONTHLY,
            'currency': 'usd',
            'interval': 'month'
        }
    
    except Exception as e:
        print(f"Error creating product/price: {e}")
        return None


def create_checkout_session(
    user_email: str,
    user_id: str,
    success_url: str,
    cancel_url: str
) -> Optional[str]:
    """
    Create a Stripe Checkout session for subscription.
    Returns the checkout URL or None on error.
    """
    if not stripe.api_key:
        if not init_stripe():
            return None
    
    try:
        product_info = get_or_create_premium_product()
        if not product_info:
            return None
        
        customers = stripe.Customer.list(email=user_email, limit=1)
        if customers.data:
            customer = customers.data[0]
        else:
            customer = stripe.Customer.create(
                email=user_email,
                metadata={'user_id': user_id}
            )
        
        success_url_with_session = f"{success_url}&session_id={{CHECKOUT_SESSION_ID}}"
        
        session = stripe.checkout.Session.create(
            customer=customer.id,
            payment_method_types=['card'],
            line_items=[{
                'price': product_info['price_id'],
                'quantity': 1
            }],
            mode='subscription',
            success_url=success_url_with_session,
            cancel_url=cancel_url,
            metadata={
                'user_id': user_id,
                'user_email': user_email
            }
        )
        
        return session.url
    
    except Exception as e:
        print(f"Error creating checkout session: {e}")
        return None


def create_customer_portal_session(customer_id: str, return_url: str) -> Optional[str]:
    """Create a Stripe Customer Portal session for managing subscription."""
    if not stripe.api_key:
        if not init_stripe():
            return None
    
    try:
        session = stripe.billing_portal.Session.create(
            customer=customer_id,
            return_url=return_url
        )
        return session.url
    except Exception as e:
        print(f"Error creating portal session: {e}")
        return None


def get_subscription_status(subscription_id: str) -> Optional[Dict[str, Any]]:
    """Get the status of a subscription."""
    if not stripe.api_key:
        if not init_stripe():
            return None
    
    try:
        subscription = stripe.Subscription.retrieve(subscription_id)
        return {
            'id': subscription.id,
            'status': subscription.status,
            'current_period_end': subscription.current_period_end,
            'cancel_at_period_end': subscription.cancel_at_period_end
        }
    except Exception as e:
        print(f"Error getting subscription: {e}")
        return None


def verify_checkout_session(session_id: str) -> Optional[Dict[str, Any]]:
    """
    Verify a checkout session and return subscription details if payment completed.
    This is the SECURE way to verify payment before granting access.
    Returns None if session is invalid or payment not completed.
    """
    if not stripe.api_key:
        if not init_stripe():
            return None
    
    try:
        session = stripe.checkout.Session.retrieve(session_id)
        
        if session.payment_status != 'paid':
            print(f"Checkout session {session_id} not paid: {session.payment_status}")
            return None
        
        if session.status != 'complete':
            print(f"Checkout session {session_id} not complete: {session.status}")
            return None
        
        customer_email = session.customer_details.email if session.customer_details else None
        
        return {
            'session_id': session.id,
            'customer_id': session.customer,
            'subscription_id': session.subscription,
            'customer_email': customer_email or session.metadata.get('user_email'),
            'payment_status': session.payment_status,
            'status': session.status,
            'amount_total': session.amount_total
        }
    
    except stripe.error.InvalidRequestError as e:
        print(f"Invalid checkout session {session_id}: {e}")
        return None
    except Exception as e:
        print(f"Error verifying checkout session: {e}")
        return None
