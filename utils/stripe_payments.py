"""
Stripe Payment Integration
Handles checkout sessions and payment verification.
"""
import os
import stripe
from typing import Optional, Dict, Any

PRICE_ID = os.environ.get('STRIPE_PRICE_ID', '')
PRODUCT_NAME = "PreMarketML Pro"
PRODUCT_PRICE = 4999

def get_stripe_client():
    """Get Stripe client with secret key from Replit connection API"""
    import httpx
    
    hostname = os.environ.get('REPLIT_CONNECTORS_HOSTNAME')
    repl_identity = os.environ.get('REPL_IDENTITY')
    web_repl_renewal = os.environ.get('WEB_REPL_RENEWAL')
    
    if repl_identity:
        x_replit_token = f'repl {repl_identity}'
    elif web_repl_renewal:
        x_replit_token = f'depl {web_repl_renewal}'
    else:
        raise Exception('Replit token not found')
    
    is_production = os.environ.get('REPLIT_DEPLOYMENT') == '1'
    target_environment = 'production' if is_production else 'development'
    
    url = f"https://{hostname}/api/v2/connection"
    params = {
        'include_secrets': 'true',
        'connector_names': 'stripe',
        'environment': target_environment
    }
    
    response = httpx.get(url, params=params, headers={
        'Accept': 'application/json',
        'X_REPLIT_TOKEN': x_replit_token
    })
    
    data = response.json()
    connection = data.get('items', [{}])[0]
    settings = connection.get('settings', {})
    
    secret_key = settings.get('secret')
    if not secret_key:
        raise Exception(f'Stripe {target_environment} connection not found')
    
    stripe.api_key = secret_key
    return stripe

def get_stripe_publishable_key() -> str:
    """Get Stripe publishable key"""
    import httpx
    
    hostname = os.environ.get('REPLIT_CONNECTORS_HOSTNAME')
    repl_identity = os.environ.get('REPL_IDENTITY')
    web_repl_renewal = os.environ.get('WEB_REPL_RENEWAL')
    
    if repl_identity:
        x_replit_token = f'repl {repl_identity}'
    elif web_repl_renewal:
        x_replit_token = f'depl {web_repl_renewal}'
    else:
        return ''
    
    is_production = os.environ.get('REPLIT_DEPLOYMENT') == '1'
    target_environment = 'production' if is_production else 'development'
    
    url = f"https://{hostname}/api/v2/connection"
    params = {
        'include_secrets': 'true',
        'connector_names': 'stripe',
        'environment': target_environment
    }
    
    try:
        response = httpx.get(url, params=params, headers={
            'Accept': 'application/json',
            'X_REPLIT_TOKEN': x_replit_token
        })
        
        data = response.json()
        connection = data.get('items', [{}])[0]
        settings = connection.get('settings', {})
        return settings.get('publishable', '')
    except:
        return ''

def create_checkout_session(user_email: str, user_id: int, success_url: str, cancel_url: str) -> Optional[str]:
    """Create a Stripe checkout session for one-time payment"""
    try:
        client = get_stripe_client()
        
        from utils.user_db import get_user_by_id, update_stripe_customer
        user = get_user_by_id(user_id)
        
        customer_id = user.get('stripe_customer_id') if user else None
        if not customer_id:
            customer = client.Customer.create(
                email=user_email,
                metadata={'user_id': str(user_id)}
            )
            customer_id = customer.id
            update_stripe_customer(user_id, customer_id)
        
        session = client.checkout.Session.create(
            customer=customer_id,
            payment_method_types=['card'],
            line_items=[{
                'price_data': {
                    'currency': 'usd',
                    'unit_amount': PRODUCT_PRICE,
                    'product_data': {
                        'name': PRODUCT_NAME,
                        'description': 'Lifetime access to all PreMarketML Pro features'
                    }
                },
                'quantity': 1
            }],
            mode='payment',
            success_url=success_url,
            cancel_url=cancel_url,
            metadata={
                'user_id': str(user_id),
                'user_email': user_email
            }
        )
        
        return session.url
    except Exception as e:
        print(f"Error creating checkout session: {e}")
        return None

def verify_session(session_id: str) -> Optional[Dict[str, Any]]:
    """Verify a checkout session and return payment details"""
    try:
        client = get_stripe_client()
        session = client.checkout.Session.retrieve(session_id)
        
        if session.payment_status == 'paid':
            return {
                'paid': True,
                'customer_id': session.customer,
                'user_id': session.metadata.get('user_id'),
                'user_email': session.metadata.get('user_email'),
                'amount': session.amount_total
            }
        return {'paid': False}
    except Exception as e:
        print(f"Error verifying session: {e}")
        return None

def handle_webhook(payload: bytes, signature: str) -> Optional[Dict[str, Any]]:
    """Handle Stripe webhook events"""
    try:
        client = get_stripe_client()
        webhook_secret = os.environ.get('STRIPE_WEBHOOK_SECRET', '')
        
        event = client.Webhook.construct_event(payload, signature, webhook_secret)
        
        if event['type'] == 'checkout.session.completed':
            session = event['data']['object']
            if session['payment_status'] == 'paid':
                user_email = session.get('metadata', {}).get('user_email')
                user_id = session.get('metadata', {}).get('user_id')
                customer_id = session.get('customer')
                
                from utils.user_db import set_user_paid, set_user_paid_by_email
                
                if user_id:
                    set_user_paid(int(user_id), True)
                elif user_email:
                    set_user_paid_by_email(user_email, True)
                
                return {
                    'type': 'payment_success',
                    'user_email': user_email,
                    'user_id': user_id,
                    'customer_id': customer_id
                }
        
        return {'type': event['type']}
    except Exception as e:
        print(f"Webhook error: {e}")
        return None
