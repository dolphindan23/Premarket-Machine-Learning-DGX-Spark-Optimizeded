"""
FastAPI webhook server for Stripe payment processing.
Runs alongside Streamlit on a different port.
"""

import os
import json
from datetime import datetime
from fastapi import FastAPI, Request, HTTPException, Header
from fastapi.responses import JSONResponse
import stripe
import psycopg2
from psycopg2.extras import RealDictCursor

app = FastAPI(title="PreMarketML Webhook Server")

stripe.api_key = os.getenv('STRIPE_SECRET_KEY', '')


def get_db_connection():
    """Get a database connection."""
    database_url = os.getenv('DATABASE_URL')
    if not database_url:
        raise Exception("DATABASE_URL not configured")
    return psycopg2.connect(database_url, cursor_factory=RealDictCursor)


def update_subscription_from_webhook(
    stripe_customer_id: str,
    stripe_subscription_id: str,
    tier: str,
    status: str,
    period_start: datetime,
    period_end: datetime
):
    """Update subscription in database from webhook data."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT u.id as user_id 
                FROM subscriptions s
                JOIN users u ON s.user_id = u.id
                WHERE s.stripe_customer_id = %s
            """, (stripe_customer_id,))
            result = cur.fetchone()
            
            if not result:
                cur.execute("""
                    UPDATE subscriptions SET
                        stripe_subscription_id = %s,
                        tier = %s,
                        status = %s,
                        current_period_start = %s,
                        current_period_end = %s,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE stripe_customer_id = %s
                    RETURNING *
                """, (stripe_subscription_id, tier, status, period_start, 
                      period_end, stripe_customer_id))
            else:
                cur.execute("""
                    UPDATE subscriptions SET
                        stripe_customer_id = %s,
                        stripe_subscription_id = %s,
                        tier = %s,
                        status = %s,
                        current_period_start = %s,
                        current_period_end = %s,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE user_id = %s
                    RETURNING *
                """, (stripe_customer_id, stripe_subscription_id, tier, status,
                      period_start, period_end, result['user_id']))
            
            conn.commit()
            return cur.fetchone()
    finally:
        conn.close()


def record_payment_from_webhook(
    stripe_customer_id: str,
    stripe_payment_id: str,
    amount_cents: int,
    currency: str,
    tier: str,
    status: str
):
    """Record payment in history from webhook."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT s.user_id 
                FROM subscriptions s
                WHERE s.stripe_customer_id = %s
            """, (stripe_customer_id,))
            result = cur.fetchone()
            
            if result:
                cur.execute("""
                    INSERT INTO payment_history 
                    (user_id, stripe_payment_id, amount_cents, currency, tier, status)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING *
                """, (result['user_id'], stripe_payment_id, amount_cents, 
                      currency, tier, status))
                conn.commit()
                return cur.fetchone()
    finally:
        conn.close()


def get_tier_from_price(price_id: str) -> str:
    """Determine subscription tier from Stripe price."""
    try:
        price = stripe.Price.retrieve(price_id)
        if price.recurring:
            interval = price.recurring.interval
            if interval == 'week':
                return 'weekly'
            elif interval == 'month':
                return 'monthly'
            elif interval == 'year':
                return 'yearly'
    except:
        pass
    return 'monthly'


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "premarketml-webhooks"}


@app.post("/webhook/stripe")
async def stripe_webhook(
    request: Request,
    stripe_signature: str = Header(None, alias="stripe-signature")
):
    """Handle Stripe webhook events."""
    
    if not stripe_signature:
        raise HTTPException(status_code=400, detail="Missing stripe-signature header")
    
    payload = await request.body()
    
    webhook_secret = os.getenv('STRIPE_WEBHOOK_SECRET', '')
    
    try:
        if webhook_secret:
            event = stripe.Webhook.construct_event(
                payload, stripe_signature, webhook_secret
            )
        else:
            event = json.loads(payload)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid payload: {str(e)}")
    except stripe.error.SignatureVerificationError as e:
        raise HTTPException(status_code=400, detail=f"Invalid signature: {str(e)}")
    
    event_type = event.get('type', '')
    data = event.get('data', {}).get('object', {})
    
    print(f"Received webhook: {event_type}")
    
    try:
        if event_type == 'checkout.session.completed':
            customer_id = data.get('customer')
            subscription_id = data.get('subscription')
            
            if subscription_id:
                sub = stripe.Subscription.retrieve(subscription_id)
                price_id = sub['items']['data'][0]['price']['id'] if sub['items']['data'] else None
                tier = get_tier_from_price(price_id) if price_id else 'monthly'
                
                update_subscription_from_webhook(
                    stripe_customer_id=customer_id,
                    stripe_subscription_id=subscription_id,
                    tier=tier,
                    status=sub['status'],
                    period_start=datetime.fromtimestamp(sub['current_period_start']),
                    period_end=datetime.fromtimestamp(sub['current_period_end'])
                )
                print(f"Updated subscription for customer {customer_id}")
        
        elif event_type == 'customer.subscription.created':
            customer_id = data.get('customer')
            subscription_id = data.get('id')
            price_id = data['items']['data'][0]['price']['id'] if data.get('items', {}).get('data') else None
            tier = get_tier_from_price(price_id) if price_id else 'monthly'
            
            update_subscription_from_webhook(
                stripe_customer_id=customer_id,
                stripe_subscription_id=subscription_id,
                tier=tier,
                status=data.get('status', 'active'),
                period_start=datetime.fromtimestamp(data.get('current_period_start', 0)),
                period_end=datetime.fromtimestamp(data.get('current_period_end', 0))
            )
            print(f"Created subscription for customer {customer_id}")
        
        elif event_type == 'customer.subscription.updated':
            customer_id = data.get('customer')
            subscription_id = data.get('id')
            price_id = data['items']['data'][0]['price']['id'] if data.get('items', {}).get('data') else None
            tier = get_tier_from_price(price_id) if price_id else 'monthly'
            
            update_subscription_from_webhook(
                stripe_customer_id=customer_id,
                stripe_subscription_id=subscription_id,
                tier=tier,
                status=data.get('status', 'active'),
                period_start=datetime.fromtimestamp(data.get('current_period_start', 0)),
                period_end=datetime.fromtimestamp(data.get('current_period_end', 0))
            )
            print(f"Updated subscription for customer {customer_id}")
        
        elif event_type == 'customer.subscription.deleted':
            customer_id = data.get('customer')
            subscription_id = data.get('id')
            
            update_subscription_from_webhook(
                stripe_customer_id=customer_id,
                stripe_subscription_id=subscription_id,
                tier=data.get('tier', 'canceled'),
                status='canceled',
                period_start=datetime.fromtimestamp(data.get('current_period_start', 0)),
                period_end=datetime.fromtimestamp(data.get('current_period_end', 0))
            )
            print(f"Canceled subscription for customer {customer_id}")
        
        elif event_type == 'invoice.payment_succeeded':
            customer_id = data.get('customer')
            payment_intent = data.get('payment_intent')
            amount = data.get('amount_paid', 0)
            currency = data.get('currency', 'usd')
            
            subscription_id = data.get('subscription')
            tier = 'monthly'
            if subscription_id:
                try:
                    sub = stripe.Subscription.retrieve(subscription_id)
                    price_id = sub['items']['data'][0]['price']['id'] if sub['items']['data'] else None
                    tier = get_tier_from_price(price_id) if price_id else 'monthly'
                except:
                    pass
            
            record_payment_from_webhook(
                stripe_customer_id=customer_id,
                stripe_payment_id=payment_intent or data.get('id'),
                amount_cents=amount,
                currency=currency,
                tier=tier,
                status='succeeded'
            )
            print(f"Recorded payment for customer {customer_id}")
        
        elif event_type == 'invoice.payment_failed':
            customer_id = data.get('customer')
            subscription_id = data.get('subscription')
            
            if subscription_id:
                update_subscription_from_webhook(
                    stripe_customer_id=customer_id,
                    stripe_subscription_id=subscription_id,
                    tier='unknown',
                    status='past_due',
                    period_start=datetime.utcnow(),
                    period_end=datetime.utcnow()
                )
            print(f"Payment failed for customer {customer_id}")
        
    except Exception as e:
        print(f"Error processing webhook {event_type}: {str(e)}")
    
    return JSONResponse(content={"received": True})


@app.get("/api/subscription/{user_id}")
async def get_subscription(user_id: int):
    """Get subscription status for a user."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT s.*, u.email, u.name 
                FROM subscriptions s
                JOIN users u ON s.user_id = u.id
                WHERE s.user_id = %s
            """, (user_id,))
            result = cur.fetchone()
            
            if result:
                return dict(result)
            return {"error": "Subscription not found"}
    finally:
        conn.close()


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("WEBHOOK_PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
