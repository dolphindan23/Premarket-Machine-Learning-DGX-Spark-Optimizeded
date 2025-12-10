"""
Stripe Webhook Handler
Runs as a separate FastAPI server to handle Stripe webhooks
"""
import os
import logging
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="PreMarketML Stripe Webhook Handler")


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "ok"}


@app.post("/webhook/stripe")
async def stripe_webhook(request: Request):
    """Handle Stripe webhook events"""
    try:
        import stripe
        from utils.token_manager import TokenManager
        from utils.stripe_service import stripe_service
    except ImportError as e:
        logger.error(f"Import error: {e}")
        raise HTTPException(status_code=500, detail="Server configuration error")
    
    payload = await request.body()
    sig_header = request.headers.get("stripe-signature")
    
    if not sig_header:
        raise HTTPException(status_code=400, detail="Missing stripe-signature header")
    
    webhook_secret = os.environ.get("STRIPE_WEBHOOK_SECRET")
    if not webhook_secret:
        logger.error("STRIPE_WEBHOOK_SECRET not configured")
        raise HTTPException(status_code=500, detail="Webhook secret not configured")
    
    try:
        stripe.api_key = os.environ.get("STRIPE_SECRET_KEY")
        event = stripe.Webhook.construct_event(payload, sig_header, webhook_secret)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid payload")
    except stripe.error.SignatureVerificationError:
        raise HTTPException(status_code=400, detail="Invalid signature")
    
    logger.info(f"Received webhook event: {event.type}")
    
    if event.type == "checkout.session.completed":
        session = event.data.object
        
        if session.payment_status == "paid":
            user_id = session.metadata.get("user_id")
            tokens = session.metadata.get("tokens")
            package_name = session.metadata.get("package_name")
            payment_intent = session.payment_intent
            
            if user_id and tokens:
                user_id = int(user_id)
                tokens = int(tokens)
                
                result = TokenManager.add_tokens(
                    user_id=user_id,
                    amount=tokens,
                    reason="purchase",
                    stripe_payment_id=payment_intent,
                    description=f"Purchased {package_name} package ({tokens} tokens)"
                )
                
                if result["success"]:
                    logger.info(f"Added {tokens} tokens to user {user_id}")
                else:
                    logger.error(f"Failed to add tokens: {result.get('error')}")
    
    elif event.type == "payment_intent.payment_failed":
        payment_intent = event.data.object
        logger.warning(f"Payment failed: {payment_intent.id}")
    
    return JSONResponse(content={"received": True})


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("WEBHOOK_PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
