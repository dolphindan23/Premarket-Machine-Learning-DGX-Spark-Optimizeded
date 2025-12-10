import os
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

try:
    import stripe
    HAS_STRIPE = True
except ImportError:
    HAS_STRIPE = False
    logger.warning("Stripe not available")


def get_stripe_keys() -> Dict[str, Optional[str]]:
    """Get Stripe API keys from environment or Replit connection"""
    secret_key = os.environ.get("STRIPE_SECRET_KEY")
    publishable_key = os.environ.get("STRIPE_PUBLISHABLE_KEY")
    
    return {
        "secret_key": secret_key,
        "publishable_key": publishable_key
    }


def init_stripe() -> bool:
    """Initialize Stripe with API key"""
    if not HAS_STRIPE:
        return False
    
    keys = get_stripe_keys()
    if not keys["secret_key"]:
        logger.warning("Stripe secret key not configured")
        return False
    
    stripe.api_key = keys["secret_key"]
    return True


class StripeService:
    """Handles Stripe payment operations"""
    
    def __init__(self):
        self.initialized = init_stripe()
    
    def is_available(self) -> bool:
        """Check if Stripe is properly configured"""
        return self.initialized and HAS_STRIPE
    
    def create_customer(self, identifier: str, user_id: int) -> Optional[str]:
        """Create a Stripe customer (can be email or username)"""
        if not self.is_available():
            return None
        
        try:
            customer_data = {
                "metadata": {"user_id": str(user_id)}
            }
            
            if "@" in identifier:
                customer_data["email"] = identifier
            else:
                customer_data["name"] = identifier
                customer_data["description"] = f"Replit user: {identifier}"
            
            customer = stripe.Customer.create(**customer_data)
            return customer.id
        except Exception as e:
            logger.error(f"Failed to create Stripe customer: {e}")
            return None
    
    def create_checkout_session(
        self,
        customer_id: str,
        package_name: str,
        tokens: int,
        price_cents: int,
        user_id: int,
        success_url: str,
        cancel_url: str
    ) -> Optional[Dict[str, Any]]:
        """Create a Stripe checkout session for token purchase"""
        if not self.is_available():
            return None
        
        try:
            session = stripe.checkout.Session.create(
                customer=customer_id,
                payment_method_types=["card"],
                line_items=[{
                    "price_data": {
                        "currency": "usd",
                        "unit_amount": price_cents,
                        "product_data": {
                            "name": f"{package_name} Token Package",
                            "description": f"{tokens} tokens for PreMarketML predictions",
                        },
                    },
                    "quantity": 1,
                }],
                mode="payment",
                success_url=success_url,
                cancel_url=cancel_url,
                metadata={
                    "user_id": str(user_id),
                    "package_name": package_name,
                    "tokens": str(tokens)
                }
            )
            
            return {
                "session_id": session.id,
                "url": session.url
            }
        except Exception as e:
            logger.error(f"Failed to create checkout session: {e}")
            return None
    
    def verify_payment(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Verify a payment was successful"""
        if not self.is_available():
            return None
        
        try:
            session = stripe.checkout.Session.retrieve(session_id)
            
            if session.payment_status == "paid":
                return {
                    "success": True,
                    "user_id": int(session.metadata.get("user_id", 0)),
                    "tokens": int(session.metadata.get("tokens", 0)),
                    "package_name": session.metadata.get("package_name", ""),
                    "payment_intent": session.payment_intent,
                    "amount_total": session.amount_total
                }
            else:
                return {
                    "success": False,
                    "status": session.payment_status
                }
        except Exception as e:
            logger.error(f"Failed to verify payment: {e}")
            return None
    
    def process_webhook(self, payload: bytes, signature: str) -> Optional[Dict[str, Any]]:
        """Process Stripe webhook"""
        if not self.is_available():
            return None
        
        webhook_secret = os.environ.get("STRIPE_WEBHOOK_SECRET")
        if not webhook_secret:
            logger.error("Stripe webhook secret not configured")
            return None
        
        try:
            event = stripe.Webhook.construct_event(
                payload, signature, webhook_secret
            )
            
            if event.type == "checkout.session.completed":
                session = event.data.object
                if session.payment_status == "paid":
                    return {
                        "type": "payment_completed",
                        "user_id": int(session.metadata.get("user_id", 0)),
                        "tokens": int(session.metadata.get("tokens", 0)),
                        "package_name": session.metadata.get("package_name", ""),
                        "payment_intent": session.payment_intent
                    }
            
            return {"type": event.type, "processed": True}
        
        except stripe.error.SignatureVerificationError as e:
            logger.error(f"Webhook signature verification failed: {e}")
            return None
        except Exception as e:
            logger.error(f"Webhook processing failed: {e}")
            return None


stripe_service = StripeService()


def get_or_create_customer(user_id: int, identifier: str) -> Optional[str]:
    """Get or create Stripe customer for user (identifier can be email or username)"""
    try:
        import psycopg2
        from psycopg2.extras import RealDictCursor
    except ImportError:
        return None
    
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        return None
    
    try:
        conn = psycopg2.connect(database_url)
    except Exception as e:
        logger.error(f"Database connection failed: {e}")
        return None
    
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT stripe_customer_id FROM users WHERE id = %s",
                (user_id,)
            )
            result = cur.fetchone()
            
            if result and result.get("stripe_customer_id"):
                return result["stripe_customer_id"]
            
            customer_id = stripe_service.create_customer(identifier, user_id)
            if customer_id:
                cur.execute(
                    "UPDATE users SET stripe_customer_id = %s WHERE id = %s",
                    (customer_id, user_id)
                )
                conn.commit()
                return customer_id
            
            return None
    except Exception as e:
        logger.error(f"Get or create customer failed: {e}")
        return None
    finally:
        conn.close()
