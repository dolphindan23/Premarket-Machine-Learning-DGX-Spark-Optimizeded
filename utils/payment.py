import stripe
import os
import streamlit as st
from utils.database import Database

class PaymentSystem:
    def __init__(self):
        self.stripe_secret_key = os.getenv('STRIPE_SECRET_KEY')
        self.stripe_publishable_key = os.getenv('STRIPE_PUBLISHABLE_KEY')
        self.price_id_monthly = os.getenv('STRIPE_PRICE_ID_MONTHLY')
        self.db = Database()
        
        if self.stripe_secret_key:
            stripe.api_key = self.stripe_secret_key
            self.configured = True
        else:
            self.configured = False
    
    def is_configured(self):
        """Check if Stripe is properly configured"""
        return self.configured
    
    def create_checkout_session_one_time(self, user_id, amount=2.99):
        """Create Stripe checkout for one-time $2.99 payment"""
        if not self.configured:
            return None
        
        try:
            session = stripe.checkout.Session.create(
                payment_method_types=['card'],
                line_items=[{
                    'price_data': {
                        'currency': 'usd',
                        'product_data': {
                            'name': 'Stock Predictor CSV Upload',
                            'description': 'Single CSV file upload and analysis',
                        },
                        'unit_amount': int(amount * 100),
                    },
                    'quantity': 1,
                }],
                mode='payment',
                success_url=f'{os.getenv("REPLIT_DOMAINS", "http://localhost:5000").split(",")[0]}/success?session_id={{CHECKOUT_SESSION_ID}}',
                cancel_url=f'{os.getenv("REPLIT_DOMAINS", "http://localhost:5000").split(",")[0]}/cancel',
                client_reference_id=user_id,
                metadata={
                    'user_id': user_id,
                    'payment_type': 'pay_per_use'
                }
            )
            return session.url
        except Exception as e:
            st.error(f"Payment error: {str(e)}")
            return None
    
    def create_checkout_session_subscription(self, user_id):
        """Create Stripe checkout for $14.99/month subscription"""
        if not self.configured or not self.price_id_monthly:
            return None
        
        try:
            session = stripe.checkout.Session.create(
                payment_method_types=['card'],
                line_items=[{
                    'price': self.price_id_monthly,
                    'quantity': 1,
                }],
                mode='subscription',
                success_url=f'{os.getenv("REPLIT_DOMAINS", "http://localhost:5000").split(",")[0]}/success?session_id={{CHECKOUT_SESSION_ID}}',
                cancel_url=f'{os.getenv("REPLIT_DOMAINS", "http://localhost:5000").split(",")[0]}/cancel',
                client_reference_id=user_id,
                metadata={
                    'user_id': user_id,
                    'payment_type': 'subscription'
                }
            )
            return session.url
        except Exception as e:
            st.error(f"Subscription error: {str(e)}")
            return None
    
    def verify_payment(self, session_id):
        """Verify a payment session and update user tier"""
        if not self.configured:
            return False
        
        try:
            session = stripe.checkout.Session.retrieve(session_id)
            
            if session.payment_status == 'paid':
                user_id = session.client_reference_id or session.metadata.get('user_id')
                payment_type = session.metadata.get('payment_type')
                
                if payment_type == 'pay_per_use':
                    self.db.update_user_tier(user_id, 'pay_per_use')
                    self.db.record_payment(
                        user_id, 
                        session.id, 
                        2.99, 
                        'pay_per_use', 
                        'completed'
                    )
                elif payment_type == 'subscription':
                    subscription_id = session.subscription
                    self.db.update_user_tier(
                        user_id, 
                        'subscription', 
                        subscription_id, 
                        'active'
                    )
                    self.db.record_payment(
                        user_id, 
                        session.id, 
                        14.99, 
                        'subscription', 
                        'completed'
                    )
                
                return True
            
            return False
        except Exception as e:
            st.error(f"Verification error: {str(e)}")
            return False
    
    def handle_webhook(self, payload, sig_header):
        """Handle Stripe webhook events"""
        webhook_secret = os.getenv('STRIPE_WEBHOOK_SECRET')
        
        if not webhook_secret:
            return False
        
        try:
            event = stripe.Webhook.construct_event(
                payload, sig_header, webhook_secret
            )
            
            if event['type'] == 'payment_intent.succeeded':
                payment_intent = event['data']['object']
                # Handle successful payment
                pass
            
            elif event['type'] == 'customer.subscription.created':
                subscription = event['data']['object']
                user_id = subscription['metadata'].get('user_id')
                if user_id:
                    self.db.update_user_tier(
                        user_id, 
                        'subscription', 
                        subscription['id'], 
                        'active'
                    )
            
            elif event['type'] == 'customer.subscription.deleted':
                subscription = event['data']['object']
                user_id = subscription['metadata'].get('user_id')
                if user_id:
                    self.db.update_user_tier(
                        user_id, 
                        'free', 
                        None, 
                        'cancelled'
                    )
            
            return True
        
        except Exception as e:
            print(f"Webhook error: {str(e)}")
            return False
    
    def get_user_tier_info(self, user_id):
        """Get user's current tier and usage information"""
        user = self.db.get_or_create_user(user_id)
        upload_count = self.db.get_upload_count(user_id)
        can_upload, _, message = self.db.can_upload_csv(user_id)
        
        return {
            'tier': user['tier'],
            'upload_count': upload_count,
            'can_upload': can_upload,
            'message': message,
            'subscription_status': user.get('subscription_status')
        }
