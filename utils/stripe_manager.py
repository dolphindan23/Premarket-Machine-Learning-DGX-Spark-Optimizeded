"""
Stripe Subscription Manager for PreMarketML

Handles subscription verification, customer management, and checkout sessions
using Replit's Stripe integration for credential management.
"""

import os
import stripe
import streamlit as st
from typing import Optional, Dict, Any, Tuple
from datetime import datetime
import json
import requests


class StripeManager:
    """Manages Stripe subscriptions and access control for PreMarketML"""
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not StripeManager._initialized:
            self._credentials = None
            self._stripe_configured = False
            StripeManager._initialized = True
    
    def _get_replit_token(self) -> Optional[str]:
        """Get Replit authentication token for connection API"""
        repl_identity = os.environ.get('REPL_IDENTITY')
        web_repl_renewal = os.environ.get('WEB_REPL_RENEWAL')
        
        if repl_identity:
            return f'repl {repl_identity}'
        elif web_repl_renewal:
            return f'depl {web_repl_renewal}'
        return None
    
    def _fetch_stripe_credentials(self) -> Optional[Dict[str, str]]:
        """Fetch Stripe credentials from Replit connection API"""
        hostname = os.environ.get('REPLIT_CONNECTORS_HOSTNAME')
        token = self._get_replit_token()
        
        if not hostname or not token:
            return None
        
        is_production = os.environ.get('REPLIT_DEPLOYMENT') == '1'
        target_env = 'production' if is_production else 'development'
        
        try:
            url = f"https://{hostname}/api/v2/connection"
            params = {
                'include_secrets': 'true',
                'connector_names': 'stripe',
                'environment': target_env
            }
            headers = {
                'Accept': 'application/json',
                'X_REPLIT_TOKEN': token
            }
            
            response = requests.get(url, params=params, headers=headers, timeout=10)
            data = response.json()
            
            if data.get('items') and len(data['items']) > 0:
                settings = data['items'][0].get('settings', {})
                if settings.get('publishable') and settings.get('secret'):
                    return {
                        'publishable_key': settings['publishable'],
                        'secret_key': settings['secret']
                    }
        except Exception as e:
            print(f"Error fetching Stripe credentials: {e}")
        
        return None
    
    def initialize(self) -> bool:
        """Initialize Stripe with credentials from Replit connection"""
        if self._stripe_configured:
            return True
        
        self._credentials = self._fetch_stripe_credentials()
        
        if self._credentials:
            stripe.api_key = self._credentials['secret_key']
            self._stripe_configured = True
            return True
        
        return False
    
    def is_configured(self) -> bool:
        """Check if Stripe is properly configured"""
        return self._stripe_configured
    
    def get_publishable_key(self) -> Optional[str]:
        """Get the Stripe publishable key for frontend use"""
        if self._credentials:
            return self._credentials['publishable_key']
        return None
    
    def create_customer(self, email: str, name: Optional[str] = None, 
                       metadata: Optional[Dict] = None) -> Optional[stripe.Customer]:
        """Create a new Stripe customer"""
        if not self.is_configured():
            return None
        
        try:
            customer_data = {'email': email}
            if name:
                customer_data['name'] = name
            if metadata:
                customer_data['metadata'] = metadata
            
            return stripe.Customer.create(**customer_data)
        except stripe.error.StripeError as e:
            print(f"Error creating customer: {e}")
            return None
    
    def get_customer(self, customer_id: str) -> Optional[stripe.Customer]:
        """Retrieve a Stripe customer by ID"""
        if not self.is_configured():
            return None
        
        try:
            return stripe.Customer.retrieve(customer_id)
        except stripe.error.StripeError as e:
            print(f"Error retrieving customer: {e}")
            return None
    
    def get_customer_by_email(self, email: str) -> Optional[stripe.Customer]:
        """Find a customer by email"""
        if not self.is_configured():
            return None
        
        try:
            customers = stripe.Customer.list(email=email, limit=1)
            if customers.data:
                return customers.data[0]
            return None
        except stripe.error.StripeError as e:
            print(f"Error finding customer: {e}")
            return None
    
    def search_customer_by_metadata(self, key: str, value: str) -> Optional[stripe.Customer]:
        """Search for a customer by metadata field"""
        if not self.is_configured():
            return None
        
        try:
            customers = stripe.Customer.search(
                query=f"metadata['{key}']:'{value}'"
            )
            if customers.data:
                return customers.data[0]
            return None
        except stripe.error.StripeError as e:
            print(f"Error searching customer by metadata: {e}")
            return None
    
    def search_subscription_by_metadata(self, key: str, value: str) -> Optional[stripe.Subscription]:
        """Search for an active subscription by metadata field"""
        if not self.is_configured():
            return None
        
        try:
            subscriptions = stripe.Subscription.search(
                query=f"metadata['{key}']:'{value}' AND status:'active'"
            )
            if subscriptions.data:
                return subscriptions.data[0]
            return None
        except stripe.error.StripeError as e:
            print(f"Error searching subscription by metadata: {e}")
            return None
    
    def get_active_subscription(self, customer_id: str) -> Optional[stripe.Subscription]:
        """Get the active subscription for a customer"""
        if not self.is_configured():
            return None
        
        try:
            subscriptions = stripe.Subscription.list(
                customer=customer_id,
                status='active',
                limit=1
            )
            if subscriptions.data:
                return subscriptions.data[0]
            return None
        except stripe.error.StripeError as e:
            print(f"Error getting subscription: {e}")
            return None
    
    def check_subscription_status(self, customer_id: str) -> Tuple[bool, Optional[str], Optional[datetime]]:
        """
        Check if customer has an active subscription
        
        Returns:
            Tuple of (is_active, plan_name, expiry_date)
        """
        subscription = self.get_active_subscription(customer_id)
        
        if subscription and subscription.status == 'active':
            plan_name = None
            if subscription.items.data:
                price = subscription.items.data[0].price
                if price.product:
                    try:
                        product = stripe.Product.retrieve(price.product)
                        plan_name = product.name
                    except:
                        plan_name = "PreMarketML Pro"
            
            expiry = datetime.fromtimestamp(subscription.current_period_end)
            return True, plan_name, expiry
        
        return False, None, None
    
    def create_checkout_session(
        self,
        price_id: str,
        customer_email: str,
        success_url: str,
        cancel_url: str,
        customer_id: Optional[str] = None,
        replit_username: Optional[str] = None
    ) -> Optional[stripe.checkout.Session]:
        """Create a Stripe Checkout session for subscription"""
        if not self.is_configured():
            return None
        
        try:
            if replit_username and not customer_id:
                existing = self.search_customer_by_metadata('replit_username', replit_username)
                if existing:
                    customer_id = existing.id
                else:
                    new_customer = self.create_customer(
                        email=customer_email,
                        name=replit_username,
                        metadata={'replit_username': replit_username}
                    )
                    if new_customer:
                        customer_id = new_customer.id
            
            session_data = {
                'payment_method_types': ['card'],
                'line_items': [{
                    'price': price_id,
                    'quantity': 1,
                }],
                'mode': 'subscription',
                'success_url': success_url,
                'cancel_url': cancel_url,
            }
            
            if customer_id:
                session_data['customer'] = customer_id
            else:
                session_data['customer_email'] = customer_email
            
            if replit_username:
                session_data['subscription_data'] = {
                    'metadata': {'replit_username': replit_username}
                }
            
            return stripe.checkout.Session.create(**session_data)
        except stripe.error.StripeError as e:
            print(f"Error creating checkout session: {e}")
            return None
    
    def create_portal_session(
        self,
        customer_id: str,
        return_url: str
    ) -> Optional[stripe.billing_portal.Session]:
        """Create a Stripe Customer Portal session for managing subscription"""
        if not self.is_configured():
            return None
        
        try:
            return stripe.billing_portal.Session.create(
                customer=customer_id,
                return_url=return_url
            )
        except stripe.error.StripeError as e:
            print(f"Error creating portal session: {e}")
            return None
    
    def list_products(self, active_only: bool = True) -> list:
        """List available products/plans"""
        if not self.is_configured():
            return []
        
        try:
            products = stripe.Product.list(active=active_only, limit=10)
            return products.data
        except stripe.error.StripeError as e:
            print(f"Error listing products: {e}")
            return []
    
    def list_prices(self, product_id: Optional[str] = None, active_only: bool = True) -> list:
        """List prices, optionally filtered by product"""
        if not self.is_configured():
            return []
        
        try:
            params = {'active': active_only, 'limit': 20}
            if product_id:
                params['product'] = product_id
            
            prices = stripe.Price.list(**params)
            return prices.data
        except stripe.error.StripeError as e:
            print(f"Error listing prices: {e}")
            return []
    
    def create_token_checkout_session(
        self,
        package_key: str,
        customer_email: str,
        success_url: str,
        cancel_url: str,
        user_id: str,
        replit_username: Optional[str] = None
    ) -> Optional[stripe.checkout.Session]:
        """Create a Stripe Checkout session for token purchase (one-time payment)"""
        if not self.is_configured():
            return None
        
        from utils.token_manager import TOKEN_PACKAGES
        
        package = TOKEN_PACKAGES.get(package_key)
        if not package:
            print(f"Invalid token package: {package_key}")
            return None
        
        try:
            customer_id = None
            if replit_username:
                existing = self.search_customer_by_metadata('replit_username', replit_username)
                if existing:
                    customer_id = existing.id
                else:
                    new_customer = self.create_customer(
                        email=customer_email,
                        name=replit_username,
                        metadata={'replit_username': replit_username}
                    )
                    if new_customer:
                        customer_id = new_customer.id
            
            total_tokens = package['tokens'] + package.get('bonus', 0)
            
            session_data = {
                'payment_method_types': ['card'],
                'line_items': [{
                    'price_data': {
                        'currency': 'usd',
                        'unit_amount': package['price_cents'],
                        'product_data': {
                            'name': f"PreMarketML {package['name']}",
                            'description': f"{total_tokens} compute tokens for ML predictions and analysis",
                        },
                    },
                    'quantity': 1,
                }],
                'mode': 'payment',
                'success_url': success_url,
                'cancel_url': cancel_url,
                'metadata': {
                    'type': 'token_purchase',
                    'package_key': package_key,
                    'tokens': str(total_tokens),
                    'user_id': user_id,
                    'replit_username': replit_username or ''
                }
            }
            
            if customer_id:
                session_data['customer'] = customer_id
            else:
                session_data['customer_email'] = customer_email
            
            return stripe.checkout.Session.create(**session_data)
        except stripe.error.StripeError as e:
            print(f"Error creating token checkout session: {e}")
            return None
    
    def verify_token_purchase(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Verify a completed token purchase session and return purchase details"""
        if not self.is_configured():
            return None
        
        try:
            session = stripe.checkout.Session.retrieve(session_id)
            
            if session.payment_status != 'paid':
                return None
            
            metadata = session.metadata or {}
            if metadata.get('type') != 'token_purchase':
                return None
            
            return {
                'session_id': session_id,
                'package_key': metadata.get('package_key'),
                'tokens': int(metadata.get('tokens', 0)),
                'user_id': metadata.get('user_id'),
                'replit_username': metadata.get('replit_username'),
                'amount_paid': session.amount_total / 100 if session.amount_total else 0,
                'customer_email': session.customer_details.email if session.customer_details else None
            }
        except stripe.error.StripeError as e:
            print(f"Error verifying token purchase: {e}")
            return None


def get_stripe_manager() -> StripeManager:
    """Get the singleton StripeManager instance"""
    manager = StripeManager()
    manager.initialize()
    return manager


def check_user_subscription(user_identifier: str) -> Dict[str, Any]:
    """
    Check subscription status for a user by email or Replit username
    
    The function searches Stripe customers by:
    1. Email (if identifier contains @)
    2. Metadata containing replit_username
    3. Name field matching the identifier
    
    Returns dict with:
        - is_subscribed: bool
        - customer_id: str or None
        - plan_name: str or None
        - expiry_date: datetime or None
        - status: str ('active', 'expired', 'none', 'error', 'not_configured')
    """
    manager = get_stripe_manager()
    
    if not manager.is_configured():
        return {
            'is_subscribed': False,
            'customer_id': None,
            'plan_name': None,
            'expiry_date': None,
            'status': 'not_configured'
        }
    
    customer = None
    
    if '@' in user_identifier:
        customer = manager.get_customer_by_email(user_identifier)
    
    if not customer:
        customer = manager.search_customer_by_metadata('replit_username', user_identifier)
    
    if not customer:
        subscription = manager.search_subscription_by_metadata('replit_username', user_identifier)
        if subscription:
            try:
                customer = stripe.Customer.retrieve(subscription.customer)
            except:
                pass
    
    if not customer:
        return {
            'is_subscribed': False,
            'customer_id': None,
            'plan_name': None,
            'expiry_date': None,
            'status': 'none'
        }
    
    is_active, plan_name, expiry = manager.check_subscription_status(customer.id)
    
    return {
        'is_subscribed': is_active,
        'customer_id': customer.id,
        'plan_name': plan_name,
        'expiry_date': expiry,
        'status': 'active' if is_active else 'expired'
    }


def render_subscription_ui():
    """Render subscription management UI in Streamlit"""
    st.subheader("💳 Subscription Management")
    
    manager = get_stripe_manager()
    
    if not manager.is_configured():
        st.warning("⚠️ Payment system is being configured. Please check back later.")
        st.info("If you're the app owner, make sure Stripe is connected in your Replit project settings.")
        return
    
    try:
        headers = st.context.headers
        replit_username = headers.get('X-Replit-User-Name', '') if headers else ''
    except:
        replit_username = ''
    
    user_info = st.session_state.get('user_info', {})
    user_identifier = user_info.get('email') or user_info.get('name') or replit_username
    
    if not user_identifier:
        st.info("Please sign in to manage your subscription.")
        return
    
    sub_status = check_user_subscription(user_identifier)
    
    if sub_status['is_subscribed']:
        st.success(f"✅ **Active Subscription**: {sub_status['plan_name'] or 'PreMarketML Pro'}")
        if sub_status['expiry_date']:
            st.write(f"**Renews on**: {sub_status['expiry_date'].strftime('%B %d, %Y')}")
        
        st.markdown("---")
        st.write("**Manage your subscription:**")
        
        if st.button("📋 Open Billing Portal", key="billing_portal"):
            domains = os.environ.get('REPLIT_DOMAINS', '').split(',')
            return_url = f"https://{domains[0]}" if domains else "/"
            
            portal = manager.create_portal_session(
                sub_status['customer_id'],
                return_url
            )
            if portal:
                st.markdown(f"[Click here to manage billing]({portal.url})")
                st.info("You'll be redirected to Stripe's secure billing portal.")
    else:
        st.info("🔒 **No Active Subscription**")
        st.write("Subscribe to PreMarketML Pro to unlock all features:")
        
        st.markdown("""
        **Pro Features Include:**
        - 🧠 LSTM Neural Network Predictions
        - 📊 YOLOv8 Chart Pattern Detection
        - 🤖 AI Multi-Agent Market Analysis
        - 📈 Batch Portfolio Processing
        - ⚡ Priority GPU Processing
        - 📥 Export Reports (JSON/Markdown)
        """)
        
        products = manager.list_products()
        
        if products:
            for product in products:
                prices = manager.list_prices(product.id)
                
                for price in prices:
                    amount = price.unit_amount / 100 if price.unit_amount else 0
                    interval = price.recurring.interval if price.recurring else 'one-time'
                    
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.write(f"**{product.name}** - ${amount:.2f}/{interval}")
                        if product.description:
                            st.caption(product.description)
                    
                    with col2:
                        if st.button("Subscribe", key=f"sub_{price.id}"):
                            domains = os.environ.get('REPLIT_DOMAINS', '').split(',')
                            base_url = f"https://{domains[0]}" if domains else ""
                            
                            customer_email = f"{replit_username}@users.replit.com" if replit_username else user_identifier
                            
                            session = manager.create_checkout_session(
                                price_id=price.id,
                                customer_email=customer_email,
                                success_url=f"{base_url}?subscription=success",
                                cancel_url=f"{base_url}?subscription=cancelled",
                                replit_username=replit_username
                            )
                            
                            if session:
                                st.markdown(f"[Complete payment]({session.url})")
                                st.info("Click the link above to complete your subscription.")
        else:
            st.info("Subscription plans are being set up. Please check back soon.")


def is_user_authorized(user_email: Optional[str] = None) -> Tuple[bool, str]:
    """
    Check if user is authorized to access the app
    
    Returns:
        Tuple of (is_authorized, reason)
    """
    from utils.app_gate import is_owner
    
    if is_owner():
        return True, "owner"
    
    if not user_email:
        user_info = st.session_state.get('user_info', {})
        user_email = user_info.get('email') or user_info.get('name')
    
    if not user_email:
        return False, "not_authenticated"
    
    sub_status = check_user_subscription(user_email)
    
    if sub_status['is_subscribed']:
        return True, "subscribed"
    
    return False, "no_subscription"


def render_token_purchase_ui():
    """Render token purchase UI in Streamlit"""
    from utils.token_manager import (
        TOKEN_PACKAGES, TOKEN_COSTS, OperationType,
        get_token_manager, format_token_balance, get_low_balance_warning
    )
    from utils.auth import get_replit_user
    
    st.subheader("🪙 Compute Tokens")
    
    st.markdown("""
    **Pay-As-You-Go Compute Credits**
    
    Tokens power the AI and machine learning features of PreMarketML. Each operation 
    uses tokens based on its compute intensity. This pay-per-use model means you only 
    pay for what you use.
    
    *Most of the cost goes directly to GPU compute for running advanced ML models 
    like LSTM neural networks and YOLOv8 pattern detection.*
    """)
    
    user = get_replit_user()
    if not user:
        st.info("Please sign in to purchase and use tokens.")
        return
    
    user_id = user.get('id', '')
    username = user.get('name', '')
    
    if not user_id:
        st.warning("Unable to identify user. Please refresh the page.")
        return
    
    token_manager = get_token_manager()
    wallet = token_manager.get_or_create_wallet(user_id, username)
    balance = wallet.get('balance', 0)
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Current Balance", format_token_balance(balance))
    with col2:
        st.metric("Total Purchased", format_token_balance(wallet.get('total_purchased', 0)))
    with col3:
        st.metric("Total Used", format_token_balance(wallet.get('total_spent', 0)))
    
    warning = get_low_balance_warning(balance)
    if warning and balance < 25:
        if balance <= 0:
            st.error(warning)
        else:
            st.warning(warning)
    
    st.markdown("---")
    st.markdown("### 💳 Buy Token Packages")
    
    manager = get_stripe_manager()
    
    if not manager.is_configured():
        st.warning("Payment system is being configured. Please check back later.")
        return
    
    cols = st.columns(3)
    
    package_details = [
        ('starter', '🟢 Starter', 'Best for trying out'),
        ('standard', '🔵 Standard', 'Most popular'),
        ('premium', '🟣 Premium', 'Best value'),
    ]
    
    for i, (key, title, subtitle) in enumerate(package_details):
        pkg = TOKEN_PACKAGES[key]
        total_tokens = pkg['tokens'] + pkg.get('bonus', 0)
        price = pkg['price_cents'] / 100
        per_token = price / total_tokens
        
        with cols[i]:
            st.markdown(f"**{title}**")
            st.caption(subtitle)
            st.markdown(f"### ${price:.2f}")
            st.markdown(f"**{total_tokens:,} tokens**")
            if pkg.get('bonus', 0) > 0:
                st.caption(f"Includes {pkg['bonus']} bonus tokens!")
            st.caption(f"${per_token:.3f} per token")
            
            if st.button(f"Buy {pkg['name']}", key=f"buy_{key}", use_container_width=True):
                domains = os.environ.get('REPLIT_DOMAINS', '').split(',')
                base_url = f"https://{domains[0]}" if domains else ""
                
                customer_email = f"{username}@users.replit.com"
                
                session = manager.create_token_checkout_session(
                    package_key=key,
                    customer_email=customer_email,
                    success_url=f"{base_url}?token_purchase=success&session_id={{CHECKOUT_SESSION_ID}}",
                    cancel_url=f"{base_url}?token_purchase=cancelled",
                    user_id=user_id,
                    replit_username=username
                )
                
                if session:
                    st.markdown(f"[Complete Payment]({session.url})")
                    st.info("Click the link above to complete your purchase.")
                else:
                    st.error("Unable to create checkout session. Please try again.")
    
    st.markdown("---")
    st.markdown("### 📊 Token Costs by Operation")
    
    cost_data = [
        ("Quick Prediction", OperationType.QUICK_PREDICTION, "~30 seconds"),
        ("Pattern Detection", OperationType.PATTERN_DETECTION, "~3 minutes"),
        ("AI Agent Call", OperationType.AI_AGENT_CALL, "~1 minute"),
        ("XGBoost Training", OperationType.XGBOOST_TRAINING, "~5 minutes"),
        ("Random Forest Training", OperationType.RANDOM_FOREST_TRAINING, "~4 minutes"),
        ("Full Report", OperationType.FULL_REPORT, "~5 minutes"),
        ("LSTM Training", OperationType.LSTM_TRAINING, "~15 minutes"),
        ("GRU Training", OperationType.GRU_TRAINING, "~15 minutes"),
        ("BiLSTM Training", OperationType.BILSTM_TRAINING, "~18 minutes"),
        ("Batch Analysis", OperationType.BATCH_ANALYSIS, "~20 minutes"),
        ("Ensemble Training", OperationType.ENSEMBLE_TRAINING, "~25 minutes"),
    ]
    
    col1, col2 = st.columns(2)
    
    for i, (name, op_type, duration) in enumerate(cost_data):
        cost = TOKEN_COSTS.get(op_type, 0)
        target_col = col1 if i % 2 == 0 else col2
        with target_col:
            st.markdown(f"**{name}**: {cost} tokens ({duration})")
    
    st.markdown("---")
    st.markdown("### 📜 Transaction History")
    
    transactions = token_manager.get_transaction_history(user_id, limit=10)
    
    if transactions:
        for tx in transactions:
            tx_type = tx.get('transaction_type', '')
            amount = tx.get('amount', 0)
            desc = tx.get('description', '')
            created = tx.get('created_at', '')
            
            if tx_type == 'credit':
                icon = "🟢"
                sign = "+"
            elif tx_type == 'refund':
                icon = "🔵"
                sign = "+"
            else:
                icon = "🔴"
                sign = "-"
            
            st.markdown(f"{icon} **{sign}{amount}** - {desc} ({created[:16] if created else 'N/A'})")
    else:
        st.info("No transactions yet.")


def process_token_purchase_callback():
    """Process token purchase callback from Stripe checkout"""
    import streamlit as st
    
    query_params = st.query_params
    
    if query_params.get('token_purchase') == 'success':
        session_id = query_params.get('session_id')
        
        if session_id:
            manager = get_stripe_manager()
            purchase_info = manager.verify_token_purchase(session_id)
            
            if purchase_info:
                from utils.token_manager import get_token_manager
                
                token_manager = get_token_manager()
                user_id = purchase_info.get('user_id')
                username = purchase_info.get('replit_username', '')
                tokens = purchase_info.get('tokens', 0)
                
                if user_id and tokens > 0:
                    success, message, new_balance = token_manager.add_tokens(
                        user_id=user_id,
                        username=username,
                        amount=tokens,
                        description=f"Purchased {purchase_info.get('package_key', 'tokens')} package",
                        stripe_session_id=session_id
                    )
                    
                    if success:
                        st.success(f"Successfully added {tokens} tokens to your account!")
                        st.balloons()
                        
                        del st.query_params['token_purchase']
                        if 'session_id' in st.query_params:
                            del st.query_params['session_id']
                        
                        return True
            
            st.warning("Unable to verify purchase. If you were charged, please contact support.")
        
        try:
            del st.query_params['token_purchase']
        except:
            pass
    
    elif query_params.get('token_purchase') == 'cancelled':
        st.info("Token purchase was cancelled.")
        try:
            del st.query_params['token_purchase']
        except:
            pass
    
    return False
