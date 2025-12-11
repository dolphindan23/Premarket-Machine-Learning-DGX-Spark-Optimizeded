"""
Access control module with admin privileges, access levels, and resource limits.
Provides tiered access: admin > paid > free with feature gating.
"""

import os
import sqlite3
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional, Dict, List, Tuple, Any
from functools import lru_cache

ADMIN_EMAILS = [
    "danquevas@gmail.com",
    "danielac95@gmail.com"
]

SUPPORT_EMAIL = "cavemanlabs@outlook.com"

ADMIN_USERNAMES = [
    "danquevas",
]


class AccessLevel(Enum):
    ADMIN = "admin"
    PAID = "paid"
    FREE = "free"
    NONE = "none"


FREE_TIER_LIMITS = {
    'ai_agent_calls_per_day': 3,
    'lstm_predictions_per_day': 1,
    'pattern_detection_per_day': 2,
    'batch_jobs_per_day': 0,
    'max_data_rows': 500,
    'allowed_datasets': ['sample'],
    'allowed_tabs': [
        'Quick Start',
        'Market Overview',
        'Get Data',
        'Technical Charts',
        'Settings',
        'Support'
    ],
    'restricted_tabs': [
        'Predictions',
        'Market Insights',
        'Options Lab',
        'AI Agents',
        'Batch Lab'
    ]
}


PAID_TIER_LIMITS = {
    'ai_agent_calls_per_day': 100,
    'lstm_predictions_per_day': 50,
    'pattern_detection_per_day': 100,
    'batch_jobs_per_day': 20,
    'max_data_rows': None,
    'allowed_datasets': ['all'],
    'allowed_tabs': 'all',
    'restricted_tabs': []
}


ADMIN_TIER_LIMITS = {
    'ai_agent_calls_per_day': None,
    'lstm_predictions_per_day': None,
    'pattern_detection_per_day': None,
    'batch_jobs_per_day': None,
    'max_data_rows': None,
    'allowed_datasets': ['all'],
    'allowed_tabs': 'all',
    'restricted_tabs': []
}


def get_usage_db_path() -> str:
    """Get path to usage tracking database"""
    return 'usage_tracking.db'


def init_usage_db():
    """Initialize the usage tracking database"""
    conn = sqlite3.connect(get_usage_db_path())
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS usage_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            username TEXT NOT NULL,
            feature TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            metadata TEXT
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            username TEXT NOT NULL,
            access_level TEXT NOT NULL,
            session_start DATETIME DEFAULT CURRENT_TIMESTAMP,
            last_activity DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_usage_user_feature_time 
        ON usage_logs(user_id, feature, timestamp)
    ''')
    
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_sessions_user 
        ON user_sessions(user_id)
    ''')
    
    conn.commit()
    conn.close()


init_usage_db()


def is_admin_email(email: str) -> bool:
    """Check if email is in admin list"""
    if not email:
        return False
    return email.lower() in [e.lower() for e in ADMIN_EMAILS]


def is_admin_username(username: str) -> bool:
    """Check if username is in admin list"""
    if not username:
        return False
    return username.lower() in [u.lower() for u in ADMIN_USERNAMES]


def get_user_access_level(user: Optional[Dict] = None) -> AccessLevel:
    """
    Determine user's access level based on:
    1. Admin email/username check
    2. Repository owner status
    3. Stripe subscription status
    4. Default to FREE if authenticated, NONE if not
    """
    from utils.auth import is_dev_mode, is_owner, get_replit_user
    
    if is_dev_mode():
        return AccessLevel.ADMIN
    
    if user is None:
        user = get_replit_user()
    
    if not user:
        return AccessLevel.NONE
    
    username = user.get('name', '')
    
    if is_admin_username(username):
        return AccessLevel.ADMIN
    
    if is_owner():
        return AccessLevel.ADMIN
    
    try:
        from utils.stripe_manager import check_user_subscription, get_stripe_manager
        
        manager = get_stripe_manager()
        if manager.is_configured():
            sub_status = check_user_subscription(username)
            
            customer = sub_status.get('customer_id')
            if customer:
                import streamlit as st
                st.session_state['stripe_customer_id'] = customer
                
                try:
                    import stripe
                    cust_obj = stripe.Customer.retrieve(customer)
                    if cust_obj and cust_obj.email:
                        if is_admin_email(cust_obj.email):
                            return AccessLevel.ADMIN
                except:
                    pass
            
            if sub_status.get('is_subscribed'):
                return AccessLevel.PAID
    except ImportError:
        pass
    except Exception as e:
        print(f"Error checking subscription for access level: {e}")
    
    return AccessLevel.FREE


def get_tier_limits(access_level: AccessLevel) -> Dict:
    """Get resource limits for an access level"""
    if access_level == AccessLevel.ADMIN:
        return ADMIN_TIER_LIMITS.copy()
    elif access_level == AccessLevel.PAID:
        return PAID_TIER_LIMITS.copy()
    elif access_level == AccessLevel.FREE:
        return FREE_TIER_LIMITS.copy()
    else:
        return {'allowed_tabs': [], 'restricted_tabs': 'all'}


def log_feature_usage(user_id: str, username: str, feature: str, metadata: str = None):
    """Log a feature usage event"""
    try:
        conn = sqlite3.connect(get_usage_db_path())
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO usage_logs (user_id, username, feature, metadata)
            VALUES (?, ?, ?, ?)
        ''', (user_id, username, feature, metadata))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error logging usage: {e}")


def get_usage_count(user_id: str, feature: str, hours: int = 24) -> int:
    """Get usage count for a feature in the last N hours"""
    try:
        conn = sqlite3.connect(get_usage_db_path())
        cursor = conn.cursor()
        
        cutoff = datetime.now() - timedelta(hours=hours)
        
        cursor.execute('''
            SELECT COUNT(*) FROM usage_logs 
            WHERE user_id = ? AND feature = ? AND timestamp > ?
        ''', (user_id, feature, cutoff.isoformat()))
        
        count = cursor.fetchone()[0]
        conn.close()
        return count
    except Exception as e:
        print(f"Error getting usage count: {e}")
        return 0


def check_feature_limit(user_id: str, username: str, feature: str, access_level: AccessLevel = None) -> Tuple[bool, str, int]:
    """
    Check if user can use a feature based on their tier limits.
    
    Returns:
        (allowed: bool, message: str, remaining: int)
    """
    if access_level is None:
        access_level = get_user_access_level()
    
    limits = get_tier_limits(access_level)
    
    if access_level == AccessLevel.ADMIN:
        return True, "Admin access - unlimited", -1
    
    limit_key = f"{feature}_per_day"
    
    if limit_key not in limits:
        return True, "Feature not limited", -1
    
    daily_limit = limits[limit_key]
    
    if daily_limit is None:
        return True, "Unlimited access", -1
    
    if daily_limit == 0:
        return False, f"This feature requires a paid subscription", 0
    
    current_usage = get_usage_count(user_id, feature, hours=24)
    remaining = daily_limit - current_usage
    
    if remaining <= 0:
        return False, f"Daily limit reached ({daily_limit}/day). Upgrade for more.", 0
    
    return True, f"{remaining} uses remaining today", remaining


def is_tab_allowed(tab_name: str, access_level: AccessLevel = None) -> bool:
    """Check if a tab is accessible for the user's access level"""
    if access_level is None:
        access_level = get_user_access_level()
    
    if access_level in [AccessLevel.ADMIN, AccessLevel.PAID]:
        return True
    
    limits = get_tier_limits(access_level)
    allowed_tabs = limits.get('allowed_tabs', [])
    
    if allowed_tabs == 'all':
        return True
    
    return tab_name in allowed_tabs


def log_session(user_id: str, username: str, access_level: AccessLevel):
    """Log a user session"""
    try:
        conn = sqlite3.connect(get_usage_db_path())
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id FROM user_sessions 
            WHERE user_id = ? 
            AND session_start > datetime('now', '-1 hour')
            ORDER BY session_start DESC LIMIT 1
        ''', (user_id,))
        
        existing = cursor.fetchone()
        
        if existing:
            cursor.execute('''
                UPDATE user_sessions SET last_activity = CURRENT_TIMESTAMP
                WHERE id = ?
            ''', (existing[0],))
        else:
            cursor.execute('''
                INSERT INTO user_sessions (user_id, username, access_level)
                VALUES (?, ?, ?)
            ''', (user_id, username, access_level.value))
        
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error logging session: {e}")


def get_user_stats() -> Dict[str, Any]:
    """Get user statistics for admin dashboard"""
    try:
        conn = sqlite3.connect(get_usage_db_path())
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT COUNT(DISTINCT user_id) FROM user_sessions
            WHERE session_start > datetime('now', '-30 days')
        ''')
        active_users_30d = cursor.fetchone()[0]
        
        cursor.execute('''
            SELECT COUNT(DISTINCT user_id) FROM user_sessions
            WHERE session_start > datetime('now', '-7 days')
        ''')
        active_users_7d = cursor.fetchone()[0]
        
        cursor.execute('''
            SELECT COUNT(DISTINCT user_id) FROM user_sessions
            WHERE session_start > datetime('now', '-1 day')
        ''')
        active_users_24h = cursor.fetchone()[0]
        
        cursor.execute('''
            SELECT access_level, COUNT(DISTINCT user_id) 
            FROM user_sessions 
            WHERE session_start > datetime('now', '-30 days')
            GROUP BY access_level
        ''')
        access_breakdown = dict(cursor.fetchall())
        
        cursor.execute('''
            SELECT feature, COUNT(*) as count
            FROM usage_logs
            WHERE timestamp > datetime('now', '-7 days')
            GROUP BY feature
            ORDER BY count DESC
            LIMIT 10
        ''')
        top_features = cursor.fetchall()
        
        cursor.execute('''
            SELECT DATE(timestamp) as date, COUNT(*) as count
            FROM usage_logs
            WHERE timestamp > datetime('now', '-30 days')
            GROUP BY DATE(timestamp)
            ORDER BY date
        ''')
        daily_usage = cursor.fetchall()
        
        conn.close()
        
        return {
            'active_users_30d': active_users_30d,
            'active_users_7d': active_users_7d,
            'active_users_24h': active_users_24h,
            'access_breakdown': access_breakdown,
            'top_features': top_features,
            'daily_usage': daily_usage
        }
    except Exception as e:
        print(f"Error getting user stats: {e}")
        return {
            'active_users_30d': 0,
            'active_users_7d': 0,
            'active_users_24h': 0,
            'access_breakdown': {},
            'top_features': [],
            'daily_usage': []
        }


def get_stripe_subscriber_stats() -> Dict[str, Any]:
    """Get subscriber statistics from Stripe"""
    try:
        from utils.stripe_manager import get_stripe_manager
        import stripe
        
        manager = get_stripe_manager()
        if not manager.is_configured():
            return {
                'total_subscribers': 0,
                'active_subscribers': 0,
                'mrr': 0,
                'configured': False
            }
        
        active_subs = stripe.Subscription.list(status='active', limit=100)
        total_active = len(active_subs.data)
        
        mrr = 0
        for sub in active_subs.data:
            for item in sub['items']['data']:
                if item['price']['recurring']:
                    amount = item['price']['unit_amount'] / 100
                    interval = item['price']['recurring']['interval']
                    if interval == 'year':
                        mrr += amount / 12
                    else:
                        mrr += amount
        
        all_subs = stripe.Subscription.list(limit=100)
        total_all = len(all_subs.data)
        
        return {
            'total_subscribers': total_all,
            'active_subscribers': total_active,
            'mrr': mrr,
            'configured': True
        }
    except Exception as e:
        print(f"Error getting Stripe stats: {e}")
        return {
            'total_subscribers': 0,
            'active_subscribers': 0,
            'mrr': 0,
            'configured': False,
            'error': str(e)
        }


def render_feature_gate(feature: str, feature_display_name: str = None) -> bool:
    """
    Render a feature gate using the token credit system.
    Returns True if user can proceed (has tokens or is admin), False if blocked.
    Shows token balance and upgrade options for users who need more credits.
    """
    import streamlit as st
    from utils.auth import get_replit_user, is_dev_mode
    
    if is_dev_mode():
        return True
    
    user = get_replit_user()
    
    if not user:
        st.info("Sign in to use this feature and get 10 free tokens to try it out!")
        _render_signin_prompt()
        return False
    
    user_id = user.get('id', '')
    username = user.get('name', '')
    access_level = get_user_access_level(user)
    
    if access_level == AccessLevel.ADMIN:
        return True
    
    try:
        from utils.token_manager import (
            get_token_manager, OperationType, TOKEN_COSTS, 
            format_token_balance, get_low_balance_warning
        )
        
        feature_to_operation = {
            'lstm_predictions': OperationType.LSTM_TRAINING,
            'lstm_training': OperationType.LSTM_TRAINING,
            'pattern_detection': OperationType.PATTERN_DETECTION,
            'ai_agent_calls': OperationType.AI_AGENT_CALL,
            'batch_analysis': OperationType.BATCH_ANALYSIS,
            'full_report': OperationType.FULL_REPORT,
            'quick_prediction': OperationType.QUICK_PREDICTION,
        }
        
        operation = feature_to_operation.get(feature)
        if not operation:
            return True
        
        manager = get_token_manager()
        wallet = manager.get_or_create_wallet(user_id, username)
        balance = wallet.get('balance', 0)
        required = TOKEN_COSTS.get(operation, 0)
        
        if balance >= required:
            warning = get_low_balance_warning(balance)
            if warning:
                st.warning(f"⚡ {warning}")
            return True
        
        display_name = feature_display_name or feature.replace('_', ' ').title()
        st.warning(f"**{display_name}** requires {required} tokens. You have {balance} tokens.")
        _render_token_upgrade_prompt(balance, required)
        return False
        
    except Exception as e:
        print(f"Token gate error: {e}")
        return True


def require_paid_access(feature_name: str = None, show_message: bool = True, 
                         min_tokens: int = 10) -> bool:
    """
    Check if user has sufficient tokens or subscription for premium features.
    Returns True if user has access (admin, subscriber, or has enough tokens).
    
    Args:
        feature_name: Display name for the feature
        show_message: Whether to show upgrade prompts
        min_tokens: Minimum token balance required (default 10)
    """
    import streamlit as st
    from utils.auth import get_replit_user, is_dev_mode
    
    if is_dev_mode():
        return True
    
    user = get_replit_user()
    if not user:
        if show_message:
            st.info("Sign in to access this feature and get 10 free tokens!")
            _render_signin_prompt()
        return False
    
    access_level = get_user_access_level(user)
    
    if access_level in [AccessLevel.ADMIN, AccessLevel.PAID]:
        return True
    
    try:
        from utils.token_manager import get_token_manager
        manager = get_token_manager()
        user_id = user.get('id', '')
        username = user.get('name', '')
        wallet = manager.get_or_create_wallet(user_id, username)
        balance = wallet.get('balance', 0)
        
        if balance >= min_tokens:
            return True
        
        if show_message:
            feature_text = f"**{feature_name}**" if feature_name else "This feature"
            st.warning(f"{feature_text} requires at least {min_tokens} tokens. You have {balance} tokens.")
            _render_token_upgrade_prompt(balance, min_tokens)
        
        return False
        
    except Exception:
        return True


def render_tab_gate(tab_name: str) -> bool:
    """
    Check if user can access a tab. 
    Free tabs are always accessible. Premium tabs require tokens or subscription.
    """
    import streamlit as st
    from utils.auth import get_replit_user, is_dev_mode
    
    FREE_TABS = [
        'Quick Start',
        'Market Overview', 
        'Get Data',
        'Technical Charts',
        'Settings',
        'Support',
        '📚 How to Use',
        '📊 Multi-Graph Dashboard',
        '🌐 Fetch Live Data',
        '🔍 Search & Fetch',
    ]
    
    for free_tab in FREE_TABS:
        if free_tab.lower() in tab_name.lower() or tab_name.lower() in free_tab.lower():
            return True
    
    if is_dev_mode():
        return True
    
    user = get_replit_user()
    if not user:
        st.info(f"Sign in to access **{tab_name}** and get 10 free tokens!")
        _render_signin_prompt()
        return False
    
    user_id = user.get('id', '')
    username = user.get('name', '')
    access_level = get_user_access_level(user)
    
    if access_level in [AccessLevel.ADMIN, AccessLevel.PAID]:
        return True
    
    try:
        from utils.token_manager import get_token_manager
        manager = get_token_manager()
        wallet = manager.get_or_create_wallet(user_id, username)
        balance = wallet.get('balance', 0)
        
        MIN_TOKENS_FOR_PREMIUM_TABS = 5
        
        if balance >= MIN_TOKENS_FOR_PREMIUM_TABS:
            return True
        
        st.warning(f"**{tab_name}** requires at least {MIN_TOKENS_FOR_PREMIUM_TABS} tokens. You have {balance} tokens.")
        _render_token_upgrade_prompt(balance, MIN_TOKENS_FOR_PREMIUM_TABS)
        return False
        
    except Exception:
        return True


def _render_signin_prompt():
    """Render a sign-in prompt for unauthenticated users"""
    import streamlit as st
    
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #1a1a2e, #0a1a3e);
        border: 1px solid #00ffff;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin: 1rem 0;
    ">
        <h4 style="color: #00ffff; margin-bottom: 0.5rem;">🚀 Get Started Free</h4>
        <p style="color: #e0e0e0; margin-bottom: 1rem;">
            Sign in with your Replit account to get <strong>10 free tokens</strong> and try our AI prediction tools!
        </p>
        <a href="/__replauth" style="
            display: inline-block;
            background: linear-gradient(135deg, #ff00ff, #00ffff);
            color: black;
            padding: 0.75rem 1.5rem;
            font-weight: bold;
            border-radius: 8px;
            text-decoration: none;
        ">Sign In with Replit</a>
    </div>
    """, unsafe_allow_html=True)


def _render_token_upgrade_prompt(current_balance: int, required: int):
    """Render upgrade options for users who need more tokens"""
    import streamlit as st
    
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #1a1a2e, #0a1a3e);
        border: 1px solid #00ff88;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    ">
        <h4 style="color: #00ff88; margin-bottom: 1rem;">💎 Get More Tokens</h4>
        <div style="display: flex; gap: 1rem; flex-wrap: wrap; justify-content: center;">
            <div style="
                background: rgba(0, 255, 136, 0.1);
                border: 1px solid #00ff88;
                border-radius: 8px;
                padding: 1rem;
                text-align: center;
                min-width: 140px;
            ">
                <div style="color: #00ff88; font-size: 1.2rem; font-weight: bold;">100 Tokens</div>
                <div style="color: #e0e0e0;">$5</div>
                <div style="color: #888; font-size: 0.8rem;">Great to try</div>
            </div>
            <div style="
                background: rgba(0, 255, 255, 0.1);
                border: 2px solid #00ffff;
                border-radius: 8px;
                padding: 1rem;
                text-align: center;
                min-width: 140px;
            ">
                <div style="color: #00ffff; font-size: 1.2rem; font-weight: bold;">500 Tokens</div>
                <div style="color: #e0e0e0;">$20 <span style="color: #00ff88;">+50 bonus</span></div>
                <div style="color: #888; font-size: 0.8rem;">Most popular</div>
            </div>
            <div style="
                background: rgba(255, 0, 255, 0.1);
                border: 1px solid #ff00ff;
                border-radius: 8px;
                padding: 1rem;
                text-align: center;
                min-width: 140px;
            ">
                <div style="color: #ff00ff; font-size: 1.2rem; font-weight: bold;">Pro Monthly</div>
                <div style="color: #e0e0e0;">$29/mo</div>
                <div style="color: #888; font-size: 0.8rem;">Unlimited access</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.info("Visit the **Settings** tab to purchase tokens or subscribe to Pro.")
