"""
Database utilities for user authentication and subscriptions.
Uses PostgreSQL for persistent storage.
"""

import os
import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
import streamlit as st


def get_db_connection():
    """Get a database connection using DATABASE_URL."""
    database_url = os.getenv('DATABASE_URL')
    if not database_url:
        raise Exception("DATABASE_URL not configured")
    return psycopg2.connect(database_url, cursor_factory=RealDictCursor)


def create_or_get_user(email: str, name: str, provider: str, 
                       provider_user_id: str, avatar_url: str = None) -> Dict[str, Any]:
    """
    Create a new user or get existing user by provider credentials.
    Returns the user record.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO users (email, name, provider, provider_user_id, avatar_url, last_login)
                VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                ON CONFLICT (provider, provider_user_id) 
                DO UPDATE SET 
                    email = EXCLUDED.email,
                    name = EXCLUDED.name,
                    avatar_url = EXCLUDED.avatar_url,
                    last_login = CURRENT_TIMESTAMP
                RETURNING *
            """, (email, name, provider, provider_user_id, avatar_url))
            user = dict(cur.fetchone())
            conn.commit()
            
            ensure_subscription_exists(user['id'])
            
            return user
    finally:
        conn.close()


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """Get user by ID."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM users WHERE id = %s", (user_id,))
            result = cur.fetchone()
            return dict(result) if result else None
    finally:
        conn.close()


def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    """Get user by email."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM users WHERE email = %s", (email,))
            result = cur.fetchone()
            return dict(result) if result else None
    finally:
        conn.close()


def ensure_subscription_exists(user_id: int) -> Dict[str, Any]:
    """Ensure a subscription record exists for user, create trial if not."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM subscriptions WHERE user_id = %s", (user_id,))
            sub = cur.fetchone()
            
            if sub:
                return dict(sub)
            
            trial_start = datetime.utcnow()
            trial_end = trial_start + timedelta(hours=24)
            
            cur.execute("""
                INSERT INTO subscriptions (user_id, tier, status, trial_started_at, trial_ends_at)
                VALUES (%s, 'free_trial', 'active', %s, %s)
                RETURNING *
            """, (user_id, trial_start, trial_end))
            sub = dict(cur.fetchone())
            conn.commit()
            return sub
    finally:
        conn.close()


def get_user_subscription(user_id: int) -> Optional[Dict[str, Any]]:
    """Get user's subscription details."""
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
            return dict(result) if result else None
    finally:
        conn.close()


def check_subscription_access(user_id: int) -> Dict[str, Any]:
    """
    Check if user has valid subscription access.
    Returns dict with 'has_access', 'tier', 'reason', 'expires_at'
    """
    sub = get_user_subscription(user_id)
    
    if not sub:
        return {
            'has_access': False,
            'tier': None,
            'reason': 'no_subscription',
            'expires_at': None
        }
    
    now = datetime.utcnow()
    
    if sub['tier'] == 'free_trial':
        if sub['trial_ends_at'] and now < sub['trial_ends_at'].replace(tzinfo=None):
            return {
                'has_access': True,
                'tier': 'free_trial',
                'reason': 'trial_active',
                'expires_at': sub['trial_ends_at'],
                'time_remaining': sub['trial_ends_at'].replace(tzinfo=None) - now
            }
        else:
            return {
                'has_access': False,
                'tier': 'free_trial',
                'reason': 'trial_expired',
                'expires_at': sub['trial_ends_at']
            }
    
    if sub['status'] != 'active':
        return {
            'has_access': False,
            'tier': sub['tier'],
            'reason': f'subscription_{sub["status"]}',
            'expires_at': sub['current_period_end']
        }
    
    if sub['current_period_end']:
        if now < sub['current_period_end'].replace(tzinfo=None):
            return {
                'has_access': True,
                'tier': sub['tier'],
                'reason': 'subscription_active',
                'expires_at': sub['current_period_end']
            }
        else:
            return {
                'has_access': False,
                'tier': sub['tier'],
                'reason': 'subscription_expired',
                'expires_at': sub['current_period_end']
            }
    
    return {
        'has_access': True,
        'tier': sub['tier'],
        'reason': 'subscription_active',
        'expires_at': None
    }


def update_subscription_from_stripe(user_id: int, stripe_customer_id: str,
                                     stripe_subscription_id: str, tier: str,
                                     status: str, period_start: datetime,
                                     period_end: datetime) -> Dict[str, Any]:
    """Update subscription from Stripe webhook data."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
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
                  period_start, period_end, user_id))
            sub = dict(cur.fetchone())
            conn.commit()
            return sub
    finally:
        conn.close()


def record_payment(user_id: int, stripe_payment_id: str, amount_cents: int,
                   currency: str, tier: str, status: str) -> Dict[str, Any]:
    """Record a payment in history."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO payment_history 
                (user_id, stripe_payment_id, amount_cents, currency, tier, status)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING *
            """, (user_id, stripe_payment_id, amount_cents, currency, tier, status))
            payment = dict(cur.fetchone())
            conn.commit()
            return payment
    finally:
        conn.close()


def get_payment_history(user_id: int, limit: int = 10) -> list:
    """Get user's payment history."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT * FROM payment_history 
                WHERE user_id = %s 
                ORDER BY created_at DESC 
                LIMIT %s
            """, (user_id, limit))
            return [dict(row) for row in cur.fetchall()]
    finally:
        conn.close()


PRICING_TIERS = {
    'free_trial': {
        'name': '24-Hour Free Trial',
        'price': 0,
        'duration': '24 hours',
        'features': [
            'Full app access',
            'AI-powered predictions',
            'Technical analysis',
            'Pattern detection',
            'Options pricing'
        ]
    },
    'weekly': {
        'name': 'Weekly Plan',
        'price': 9.99,
        'price_cents': 999,
        'duration': '7 days',
        'stripe_price_id': None,
        'features': [
            'Full app access',
            'AI-powered predictions',
            'Technical analysis',
            'Pattern detection',
            'Options pricing',
            'Priority support',
            'Weekly market updates'
        ]
    },
    'monthly': {
        'name': 'Monthly Plan',
        'price': 29.99,
        'price_cents': 2999,
        'duration': '30 days',
        'stripe_price_id': None,
        'features': [
            'Full app access',
            'AI-powered predictions',
            'Technical analysis',
            'Pattern detection',
            'Options pricing',
            'Priority support',
            'Weekly market updates',
            'Save 25% vs weekly'
        ]
    },
    'yearly': {
        'name': 'Annual Plan',
        'price': 199.99,
        'price_cents': 19999,
        'duration': '1 year',
        'stripe_price_id': None,
        'features': [
            'Full app access',
            'AI-powered predictions',
            'Technical analysis',
            'Pattern detection',
            'Options pricing',
            'Priority support',
            'Weekly market updates',
            'Save 45% vs monthly',
            'Early access to new features'
        ]
    }
}
