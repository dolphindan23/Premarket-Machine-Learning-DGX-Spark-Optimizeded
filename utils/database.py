import psycopg2
import os
from datetime import datetime
from contextlib import contextmanager

class Database:
    def __init__(self):
        self.connection_string = os.getenv('DATABASE_URL')
    
    @contextmanager
    def get_connection(self):
        """Context manager for database connections"""
        conn = psycopg2.connect(self.connection_string)
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()
    
    def get_user_by_username(self, username):
        """Get user by username"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT user_id, email, username, tier, subscription_status, password_hash FROM users WHERE user_id = %s",
                (username,)
            )
            user = cursor.fetchone()
            
            if user:
                return {
                    'user_id': user[0],
                    'email': user[1],
                    'username': user[2],
                    'tier': user[3],
                    'subscription_status': user[4],
                    'password_hash': user[5]
                }
            return None
    
    def create_user(self, user_id, email, username, password_hash):
        """Create a new user with hashed password"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """INSERT INTO users (user_id, email, username, password_hash, tier) 
                   VALUES (%s, %s, %s, %s, 'free') 
                   RETURNING user_id, email, username, tier, subscription_status""",
                (user_id, email, username, password_hash)
            )
            new_user = cursor.fetchone()
            
            return {
                'user_id': new_user[0],
                'email': new_user[1],
                'username': new_user[2],
                'tier': new_user[3],
                'subscription_status': new_user[4]
            }
    
    def get_or_create_user(self, user_id, email=None, username=None):
        """Get existing user or create new one with free tier (backward compatibility)"""
        user = self.get_user_by_username(user_id)
        if user:
            return user
        
        return {
            'user_id': user_id,
            'email': email,
            'username': username,
            'tier': 'free',
            'subscription_status': None
        }
    
    def get_upload_count(self, user_id):
        """Get total CSV uploads for a user"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT COUNT(*) FROM csv_uploads WHERE user_id = %s",
                (user_id,)
            )
            count = cursor.fetchone()[0]
            return count
    
    def record_csv_upload(self, user_id, ticker_symbol=None):
        """Record a new CSV upload"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO csv_uploads (user_id, ticker_symbol) VALUES (%s, %s)",
                (user_id, ticker_symbol)
            )
    
    def update_user_tier(self, user_id, tier, subscription_id=None, subscription_status=None):
        """Update user's tier and subscription info"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """UPDATE users 
                   SET tier = %s, subscription_id = %s, subscription_status = %s, updated_at = %s
                   WHERE user_id = %s""",
                (tier, subscription_id, subscription_status, datetime.now(), user_id)
            )
    
    def record_payment(self, user_id, stripe_payment_id, amount, payment_type, status='completed'):
        """Record a payment transaction"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """INSERT INTO payments (user_id, stripe_payment_id, amount, payment_type, status)
                   VALUES (%s, %s, %s, %s, %s)""",
                (user_id, stripe_payment_id, amount, payment_type, status)
            )
    
    def can_upload_csv(self, user_id):
        """Check if user can upload a CSV based on their tier and usage"""
        user = self.get_or_create_user(user_id)
        upload_count = self.get_upload_count(user_id)
        
        tier = user['tier']
        
        if tier == 'subscription' and user['subscription_status'] == 'active':
            return True, upload_count, "Unlimited uploads with your subscription"
        
        if tier == 'free' and upload_count == 0:
            return True, upload_count, "Free tier: 1 CSV remaining"
        
        if tier == 'pay_per_use':
            purchased_credits = self.get_available_credits(user_id)
            if purchased_credits > 0:
                return True, upload_count, f"Pay-per-use: {purchased_credits} credit(s) remaining"
            else:
                return False, upload_count, "No credits remaining. Purchase more to continue."
        
        return False, upload_count, "Upload limit reached. Please upgrade your plan."
    
    def get_available_credits(self, user_id):
        """Get number of available upload credits for pay-per-use tier"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """SELECT COUNT(*) FROM payments 
                   WHERE user_id = %s AND payment_type = 'pay_per_use' AND status = 'completed'""",
                (user_id,)
            )
            total_payments = cursor.fetchone()[0]
            
            cursor.execute(
                "SELECT COUNT(*) FROM csv_uploads WHERE user_id = %s",
                (user_id,)
            )
            total_uploads = cursor.fetchone()[0]
            
            free_tier_allowance = 1
            credits_purchased = total_payments
            credits_used = max(0, total_uploads - free_tier_allowance)
            
            return max(0, credits_purchased - credits_used)
