"""
Admin Dashboard - User statistics and analytics for PreMarketML admins.
Only accessible by admin accounts.
"""

import streamlit as st
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, Any, List, Tuple
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


def get_usage_db_path() -> str:
    """Get the path to the usage database"""
    return 'usage_tracking.db'


def get_recent_sessions(limit: int = 50) -> List[Dict]:
    """Get recent user sessions with details"""
    try:
        conn = sqlite3.connect(get_usage_db_path())
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT user_id, username, access_level, session_start, last_activity
            FROM user_sessions
            ORDER BY session_start DESC
            LIMIT ?
        ''', (limit,))
        
        sessions = []
        for row in cursor.fetchall():
            sessions.append({
                'user_id': row[0],
                'username': row[1],
                'access_level': row[2],
                'session_start': row[3],
                'last_activity': row[4]
            })
        
        conn.close()
        return sessions
    except Exception as e:
        return []


def get_hourly_activity(days: int = 7) -> List[Tuple]:
    """Get hourly activity breakdown"""
    try:
        conn = sqlite3.connect(get_usage_db_path())
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT strftime('%H', session_start) as hour, COUNT(*) as count
            FROM user_sessions
            WHERE session_start > datetime('now', ?)
            GROUP BY hour
            ORDER BY hour
        ''', (f'-{days} days',))
        
        result = cursor.fetchall()
        conn.close()
        return result
    except Exception:
        return []


def get_access_denied_attempts() -> List[Dict]:
    """Get users who were denied access (free tier trying premium features)"""
    try:
        conn = sqlite3.connect(get_usage_db_path())
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT username, access_level, COUNT(*) as session_count, 
                   MAX(session_start) as last_seen
            FROM user_sessions
            WHERE access_level IN ('free', 'none')
            GROUP BY username
            ORDER BY session_count DESC
            LIMIT 20
        ''')
        
        users = []
        for row in cursor.fetchall():
            users.append({
                'username': row[0],
                'access_level': row[1],
                'session_count': row[2],
                'last_seen': row[3]
            })
        
        conn.close()
        return users
    except Exception:
        return []


def render_admin_dashboard():
    """Render the admin dashboard with user statistics"""
    from utils.access_control import get_user_access_level, AccessLevel, get_user_stats, get_stripe_subscriber_stats
    from utils.auth import get_replit_user, is_dev_mode
    
    user = get_replit_user()
    access_level = get_user_access_level(user) if user else None
    
    if not is_dev_mode() and access_level != AccessLevel.ADMIN:
        st.error("Access denied. Admin only.")
        return
    
    st.markdown("""
    <style>
        .admin-stat-card {
            background: linear-gradient(135deg, #1a1a2e, #0f0f1a);
            border: 1px solid #00ff88;
            border-radius: 12px;
            padding: 1.5rem;
            text-align: center;
            margin-bottom: 1rem;
        }
        .admin-stat-value {
            font-size: 2.5rem;
            font-weight: bold;
            color: #00ff88;
        }
        .admin-stat-label {
            color: #888;
            font-size: 0.9rem;
            margin-top: 0.5rem;
        }
        .admin-section {
            background: #1a1a1a;
            border-radius: 12px;
            padding: 1.5rem;
            margin: 1rem 0;
            border: 1px solid #333;
        }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("## Admin Dashboard")
    st.markdown("Real-time user statistics and analytics")
    
    st.markdown("---")
    
    user_stats = get_user_stats()
    stripe_stats = get_stripe_subscriber_stats()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="admin-stat-card">
            <div class="admin-stat-value">{user_stats.get('active_users_24h', 0)}</div>
            <div class="admin-stat-label">Active Today</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="admin-stat-card">
            <div class="admin-stat-value">{user_stats.get('active_users_7d', 0)}</div>
            <div class="admin-stat-label">Active (7 days)</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="admin-stat-card">
            <div class="admin-stat-value">{user_stats.get('active_users_30d', 0)}</div>
            <div class="admin-stat-label">Active (30 days)</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        mrr = stripe_stats.get('mrr', 0)
        st.markdown(f"""
        <div class="admin-stat-card">
            <div class="admin-stat-value">${mrr:.0f}</div>
            <div class="admin-stat-label">Monthly Revenue</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### Subscription Overview")
    
    sub_col1, sub_col2, sub_col3 = st.columns(3)
    
    with sub_col1:
        active_subs = stripe_stats.get('active_subscribers', 0)
        st.metric("Active Subscribers", active_subs)
    
    with sub_col2:
        total_subs = stripe_stats.get('total_subscribers', 0)
        st.metric("Total Subscribers (All Time)", total_subs)
    
    with sub_col3:
        if stripe_stats.get('configured'):
            st.success("Stripe Connected")
        else:
            st.warning("Stripe Not Configured")
    
    st.markdown("### Access Level Breakdown")
    
    access_breakdown = user_stats.get('access_breakdown', {})
    if access_breakdown:
        access_df = pd.DataFrame([
            {'Access Level': k, 'Users': v} 
            for k, v in access_breakdown.items()
        ])
        
        if not access_df.empty:
            fig = px.pie(
                access_df, 
                names='Access Level', 
                values='Users',
                color='Access Level',
                color_discrete_map={
                    'admin': '#00ff88',
                    'paid': '#00ccff',
                    'free': '#ffaa00',
                    'none': '#ff4444'
                }
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e0e0e0')
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No access level data yet")
    
    st.markdown("### Daily Usage Trend")
    
    daily_usage = user_stats.get('daily_usage', [])
    if daily_usage:
        usage_df = pd.DataFrame(daily_usage, columns=['Date', 'Actions'])
        
        fig = px.area(
            usage_df,
            x='Date',
            y='Actions',
            title=''
        )
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e0e0e0'),
            xaxis=dict(gridcolor='#333'),
            yaxis=dict(gridcolor='#333')
        )
        fig.update_traces(fillcolor='rgba(0, 255, 136, 0.3)', line_color='#00ff88')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No usage data yet")
    
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.markdown("### Top Features Used")
        
        top_features = user_stats.get('top_features', [])
        if top_features:
            features_df = pd.DataFrame(top_features, columns=['Feature', 'Count'])
            
            fig = px.bar(
                features_df,
                x='Count',
                y='Feature',
                orientation='h',
                color='Count',
                color_continuous_scale=['#1a1a1a', '#00ff88']
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e0e0e0'),
                showlegend=False,
                coloraxis_showscale=False
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No feature usage data yet")
    
    with col_right:
        st.markdown("### Activity by Hour")
        
        hourly = get_hourly_activity()
        if hourly:
            hourly_df = pd.DataFrame(hourly, columns=['Hour', 'Sessions'])
            hourly_df['Hour'] = hourly_df['Hour'].astype(int)
            
            fig = px.bar(
                hourly_df,
                x='Hour',
                y='Sessions',
                color='Sessions',
                color_continuous_scale=['#1a1a1a', '#00ccff']
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e0e0e0'),
                showlegend=False,
                coloraxis_showscale=False,
                xaxis=dict(tickmode='linear', dtick=4)
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No hourly data yet")
    
    st.markdown("### Recent Sessions")
    
    sessions = get_recent_sessions(30)
    if sessions:
        sessions_df = pd.DataFrame(sessions)
        
        def format_access(level):
            colors = {
                'admin': '🟢',
                'paid': '🔵',
                'free': '🟡',
                'none': '🔴'
            }
            return f"{colors.get(level, '⚪')} {level}"
        
        sessions_df['Access'] = sessions_df['access_level'].apply(format_access)
        sessions_df['Started'] = pd.to_datetime(sessions_df['session_start']).dt.strftime('%Y-%m-%d %H:%M')
        
        display_df = sessions_df[['username', 'Access', 'Started']].copy()
        display_df.columns = ['Username', 'Access Level', 'Session Started']
        
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.info("No session data yet")
    
    st.markdown("### Free Users (Potential Conversions)")
    
    free_users = get_access_denied_attempts()
    if free_users:
        free_df = pd.DataFrame(free_users)
        free_df['Last Seen'] = pd.to_datetime(free_df['last_seen']).dt.strftime('%Y-%m-%d %H:%M')
        
        display_free = free_df[['username', 'session_count', 'Last Seen']].copy()
        display_free.columns = ['Username', 'Visit Count', 'Last Seen']
        
        st.dataframe(display_free, use_container_width=True, hide_index=True)
        st.caption("These users signed in but don't have a subscription - potential customers!")
    else:
        st.info("No free user data yet")
    
    st.markdown("---")
    st.caption(f"Dashboard refreshed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def is_admin() -> bool:
    """Check if current user is an admin"""
    import os
    from utils.access_control import get_user_access_level, AccessLevel
    from utils.auth import get_replit_user, is_dev_mode
    
    user = get_replit_user()
    
    if is_dev_mode():
        if user:
            access_level = get_user_access_level(user)
            return access_level == AccessLevel.ADMIN
        owner = os.getenv('REPL_OWNER', '')
        if owner:
            return True
        return True
    
    if not user:
        return False
    
    access_level = get_user_access_level(user)
    return access_level == AccessLevel.ADMIN
