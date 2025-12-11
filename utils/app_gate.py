"""
Simple application gate - controls access based on Replit authentication and Stripe subscription.
Shows landing page to visitors, subscription page to non-subscribers, app only to authorized users.
"""

import streamlit as st
from utils.auth import (
    is_authenticated, 
    is_authorized, 
    is_owner,
    get_replit_user,
    render_login_button,
    render_user_menu,
    render_unauthorized_message,
    render_onboarding_checklist
)
from utils.landing_page import render_landing_page, render_signin_buttons


__all__ = ['check_access', 'render_access_gate', 'is_owner', 'render_onboarding_checklist']


def check_access() -> dict:
    """
    Check if user has access to the app.
    Returns dict with:
        - show_app: bool - whether to show main app
        - show_landing: bool - whether to show landing page
        - user: dict or None - current user
    """
    if not is_authenticated():
        return {
            'show_app': False,
            'show_landing': True,
            'show_login': True,
            'show_unauthorized': False,
            'user': None
        }
    
    if not is_authorized():
        return {
            'show_app': False,
            'show_landing': False,
            'show_login': False,
            'show_unauthorized': True,
            'user': get_replit_user()
        }
    
    return {
        'show_app': True,
        'show_landing': False,
        'show_login': False,
        'show_unauthorized': False,
        'user': get_replit_user()
    }


def render_access_gate():
    """
    Main gate function - call this at the start of app.py
    Returns True if user should see the app, False otherwise.
    """
    access = check_access()
    
    if access['show_landing']:
        render_landing_page()
        render_signin_buttons()
        return False
    
    if access['show_unauthorized']:
        render_unauthorized_message()
        return False
    
    if access['show_app']:
        render_user_menu()
        return True
    
    return False
