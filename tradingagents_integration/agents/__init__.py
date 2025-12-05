"""
TradingAgents - Agent Modules

This package contains the specialized agents for market analysis:
- Analyst Team: Fundamentals, Sentiment, News, Technical
- Research Team: Bull and Bear researchers
- Execution: Trader and Risk Manager
"""

from .base import BaseAgent, AgentReport, get_last_successful_model, set_last_successful_model
from .analysts import (
    FundamentalsAnalyst,
    SentimentAnalyst,
    NewsAnalyst,
    TechnicalAnalyst
)
from .researchers import BullResearcher, BearResearcher, run_debate
from .execution import Trader, RiskManager, TradingDecision

__all__ = [
    "BaseAgent",
    "AgentReport",
    "get_last_successful_model",
    "set_last_successful_model",
    "FundamentalsAnalyst",
    "SentimentAnalyst", 
    "NewsAnalyst",
    "TechnicalAnalyst",
    "BullResearcher",
    "BearResearcher",
    "run_debate",
    "Trader",
    "RiskManager",
    "TradingDecision"
]
