"""
TradingAgents Integration Module

A multi-agent market analysis system inspired by TauricResearch/TradingAgents.
This implementation uses Ollama for local LLM inference, avoiding OpenAI API costs.

Architecture:
    - Analyst Team: 4 specialized analysts (Fundamentals, Sentiment, News, Technical)
    - Research Team: Bull/Bear researchers that debate the analysis
    - Trader Agent: Makes trading decisions based on research
    - Risk Manager: Evaluates portfolio risk

Compatible with any OpenAI-compatible LLM backend (Ollama, vLLM, LocalAI, etc.)
"""

from .config import TradingAgentsConfig, DEFAULT_CONFIG
from .llm_client import OllamaClient
from .orchestrator import TradingAgentsOrchestrator

__version__ = "1.0.0"
__all__ = [
    "TradingAgentsConfig",
    "DEFAULT_CONFIG", 
    "OllamaClient",
    "TradingAgentsOrchestrator"
]
