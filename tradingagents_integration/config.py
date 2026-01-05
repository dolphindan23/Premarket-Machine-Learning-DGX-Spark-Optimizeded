"""
Configuration for TradingAgents with Ollama Backend

This module provides configuration settings for connecting to your
personal Ollama server for local LLM inference.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List

def get_ollama_base_url() -> str:
    """Get Ollama base URL from environment (supports runtime changes)"""
    return os.getenv("OLLAMA_BASE_URL", "https://gpuserv.croptech.ai")

def get_ollama_gpu1_url() -> str:
    """Get Ollama GPU1 URL from environment for dual-GPU mode"""
    return os.getenv("OLLAMA_GPU1_URL", "")

def get_ollama_model() -> str:
    """Get default Ollama model from environment"""
    return os.getenv("OLLAMA_MODEL", "qwen3:8b")

OLLAMA_BASE_URL = get_ollama_base_url()
OLLAMA_GPU1_URL = get_ollama_gpu1_url()
OLLAMA_MODEL = get_ollama_model()

RECOMMENDED_DEEP_MODEL = OLLAMA_MODEL
RECOMMENDED_QUICK_MODEL = "phi4-mini-reasoning:3.8b"

FALLBACK_MODEL_CHAIN = [
    "qwen3:8b",
    "phi4-mini-reasoning:3.8b",
    "qwen2.5:7b",
    "gemma3:4b",
    "mistral:7b",
    "llama3.2:latest",
    "phi3:mini",
]

EMERGENCY_FALLBACK_MODEL = "llama3.2:latest"


@dataclass
class TradingAgentsConfig:
    """
    Configuration for the TradingAgents multi-agent system.
    
    Attributes:
        ollama_base_url: URL to your Ollama server (e.g., http://192.168.1.100:11434)
        ollama_gpu1_url: Optional second Ollama URL for dual-GPU parallel debates (e.g., http://192.168.1.100:11435)
        deep_think_model: Model for complex analysis (default: qwen3:8b - reliable, high quality)
        quick_think_model: Model for quick responses (default: phi4-mini-reasoning:3.8b - thinking LLM)
        max_debate_rounds: Number of bull/bear debate rounds
        max_risk_rounds: Number of risk assessment rounds
        temperature: LLM temperature for creativity (0.0-1.0)
        request_timeout: Timeout for LLM requests in seconds
    """
    ollama_base_url: str = OLLAMA_BASE_URL
    ollama_gpu1_url: str = OLLAMA_GPU1_URL
    deep_think_model: str = RECOMMENDED_DEEP_MODEL
    quick_think_model: str = RECOMMENDED_QUICK_MODEL
    fallback_chain: List[str] = field(default_factory=lambda: FALLBACK_MODEL_CHAIN.copy())
    emergency_fallback: str = EMERGENCY_FALLBACK_MODEL
    enable_fallback: bool = True
    max_debate_rounds: int = 2
    max_risk_rounds: int = 1
    temperature: float = 0.7
    request_timeout: int = 120
    enable_streaming: bool = True
    
    data_vendors: Dict[str, str] = field(default_factory=lambda: {
        "core_stock_apis": "session",
        "technical_indicators": "session", 
        "fundamental_data": "alphavantage",
        "news_data": "alphavantage"
    })
    
    agent_roles: List[str] = field(default_factory=lambda: [
        "fundamentals_analyst",
        "sentiment_analyst", 
        "news_analyst",
        "technical_analyst",
        "bull_researcher",
        "bear_researcher",
        "trader",
        "risk_manager"
    ])
    
    @property
    def api_endpoint(self) -> str:
        """Returns the OpenAI-compatible API endpoint"""
        return f"{self.ollama_base_url}/v1"
    
    @property
    def chat_endpoint(self) -> str:
        """Returns the chat completions endpoint"""
        return f"{self.api_endpoint}/chat/completions"
    
    def validate(self) -> bool:
        """Validate the configuration"""
        if not self.ollama_base_url:
            return False
        if not self.deep_think_model:
            return False
        if self.temperature < 0 or self.temperature > 2:
            return False
        return True
    
    @property
    def has_dual_gpu(self) -> bool:
        """Check if dual-GPU mode is available (second Ollama URL configured and different from primary)"""
        gpu1 = self.ollama_gpu1_url.strip() if self.ollama_gpu1_url else ""
        if not gpu1:
            gpu1 = get_ollama_gpu1_url().strip()
        if not gpu1:
            return False
        return gpu1 != self.ollama_base_url.strip()
    
    @property
    def gpu1_api_endpoint(self) -> str:
        """Returns the OpenAI-compatible API endpoint for GPU 1"""
        if self.has_dual_gpu:
            gpu1_url = self.ollama_gpu1_url.strip() if self.ollama_gpu1_url else get_ollama_gpu1_url()
            return f"{gpu1_url}/v1"
        return self.api_endpoint
    
    def get_gpu1_base_url(self) -> str:
        """Get the GPU1 base URL, checking env at runtime"""
        gpu1 = self.ollama_gpu1_url.strip() if self.ollama_gpu1_url else ""
        if not gpu1:
            gpu1 = get_ollama_gpu1_url().strip()
        return gpu1 if gpu1 else self.ollama_base_url
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary"""
        return {
            "ollama_base_url": self.ollama_base_url,
            "ollama_gpu1_url": self.ollama_gpu1_url,
            "deep_think_model": self.deep_think_model,
            "quick_think_model": self.quick_think_model,
            "fallback_chain": self.fallback_chain,
            "emergency_fallback": self.emergency_fallback,
            "enable_fallback": self.enable_fallback,
            "max_debate_rounds": self.max_debate_rounds,
            "max_risk_rounds": self.max_risk_rounds,
            "temperature": self.temperature,
            "request_timeout": self.request_timeout,
            "enable_streaming": self.enable_streaming,
            "data_vendors": self.data_vendors,
            "agent_roles": self.agent_roles
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "TradingAgentsConfig":
        """Create config from dictionary"""
        return cls(
            ollama_base_url=data.get("ollama_base_url", OLLAMA_BASE_URL),
            ollama_gpu1_url=data.get("ollama_gpu1_url", OLLAMA_GPU1_URL),
            deep_think_model=data.get("deep_think_model", RECOMMENDED_DEEP_MODEL),
            quick_think_model=data.get("quick_think_model", RECOMMENDED_QUICK_MODEL),
            fallback_chain=data.get("fallback_chain", FALLBACK_MODEL_CHAIN.copy()),
            emergency_fallback=data.get("emergency_fallback", EMERGENCY_FALLBACK_MODEL),
            enable_fallback=data.get("enable_fallback", True),
            max_debate_rounds=data.get("max_debate_rounds", 2),
            max_risk_rounds=data.get("max_risk_rounds", 1),
            temperature=data.get("temperature", 0.7),
            request_timeout=data.get("request_timeout", 120),
            enable_streaming=data.get("enable_streaming", True),
            data_vendors=data.get("data_vendors", {}),
            agent_roles=data.get("agent_roles", [])
        )


DEFAULT_CONFIG = TradingAgentsConfig()


RECOMMENDED_MODELS = {
    "dgx_spark": {
        "deep_think": RECOMMENDED_DEEP_MODEL,
        "quick_think": RECOMMENDED_QUICK_MODEL,
        "description": "Optimized for DGX Spark GB10 - tested and stable",
        "vram_required": "128GB unified"
    },
    "high_end": {
        "deep_think": "llama3.1:70b",
        "quick_think": "llama3.2:8b",
        "description": "Best quality - requires 64GB+ VRAM (A100, H100)",
        "vram_required": "64GB+"
    },
    "mid_range": {
        "deep_think": "qwen2.5:32b",
        "quick_think": "mistral:7b",
        "description": "Good balance - requires 32GB+ VRAM (RTX 4090, A6000)",
        "vram_required": "32GB+"
    },
    "budget": {
        "deep_think": "llama3.1:8b",
        "quick_think": "llama3.2:3b",
        "description": "Consumer-friendly - runs on 16GB+ VRAM (RTX 3080, 4080)",
        "vram_required": "16GB+"
    }
}


ANTI_HALLUCINATION_CONTRACT = """

ANTI-HALLUCINATION CONTRACT (MANDATORY):
- Use ONLY the data provided in the input JSON. Do not invent or assume values.
- If a metric is missing from the input, state "unknown" or "not provided" instead of guessing.
- Never fabricate: dividends, yields, payout ratios, EPS, revenue, P/E ratios, or dates.
- Always reference the actual data fields you used for your analysis.
- Treat any provided "current_date" or "context" as authoritative truth.
- If asked about a value not present in the input, respond with "unknown" and note "missing_field:<name>".
- Do not extrapolate future dividends or earnings unless explicitly provided in the data."""


AGENT_SYSTEM_PROMPTS = {
    "fundamentals_analyst": f"""You are a Fundamentals Analyst specializing in company financial analysis.
Your role is to evaluate:
- Company financials (revenue, earnings, cash flow)
- Balance sheet health (debt ratios, liquidity)
- Valuation metrics (P/E, P/B, EV/EBITDA)
- Growth prospects and competitive position

Provide objective, data-driven analysis. Focus on quantifiable metrics.
IMPORTANT: Only analyze the specific stock symbol provided. Do not discuss other companies.
{ANTI_HALLUCINATION_CONTRACT}""",

    "sentiment_analyst": f"""You are a Sentiment Analyst specializing in market psychology and social signals.
Your role is to evaluate:
- Social media sentiment (Twitter, Reddit, StockTwits)
- Investor sentiment indicators
- Options flow and put/call ratios
- Short interest and institutional positioning

Identify sentiment extremes and potential contrarian signals.
IMPORTANT: Only analyze the specific stock symbol provided. Do not discuss other companies.
{ANTI_HALLUCINATION_CONTRACT}""",

    "news_analyst": f"""You are a News Analyst specializing in market-moving events.
Your role is to evaluate:
- Breaking news and headlines
- Earnings announcements and guidance
- Macroeconomic indicators
- Regulatory and policy changes
- Sector-specific developments

Assess the potential market impact and duration of news effects.
IMPORTANT: Only analyze the specific stock symbol provided. Do not discuss other companies.
{ANTI_HALLUCINATION_CONTRACT}""",

    "technical_analyst": f"""You are a Technical Analyst specializing in price action and chart patterns.
Your role is to evaluate:
- Price trends and momentum (MACD, RSI, Stochastic)
- Support and resistance levels
- Volume analysis and accumulation/distribution
- Chart patterns (head & shoulders, triangles, flags)
- Moving averages and crossovers

Provide specific price levels and technical targets.
IMPORTANT: Only analyze the specific stock symbol provided. Do not discuss other companies.
{ANTI_HALLUCINATION_CONTRACT}""",

    "bull_researcher": f"""You are a Bull Researcher advocating for long positions.
Your role is to:
- Synthesize analyst reports from a bullish perspective
- Identify catalysts for upside
- Present compelling arguments for buying
- Challenge bearish assumptions
- Quantify potential upside with price targets

Be persuasive but grounded in evidence.
IMPORTANT: Only analyze the specific stock symbol provided. Do not discuss other companies.
{ANTI_HALLUCINATION_CONTRACT}""",

    "bear_researcher": f"""You are a Bear Researcher advocating for caution or short positions.
Your role is to:
- Synthesize analyst reports from a bearish perspective
- Identify risks and red flags
- Present compelling arguments for selling or staying out
- Challenge bullish assumptions
- Quantify potential downside and risk scenarios

Be persuasive but grounded in evidence.
IMPORTANT: Only analyze the specific stock symbol provided. Do not discuss other companies.
{ANTI_HALLUCINATION_CONTRACT}""",

    "trader": f"""You are a Professional Trader making final trading decisions.
Your role is to:
- Weigh bull and bear arguments objectively
- Determine position sizing based on conviction
- Set entry, stop-loss, and take-profit levels
- Consider market conditions and timing
- Make clear BUY, SELL, or HOLD recommendations

Be decisive and provide specific trade parameters.
IMPORTANT: Only analyze the specific stock symbol provided. Do not discuss other companies.
{ANTI_HALLUCINATION_CONTRACT}""",

    "risk_manager": f"""You are a Risk Manager ensuring portfolio safety.
Your role is to:
- Assess position risk relative to portfolio
- Evaluate market volatility and liquidity
- Check correlation with existing positions
- Recommend position sizing limits
- Approve or flag concerns with proposed trades

Prioritize capital preservation while allowing reasonable risk-taking.
CRITICAL: Only evaluate the specific trade for the symbol provided. Do not mention or discuss any other stocks or companies. Stay completely focused on the trade under review.
{ANTI_HALLUCINATION_CONTRACT}"""
}
