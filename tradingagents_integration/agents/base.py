"""
Base Agent Class

Provides the foundation for all specialized trading agents.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import json

_last_successful_model: Optional[str] = None

def get_last_successful_model() -> Optional[str]:
    """Get the last model that successfully responded"""
    global _last_successful_model
    return _last_successful_model

def set_last_successful_model(model: str):
    """Set the last model that successfully responded"""
    global _last_successful_model
    _last_successful_model = model


@dataclass
class AgentReport:
    """Represents an agent's analysis report"""
    agent_name: str
    agent_type: str
    symbol: str
    timestamp: datetime
    analysis: str
    confidence: float
    key_points: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    recommendation: Optional[str] = None
    latency_ms: float = 0.0
    model_used: str = ""
    
    def to_dict(self) -> Dict:
        return {
            "agent_name": self.agent_name,
            "agent_type": self.agent_type,
            "symbol": self.symbol,
            "timestamp": self.timestamp.isoformat(),
            "analysis": self.analysis,
            "confidence": self.confidence,
            "key_points": self.key_points,
            "metrics": self.metrics,
            "recommendation": self.recommendation,
            "latency_ms": self.latency_ms,
            "model_used": self.model_used
        }
    
    def to_summary(self) -> str:
        """Generate a brief summary for other agents to consume"""
        points = "\n".join([f"  - {p}" for p in self.key_points[:5]])
        return f"""
## {self.agent_name} Report ({self.symbol})
**Confidence**: {self.confidence:.0%}
**Key Findings**:
{points}

**Analysis Summary**:
{self.analysis[:500]}...
"""


class BaseAgent(ABC):
    """
    Base class for all trading agents.
    
    Each agent has:
    - A specific role and expertise area
    - Access to an LLM client for analysis
    - Standard input/output formats
    """
    
    def __init__(
        self,
        name: str,
        agent_type: str,
        system_prompt: str,
        llm_client: Any,
        model: str,
        enable_fallback: bool = True
    ):
        self.name = name
        self.agent_type = agent_type
        self.system_prompt = system_prompt
        self.llm_client = llm_client
        self.model = model
        self.enable_fallback = enable_fallback
        self.history: List[AgentReport] = []
    
    @abstractmethod
    def analyze(self, symbol: str, data: Dict) -> AgentReport:
        """
        Perform analysis on the given data.
        
        Args:
            symbol: Stock ticker symbol
            data: Relevant data for analysis
            
        Returns:
            AgentReport with analysis results
        """
        pass
    
    def clear_history(self):
        """Clear agent's analysis history to prevent cross-symbol contamination"""
        self.history = []
    
    def _build_data_prompt(self, symbol: str, data: Dict) -> str:
        """Build a user prompt from the provided data"""
        enriched_context = data.get('enriched_context', None)
        available_sources = data.get('available_data_sources', [])
        
        data_str = json.dumps(data, indent=2, default=str)
        
        context_section = ""
        if enriched_context and len(available_sources) > 0:
            context_section = f"""
## IMPORTANT: Enriched Analysis Data Available
The following additional analysis has been performed on this stock using other tools.
Incorporate these insights into your analysis:

{enriched_context}

---

"""
        
        return f"""
Analyze the following data for {symbol}:
{context_section}
{data_str}

Provide your analysis including:
1. Key findings and observations
2. Confidence level (0-100%)
3. Specific metrics or indicators
4. Overall assessment
{"5. How the enriched data (LSTM predictions, patterns, etc.) informs your analysis" if context_section else ""}

Be concise but thorough. Focus on actionable insights.
"""
    
    def _parse_confidence(self, text: str) -> float:
        """Extract confidence score from analysis text"""
        import re
        patterns = [
            r'confidence[:\s]+(\d+)%',
            r'(\d+)%\s+confidence',
            r'confidence[:\s]+(\d+\.\d+)',
            r'(\d+)/100'
        ]
        for pattern in patterns:
            match = re.search(pattern, text.lower())
            if match:
                value = float(match.group(1))
                if value > 1:
                    value = value / 100
                return min(max(value, 0), 1)
        return 0.5
    
    def _extract_key_points(self, text: str) -> List[str]:
        """Extract bullet points or key findings from text"""
        import re
        points = []
        patterns = [
            r'[-•*]\s*(.+)',
            r'\d+\.\s*(.+)',
            r'Key\s*(?:finding|point|observation)[s]?[:\s]+(.+)',
        ]
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                cleaned = match.strip()
                if len(cleaned) > 10 and len(cleaned) < 200:
                    points.append(cleaned)
        return points[:10]
    
    def _extract_recommendation(self, text: str) -> Optional[str]:
        """Extract buy/sell/hold recommendation"""
        text_lower = text.lower()
        if any(word in text_lower for word in ['strong buy', 'strongly recommend buying']):
            return "STRONG BUY"
        elif any(word in text_lower for word in ['buy', 'bullish', 'long', 'accumulate']):
            return "BUY"
        elif any(word in text_lower for word in ['strong sell', 'strongly recommend selling']):
            return "STRONG SELL"
        elif any(word in text_lower for word in ['sell', 'bearish', 'short', 'exit']):
            return "SELL"
        elif any(word in text_lower for word in ['hold', 'neutral', 'wait']):
            return "HOLD"
        return None
    
    def _clean_response(self, text: str, symbol: str) -> str:
        """
        Clean LLM response to remove thinking traces and irrelevant content.
        
        Handles DeepSeek-R1 style <think>...</think> blocks and other noise.
        """
        import re
        
        cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'<thinking>.*?</thinking>', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'\[thinking\].*?\[/thinking\]', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        
        cleaned = re.sub(r'^(Hmm|Let me think|Okay so|Wait|Actually),?\s*', '', cleaned, flags=re.MULTILINE | re.IGNORECASE)
        
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
        cleaned = cleaned.strip()
        
        return cleaned
    
    def _chat_with_fallback(
        self,
        messages: List[Any],
        fallback_chain: Optional[List[str]] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> Tuple[Any, str]:
        """
        Send a chat request with automatic fallback support.
        
        Uses the fallback chain from config if available, otherwise
        falls back to direct chat with the primary model.
        
        Args:
            messages: List of ChatMessage objects
            fallback_chain: Optional list of fallback models
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Tuple of (ChatResponse, model_used)
        """
        from ..config import FALLBACK_MODEL_CHAIN
        
        chain = fallback_chain or FALLBACK_MODEL_CHAIN
        last_successful = get_last_successful_model()
        
        if hasattr(self.llm_client, 'chat_with_fallback'):
            response, model_used = self.llm_client.chat_with_fallback(
                messages=messages,
                primary_model=self.model,
                fallback_chain=chain,
                temperature=temperature,
                max_tokens=max_tokens,
                last_successful_model=last_successful,
                allow_fallback=self.enable_fallback
            )
            
            if response.finish_reason in ["stop", "length"]:
                set_last_successful_model(model_used)
            
            return response, model_used
        else:
            response = self.llm_client.chat(
                messages=messages,
                model=self.model,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False
            )
            if response.finish_reason in ["stop", "length"]:
                set_last_successful_model(self.model)
            return response, self.model
