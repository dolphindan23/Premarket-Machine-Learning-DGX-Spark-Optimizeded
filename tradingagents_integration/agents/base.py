"""
Base Agent Class

Provides the foundation for all specialized trading agents.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime
import json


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
        model: str
    ):
        self.name = name
        self.agent_type = agent_type
        self.system_prompt = system_prompt
        self.llm_client = llm_client
        self.model = model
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
    
    def _build_data_prompt(self, symbol: str, data: Dict) -> str:
        """Build a user prompt from the provided data"""
        data_str = json.dumps(data, indent=2, default=str)
        return f"""
Analyze the following data for {symbol}:

{data_str}

Provide your analysis including:
1. Key findings and observations
2. Confidence level (0-100%)
3. Specific metrics or indicators
4. Overall assessment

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
