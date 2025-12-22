"""
Execution Agents

Trader and Risk Manager that make final trading decisions.
"""

from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

from .base import BaseAgent, AgentReport, get_last_successful_model, set_last_successful_model
from ..config import AGENT_SYSTEM_PROMPTS


@dataclass
class TradingDecision:
    """Represents a final trading decision"""
    symbol: str
    action: str
    confidence: float
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    position_size_pct: float = 0.0
    rationale: str = ""
    risk_approved: bool = False
    risk_notes: str = ""
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
    
    def to_dict(self) -> Dict:
        return {
            'symbol': self.symbol,
            'action': self.action,
            'confidence': self.confidence,
            'entry_price': self.entry_price,
            'stop_loss': self.stop_loss,
            'take_profit': self.take_profit,
            'position_size_pct': self.position_size_pct,
            'rationale': self.rationale,
            'risk_approved': self.risk_approved,
            'risk_notes': self.risk_notes,
            'timestamp': self.timestamp.isoformat()
        }


class Trader(BaseAgent):
    """
    Professional trader that weighs research and makes trading decisions.
    """
    
    def __init__(self, llm_client: Any, model: str, enable_fallback: bool = True):
        super().__init__(
            name="Trader",
            agent_type="trader",
            system_prompt=AGENT_SYSTEM_PROMPTS["trader"],
            llm_client=llm_client,
            model=model,
            enable_fallback=enable_fallback
        )
    
    def analyze(self, symbol: str, data: Dict) -> AgentReport:
        """
        Make a trading decision based on research.
        
        Expected data keys:
        - bull_reports: List of bull researcher reports
        - bear_reports: List of bear researcher reports
        - analyst_reports: Original analyst reports
        - current_price: Current stock price
        """
        research_summary = self._summarize_research(data)
        current_price = data.get('current_price', 'Unknown')
        
        prompt = f"""
Based on the following research for {symbol}, make a trading decision:

**Current Price**: ${current_price}

**Research Summary**:
{research_summary}

Make a DECISIVE trading decision with:
1. ACTION: BUY, SELL, or HOLD
2. CONFIDENCE: 0-100%
3. ENTRY PRICE: Specific price level
4. STOP LOSS: Protective stop level
5. TAKE PROFIT: Target price(s)
6. POSITION SIZE: % of portfolio (1-10%)
7. RATIONALE: Brief explanation

Format your response clearly with these specific fields.
Be decisive - the market rewards conviction.
"""
        
        response, model_used = self.llm_client.generate_analysis_with_fallback(
            system_prompt=self.system_prompt,
            user_prompt=prompt,
            model=self.model,
            last_successful_model=get_last_successful_model()
        )
        
        if response.finish_reason in ["stop", "length"]:
            set_last_successful_model(model_used)
        
        cleaned_content = self._clean_response(response.content, symbol)
        
        decision = self._parse_decision(cleaned_content, symbol, current_price)
        
        report = AgentReport(
            agent_name=self.name,
            agent_type=self.agent_type,
            symbol=symbol,
            timestamp=datetime.now(),
            analysis=cleaned_content,
            confidence=decision.confidence,
            key_points=self._extract_key_points(cleaned_content),
            metrics={
                'action': decision.action,
                'entry_price': decision.entry_price,
                'stop_loss': decision.stop_loss,
                'take_profit': decision.take_profit,
                'position_size': decision.position_size_pct
            },
            recommendation=decision.action,
            latency_ms=response.latency_ms,
            model_used=model_used
        )
        
        self.history.append(report)
        return report
    
    def _summarize_research(self, data: Dict) -> str:
        """Summarize bull and bear research"""
        summaries = []
        
        bull_reports = data.get('bull_reports', [])
        if bull_reports:
            latest_bull = bull_reports[-1]
            summaries.append(f"""
### BULLISH CASE (Confidence: {latest_bull.confidence:.0%})
{latest_bull.analysis[:500]}...
""")
        
        bear_reports = data.get('bear_reports', [])
        if bear_reports:
            latest_bear = bear_reports[-1]
            summaries.append(f"""
### BEARISH CASE (Confidence: {latest_bear.confidence:.0%})
{latest_bear.analysis[:500]}...
""")
        
        if not summaries:
            analyst_reports = data.get('analyst_reports', [])
            for report in analyst_reports:
                summaries.append(f"""
### {report.agent_name} (Confidence: {report.confidence:.0%})
Recommendation: {report.recommendation or 'N/A'}
""")
        
        return "\n".join(summaries) if summaries else "No research available."
    
    def _parse_decision(self, text: str, symbol: str, current_price: Any) -> TradingDecision:
        """Parse trading decision from LLM response"""
        import re
        
        action = "HOLD"
        action_patterns = [
            (r'\bACTION[:\s]+(\w+)', 1),
            (r'\b(BUY|SELL|HOLD)\b', 1),
            (r'recommend\w*\s+(buying|selling|holding)', 1)
        ]
        for pattern, group in action_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                action_str = match.group(group).upper()
                if 'BUY' in action_str:
                    action = "BUY"
                elif 'SELL' in action_str:
                    action = "SELL"
                else:
                    action = "HOLD"
                break
        
        confidence = self._parse_confidence(text)
        
        def extract_price(patterns: List[str]) -> Optional[float]:
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    try:
                        return float(match.group(1).replace(',', ''))
                    except ValueError:
                        continue
            return None
        
        try:
            if isinstance(current_price, str):
                current_price = float(current_price.replace('$', '').replace(',', ''))
        except (ValueError, AttributeError):
            current_price = None
        
        entry_price = extract_price([
            r'entry[:\s]+\$?(\d+\.?\d*)',
            r'entry\s+price[:\s]+\$?(\d+\.?\d*)',
            r'buy\s+at[:\s]+\$?(\d+\.?\d*)'
        ])
        if entry_price is None and current_price:
            entry_price = current_price
        
        stop_loss = extract_price([
            r'stop[:\s]+\$?(\d+\.?\d*)',
            r'stop.?loss[:\s]+\$?(\d+\.?\d*)',
            r'protective\s+stop[:\s]+\$?(\d+\.?\d*)'
        ])
        
        take_profit = extract_price([
            r'target[:\s]+\$?(\d+\.?\d*)',
            r'take.?profit[:\s]+\$?(\d+\.?\d*)',
            r'profit\s+target[:\s]+\$?(\d+\.?\d*)'
        ])
        
        position_size = 5.0
        size_match = re.search(r'position[:\s]+(\d+)%', text, re.IGNORECASE)
        if size_match:
            position_size = min(float(size_match.group(1)), 10.0)
        
        return TradingDecision(
            symbol=symbol,
            action=action,
            confidence=confidence,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size_pct=position_size,
            rationale=text[:300]
        )


class RiskManager(BaseAgent):
    """
    Risk manager that evaluates and approves/rejects trading decisions.
    """
    
    def __init__(self, llm_client: Any, model: str, enable_fallback: bool = True):
        super().__init__(
            name="Risk Manager",
            agent_type="risk_manager",
            system_prompt=AGENT_SYSTEM_PROMPTS["risk_manager"],
            llm_client=llm_client,
            model=model,
            enable_fallback=enable_fallback
        )
    
    def analyze(self, symbol: str, data: Dict) -> AgentReport:
        """
        Evaluate a trading decision for risk.
        
        Expected data keys:
        - trading_decision: TradingDecision or dict
        - portfolio_value: Optional current portfolio value
        - existing_positions: Optional list of existing positions
        """
        decision = data.get('trading_decision', {})
        if isinstance(decision, TradingDecision):
            decision = decision.to_dict()
        
        prompt = f"""
IMPORTANT: You are evaluating a trade for {symbol} ONLY. Do not discuss any other stocks or companies.

## Trade Under Review: {symbol}

**Proposed Trade Parameters**:
- Symbol: {symbol}
- Action: {decision.get('action', 'N/A')}
- Entry Price: ${decision.get('entry_price', 'N/A')}
- Stop Loss: ${decision.get('stop_loss', 'N/A')}
- Take Profit: ${decision.get('take_profit', 'N/A')}
- Position Size: {decision.get('position_size_pct', 0)}% of portfolio
- Trader Confidence: {decision.get('confidence', 0):.0%}

**Your Risk Assessment for {symbol} Must Include**:
1. Risk/Reward ratio analysis for this {symbol} trade
2. Position sizing appropriateness
3. Stop loss adequacy relative to {symbol}'s volatility
4. Market volatility considerations for {symbol}

**Your Decision Format**:
- **Decision**: APPROVE or REJECT (for {symbol} only)
- **Confidence**: 0-100%
- **Risk Notes**: Key concerns or modifications needed for this {symbol} trade

Stay focused on {symbol}. Do not mention other stocks.
"""
        
        response, model_used = self.llm_client.generate_analysis_with_fallback(
            system_prompt=self.system_prompt,
            user_prompt=prompt,
            model=self.model,
            last_successful_model=get_last_successful_model()
        )
        
        if response.finish_reason in ["stop", "length"]:
            set_last_successful_model(model_used)
        
        cleaned_content = self._clean_response(response.content, symbol)
        
        approved = self._parse_approval(cleaned_content)
        
        report = AgentReport(
            agent_name=self.name,
            agent_type=self.agent_type,
            symbol=symbol,
            timestamp=datetime.now(),
            analysis=cleaned_content,
            confidence=self._parse_confidence(cleaned_content),
            key_points=self._extract_key_points(cleaned_content),
            metrics={
                'approved': approved,
                'original_action': decision.get('action'),
                'original_size': decision.get('position_size_pct')
            },
            recommendation="APPROVED" if approved else "REJECTED",
            latency_ms=response.latency_ms,
            model_used=model_used
        )
        
        self.history.append(report)
        return report
    
    def _parse_approval(self, text: str) -> bool:
        """Parse whether the trade was approved based on explicit decision patterns."""
        import re
        text_lower = text.lower()
        
        decision_patterns = [
            r'\*?\*?decision\*?\*?\s*[:=]\s*\*?\*?(approve|reject)',
            r'decision\s*[:=]\s*(approve|reject)',
            r'(approve|reject)\s+(?:this\s+)?(?:trade|position|transaction)',
            r'(?:i|we)\s+(?:will\s+)?(approve|reject)',
            r'recommendation\s*[:=]\s*\*?\*?(approved|rejected)',
        ]
        
        for pattern in decision_patterns:
            match = re.search(pattern, text_lower)
            if match:
                decision_word = match.group(1) if match.group(1) else match.group(0)
                return 'approve' in decision_word
        
        has_reject = any(phrase in text_lower for phrase in ['reject', 'rejected', 'deny', 'do not proceed', 'cannot approve'])
        has_approve = any(phrase in text_lower for phrase in ['approve', 'approved', 'accept', 'proceed with'])
        
        if has_reject and has_approve:
            return False
        elif has_approve:
            return True
        elif has_reject:
            return False
        
        return False
    
    def review_decision(
        self,
        decision: TradingDecision,
        portfolio_value: float = 100000
    ) -> TradingDecision:
        """
        Review and potentially modify a trading decision.
        
        Returns updated decision with risk approval status.
        """
        data = {
            'trading_decision': decision,
            'portfolio_value': portfolio_value
        }
        
        report = self.analyze(decision.symbol, data)
        
        decision.risk_approved = report.metrics.get('approved', False)
        decision.risk_notes = report.analysis[:500]
        
        return decision
