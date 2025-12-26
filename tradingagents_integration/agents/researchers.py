"""
Research Agents

Bull and Bear researchers that synthesize analyst reports
and engage in structured debates to evaluate opportunities.
"""

from datetime import datetime
from typing import Dict, List, Any

from .base import BaseAgent, AgentReport, get_last_successful_model, set_last_successful_model
from ..config import AGENT_SYSTEM_PROMPTS


class BullResearcher(BaseAgent):
    """
    Bullish researcher that advocates for long positions.
    Synthesizes analyst reports to build a case for buying.
    """
    
    def __init__(self, llm_client: Any, model: str, enable_fallback: bool = True):
        super().__init__(
            name="Bull Researcher",
            agent_type="bull_researcher",
            system_prompt=AGENT_SYSTEM_PROMPTS["bull_researcher"],
            llm_client=llm_client,
            model=model,
            enable_fallback=enable_fallback
        )
    
    def analyze(self, symbol: str, data: Dict) -> AgentReport:
        """
        Build a bullish case from analyst reports.
        
        Expected data keys:
        - analyst_reports: List of AgentReport from analysts
        - bear_argument: Optional previous bear argument to counter
        """
        analyst_summaries = self._compile_analyst_reports(data.get('analyst_reports', []))
        bear_arg = data.get('bear_argument', '')
        
        if bear_arg:
            prompt = f"""
The Bear Researcher has argued:

{bear_arg}

You must counter this bearish argument for {symbol}.

**Analyst Reports Summary**:
{analyst_summaries}

Provide a compelling counter-argument that:
1. Addresses the bear's specific concerns
2. Highlights overlooked bullish factors
3. Provides specific upside catalysts
4. Gives a price target with confidence level
"""
        else:
            prompt = f"""
Synthesize the following analyst reports for {symbol} into a BULLISH investment thesis:

{analyst_summaries}

Your bullish case should include:
1. Key reasons to buy
2. Specific catalysts for upside
3. Price target and timeframe
4. Why the risks are manageable
5. Confidence level (0-100%)

Be persuasive but grounded in the data provided.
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
        
        report = AgentReport(
            agent_name=self.name,
            agent_type=self.agent_type,
            symbol=symbol,
            timestamp=datetime.now(),
            analysis=cleaned_content,
            confidence=self._parse_confidence(cleaned_content),
            key_points=self._extract_key_points(cleaned_content),
            metrics={'debate_round': data.get('debate_round', 1)},
            recommendation="BUY",
            latency_ms=response.latency_ms,
            model_used=model_used
        )
        
        self.history.append(report)
        return report
    
    def _compile_analyst_reports(self, reports: List[AgentReport]) -> str:
        """Compile analyst reports into a summary"""
        if not reports:
            return "No analyst reports available."
        
        summaries = []
        for report in reports:
            summary = f"""
### {report.agent_name}
**Confidence**: {report.confidence:.0%}
**Key Points**: {', '.join(report.key_points[:3])}
**Recommendation**: {report.recommendation or 'N/A'}
"""
            summaries.append(summary)
        
        return "\n".join(summaries)


class BearResearcher(BaseAgent):
    """
    Bearish researcher that advocates for caution or short positions.
    Identifies risks and challenges bullish assumptions.
    """
    
    def __init__(self, llm_client: Any, model: str, enable_fallback: bool = True):
        super().__init__(
            name="Bear Researcher",
            agent_type="bear_researcher",
            system_prompt=AGENT_SYSTEM_PROMPTS["bear_researcher"],
            llm_client=llm_client,
            model=model,
            enable_fallback=enable_fallback
        )
    
    def analyze(self, symbol: str, data: Dict) -> AgentReport:
        """
        Build a bearish case from analyst reports.
        
        Expected data keys:
        - analyst_reports: List of AgentReport from analysts
        - bull_argument: Optional previous bull argument to counter
        """
        analyst_summaries = self._compile_analyst_reports(data.get('analyst_reports', []))
        bull_arg = data.get('bull_argument', '')
        
        if bull_arg:
            prompt = f"""
The Bull Researcher has argued:

{bull_arg}

You must counter this bullish argument for {symbol}.

**Analyst Reports Summary**:
{analyst_summaries}

Provide a compelling counter-argument that:
1. Addresses the bull's specific claims
2. Highlights overlooked risks
3. Provides specific downside catalysts
4. Gives a risk assessment with confidence level
"""
        else:
            prompt = f"""
Synthesize the following analyst reports for {symbol} into a BEARISH or CAUTIOUS thesis:

{analyst_summaries}

Your bearish case should include:
1. Key risks and red flags
2. Specific downside catalysts
3. Potential downside target
4. Why the bullish factors are overstated
5. Confidence level (0-100%)

Be persuasive but grounded in the data provided.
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
        
        report = AgentReport(
            agent_name=self.name,
            agent_type=self.agent_type,
            symbol=symbol,
            timestamp=datetime.now(),
            analysis=cleaned_content,
            confidence=self._parse_confidence(cleaned_content),
            key_points=self._extract_key_points(cleaned_content),
            metrics={'debate_round': data.get('debate_round', 1)},
            recommendation="SELL",
            latency_ms=response.latency_ms,
            model_used=model_used
        )
        
        self.history.append(report)
        return report
    
    def _compile_analyst_reports(self, reports: List[AgentReport]) -> str:
        """Compile analyst reports into a summary"""
        if not reports:
            return "No analyst reports available."
        
        summaries = []
        for report in reports:
            summary = f"""
### {report.agent_name}
**Confidence**: {report.confidence:.0%}
**Key Points**: {', '.join(report.key_points[:3])}
**Recommendation**: {report.recommendation or 'N/A'}
"""
            summaries.append(summary)
        
        return "\n".join(summaries)


def run_debate(
    bull: BullResearcher,
    bear: BearResearcher,
    symbol: str,
    analyst_reports: List[AgentReport],
    max_rounds: int = 2
) -> Dict[str, List[AgentReport]]:
    """
    Run a structured debate between bull and bear researchers.
    
    Args:
        bull: Bull researcher agent
        bear: Bear researcher agent
        symbol: Stock symbol
        analyst_reports: Reports from analyst team
        max_rounds: Number of debate rounds
        
    Returns:
        Dict with 'bull_reports' and 'bear_reports' lists
    """
    bull_reports = []
    bear_reports = []
    
    for round_num in range(1, max_rounds + 1):
        bull_data = {
            'analyst_reports': analyst_reports,
            'debate_round': round_num,
            'bear_argument': bear_reports[-1].analysis if bear_reports else ''
        }
        bull_report = bull.analyze(symbol, bull_data)
        bull_reports.append(bull_report)
        
        bear_data = {
            'analyst_reports': analyst_reports,
            'debate_round': round_num,
            'bull_argument': bull_report.analysis
        }
        bear_report = bear.analyze(symbol, bear_data)
        bear_reports.append(bear_report)
    
    return {
        'bull_reports': bull_reports,
        'bear_reports': bear_reports
    }


def run_debate_parallel(
    bull: BullResearcher,
    bear: BearResearcher,
    symbol: str,
    analyst_reports: List[AgentReport],
    max_rounds: int = 2,
    fast_mode: bool = False,
    timings_callback: Any = None
) -> Dict[str, Any]:
    """
    Run a phase-parallel debate between bull and bear researchers.
    
    Phase-parallel execution:
    - Round 1: Bull and Bear thesis generated in parallel (no prior arguments)
    - Round 2+: Critiques generated in parallel (each responds to other's thesis)
    - Judge phase remains serial (needs all context)
    
    Args:
        bull: Bull researcher agent
        bear: Bear researcher agent
        symbol: Stock symbol
        analyst_reports: Reports from analyst team
        max_rounds: Number of debate rounds
        fast_mode: Skip critique phase (thesis + judge only)
        timings_callback: Optional callback to receive DebateTimings
        
    Returns:
        Dict with 'bull_reports', 'bear_reports', and 'timings'
    """
    import time
    import logging
    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    logger = logging.getLogger(__name__)
    
    try:
        from utils.ollama_client import DebateTimings
        timings = DebateTimings()
    except ImportError:
        timings = None
    
    bull_reports = []
    bear_reports = []
    total_start = time.time()
    
    def run_bull_thesis(round_num: int, bear_arg: str = '') -> AgentReport:
        start = time.time()
        data = {
            'analyst_reports': analyst_reports,
            'debate_round': round_num,
            'bear_argument': bear_arg
        }
        report = bull.analyze(symbol, data)
        elapsed = time.time() - start
        if timings:
            if round_num == 1:
                timings.thesis_bull_s = elapsed
            else:
                timings.critique_bull_s = elapsed
        return report
    
    def run_bear_thesis(round_num: int, bull_arg: str = '') -> AgentReport:
        start = time.time()
        data = {
            'analyst_reports': analyst_reports,
            'debate_round': round_num,
            'bull_argument': bull_arg
        }
        report = bear.analyze(symbol, data)
        elapsed = time.time() - start
        if timings:
            if round_num == 1:
                timings.thesis_bear_s = elapsed
            else:
                timings.critique_bear_s = elapsed
        return report
    
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            logger.debug(f"Running parallel thesis phase for {symbol}")
            
            bull_future = executor.submit(run_bull_thesis, 1, '')
            bear_future = executor.submit(run_bear_thesis, 1, '')
            
            bull_thesis = bull_future.result()
            bear_thesis = bear_future.result()
            
            bull_reports.append(bull_thesis)
            bear_reports.append(bear_thesis)
            
            if not fast_mode and max_rounds >= 2:
                for round_num in range(2, max_rounds + 1):
                    logger.debug(f"Running parallel critique phase round {round_num} for {symbol}")
                    
                    bull_critique_future = executor.submit(
                        run_bull_thesis, round_num, bear_reports[-1].analysis
                    )
                    bear_critique_future = executor.submit(
                        run_bear_thesis, round_num, bull_reports[-1].analysis
                    )
                    
                    bull_critique = bull_critique_future.result()
                    bear_critique = bear_critique_future.result()
                    
                    bull_reports.append(bull_critique)
                    bear_reports.append(bear_critique)
    
    except Exception as e:
        logger.warning(f"Parallel debate failed, falling back to serial: {e}")
        return run_debate(bull, bear, symbol, analyst_reports, max_rounds)
    
    if timings:
        timings.total_s = time.time() - total_start
        timings.tokens_generated = sum(r.latency_ms for r in bull_reports + bear_reports) // 10
        if bull_reports:
            timings.model_used = bull_reports[0].model_used or bull.model
        timings.log_summary()
    
    result = {
        'bull_reports': bull_reports,
        'bear_reports': bear_reports,
    }
    
    if timings:
        result['timings'] = timings.to_dict()
        if timings_callback:
            timings_callback(timings)
    
    return result
