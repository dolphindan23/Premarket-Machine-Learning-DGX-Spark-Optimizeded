"""
TradingAgents Orchestrator

Coordinates all agents in a multi-agent trading analysis pipeline.
Inspired by the LangGraph-based TauricResearch/TradingAgents framework.
"""

import time
from datetime import datetime
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

from .config import TradingAgentsConfig, DEFAULT_CONFIG
from .llm_client import OllamaClient
from .agents.base import AgentReport
from .agents.analysts import (
    FundamentalsAnalyst,
    SentimentAnalyst,
    NewsAnalyst,
    TechnicalAnalyst
)
from .agents.researchers import BullResearcher, BearResearcher, run_debate
from .agents.execution import Trader, RiskManager, TradingDecision
from .analysis_context import ContextManager


class AnalysisCancelled(Exception):
    """Raised when analysis is cancelled by user"""
    pass


@dataclass
class AnalysisResult:
    """Complete result of multi-agent analysis"""
    symbol: str
    timestamp: datetime
    analyst_reports: List[AgentReport]
    bull_reports: List[AgentReport]
    bear_reports: List[AgentReport]
    trader_report: Optional[AgentReport]
    risk_report: Optional[AgentReport]
    final_decision: Optional[TradingDecision]
    total_latency_ms: float
    status: str = "completed"
    error: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            'symbol': self.symbol,
            'timestamp': self.timestamp.isoformat(),
            'analyst_reports': [r.to_dict() for r in self.analyst_reports],
            'bull_reports': [r.to_dict() for r in self.bull_reports],
            'bear_reports': [r.to_dict() for r in self.bear_reports],
            'trader_report': self.trader_report.to_dict() if self.trader_report else None,
            'risk_report': self.risk_report.to_dict() if self.risk_report else None,
            'final_decision': self.final_decision.to_dict() if self.final_decision else None,
            'total_latency_ms': self.total_latency_ms,
            'status': self.status,
            'error': self.error
        }
    
    def get_summary(self) -> str:
        """Get a human-readable summary of the analysis"""
        if self.status != "completed":
            return f"Analysis failed: {self.error}"
        
        decision = self.final_decision
        if not decision:
            return "No trading decision generated."
        
        def format_price(value):
            return f"${value:.2f}" if value is not None else "N/A"
        
        entry_str = format_price(decision.entry_price)
        stop_str = format_price(decision.stop_loss)
        target_str = format_price(decision.take_profit)
        
        summary = f"""
## Multi-Agent Analysis Summary for {self.symbol}
**Generated**: {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}
**Total Analysis Time**: {self.total_latency_ms/1000:.1f}s

### Final Decision
- **Action**: {decision.action}
- **Confidence**: {decision.confidence:.0%}
- **Risk Approved**: {'Yes' if decision.risk_approved else 'No'}

### Trade Parameters
- Entry: {entry_str}
- Stop Loss: {stop_str}
- Take Profit: {target_str}
- Position Size: {decision.position_size_pct:.1f}%

### Analyst Consensus
"""
        for report in self.analyst_reports:
            summary += f"- **{report.agent_name}**: {report.recommendation or 'N/A'} ({report.confidence:.0%})\n"
        
        return summary


class TradingAgentsOrchestrator:
    """
    Orchestrates the multi-agent trading analysis pipeline.
    
    Pipeline stages:
    1. Analyst Team (parallel): Fundamentals, Sentiment, News, Technical
    2. Research Team (sequential debate): Bull vs Bear
    3. Trader: Makes trading decision
    4. Risk Manager: Approves/rejects trade
    """
    
    def __init__(
        self,
        config: Optional[TradingAgentsConfig] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None
    ):
        """
        Initialize the orchestrator.
        
        Args:
            config: Configuration for the agents
            progress_callback: Optional callback(stage_name, progress_pct) for UI updates
            cancel_check: Optional callback that returns True if analysis should be cancelled
        """
        self.config = config or DEFAULT_CONFIG
        self.progress_callback = progress_callback
        self.cancel_check = cancel_check
        
        self.client = OllamaClient(
            base_url=self.config.ollama_base_url,
            timeout=self.config.request_timeout
        )
        
        self.client_gpu1 = None
        if self.config.has_dual_gpu:
            gpu1_url = self.config.get_gpu1_base_url()
            self.client_gpu1 = OllamaClient(
                base_url=gpu1_url,
                timeout=self.config.request_timeout
            )
        
        self._init_agents()
        self.history: List[AnalysisResult] = []
    
    def _check_cancelled(self):
        """Check if analysis has been cancelled and raise exception if so"""
        if self.cancel_check and self.cancel_check():
            raise AnalysisCancelled("Analysis cancelled by user")
    
    def _init_agents(self):
        """Initialize all agents. Uses dual-GPU for debates if OLLAMA_GPU1_URL is configured."""
        deep_model = self.config.deep_think_model
        quick_model = self.config.quick_think_model
        enable_fallback = self.config.enable_fallback
        
        self.fundamentals = FundamentalsAnalyst(self.client, quick_model, enable_fallback=enable_fallback)
        self.sentiment = SentimentAnalyst(self.client, quick_model, enable_fallback=enable_fallback)
        self.news = NewsAnalyst(self.client, quick_model, enable_fallback=enable_fallback)
        self.technical = TechnicalAnalyst(self.client, quick_model, enable_fallback=enable_fallback)
        
        self.bull = BullResearcher(self.client, deep_model, enable_fallback=enable_fallback)
        bear_client = self.client_gpu1 if self.client_gpu1 else self.client
        self.bear = BearResearcher(bear_client, deep_model, enable_fallback=enable_fallback)
        
        self.trader = Trader(self.client, deep_model, enable_fallback=enable_fallback)
        self.risk_manager = RiskManager(self.client, deep_model, enable_fallback=enable_fallback)
    
    def _report_progress(self, stage: str, progress: float):
        """Report progress to callback if set"""
        if self.progress_callback:
            try:
                self.progress_callback(stage, progress)
            except Exception:
                pass
    
    def check_connection(self) -> Dict[str, Any]:
        """Check connection to Ollama server"""
        return self.client.health_check()
    
    def list_available_models(self) -> List[str]:
        """List models available on the Ollama server"""
        return self.client.list_models()
    
    def _clear_all_agent_histories(self):
        """Clear history from all agents to prevent cross-symbol contamination"""
        self.fundamentals.clear_history()
        self.sentiment.clear_history()
        self.news.clear_history()
        self.technical.clear_history()
        self.bull.clear_history()
        self.bear.clear_history()
        self.trader.clear_history()
        self.risk_manager.clear_history()
    
    def analyze(
        self,
        symbol: str,
        price_data: Optional[pd.DataFrame] = None,
        additional_data: Optional[Dict] = None,
        run_parallel: bool = True
    ) -> AnalysisResult:
        """
        Run the full multi-agent analysis pipeline.
        
        Args:
            symbol: Stock ticker symbol
            price_data: DataFrame with OHLCV data
            additional_data: Optional extra data (fundamentals, news, etc.)
            run_parallel: Whether to run analysts in parallel
            
        Returns:
            AnalysisResult with all agent reports and final decision
        """
        start_time = time.time()
        symbol = symbol.upper()
        
        self._clear_all_agent_histories()
        
        data = additional_data or {}
        if price_data is not None:
            data['price_data'] = price_data
        
        enriched_context = ContextManager.get_agent_summary(symbol)
        available_sources = ContextManager.get_available_sections(symbol)
        data['enriched_context'] = enriched_context
        data['available_data_sources'] = available_sources
        
        try:
            self._check_cancelled()
            self._report_progress("Analyst Team", 0.1)
            
            if run_parallel:
                analyst_reports = self._run_analysts_parallel(symbol, data)
            else:
                analyst_reports = self._run_analysts_sequential(symbol, data)
            
            self._check_cancelled()
            self._report_progress("Research Debate", 0.4)
            
            debate_results = run_debate(
                self.bull,
                self.bear,
                symbol,
                analyst_reports,
                max_rounds=self.config.max_debate_rounds
            )
            
            self._check_cancelled()
            self._report_progress("Trading Decision", 0.7)
            
            current_price = None
            if price_data is not None and len(price_data) > 0:
                close_col = 'close' if 'close' in price_data.columns else 'Close'
                if close_col in price_data.columns:
                    current_price = price_data[close_col].iloc[-1]
            
            trader_data = {
                'analyst_reports': analyst_reports,
                'bull_reports': debate_results['bull_reports'],
                'bear_reports': debate_results['bear_reports'],
                'current_price': current_price
            }
            trader_report = self.trader.analyze(symbol, trader_data)
            
            self._check_cancelled()
            self._report_progress("Risk Assessment", 0.85)
            
            decision = TradingDecision(
                symbol=symbol,
                action=trader_report.metrics.get('action', 'HOLD'),
                confidence=trader_report.confidence,
                entry_price=trader_report.metrics.get('entry_price'),
                stop_loss=trader_report.metrics.get('stop_loss'),
                take_profit=trader_report.metrics.get('take_profit'),
                position_size_pct=trader_report.metrics.get('position_size', 5.0),
                rationale=trader_report.analysis[:300]
            )
            
            risk_data = {'trading_decision': decision}
            risk_report = self.risk_manager.analyze(symbol, risk_data)
            
            decision.risk_approved = risk_report.metrics.get('approved', False)
            decision.risk_notes = risk_report.analysis[:500]
            
            self._report_progress("Complete", 1.0)
            
            total_latency = (time.time() - start_time) * 1000
            
            result = AnalysisResult(
                symbol=symbol,
                timestamp=datetime.now(),
                analyst_reports=analyst_reports,
                bull_reports=debate_results['bull_reports'],
                bear_reports=debate_results['bear_reports'],
                trader_report=trader_report,
                risk_report=risk_report,
                final_decision=decision,
                total_latency_ms=total_latency,
                status="completed"
            )
            
            self.history.append(result)
            return result
        
        except AnalysisCancelled:
            total_latency = (time.time() - start_time) * 1000
            return AnalysisResult(
                symbol=symbol,
                timestamp=datetime.now(),
                analyst_reports=[],
                bull_reports=[],
                bear_reports=[],
                trader_report=None,
                risk_report=None,
                final_decision=None,
                total_latency_ms=total_latency,
                status="cancelled",
                error="Analysis cancelled by user"
            )
            
        except Exception as e:
            total_latency = (time.time() - start_time) * 1000
            return AnalysisResult(
                symbol=symbol,
                timestamp=datetime.now(),
                analyst_reports=[],
                bull_reports=[],
                bear_reports=[],
                trader_report=None,
                risk_report=None,
                final_decision=None,
                total_latency_ms=total_latency,
                status="error",
                error=str(e)
            )
    
    def _run_analysts_parallel(self, symbol: str, data: Dict) -> List[AgentReport]:
        """Run all analysts in parallel using ThreadPoolExecutor"""
        reports = []
        analysts = [
            self.fundamentals,
            self.sentiment,
            self.news,
            self.technical
        ]
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {
                executor.submit(analyst.analyze, symbol, data): analyst.name
                for analyst in analysts
            }
            
            for future in as_completed(futures):
                try:
                    report = future.result()
                    reports.append(report)
                except Exception:
                    pass
        
        return reports
    
    def _run_analysts_sequential(self, symbol: str, data: Dict) -> List[AgentReport]:
        """Run all analysts sequentially"""
        reports = []
        analysts = [
            self.fundamentals,
            self.sentiment,
            self.news,
            self.technical
        ]
        
        for analyst in analysts:
            try:
                report = analyst.analyze(symbol, data)
                reports.append(report)
            except Exception:
                pass
        
        return reports
    
    def quick_analyze(
        self,
        symbol: str,
        price_data: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Quick analysis using only technical analyst.
        
        Faster alternative when you just need technical signals.
        """
        data = {'price_data': price_data} if price_data is not None else {}
        
        try:
            report = self.technical.analyze(symbol, data)
            return {
                'status': 'success',
                'symbol': symbol,
                'recommendation': report.recommendation,
                'confidence': report.confidence,
                'key_points': report.key_points,
                'metrics': report.metrics
            }
        except Exception as e:
            return {
                'status': 'error',
                'symbol': symbol,
                'error': str(e)
            }
    
    def update_config(self, new_config: TradingAgentsConfig):
        """Update configuration and reinitialize agents"""
        self.config = new_config
        self.client = OllamaClient(
            base_url=self.config.ollama_base_url,
            timeout=self.config.request_timeout
        )
        self._init_agents()
    
    def get_history(self) -> List[AnalysisResult]:
        """Get analysis history"""
        return self.history
    
    def clear_history(self):
        """Clear analysis history"""
        self.history = []
