"""
Analysis Context Module

Unified data structure that collects results from all analysis tools
(LSTM predictions, YOLOv8 patterns, options pricing, performance metrics)
and makes them available to AI agents for enriched analysis.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
import json


@dataclass
class DataSection:
    """Base class for a section of analysis data"""
    status: str = "missing"  # "available", "stale", "missing"
    timestamp: Optional[datetime] = None
    source: str = ""
    data: Dict[str, Any] = field(default_factory=dict)
    
    def is_available(self) -> bool:
        return self.status == "available"
    
    def is_stale(self, max_age_minutes: int = 60) -> bool:
        if self.timestamp is None:
            return True
        age = (datetime.now() - self.timestamp).total_seconds() / 60
        return age > max_age_minutes
    
    def to_dict(self) -> Dict:
        return {
            "status": self.status,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "source": self.source,
            "data": self.data
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "DataSection":
        timestamp = None
        if data.get("timestamp"):
            try:
                timestamp = datetime.fromisoformat(data["timestamp"])
            except:
                pass
        return cls(
            status=data.get("status", "missing"),
            timestamp=timestamp,
            source=data.get("source", ""),
            data=data.get("data", {})
        )


@dataclass
class MarketDataSection(DataSection):
    """Raw market/price data from CSV or API"""
    pass


@dataclass
class ModelInsightsSection(DataSection):
    """LSTM/ML model predictions and metrics"""
    pass


@dataclass 
class PatternSignalsSection(DataSection):
    """YOLOv8 chart pattern detection results"""
    pass


@dataclass
class OptionsLabSection(DataSection):
    """Options pricing, Greeks, and strategy analysis"""
    pass


@dataclass
class PerformanceMetricsSection(DataSection):
    """Portfolio performance metrics (Sharpe, drawdown, etc.)"""
    pass


@dataclass
class IndicatorSummarySection(DataSection):
    """Technical indicator summaries and signal strengths"""
    pass


@dataclass
class AnalysisContext:
    """
    Unified context containing all analysis data sources.
    
    This is the central data structure that agents use to access
    insights from all tools: LSTM predictions, pattern detection,
    options pricing, performance metrics, etc.
    """
    symbol: str = ""
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    market_data: MarketDataSection = field(default_factory=MarketDataSection)
    model_insights: ModelInsightsSection = field(default_factory=ModelInsightsSection)
    pattern_signals: PatternSignalsSection = field(default_factory=PatternSignalsSection)
    options_lab: OptionsLabSection = field(default_factory=OptionsLabSection)
    performance_metrics: PerformanceMetricsSection = field(default_factory=PerformanceMetricsSection)
    indicator_summary: IndicatorSummarySection = field(default_factory=IndicatorSummarySection)
    
    def update_timestamp(self):
        """Update the last modified timestamp"""
        self.updated_at = datetime.now()
    
    def get_available_sections(self) -> List[str]:
        """Get list of sections that have data available"""
        available = []
        if self.market_data.is_available():
            available.append("market_data")
        if self.model_insights.is_available():
            available.append("model_insights")
        if self.pattern_signals.is_available():
            available.append("pattern_signals")
        if self.options_lab.is_available():
            available.append("options_lab")
        if self.performance_metrics.is_available():
            available.append("performance_metrics")
        if self.indicator_summary.is_available():
            available.append("indicator_summary")
        return available
    
    def get_summary_for_agents(self) -> str:
        """
        Generate a text summary of all available data for agent consumption.
        This is what gets included in agent prompts.
        """
        sections = []
        
        if self.market_data.is_available():
            data = self.market_data.data
            sections.append(f"""
### Market Data (Source: {self.market_data.source})
- Symbol: {self.symbol}
- Latest Price: ${data.get('latest_price', 'N/A')}
- Price Change: {data.get('price_change_pct', 'N/A')}%
- Volume: {data.get('volume', 'N/A')}
- Data Points: {data.get('data_points', 'N/A')} trading days
- Date Range: {data.get('date_range', 'N/A')}
""")
        
        if self.model_insights.is_available():
            data = self.model_insights.data
            sections.append(f"""
### LSTM Model Predictions (Source: {self.model_insights.source})
- Predicted Direction: {data.get('direction', 'N/A')}
- Predicted Change: {data.get('predicted_change_pct', 'N/A')}%
- Prediction Confidence: {data.get('confidence', 'N/A')}%
- Forecast Horizon: {data.get('horizon_days', 'N/A')} days
- Model Accuracy (Historical): {data.get('model_accuracy', 'N/A')}%
- Monte Carlo Range: ${data.get('mc_low', 'N/A')} - ${data.get('mc_high', 'N/A')}
- Training Loss: {data.get('train_loss', 'N/A')}
- Validation Loss: {data.get('val_loss', 'N/A')}
""")
        
        if self.pattern_signals.is_available():
            data = self.pattern_signals.data
            patterns = data.get('patterns', [])
            pattern_list = ", ".join([f"{p['name']} ({p['confidence']:.0%})" for p in patterns]) if patterns else "None detected"
            sections.append(f"""
### Chart Pattern Detection - YOLOv8 (Source: {self.pattern_signals.source})
- Timeframe Analyzed: {data.get('timeframe', 'N/A')}
- Patterns Detected: {pattern_list}
- Dominant Pattern: {data.get('dominant_pattern', 'None')}
- Pattern Implications: {data.get('implications', 'N/A')}
- Detection Confidence: {data.get('overall_confidence', 'N/A')}%
""")
        
        if self.options_lab.is_available():
            data = self.options_lab.data
            sections.append(f"""
### Options Analysis (Source: {self.options_lab.source})
- Option Type: {data.get('option_type', 'N/A')}
- Strike Price: ${data.get('strike', 'N/A')}
- Days to Expiry: {data.get('days_to_expiry', 'N/A')}
- Option Price: ${data.get('price', 'N/A')}
- Implied Volatility: {data.get('iv', 'N/A')}%
- Delta: {data.get('delta', 'N/A')}
- Gamma: {data.get('gamma', 'N/A')}
- Theta: {data.get('theta', 'N/A')}
- Vega: {data.get('vega', 'N/A')}
- Moneyness: {data.get('moneyness', 'N/A')}
""")
        
        if self.performance_metrics.is_available():
            data = self.performance_metrics.data
            sections.append(f"""
### Performance Metrics (Source: {self.performance_metrics.source})
- Total Return: {data.get('total_return', 'N/A')}%
- Annualized Return: {data.get('annualized_return', 'N/A')}%
- Volatility (Annual): {data.get('volatility', 'N/A')}%
- Sharpe Ratio: {data.get('sharpe_ratio', 'N/A')}
- Sortino Ratio: {data.get('sortino_ratio', 'N/A')}
- Max Drawdown: {data.get('max_drawdown', 'N/A')}%
- Win Rate: {data.get('win_rate', 'N/A')}%
- Best Day: {data.get('best_day', 'N/A')}%
- Worst Day: {data.get('worst_day', 'N/A')}%
""")
        
        if self.indicator_summary.is_available():
            data = self.indicator_summary.data
            sections.append(f"""
### Technical Indicators Summary (Source: {self.indicator_summary.source})
- Overall Signal: {data.get('overall_signal', 'N/A')}
- Signal Strength: {data.get('signal_strength', 'N/A')}/100
- RSI (14): {data.get('rsi', 'N/A')} ({data.get('rsi_signal', 'N/A')})
- MACD Signal: {data.get('macd_signal', 'N/A')}
- Moving Average Trend: {data.get('ma_trend', 'N/A')}
- Bollinger Band Position: {data.get('bb_position', 'N/A')}
- Volume Trend: {data.get('volume_trend', 'N/A')}
- Support Level: ${data.get('support', 'N/A')}
- Resistance Level: ${data.get('resistance', 'N/A')}
""")
        
        if not sections:
            return """
### Available Data
No enriched analysis data available. Only basic price data will be used for analysis.
Run the following tools to enhance agent insights:
- LSTM Predictions (for price forecasts)
- Pattern Detection (for chart patterns)
- Options Lab (for derivatives analysis)
- Advanced Analysis (for performance metrics)
"""
        
        header = f"""
## Enriched Analysis Context for {self.symbol}
**Last Updated:** {self.updated_at.strftime('%Y-%m-%d %H:%M:%S')}
**Available Data Sources:** {', '.join(self.get_available_sections())}

---
"""
        return header + "\n".join(sections)
    
    def to_dict(self) -> Dict:
        """Serialize to dictionary"""
        return {
            "symbol": self.symbol,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "market_data": self.market_data.to_dict(),
            "model_insights": self.model_insights.to_dict(),
            "pattern_signals": self.pattern_signals.to_dict(),
            "options_lab": self.options_lab.to_dict(),
            "performance_metrics": self.performance_metrics.to_dict(),
            "indicator_summary": self.indicator_summary.to_dict()
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "AnalysisContext":
        """Deserialize from dictionary"""
        created_at = datetime.now()
        updated_at = datetime.now()
        try:
            if data.get("created_at"):
                created_at = datetime.fromisoformat(data["created_at"])
            if data.get("updated_at"):
                updated_at = datetime.fromisoformat(data["updated_at"])
        except:
            pass
        
        return cls(
            symbol=data.get("symbol", ""),
            created_at=created_at,
            updated_at=updated_at,
            market_data=MarketDataSection.from_dict(data.get("market_data", {})),
            model_insights=ModelInsightsSection.from_dict(data.get("model_insights", {})),
            pattern_signals=PatternSignalsSection.from_dict(data.get("pattern_signals", {})),
            options_lab=OptionsLabSection.from_dict(data.get("options_lab", {})),
            performance_metrics=PerformanceMetricsSection.from_dict(data.get("performance_metrics", {})),
            indicator_summary=IndicatorSummarySection.from_dict(data.get("indicator_summary", {}))
        )


class ContextManager:
    """
    Helper class to manage AnalysisContext in Streamlit session state.
    
    Usage in app.py:
        from tradingagents_integration.analysis_context import ContextManager
        
        # Get or create context for a symbol
        ctx = ContextManager.get_or_create(symbol="AAPL")
        
        # Update with LSTM predictions
        ContextManager.update_model_insights(symbol="AAPL", data={...})
        
        # Get summary for agents
        summary = ContextManager.get_agent_summary(symbol="AAPL")
    """
    
    SESSION_KEY = "agent_analysis_context"
    
    @classmethod
    def _get_session_state(cls):
        """Get streamlit session state (import here to avoid circular imports)"""
        import streamlit as st
        if cls.SESSION_KEY not in st.session_state:
            st.session_state[cls.SESSION_KEY] = {}
        return st.session_state[cls.SESSION_KEY]
    
    @classmethod
    def get_or_create(cls, symbol: str) -> AnalysisContext:
        """Get existing context for symbol or create new one"""
        contexts = cls._get_session_state()
        symbol = symbol.upper()
        
        if symbol not in contexts:
            contexts[symbol] = AnalysisContext(symbol=symbol)
        
        return contexts[symbol]
    
    @classmethod
    def get(cls, symbol: str) -> Optional[AnalysisContext]:
        """Get context for symbol if exists"""
        contexts = cls._get_session_state()
        return contexts.get(symbol.upper())
    
    @classmethod
    def update_market_data(
        cls,
        symbol: str,
        latest_price: float,
        price_change_pct: float,
        volume: int,
        data_points: int,
        date_range: str,
        source: str = "session"
    ):
        """Update market data section"""
        ctx = cls.get_or_create(symbol)
        ctx.market_data = MarketDataSection(
            status="available",
            timestamp=datetime.now(),
            source=source,
            data={
                "latest_price": latest_price,
                "price_change_pct": price_change_pct,
                "volume": volume,
                "data_points": data_points,
                "date_range": date_range
            }
        )
        ctx.update_timestamp()
    
    @classmethod
    def update_model_insights(
        cls,
        symbol: str,
        direction: str,
        predicted_change_pct: float,
        confidence: float,
        horizon_days: int,
        model_accuracy: Optional[float] = None,
        mc_low: Optional[float] = None,
        mc_high: Optional[float] = None,
        train_loss: Optional[float] = None,
        val_loss: Optional[float] = None,
        source: str = "LSTM Model"
    ):
        """Update LSTM model predictions section"""
        ctx = cls.get_or_create(symbol)
        ctx.model_insights = ModelInsightsSection(
            status="available",
            timestamp=datetime.now(),
            source=source,
            data={
                "direction": direction,
                "predicted_change_pct": round(predicted_change_pct, 2),
                "confidence": round(confidence, 1),
                "horizon_days": horizon_days,
                "model_accuracy": round(model_accuracy, 1) if model_accuracy else None,
                "mc_low": round(mc_low, 2) if mc_low else None,
                "mc_high": round(mc_high, 2) if mc_high else None,
                "train_loss": round(train_loss, 4) if train_loss else None,
                "val_loss": round(val_loss, 4) if val_loss else None
            }
        )
        ctx.update_timestamp()
    
    @classmethod
    def update_pattern_signals(
        cls,
        symbol: str,
        patterns: List[Dict[str, Any]],
        timeframe: str,
        dominant_pattern: Optional[str] = None,
        implications: Optional[str] = None,
        overall_confidence: Optional[float] = None,
        source: str = "YOLOv8"
    ):
        """Update YOLOv8 pattern detection section"""
        ctx = cls.get_or_create(symbol)
        ctx.pattern_signals = PatternSignalsSection(
            status="available",
            timestamp=datetime.now(),
            source=source,
            data={
                "patterns": patterns,
                "timeframe": timeframe,
                "dominant_pattern": dominant_pattern,
                "implications": implications,
                "overall_confidence": overall_confidence
            }
        )
        ctx.update_timestamp()
    
    @classmethod
    def update_options_lab(
        cls,
        symbol: str,
        option_type: str,
        strike: float,
        days_to_expiry: int,
        price: float,
        iv: Optional[float] = None,
        delta: Optional[float] = None,
        gamma: Optional[float] = None,
        theta: Optional[float] = None,
        vega: Optional[float] = None,
        moneyness: Optional[str] = None,
        source: str = "Black-Scholes"
    ):
        """Update options pricing section"""
        ctx = cls.get_or_create(symbol)
        ctx.options_lab = OptionsLabSection(
            status="available",
            timestamp=datetime.now(),
            source=source,
            data={
                "option_type": option_type,
                "strike": strike,
                "days_to_expiry": days_to_expiry,
                "price": round(price, 2),
                "iv": round(iv * 100, 1) if iv else None,
                "delta": round(delta, 4) if delta else None,
                "gamma": round(gamma, 4) if gamma else None,
                "theta": round(theta, 4) if theta else None,
                "vega": round(vega, 4) if vega else None,
                "moneyness": moneyness
            }
        )
        ctx.update_timestamp()
    
    @classmethod
    def update_performance_metrics(
        cls,
        symbol: str,
        total_return: float,
        annualized_return: Optional[float] = None,
        volatility: Optional[float] = None,
        sharpe_ratio: Optional[float] = None,
        sortino_ratio: Optional[float] = None,
        max_drawdown: Optional[float] = None,
        win_rate: Optional[float] = None,
        best_day: Optional[float] = None,
        worst_day: Optional[float] = None,
        source: str = "Performance Analysis"
    ):
        """Update performance metrics section"""
        ctx = cls.get_or_create(symbol)
        ctx.performance_metrics = PerformanceMetricsSection(
            status="available",
            timestamp=datetime.now(),
            source=source,
            data={
                "total_return": round(total_return, 2),
                "annualized_return": round(annualized_return, 2) if annualized_return else None,
                "volatility": round(volatility, 2) if volatility else None,
                "sharpe_ratio": round(sharpe_ratio, 2) if sharpe_ratio else None,
                "sortino_ratio": round(sortino_ratio, 2) if sortino_ratio else None,
                "max_drawdown": round(max_drawdown, 2) if max_drawdown else None,
                "win_rate": round(win_rate, 1) if win_rate else None,
                "best_day": round(best_day, 2) if best_day else None,
                "worst_day": round(worst_day, 2) if worst_day else None
            }
        )
        ctx.update_timestamp()
    
    @classmethod
    def update_indicator_summary(
        cls,
        symbol: str,
        overall_signal: str,
        signal_strength: int,
        rsi: Optional[float] = None,
        rsi_signal: Optional[str] = None,
        macd_signal: Optional[str] = None,
        ma_trend: Optional[str] = None,
        bb_position: Optional[str] = None,
        volume_trend: Optional[str] = None,
        support: Optional[float] = None,
        resistance: Optional[float] = None,
        source: str = "Technical Analysis"
    ):
        """Update technical indicator summary section"""
        ctx = cls.get_or_create(symbol)
        ctx.indicator_summary = IndicatorSummarySection(
            status="available",
            timestamp=datetime.now(),
            source=source,
            data={
                "overall_signal": overall_signal,
                "signal_strength": signal_strength,
                "rsi": round(rsi, 2) if rsi else None,
                "rsi_signal": rsi_signal,
                "macd_signal": macd_signal,
                "ma_trend": ma_trend,
                "bb_position": bb_position,
                "volume_trend": volume_trend,
                "support": round(support, 2) if support else None,
                "resistance": round(resistance, 2) if resistance else None
            }
        )
        ctx.update_timestamp()
    
    @classmethod
    def get_agent_summary(cls, symbol: str) -> str:
        """Get formatted summary for agent consumption"""
        ctx = cls.get(symbol)
        if ctx is None:
            return f"No analysis context available for {symbol}. Basic price data will be used."
        return ctx.get_summary_for_agents()
    
    @classmethod
    def get_available_sections(cls, symbol: str) -> List[str]:
        """Get list of available data sections for symbol"""
        ctx = cls.get(symbol)
        if ctx is None:
            return []
        return ctx.get_available_sections()
    
    @classmethod
    def clear(cls, symbol: str):
        """Clear context for a symbol"""
        contexts = cls._get_session_state()
        symbol = symbol.upper()
        if symbol in contexts:
            del contexts[symbol]
    
    @classmethod
    def clear_all(cls):
        """Clear all contexts"""
        import streamlit as st
        st.session_state[cls.SESSION_KEY] = {}
