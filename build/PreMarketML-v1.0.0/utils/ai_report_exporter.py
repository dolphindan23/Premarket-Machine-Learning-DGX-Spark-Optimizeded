"""
AI Report Exporter - Export AI agent analysis reports to files.

Supports JSON and Markdown export formats with prediction influence tracking.
"""

import json
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from decimal import Decimal
import io


def json_serializer(obj):
    """Custom JSON serializer for objects not serializable by default json code"""
    if isinstance(obj, datetime):
        return obj.isoformat()
    elif isinstance(obj, Decimal):
        return float(obj)
    elif hasattr(obj, 'to_dict'):
        return obj.to_dict()
    elif hasattr(obj, '__dict__'):
        return obj.__dict__
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


@dataclass
class PredictionInfluence:
    """Tracks if/how ML predictions influenced the AI analysis"""
    predictions_used: bool = False
    model_type: Optional[str] = None
    prediction_date: Optional[str] = None
    predicted_price: Optional[float] = None
    prediction_confidence: Optional[float] = None
    prediction_horizon: Optional[str] = None
    model_id: Optional[str] = None
    model_name: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            'predictions_used': self.predictions_used,
            'model_type': self.model_type,
            'prediction_date': self.prediction_date,
            'predicted_price': self.predicted_price,
            'prediction_confidence': self.prediction_confidence,
            'prediction_horizon': self.prediction_horizon,
            'model_id': self.model_id,
            'model_name': self.model_name
        }
    
    def summary(self) -> str:
        if not self.predictions_used:
            return "No ML predictions were used in this analysis."
        
        parts = ["ML predictions were used to inform the AI analysis:"]
        if self.model_type:
            parts.append(f"  - Model Type: {self.model_type}")
        if self.model_name:
            parts.append(f"  - Model Name: {self.model_name}")
        if self.predicted_price:
            parts.append(f"  - Predicted Price: ${self.predicted_price:.2f}")
        if self.prediction_confidence:
            parts.append(f"  - Confidence: {self.prediction_confidence:.1%}")
        if self.prediction_horizon:
            parts.append(f"  - Horizon: {self.prediction_horizon}")
        if self.prediction_date:
            parts.append(f"  - Prediction Date: {self.prediction_date}")
        return "\n".join(parts)


@dataclass
class ExportableReport:
    """Container for exportable AI agent reports"""
    symbol: str
    company_name: Optional[str]
    export_timestamp: datetime
    analysis_timestamp: Optional[datetime]
    prediction_influence: PredictionInfluence
    analyst_reports: List[Dict] = field(default_factory=list)
    bull_reports: List[Dict] = field(default_factory=list)
    bear_reports: List[Dict] = field(default_factory=list)
    trader_report: Optional[Dict] = None
    risk_report: Optional[Dict] = None
    final_decision: Optional[Dict] = None
    total_latency_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            'export_info': {
                'symbol': self.symbol,
                'company_name': self.company_name,
                'export_timestamp': self.export_timestamp.isoformat(),
                'analysis_timestamp': self.analysis_timestamp.isoformat() if self.analysis_timestamp else None,
                'generator': 'PreMarketML AI Agents',
                'version': '1.0'
            },
            'prediction_influence': self.prediction_influence.to_dict(),
            'analyst_reports': self.analyst_reports,
            'bull_reports': self.bull_reports,
            'bear_reports': self.bear_reports,
            'trader_report': self.trader_report,
            'risk_report': self.risk_report,
            'final_decision': self.final_decision,
            'performance': {
                'total_latency_ms': self.total_latency_ms
            },
            'metadata': self.metadata
        }


class AIReportExporter:
    """Export AI agent reports to various formats"""
    
    @staticmethod
    def from_analysis_result(
        result: Any,
        symbol: str,
        company_name: Optional[str] = None,
        prediction_influence: Optional[PredictionInfluence] = None
    ) -> ExportableReport:
        """
        Create an exportable report from an AnalysisResult object.
        
        Args:
            result: AnalysisResult from the orchestrator
            symbol: Stock symbol
            company_name: Company name (optional)
            prediction_influence: Prediction influence tracking (optional)
        """
        if prediction_influence is None:
            prediction_influence = PredictionInfluence()
        
        analyst_reports = []
        bull_reports = []
        bear_reports = []
        trader_report = None
        risk_report = None
        final_decision = None
        analysis_timestamp = None
        total_latency = 0.0
        
        if hasattr(result, 'analyst_reports'):
            analyst_reports = [r.to_dict() if hasattr(r, 'to_dict') else r for r in result.analyst_reports]
        
        if hasattr(result, 'bull_reports'):
            bull_reports = [r.to_dict() if hasattr(r, 'to_dict') else r for r in result.bull_reports]
        
        if hasattr(result, 'bear_reports'):
            bear_reports = [r.to_dict() if hasattr(r, 'to_dict') else r for r in result.bear_reports]
        
        if hasattr(result, 'trader_report') and result.trader_report:
            trader_report = result.trader_report.to_dict() if hasattr(result.trader_report, 'to_dict') else result.trader_report
        
        if hasattr(result, 'risk_report') and result.risk_report:
            risk_report = result.risk_report.to_dict() if hasattr(result.risk_report, 'to_dict') else result.risk_report
        
        if hasattr(result, 'final_decision') and result.final_decision:
            final_decision = result.final_decision.to_dict() if hasattr(result.final_decision, 'to_dict') else result.final_decision
        
        if hasattr(result, 'timestamp'):
            analysis_timestamp = result.timestamp
        
        if hasattr(result, 'total_latency_ms'):
            total_latency = result.total_latency_ms
        
        return ExportableReport(
            symbol=symbol,
            company_name=company_name,
            export_timestamp=datetime.now(),
            analysis_timestamp=analysis_timestamp,
            prediction_influence=prediction_influence,
            analyst_reports=analyst_reports,
            bull_reports=bull_reports,
            bear_reports=bear_reports,
            trader_report=trader_report,
            risk_report=risk_report,
            final_decision=final_decision,
            total_latency_ms=total_latency
        )
    
    @staticmethod
    def from_session_state(
        session_state: Dict,
        prediction_influence: Optional[PredictionInfluence] = None
    ) -> Optional[ExportableReport]:
        """
        Create an exportable report from Streamlit session state.
        
        Args:
            session_state: Streamlit session state dict
            prediction_influence: Prediction influence tracking (optional)
        """
        if prediction_influence is None:
            prediction_influence = PredictionInfluence()
        
        result = session_state.get('analysis_result')
        if not result:
            return None
        
        symbol = session_state.get('ticker', 'UNKNOWN')
        company_name = session_state.get('company_name')
        
        return AIReportExporter.from_analysis_result(
            result=result,
            symbol=symbol,
            company_name=company_name,
            prediction_influence=prediction_influence
        )
    
    @staticmethod
    def to_json(report: ExportableReport, indent: int = 2) -> str:
        """Export report to JSON string"""
        return json.dumps(report.to_dict(), indent=indent, default=json_serializer)
    
    @staticmethod
    def to_json_file(report: ExportableReport) -> io.BytesIO:
        """Export report to downloadable JSON file"""
        json_str = AIReportExporter.to_json(report)
        buffer = io.BytesIO()
        buffer.write(json_str.encode('utf-8'))
        buffer.seek(0)
        return buffer
    
    @staticmethod
    def to_markdown(report: ExportableReport) -> str:
        """Export report to Markdown format"""
        lines = []
        
        lines.append(f"# AI Analysis Report: {report.symbol}")
        if report.company_name:
            lines.append(f"## {report.company_name}")
        lines.append("")
        
        lines.append("## Report Information")
        lines.append(f"- **Symbol:** {report.symbol}")
        if report.company_name:
            lines.append(f"- **Company:** {report.company_name}")
        if report.analysis_timestamp:
            lines.append(f"- **Analysis Date:** {report.analysis_timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"- **Export Date:** {report.export_timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"- **Total Processing Time:** {report.total_latency_ms:.0f}ms")
        lines.append("")
        
        lines.append("## Prediction Influence")
        lines.append(report.prediction_influence.summary())
        lines.append("")
        
        if report.final_decision:
            lines.append("## Final Trading Decision")
            decision = report.final_decision
            lines.append(f"- **Action:** {decision.get('action', 'N/A')}")
            lines.append(f"- **Confidence:** {decision.get('confidence', 0):.1%}")
            if decision.get('entry_price'):
                lines.append(f"- **Entry Price:** ${decision.get('entry_price'):.2f}")
            if decision.get('stop_loss'):
                lines.append(f"- **Stop Loss:** ${decision.get('stop_loss'):.2f}")
            if decision.get('take_profit'):
                lines.append(f"- **Take Profit:** ${decision.get('take_profit'):.2f}")
            if decision.get('position_size_pct'):
                lines.append(f"- **Position Size:** {decision.get('position_size_pct'):.1f}%")
            lines.append(f"- **Risk Approved:** {'Yes' if decision.get('risk_approved') else 'No'}")
            if decision.get('rationale'):
                lines.append(f"\n**Rationale:** {decision.get('rationale')}")
            if decision.get('risk_notes'):
                lines.append(f"\n**Risk Notes:** {decision.get('risk_notes')}")
            lines.append("")
        
        if report.analyst_reports:
            lines.append("## Analyst Reports")
            lines.append("")
            for i, analyst in enumerate(report.analyst_reports, 1):
                lines.append(f"### {analyst.get('agent_name', f'Analyst {i}')}")
                lines.append(f"*Type: {analyst.get('agent_type', 'Unknown')} | Model: {analyst.get('model_used', 'Unknown')}*")
                lines.append("")
                if analyst.get('analysis'):
                    lines.append(analyst.get('analysis'))
                    lines.append("")
                if analyst.get('confidence'):
                    lines.append(f"**Confidence:** {analyst.get('confidence'):.1%}")
                if analyst.get('recommendation'):
                    lines.append(f"**Recommendation:** {analyst.get('recommendation')}")
                if analyst.get('key_points'):
                    lines.append("\n**Key Points:**")
                    for point in analyst.get('key_points', []):
                        lines.append(f"- {point}")
                if analyst.get('metrics'):
                    lines.append("\n**Metrics:**")
                    for key, value in analyst.get('metrics', {}).items():
                        lines.append(f"- {key}: {value}")
                lines.append("")
                lines.append("---")
                lines.append("")
        
        if report.bull_reports:
            lines.append("## Bull Case Analysis")
            lines.append("")
            for i, bull in enumerate(report.bull_reports, 1):
                lines.append(f"### {bull.get('agent_name', f'Bull Researcher {i}')}")
                lines.append(f"*Model: {bull.get('model_used', 'Unknown')}*")
                lines.append("")
                if bull.get('analysis'):
                    lines.append(bull.get('analysis'))
                    lines.append("")
                if bull.get('confidence'):
                    lines.append(f"**Confidence:** {bull.get('confidence'):.1%}")
                if bull.get('key_points'):
                    lines.append("\n**Key Points:**")
                    for point in bull.get('key_points', []):
                        lines.append(f"- {point}")
                lines.append("")
        
        if report.bear_reports:
            lines.append("## Bear Case Analysis")
            lines.append("")
            for i, bear in enumerate(report.bear_reports, 1):
                lines.append(f"### {bear.get('agent_name', f'Bear Researcher {i}')}")
                lines.append(f"*Model: {bear.get('model_used', 'Unknown')}*")
                lines.append("")
                if bear.get('analysis'):
                    lines.append(bear.get('analysis'))
                    lines.append("")
                if bear.get('confidence'):
                    lines.append(f"**Confidence:** {bear.get('confidence'):.1%}")
                if bear.get('key_points'):
                    lines.append("\n**Key Points:**")
                    for point in bear.get('key_points', []):
                        lines.append(f"- {point}")
                lines.append("")
        
        if report.trader_report:
            lines.append("## Trader Analysis")
            lines.append(f"*Model: {report.trader_report.get('model_used', 'Unknown')}*")
            lines.append("")
            if report.trader_report.get('analysis'):
                lines.append(report.trader_report.get('analysis'))
                lines.append("")
        
        if report.risk_report:
            lines.append("## Risk Assessment")
            lines.append(f"*Model: {report.risk_report.get('model_used', 'Unknown')}*")
            lines.append("")
            if report.risk_report.get('analysis'):
                lines.append(report.risk_report.get('analysis'))
                lines.append("")
            if report.risk_report.get('recommendation'):
                lines.append(f"**Status:** {report.risk_report.get('recommendation')}")
                lines.append("")
        
        lines.append("---")
        lines.append("*Generated by PreMarketML AI Agents*")
        lines.append("")
        
        return "\n".join(lines)
    
    @staticmethod
    def to_markdown_file(report: ExportableReport) -> io.BytesIO:
        """Export report to downloadable Markdown file"""
        md_str = AIReportExporter.to_markdown(report)
        buffer = io.BytesIO()
        buffer.write(md_str.encode('utf-8'))
        buffer.seek(0)
        return buffer
    
    @staticmethod
    def get_filename(report: ExportableReport, extension: str) -> str:
        """Generate a descriptive filename for the report"""
        timestamp = report.export_timestamp.strftime('%Y%m%d_%H%M%S')
        return f"ai_report_{report.symbol}_{timestamp}.{extension}"


def create_prediction_influence(
    predictions_used: bool = False,
    session_state: Optional[Dict] = None
) -> PredictionInfluence:
    """
    Helper function to create PredictionInfluence from session state.
    
    Args:
        predictions_used: Whether predictions were used
        session_state: Streamlit session state to extract prediction details
    """
    influence = PredictionInfluence(predictions_used=predictions_used)
    
    if not predictions_used or session_state is None:
        return influence
    
    if 'prediction_result' in session_state:
        pred = session_state['prediction_result']
        if isinstance(pred, dict):
            influence.predicted_price = pred.get('predicted_price')
            influence.prediction_confidence = pred.get('confidence')
            influence.prediction_horizon = pred.get('horizon')
            influence.prediction_date = pred.get('date')
    
    if 'active_model' in session_state:
        model = session_state['active_model']
        if isinstance(model, dict):
            influence.model_type = model.get('model_type')
            influence.model_id = model.get('id')
            influence.model_name = model.get('name')
    
    if 'trained_model' in session_state:
        model = session_state['trained_model']
        if hasattr(model, 'model_type'):
            influence.model_type = model.model_type
        elif isinstance(model, dict):
            influence.model_type = model.get('model_type')
    
    return influence
