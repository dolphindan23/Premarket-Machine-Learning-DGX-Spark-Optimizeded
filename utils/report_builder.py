"""
Report Builder for PreMarketML
Generates investor-friendly PDF reports with comprehensive stock analysis.
"""

import os
import json
import logging
from datetime import datetime
from typing import Dict, List, Any, Optional
from io import BytesIO

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class ReportBuilder:
    """Builds comprehensive stock analysis reports for retail investors."""
    
    def __init__(self):
        self.report_data = {}
        self.generated_at = None
    
    def collect_stock_data(self, df: pd.DataFrame, symbol: str, alpha_data: dict = None) -> dict:
        """Collect basic stock data from the dataframe."""
        data = {
            'symbol': symbol.upper(),
            'data_points': len(df),
            'date_range': {
                'start': str(df.index[0]) if hasattr(df.index[0], 'strftime') else str(df.iloc[0].name),
                'end': str(df.index[-1]) if hasattr(df.index[-1], 'strftime') else str(df.iloc[-1].name)
            }
        }
        
        close_col = self._get_column(df, ['Close', 'close', 'Adj Close', 'adj_close'])
        high_col = self._get_column(df, ['High', 'high'])
        low_col = self._get_column(df, ['Low', 'low'])
        volume_col = self._get_column(df, ['Volume', 'volume'])
        
        if close_col:
            data['latest_price'] = float(df[close_col].iloc[-1])
            data['starting_price'] = float(df[close_col].iloc[0])
            data['total_change_pct'] = ((data['latest_price'] - data['starting_price']) / data['starting_price']) * 100
            data['high_52w'] = float(df[high_col].max()) if high_col else None
            data['low_52w'] = float(df[low_col].min()) if low_col else None
        
        if volume_col:
            data['avg_volume'] = float(df[volume_col].mean())
            data['latest_volume'] = float(df[volume_col].iloc[-1])
        
        if alpha_data:
            data['company_name'] = alpha_data.get('company_name', '')
            data['exchange'] = alpha_data.get('exchange', '')
            data['data_source'] = alpha_data.get('source', 'Unknown')
        
        return data
    
    def collect_performance_metrics(self, df: pd.DataFrame) -> dict:
        """Calculate performance metrics from the stock data."""
        close_col = self._get_column(df, ['Close', 'close', 'Adj Close', 'adj_close'])
        
        if not close_col:
            return {}
        
        close = df[close_col]
        returns = close.pct_change().dropna()
        
        total_return = (close.iloc[-1] / close.iloc[0] - 1) * 100
        annual_return = returns.mean() * 252 * 100
        annual_volatility = returns.std() * np.sqrt(252) * 100
        
        sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0
        
        rolling_max = close.cummax()
        drawdown = (close - rolling_max) / rolling_max * 100
        max_drawdown = drawdown.min()
        
        positive_days = (returns > 0).sum()
        total_days = len(returns)
        win_rate = (positive_days / total_days) * 100 if total_days > 0 else 0
        
        return {
            'total_return': round(total_return, 2),
            'annual_return': round(annual_return, 2),
            'annual_volatility': round(annual_volatility, 2),
            'sharpe_ratio': round(sharpe_ratio, 2),
            'max_drawdown': round(max_drawdown, 2),
            'win_rate': round(win_rate, 1),
            'total_trading_days': total_days
        }
    
    def collect_model_info(self, model_registry_data: List[dict] = None) -> dict:
        """Collect information about ML models used."""
        if not model_registry_data:
            return {'models_used': []}
        
        models = []
        for model in model_registry_data[:5]:
            models.append({
                'id': model.get('id', ''),
                'type': model.get('model_type', 'unknown'),
                'created': model.get('created_at', ''),
                'accuracy': model.get('val_loss', None),
                'is_active': model.get('is_active', False)
            })
        
        return {'models_used': models}
    
    def collect_predictions(self, predictions: List[dict] = None) -> dict:
        """Collect prediction data."""
        if not predictions:
            return {'predictions': []}
        
        return {
            'predictions': predictions,
            'prediction_count': len(predictions)
        }
    
    def collect_pattern_signals(self, pattern_data: dict = None) -> dict:
        """Collect pattern detection results."""
        if not pattern_data:
            return {'patterns': []}
        
        return {
            'patterns': pattern_data.get('patterns', []),
            'dominant_pattern': pattern_data.get('dominant_pattern', ''),
            'implications': pattern_data.get('implications', ''),
            'confidence': pattern_data.get('overall_confidence', 0)
        }
    
    def collect_agent_insights(self, agent_data: List[dict] = None) -> dict:
        """Collect AI agent analysis results."""
        if not agent_data:
            return {'agent_insights': []}
        
        insights = []
        for agent in agent_data[:5]:
            insights.append({
                'agent_name': agent.get('agent', 'Unknown'),
                'summary': agent.get('summary', ''),
                'recommendation': agent.get('recommendation', ''),
                'confidence': agent.get('confidence', 0)
            })
        
        return {'agent_insights': insights}
    
    def build_report(
        self,
        symbol: str,
        df: pd.DataFrame,
        alpha_data: dict = None,
        model_data: List[dict] = None,
        predictions: List[dict] = None,
        pattern_data: dict = None,
        agent_data: List[dict] = None,
        context_data: dict = None
    ) -> dict:
        """Build a comprehensive report from all data sources."""
        self.generated_at = datetime.now()
        
        self.report_data = {
            'meta': {
                'generated_at': self.generated_at.isoformat(),
                'report_version': '1.0',
                'symbol': symbol.upper()
            },
            'stock_overview': self.collect_stock_data(df, symbol, alpha_data),
            'performance': self.collect_performance_metrics(df),
            'models': self.collect_model_info(model_data),
            'predictions': self.collect_predictions(predictions),
            'patterns': self.collect_pattern_signals(pattern_data),
            'ai_insights': self.collect_agent_insights(agent_data)
        }
        
        if context_data:
            self.report_data['context'] = context_data
        
        return self.report_data
    
    def generate_plain_language_summary(self) -> str:
        """Generate a plain-language summary for retail investors."""
        if not self.report_data:
            return "No report data available."
        
        lines = []
        meta = self.report_data.get('meta', {})
        overview = self.report_data.get('stock_overview', {})
        perf = self.report_data.get('performance', {})
        predictions = self.report_data.get('predictions', {})
        patterns = self.report_data.get('patterns', {})
        ai = self.report_data.get('ai_insights', {})
        
        symbol = overview.get('symbol', 'Stock')
        company = overview.get('company_name', '')
        
        lines.append(f"# Stock Analysis Report: {symbol}")
        if company:
            lines.append(f"**Company:** {company}")
        lines.append(f"**Report Generated:** {meta.get('generated_at', 'Unknown')[:10]}")
        lines.append("")
        
        lines.append("## What This Report Shows")
        lines.append("")
        lines.append("This report analyzes the stock using multiple tools including price history, ")
        lines.append("machine learning predictions, chart patterns, and AI-powered market analysis. ")
        lines.append("Below you'll find key findings explained in simple terms.")
        lines.append("")
        
        lines.append("## Stock Overview")
        lines.append("")
        if overview.get('latest_price'):
            lines.append(f"- **Current Price:** ${overview['latest_price']:.2f}")
        if overview.get('total_change_pct') is not None:
            change = overview['total_change_pct']
            direction = "up" if change > 0 else "down"
            lines.append(f"- **Price Change:** The stock is {direction} {abs(change):.1f}% over the analyzed period")
        if overview.get('high_52w') and overview.get('low_52w'):
            lines.append(f"- **Price Range:** Between ${overview['low_52w']:.2f} and ${overview['high_52w']:.2f}")
        if overview.get('avg_volume'):
            vol_millions = overview['avg_volume'] / 1e6
            lines.append(f"- **Average Trading Volume:** {vol_millions:.1f} million shares per day")
        lines.append("")
        
        lines.append("## Performance Snapshot")
        lines.append("")
        if perf.get('total_return') is not None:
            ret = perf['total_return']
            if ret > 20:
                assessment = "This is a strong positive return."
            elif ret > 0:
                assessment = "This is a positive return."
            elif ret > -10:
                assessment = "This is a slight loss."
            else:
                assessment = "This represents a significant decline."
            lines.append(f"- **Total Return:** {ret:+.1f}% - {assessment}")
        
        if perf.get('annual_volatility') is not None:
            vol = perf['annual_volatility']
            if vol < 20:
                risk_level = "low"
            elif vol < 40:
                risk_level = "moderate"
            else:
                risk_level = "high"
            lines.append(f"- **Risk Level:** {risk_level.title()} ({vol:.1f}% volatility)")
        
        if perf.get('sharpe_ratio') is not None:
            sharpe = perf['sharpe_ratio']
            if sharpe > 1:
                sharpe_text = "Good risk-adjusted returns"
            elif sharpe > 0:
                sharpe_text = "Returns are positive but modest relative to risk"
            else:
                sharpe_text = "Returns don't compensate well for the risk taken"
            lines.append(f"- **Risk vs Reward:** {sharpe_text} (Sharpe: {sharpe:.2f})")
        
        if perf.get('max_drawdown') is not None:
            dd = abs(perf['max_drawdown'])
            lines.append(f"- **Worst Decline:** At one point, the stock fell {dd:.1f}% from its peak")
        
        if perf.get('win_rate') is not None:
            wr = perf['win_rate']
            lines.append(f"- **Winning Days:** {wr:.0f}% of trading days closed higher")
        lines.append("")
        
        models = self.report_data.get('models', {}).get('models_used', [])
        if models:
            lines.append("## AI Models Used")
            lines.append("")
            lines.append("This analysis used the following machine learning models:")
            lines.append("")
            model_types = {
                'lstm': 'LSTM (Long Short-Term Memory) - A neural network that learns patterns in price history',
                'gru': 'GRU (Gated Recurrent Unit) - Similar to LSTM but faster to train',
                'bilstm': 'Bidirectional LSTM - Analyzes price data forwards and backwards',
                'bidirectional_lstm': 'Bidirectional LSTM - Analyzes price data forwards and backwards',
                'xgboost': 'XGBoost - A powerful decision tree algorithm',
                'random_forest': 'Random Forest - Combines many decision trees for predictions',
                'ensemble': 'Ensemble - Combines multiple models for better accuracy'
            }
            for m in models:
                mtype = m.get('type', '').lower()
                desc = model_types.get(mtype, 'Machine learning model')
                lines.append(f"- **{mtype.upper()}:** {desc}")
            lines.append("")
        
        pred_list = predictions.get('predictions', [])
        if pred_list:
            lines.append("## Price Predictions")
            lines.append("")
            lines.append("The AI models predict the following price movements:")
            lines.append("")
            for pred in pred_list[:3]:
                if isinstance(pred, dict):
                    direction = pred.get('direction', 'uncertain')
                    change = pred.get('price_change_pct', 0)
                    conf = pred.get('confidence', 0)
                    lines.append(f"- **{direction.title()}** movement expected ({change:+.1f}%)")
            lines.append("")
        
        pattern_list = patterns.get('patterns', [])
        if pattern_list:
            lines.append("## Chart Patterns Detected")
            lines.append("")
            dom_pattern = patterns.get('dominant_pattern', '')
            if dom_pattern:
                lines.append(f"**Main Pattern:** {dom_pattern}")
            impl = patterns.get('implications', '')
            if impl:
                lines.append(f"**What This Means:** {impl}")
            lines.append("")
        
        agent_list = ai.get('agent_insights', [])
        if agent_list:
            lines.append("## AI Expert Analysis")
            lines.append("")
            for insight in agent_list:
                name = insight.get('agent_name', 'AI Analyst')
                summary = insight.get('summary', '')
                rec = insight.get('recommendation', '')
                if summary:
                    lines.append(f"**{name}:** {summary}")
                if rec:
                    lines.append(f"*Recommendation:* {rec}")
                lines.append("")
        
        lines.append("## Important Disclaimer")
        lines.append("")
        lines.append("This report is for informational purposes only and should not be considered ")
        lines.append("financial advice. Past performance does not guarantee future results. ")
        lines.append("AI predictions are based on historical patterns and may not account for ")
        lines.append("sudden market changes, news events, or economic shifts. Always consult ")
        lines.append("with a qualified financial advisor before making investment decisions.")
        lines.append("")
        lines.append("---")
        lines.append(f"*Report generated by PreMarketML on {self.generated_at.strftime('%B %d, %Y at %I:%M %p')}*")
        
        return "\n".join(lines)
    
    def to_html(self) -> str:
        """Convert the report to HTML format."""
        markdown_text = self.generate_plain_language_summary()
        
        try:
            import markdown
            html_content = markdown.markdown(markdown_text)
        except ImportError:
            html_content = f"<pre>{markdown_text}</pre>"
        
        html_template = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Stock Analysis Report - {self.report_data.get('meta', {}).get('symbol', 'Stock')}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            max-width: 800px;
            margin: 0 auto;
            padding: 40px;
            background-color: #f5f5f5;
        }}
        h1 {{ color: #1a365d; border-bottom: 3px solid #3182ce; padding-bottom: 10px; }}
        h2 {{ color: #2c5282; margin-top: 30px; }}
        ul {{ list-style-type: none; padding-left: 0; }}
        li {{ padding: 8px 0; border-bottom: 1px solid #e2e8f0; }}
        li strong {{ color: #2d3748; }}
        .disclaimer {{ 
            background-color: #fff5f5; 
            border-left: 4px solid #fc8181; 
            padding: 15px; 
            margin-top: 30px;
        }}
        .generated {{ 
            text-align: center; 
            color: #718096; 
            font-style: italic; 
            margin-top: 40px;
        }}
    </style>
</head>
<body>
    {html_content}
</body>
</html>
"""
        return html_template
    
    def to_pdf_bytes(self) -> Optional[bytes]:
        """Generate PDF bytes from the report."""
        html_content = self.to_html()
        
        try:
            from weasyprint import HTML
            pdf_buffer = BytesIO()
            HTML(string=html_content).write_pdf(pdf_buffer)
            return pdf_buffer.getvalue()
        except ImportError:
            logger.warning("weasyprint not available, falling back to HTML only")
            return None
        except Exception as e:
            logger.error(f"PDF generation failed: {e}")
            return None
    
    def _get_column(self, df: pd.DataFrame, possible_names: List[str]) -> Optional[str]:
        """Find column by checking possible names."""
        for name in possible_names:
            if name in df.columns:
                return name
        return None


def get_report_builder() -> ReportBuilder:
    """Get a fresh ReportBuilder instance."""
    return ReportBuilder()
