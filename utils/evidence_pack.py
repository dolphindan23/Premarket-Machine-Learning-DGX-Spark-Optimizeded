"""
Evidence Pack Builder v1
Creates compact JSON evidence packages for trading agent debates.
Reduces token usage while preserving essential context.
"""

import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

EVIDENCE_PACK_VERSION = "1.0.0"


@dataclass
class PriceSnapshot:
    current_price: float
    previous_close: float
    day_change_pct: float
    day_high: float
    day_low: float
    volume: int
    avg_volume_20d: Optional[int] = None
    week_52_high: Optional[float] = None
    week_52_low: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class TechnicalSnapshot:
    rsi_14: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_histogram: Optional[float] = None
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None
    sma_200: Optional[float] = None
    ema_12: Optional[float] = None
    ema_26: Optional[float] = None
    bollinger_upper: Optional[float] = None
    bollinger_lower: Optional[float] = None
    atr_14: Optional[float] = None
    volume_sma_20: Optional[float] = None
    trend_direction: Optional[str] = None
    support_level: Optional[float] = None
    resistance_level: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {k: round(v, 2) if isinstance(v, float) else v 
                for k, v in asdict(self).items() if v is not None}


@dataclass
class FundamentalsSnapshot:
    market_cap: Optional[float] = None
    pe_ratio: Optional[float] = None
    forward_pe: Optional[float] = None
    eps: Optional[float] = None
    revenue_growth: Optional[float] = None
    profit_margin: Optional[float] = None
    debt_to_equity: Optional[float] = None
    dividend_yield: Optional[float] = None
    beta: Optional[float] = None
    sector: Optional[str] = None
    industry: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class NewsBullet:
    headline: str
    sentiment: str
    source: Optional[str] = None
    published_date: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LSTMSummary:
    prediction_date: str
    predicted_price: float
    confidence_interval: Optional[List[float]] = None
    trend_direction: str = 'neutral'
    model_confidence: float = 0.5
    uncertainty_pct: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class RiskFlags:
    high_volatility: bool = False
    earnings_soon: bool = False
    unusual_volume: bool = False
    near_52w_high: bool = False
    near_52w_low: bool = False
    negative_momentum: bool = False
    overbought: bool = False
    oversold: bool = False
    notes: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        flags = {k: v for k, v in asdict(self).items() if v and k != 'notes'}
        if self.notes:
            flags['notes'] = self.notes
        return flags


@dataclass
class EvidencePack:
    version: str = EVIDENCE_PACK_VERSION
    symbol: str = ''
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    price: Optional[PriceSnapshot] = None
    technicals: Optional[TechnicalSnapshot] = None
    fundamentals: Optional[FundamentalsSnapshot] = None
    news: List[NewsBullet] = field(default_factory=list)
    lstm_prediction: Optional[LSTMSummary] = None
    risk_flags: Optional[RiskFlags] = None
    custom_data: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        result = {
            'version': self.version,
            'symbol': self.symbol,
            'timestamp': self.timestamp
        }
        
        if self.price:
            result['price'] = self.price.to_dict()
        if self.technicals:
            result['technicals'] = self.technicals.to_dict()
        if self.fundamentals:
            result['fundamentals'] = self.fundamentals.to_dict()
        if self.news:
            result['news'] = [n.to_dict() for n in self.news[:5]]
        if self.lstm_prediction:
            result['lstm'] = self.lstm_prediction.to_dict()
        if self.risk_flags:
            flags = self.risk_flags.to_dict()
            if flags:
                result['risks'] = flags
        if self.custom_data:
            result['custom'] = self.custom_data
        
        return result
    
    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)
    
    def compute_hash(self) -> str:
        content = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def estimate_tokens(self) -> int:
        json_str = self.to_json(indent=None)
        return len(json_str) // 4


def build_evidence_pack(
    symbol: str,
    price_data: Optional[Dict[str, Any]] = None,
    technical_data: Optional[Dict[str, Any]] = None,
    fundamental_data: Optional[Dict[str, Any]] = None,
    news_items: Optional[List[Dict[str, Any]]] = None,
    lstm_result: Optional[Dict[str, Any]] = None,
    risk_assessment: Optional[Dict[str, Any]] = None
) -> EvidencePack:
    pack = EvidencePack(symbol=symbol.upper())
    
    if price_data:
        pack.price = PriceSnapshot(
            current_price=price_data.get('close', price_data.get('current_price', 0)),
            previous_close=price_data.get('previous_close', price_data.get('open', 0)),
            day_change_pct=price_data.get('change_pct', 0),
            day_high=price_data.get('high', 0),
            day_low=price_data.get('low', 0),
            volume=price_data.get('volume', 0),
            avg_volume_20d=price_data.get('avg_volume', price_data.get('avg_volume_20d')),
            week_52_high=price_data.get('52w_high', price_data.get('week_52_high')),
            week_52_low=price_data.get('52w_low', price_data.get('week_52_low'))
        )
    
    if technical_data:
        pack.technicals = TechnicalSnapshot(
            rsi_14=technical_data.get('rsi', technical_data.get('rsi_14')),
            macd=technical_data.get('macd'),
            macd_signal=technical_data.get('macd_signal'),
            macd_histogram=technical_data.get('macd_histogram', technical_data.get('macd_hist')),
            sma_20=technical_data.get('sma_20'),
            sma_50=technical_data.get('sma_50'),
            sma_200=technical_data.get('sma_200'),
            ema_12=technical_data.get('ema_12'),
            ema_26=technical_data.get('ema_26'),
            bollinger_upper=technical_data.get('bb_upper', technical_data.get('bollinger_upper')),
            bollinger_lower=technical_data.get('bb_lower', technical_data.get('bollinger_lower')),
            atr_14=technical_data.get('atr', technical_data.get('atr_14')),
            trend_direction=technical_data.get('trend'),
            support_level=technical_data.get('support'),
            resistance_level=technical_data.get('resistance')
        )
    
    if fundamental_data:
        pack.fundamentals = FundamentalsSnapshot(
            market_cap=fundamental_data.get('market_cap', fundamental_data.get('marketCap')),
            pe_ratio=fundamental_data.get('pe', fundamental_data.get('pe_ratio', fundamental_data.get('trailingPE'))),
            forward_pe=fundamental_data.get('forward_pe', fundamental_data.get('forwardPE')),
            eps=fundamental_data.get('eps'),
            revenue_growth=fundamental_data.get('revenue_growth', fundamental_data.get('revenueGrowth')),
            profit_margin=fundamental_data.get('profit_margin', fundamental_data.get('profitMargin')),
            debt_to_equity=fundamental_data.get('debt_equity', fundamental_data.get('debtToEquity')),
            dividend_yield=fundamental_data.get('dividend_yield', fundamental_data.get('dividendYield')),
            beta=fundamental_data.get('beta'),
            sector=fundamental_data.get('sector'),
            industry=fundamental_data.get('industry')
        )
    
    if news_items:
        for item in news_items[:5]:
            pack.news.append(NewsBullet(
                headline=item.get('title', item.get('headline', '')),
                sentiment=item.get('sentiment', 'neutral'),
                source=item.get('source'),
                published_date=item.get('published', item.get('date'))
            ))
    
    if lstm_result:
        pack.lstm_prediction = LSTMSummary(
            prediction_date=lstm_result.get('date', lstm_result.get('prediction_date', '')),
            predicted_price=lstm_result.get('price', lstm_result.get('predicted_price', 0)),
            confidence_interval=lstm_result.get('confidence_interval', lstm_result.get('ci')),
            trend_direction=lstm_result.get('trend', lstm_result.get('direction', 'neutral')),
            model_confidence=lstm_result.get('confidence', lstm_result.get('model_confidence', 0.5)),
            uncertainty_pct=lstm_result.get('uncertainty', lstm_result.get('uncertainty_pct'))
        )
    
    if risk_assessment:
        pack.risk_flags = RiskFlags(
            high_volatility=risk_assessment.get('high_volatility', False),
            earnings_soon=risk_assessment.get('earnings_soon', False),
            unusual_volume=risk_assessment.get('unusual_volume', False),
            near_52w_high=risk_assessment.get('near_high', risk_assessment.get('near_52w_high', False)),
            near_52w_low=risk_assessment.get('near_low', risk_assessment.get('near_52w_low', False)),
            negative_momentum=risk_assessment.get('negative_momentum', False),
            overbought=risk_assessment.get('overbought', False),
            oversold=risk_assessment.get('oversold', False),
            notes=risk_assessment.get('notes', [])
        )
    
    logger.debug(f"Built evidence pack for {symbol}: ~{pack.estimate_tokens()} tokens")
    return pack


def build_evidence_pack_from_reports(
    symbol: str,
    analyst_reports: List[Any]
) -> EvidencePack:
    pack = EvidencePack(symbol=symbol.upper())
    
    for report in analyst_reports:
        if hasattr(report, 'agent_type'):
            agent_type = report.agent_type
        elif isinstance(report, dict):
            agent_type = report.get('agent_type', '')
        else:
            continue
        
        metrics = report.metrics if hasattr(report, 'metrics') else report.get('metrics', {})
        
        if agent_type == 'technical':
            pack.technicals = TechnicalSnapshot(
                rsi_14=metrics.get('rsi'),
                macd=metrics.get('macd'),
                sma_50=metrics.get('sma_50'),
                sma_200=metrics.get('sma_200'),
                trend_direction=metrics.get('trend')
            )
        elif agent_type == 'fundamentals':
            pack.fundamentals = FundamentalsSnapshot(
                pe_ratio=metrics.get('pe_ratio'),
                market_cap=metrics.get('market_cap'),
                revenue_growth=metrics.get('revenue_growth'),
                sector=metrics.get('sector')
            )
        elif agent_type == 'sentiment':
            if metrics.get('sentiment_score'):
                if not pack.news:
                    pack.news.append(NewsBullet(
                        headline=f"Sentiment score: {metrics.get('sentiment_score')}",
                        sentiment=metrics.get('overall_sentiment', 'neutral')
                    ))
    
    return pack


def format_evidence_for_prompt(pack: EvidencePack) -> str:
    lines = [f"## Evidence for {pack.symbol}"]
    
    if pack.price:
        p = pack.price
        lines.append(f"\n### Price: ${p.current_price:.2f}")
        lines.append(f"- Day change: {p.day_change_pct:+.2f}%")
        lines.append(f"- Range: ${p.day_low:.2f} - ${p.day_high:.2f}")
        if p.volume:
            lines.append(f"- Volume: {p.volume:,}")
    
    if pack.technicals:
        t = pack.technicals
        lines.append("\n### Technical Indicators")
        if t.rsi_14:
            status = "overbought" if t.rsi_14 > 70 else "oversold" if t.rsi_14 < 30 else "neutral"
            lines.append(f"- RSI(14): {t.rsi_14:.1f} ({status})")
        if t.macd is not None:
            lines.append(f"- MACD: {t.macd:.2f}")
        if t.sma_50 and t.sma_200:
            cross = "bullish" if t.sma_50 > t.sma_200 else "bearish"
            lines.append(f"- SMA 50/200: {cross} alignment")
        if t.trend_direction:
            lines.append(f"- Trend: {t.trend_direction}")
    
    if pack.fundamentals:
        f = pack.fundamentals
        lines.append("\n### Fundamentals")
        if f.pe_ratio:
            lines.append(f"- P/E: {f.pe_ratio:.1f}")
        if f.revenue_growth:
            lines.append(f"- Revenue growth: {f.revenue_growth:.1%}")
        if f.sector:
            lines.append(f"- Sector: {f.sector}")
    
    if pack.lstm_prediction:
        l = pack.lstm_prediction
        lines.append(f"\n### ML Prediction")
        lines.append(f"- Predicted: ${l.predicted_price:.2f} ({l.trend_direction})")
        lines.append(f"- Model confidence: {l.model_confidence:.0%}")
    
    if pack.news:
        lines.append("\n### Recent News")
        for n in pack.news[:3]:
            lines.append(f"- [{n.sentiment}] {n.headline}")
    
    if pack.risk_flags:
        flags = pack.risk_flags.to_dict()
        if flags:
            lines.append("\n### Risk Flags")
            for flag, value in flags.items():
                if flag != 'notes' and value:
                    lines.append(f"- ⚠️ {flag.replace('_', ' ').title()}")
    
    return "\n".join(lines)
