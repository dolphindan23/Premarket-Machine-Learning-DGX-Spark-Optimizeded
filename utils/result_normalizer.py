"""
Result Normalizer - Stable iOS-facing schema for agent analysis results.
Converts orchestrator output into a versioned, mobile-friendly format.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from datetime import datetime, timezone


def _list(x) -> List[Any]:
    """Ensure value is a list."""
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def _extract_string(data: dict, *keys: str, default: str = None) -> Optional[str]:
    """Extract first matching key from dict."""
    for key in keys:
        val = data.get(key)
        if val:
            if isinstance(val, str):
                return val
            if isinstance(val, dict) and 'text' in val:
                return val['text']
            if isinstance(val, dict) and 'content' in val:
                return val['content']
    return default


def _extract_list(data: dict, *keys: str) -> List[Any]:
    """Extract first matching list key from dict."""
    for key in keys:
        val = data.get(key)
        if val:
            return _list(val)
    return []


def normalize_agent_result(
    raw: Dict[str, Any],
    *,
    ticker: str,
    mode: str,
    engine: str = "multi_agent_orchestrator",
    as_of: Optional[str] = None,
    include_raw: bool = False
) -> Dict[str, Any]:
    """
    Convert orchestrator output into a stable mobile-facing schema.
    
    Schema version 1:
    - Designed for iOS app consumption
    - All fields have consistent types
    - Missing data becomes empty arrays/None, never undefined
    
    Args:
        raw: Raw orchestrator result (dict or has .to_dict())
        ticker: Stock ticker symbol
        mode: Analysis mode (quick/debate)
        engine: Backend engine used
        as_of: Dataset date if applicable
        include_raw: Include raw result for debugging
        
    Returns:
        Normalized result with stable schema
    """
    now = datetime.now(timezone.utc).isoformat()
    
    if hasattr(raw, 'to_dict'):
        raw = raw.to_dict()
    
    if raw is None:
        raw = {}
    
    bull = _extract_list(raw, 'bull_case', 'bull', 'pros', 'bullish_points', 'bullish')
    bear = _extract_list(raw, 'bear_case', 'bear', 'cons', 'bearish_points', 'bearish')
    risks = _extract_list(raw, 'risk_notes', 'risks', 'risk', 'risk_factors', 'warnings')
    verify = _extract_list(raw, 'what_to_verify', 'verify', 'checks', 'due_diligence', 'action_items')
    sources = _extract_list(raw, 'sources', 'citations', 'refs', 'references', 'data_sources')
    transcript = _extract_list(raw, 'transcript', 'debate_transcript', 'discussion', 'turns')
    
    confidence = raw.get('confidence')
    if confidence is not None:
        try:
            confidence = float(confidence)
            if confidence > 1:
                confidence = confidence / 100.0
        except (TypeError, ValueError):
            confidence = None
    
    summary = _extract_string(
        raw, 
        'final_summary', 'summary', 'stance', 'decision', 
        'recommendation', 'conclusion', 'verdict'
    )
    
    action = _extract_string(
        raw,
        'action', 'recommendation', 'stance',
        default='hold'
    )
    if action:
        action = action.lower()
        if action not in ('buy', 'sell', 'hold', 'strong_buy', 'strong_sell'):
            action = 'hold'
    
    final_decision = raw.get('final_decision')
    if final_decision and hasattr(final_decision, 'action'):
        action = final_decision.action.lower() if final_decision.action else action
        if hasattr(final_decision, 'confidence') and final_decision.confidence:
            confidence = float(final_decision.confidence)
        if hasattr(final_decision, 'rationale') and final_decision.rationale:
            summary = final_decision.rationale
    elif isinstance(final_decision, dict):
        action = final_decision.get('action', action)
        if action:
            action = action.lower()
        confidence = final_decision.get('confidence', confidence)
        summary = final_decision.get('rationale', summary) or final_decision.get('summary', summary)
    
    bull_points = []
    for item in bull:
        if isinstance(item, str):
            bull_points.append(item)
        elif isinstance(item, dict):
            text = item.get('point') or item.get('text') or item.get('argument') or str(item)
            bull_points.append(text)
    
    bear_points = []
    for item in bear:
        if isinstance(item, str):
            bear_points.append(item)
        elif isinstance(item, dict):
            text = item.get('point') or item.get('text') or item.get('argument') or str(item)
            bear_points.append(text)
    
    risk_points = []
    for item in risks:
        if isinstance(item, str):
            risk_points.append(item)
        elif isinstance(item, dict):
            text = item.get('note') or item.get('text') or item.get('risk') or str(item)
            risk_points.append(text)
    
    verify_points = []
    for item in verify:
        if isinstance(item, str):
            verify_points.append(item)
        elif isinstance(item, dict):
            text = item.get('item') or item.get('text') or item.get('check') or str(item)
            verify_points.append(text)
    
    result = {
        "schema_version": 1,
        "ticker": ticker.upper() if ticker else None,
        "mode": mode,
        "engine": engine,
        "as_of": as_of,
        "generated_at": now,
        "action": action or "hold",
        "summary": summary,
        "confidence": confidence,
        "bull_case": bull_points[:10],
        "bear_case": bear_points[:10],
        "risk_notes": risk_points[:10],
        "what_to_verify": verify_points[:10],
        "sources": sources[:10] if sources else [],
        "transcript": transcript[:50] if (mode == 'debate' and transcript) else [],
    }
    
    if include_raw:
        result["raw"] = raw
    
    return result


def normalize_prediction_result(
    raw: Dict[str, Any],
    *,
    ticker: str,
    mode: str,
    engine: str = "lstm",
) -> Dict[str, Any]:
    """
    Normalize prediction results for stable iOS schema.
    
    Args:
        raw: Raw prediction result
        ticker: Stock ticker symbol
        mode: Prediction mode (quick/full)
        engine: Model engine used
        
    Returns:
        Normalized prediction result
    """
    now = datetime.now(timezone.utc).isoformat()
    
    if raw is None:
        raw = {}
    
    predictions = raw.get('predictions', [])
    if predictions:
        predictions = [float(p) for p in predictions]
    
    current_price = raw.get('current_price')
    if current_price:
        current_price = float(current_price)
    
    model_type = raw.get('model_type')
    model_label = raw.get('model_label')
    
    if model_type and not model_label:
        try:
            from utils.model_mapping import get_model_label
            model_label = get_model_label(model_type)
        except (ImportError, ValueError):
            model_label = model_type.upper() if model_type else None
    
    return {
        "schema_version": 1,
        "ticker": ticker.upper() if ticker else None,
        "mode": mode,
        "engine": engine,
        "generated_at": now,
        "current_price": current_price,
        "predictions": predictions,
        "forecast_days": raw.get('forecast_days', len(predictions)),
        "model_type": model_type,
        "model_label": model_label,
        "analysis_kind": raw.get('analysis_kind', 'prediction'),
        "model_id": raw.get('model_id'),
        "direction": raw.get('direction', 'neutral'),
        "price_change_pct": raw.get('price_change_pct'),
        "training_time_seconds": raw.get('training_time_seconds'),
        "data_points": raw.get('data_points'),
    }
