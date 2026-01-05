"""
Dividend Intelligence Agent - Analyzes dividend sustainability and quality.

Only runs when dividends.json exists and has_dividends is true.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)


def calculate_dividend_scores(dividend_data: Dict[str, Any]) -> Dict[str, float]:
    """Calculate dividend quality scores based on available data.
    
    Returns scores between 0-1 for different aspects.
    """
    data = dividend_data.get("data", {})
    scores = {}
    
    ttm_yield = data.get("ttm_yield")
    if ttm_yield is not None:
        if ttm_yield <= 0:
            scores["yield_score"] = 0.0
        elif ttm_yield < 0.02:
            scores["yield_score"] = 0.3
        elif ttm_yield < 0.04:
            scores["yield_score"] = 0.6
        elif ttm_yield < 0.06:
            scores["yield_score"] = 0.8
        elif ttm_yield < 0.08:
            scores["yield_score"] = 0.7
        else:
            scores["yield_score"] = 0.4
    
    payout_ratio = data.get("payout_ratio")
    if payout_ratio is not None:
        if payout_ratio < 0:
            scores["sustainability_score"] = 0.2
        elif payout_ratio < 0.3:
            scores["sustainability_score"] = 0.95
        elif payout_ratio < 0.5:
            scores["sustainability_score"] = 0.9
        elif payout_ratio < 0.7:
            scores["sustainability_score"] = 0.75
        elif payout_ratio < 0.9:
            scores["sustainability_score"] = 0.5
        elif payout_ratio < 1.2:
            scores["sustainability_score"] = 0.3
        else:
            scores["sustainability_score"] = 0.1
    
    history = data.get("history", [])
    if len(history) >= 4:
        amounts = [h["amount"] for h in history[-8:]]
        if len(amounts) >= 2:
            if all(amounts[i] <= amounts[i+1] for i in range(len(amounts)-1)):
                scores["growth_score"] = 0.9
            elif amounts[-1] > amounts[0]:
                growth_pct = (amounts[-1] - amounts[0]) / amounts[0]
                scores["growth_score"] = min(0.9, 0.5 + growth_pct)
            elif amounts[-1] == amounts[0]:
                scores["growth_score"] = 0.5
            else:
                scores["growth_score"] = 0.3
    
    if scores:
        valid_scores = [s for s in scores.values() if s is not None]
        if valid_scores:
            scores["overall"] = round(sum(valid_scores) / len(valid_scores), 2)
    
    return {k: round(v, 2) for k, v in scores.items()}


def assess_dividend_risks(dividend_data: Dict[str, Any]) -> Dict[str, Any]:
    """Assess dividend-related risks."""
    data = dividend_data.get("data", {})
    checks = {}
    warnings = []
    
    payout_ratio = data.get("payout_ratio")
    if payout_ratio is not None:
        checks["payout_ratio_ok"] = payout_ratio < 0.9
        if payout_ratio > 0.9:
            warnings.append(f"High payout ratio ({payout_ratio:.0%}) may not be sustainable")
        if payout_ratio > 1.0:
            checks["dividend_cut_risk"] = "high"
        elif payout_ratio > 0.8:
            checks["dividend_cut_risk"] = "medium"
        else:
            checks["dividend_cut_risk"] = "low"
    
    ttm_yield = data.get("ttm_yield")
    if ttm_yield is not None:
        if ttm_yield > 0.08:
            if payout_ratio and payout_ratio < 0.7:
                checks["yield_trap_risk"] = "medium"
                warnings.append(f"High yield ({ttm_yield:.1%}) - verify sustainability")
            else:
                checks["yield_trap_risk"] = "high"
                warnings.append(f"Possible yield trap: {ttm_yield:.1%} yield with {payout_ratio:.0%} payout")
        elif ttm_yield > 0.06:
            checks["yield_trap_risk"] = "low"
        else:
            checks["yield_trap_risk"] = "low"
    
    history = data.get("history", [])
    if len(history) >= 2:
        if history[-1]["amount"] < history[-2]["amount"]:
            warnings.append("Recent dividend was reduced")
            checks["recent_cut"] = True
    
    return {"checks": checks, "warnings": warnings}


def generate_dividend_summary(scores: Dict[str, float], checks: Dict[str, Any], data: Dict[str, Any]) -> str:
    """Generate human-readable dividend summary."""
    parts = []
    
    overall = scores.get("overall", 0)
    if overall >= 0.8:
        quality = "high quality"
    elif overall >= 0.6:
        quality = "moderate quality"
    elif overall >= 0.4:
        quality = "below average"
    else:
        quality = "concerning"
    
    parts.append(f"Dividend appears {quality}")
    
    yield_val = data.get("data", {}).get("ttm_yield")
    if yield_val:
        parts.append(f"with {yield_val:.1%} yield")
    
    payout = data.get("data", {}).get("payout_ratio")
    if payout:
        parts.append(f"and {payout:.0%} payout ratio")
    
    sustainability = scores.get("sustainability_score", 0)
    if sustainability >= 0.8:
        parts.append("- appears sustainable")
    elif sustainability >= 0.5:
        parts.append("- sustainability moderate")
    else:
        parts.append("- sustainability concerns")
    
    return ". ".join(parts) + "."


def generate_citations(dividend_data: Dict[str, Any]) -> List[Dict[str, str]]:
    """Generate citations for data fields used."""
    citations = []
    data = dividend_data.get("data", {})
    source_file = "dividends.json"
    fetched_at = dividend_data.get("fetched_at", "unknown")
    
    field_paths = [
        ("ttm_dividend_per_share", "$.data.ttm_dividend_per_share"),
        ("ttm_yield", "$.data.ttm_yield"),
        ("payout_ratio", "$.data.payout_ratio"),
        ("frequency", "$.data.frequency")
    ]
    
    for field, json_path in field_paths:
        if data.get(field) is not None:
            citations.append({
                "field": field,
                "source_file": source_file,
                "json_path": json_path,
                "fetched_at": fetched_at
            })
    
    return citations


def run_dividend_intelligence(ticker: str, dividend_data: Dict[str, Any], context: Dict[str, Any] = None) -> Dict[str, Any]:
    """Run dividend intelligence analysis on a ticker.
    
    Args:
        ticker: Stock ticker symbol
        dividend_data: Loaded dividends.json content
        context: Optional context.json content
        
    Returns:
        dividend_intel.json content
    """
    if not dividend_data or not dividend_data.get("data", {}).get("has_dividends"):
        return {"skipped": True, "reason": "no dividend data"}
    
    scores = calculate_dividend_scores(dividend_data)
    risk_assessment = assess_dividend_risks(dividend_data)
    summary = generate_dividend_summary(scores, risk_assessment["checks"], dividend_data)
    citations = generate_citations(dividend_data)
    
    as_of = context.get("current_date") if context else datetime.now(timezone.utc).strftime("%Y-%m-%d")
    
    return {
        "ticker": ticker.upper(),
        "as_of": as_of,
        "scores": scores,
        "checks": risk_assessment["checks"],
        "summary": summary,
        "warnings": risk_assessment["warnings"],
        "citations": citations
    }


def write_dividend_intel_json(ticker_dir: Path, ticker: str, context: Dict[str, Any] = None) -> Optional[str]:
    """Generate and write dividend_intel.json if dividends exist.
    
    Returns path if written, None otherwise.
    """
    dividend_file = ticker_dir / "dividends.json"
    if not dividend_file.exists():
        logger.debug(f"{ticker}: No dividends.json, skipping dividend intel")
        return None
    
    try:
        with open(dividend_file) as f:
            dividend_data = json.load(f)
        
        if not dividend_data.get("data", {}).get("has_dividends"):
            logger.debug(f"{ticker}: has_dividends is false, skipping dividend intel")
            return None
        
        intel = run_dividend_intelligence(ticker, dividend_data, context)
        
        if intel.get("skipped"):
            return None
        
        path = ticker_dir / "dividend_intel.json"
        with open(path, 'w') as f:
            json.dump(intel, f, indent=2)
        
        logger.info(f"Wrote dividend_intel.json for {ticker}")
        return str(path)
        
    except Exception as e:
        logger.error(f"Failed to write dividend_intel.json for {ticker}: {e}")
        return None
