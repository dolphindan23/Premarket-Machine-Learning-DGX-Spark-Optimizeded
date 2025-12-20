"""
Freshness Validator - Tracks data staleness and enforces freshness policies.

Handles:
- Creating context.json with current date and freshness policies
- Validating data files for staleness based on fetched_at timestamps
- Generating freshness_report.json per run
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)

FRESHNESS_POLICY = {
    "max_age_hours": {
        "price_history": 24,
        "fundamentals": 72,
        "dividends": 168,
        "news": 24,
        "indicators": 24
    },
    "hard_fail_if_stale": ["price_history"]
}


def get_current_context() -> Dict[str, Any]:
    """Generate context.json content with current date and freshness policy."""
    now = datetime.now(timezone.utc)
    return {
        "current_date": now.strftime("%Y-%m-%d"),
        "current_datetime": now.isoformat(),
        "timezone": "America/Los_Angeles",
        "market_timezone": "America/New_York",
        "current_year": now.year,
        "next_year": now.year + 1,
        "build": {
            "premarketml_version": "1.0.0",
            "generator": "PreMarketML Batch Pipeline"
        },
        "freshness_policy": FRESHNESS_POLICY
    }


def write_context_json(run_dir: Path) -> Optional[str]:
    """Write context.json to run directory."""
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        context = get_current_context()
        path = run_dir / "context.json"
        with open(path, 'w') as f:
            json.dump(context, f, indent=2)
        logger.info(f"Wrote context.json to {path}")
        return str(path)
    except Exception as e:
        logger.error(f"Failed to write context.json: {e}")
        return None


def is_stale(fetched_at_iso: str, max_age_hours: int) -> bool:
    """Check if a timestamp is stale based on max age in hours."""
    try:
        if not fetched_at_iso:
            return True
        fetched_at = datetime.fromisoformat(fetched_at_iso.replace('Z', '+00:00'))
        now = datetime.now(timezone.utc)
        age_hours = (now - fetched_at).total_seconds() / 3600
        return age_hours > max_age_hours
    except Exception as e:
        logger.warning(f"Error parsing timestamp {fetched_at_iso}: {e}")
        return True


def get_file_staleness(file_path: Path, file_type: str) -> Dict[str, Any]:
    """Check staleness of a single data file.
    
    Returns:
        {"status": "ok"|"stale"|"missing"|"invalid", "fetched_at": str, "age_hours": float}
    """
    max_age = FRESHNESS_POLICY["max_age_hours"].get(file_type, 24)
    
    if not file_path.exists():
        return {"status": "missing", "fetched_at": None, "age_hours": None}
    
    try:
        with open(file_path) as f:
            data = json.load(f)
        
        fetched_at = data.get("fetched_at")
        if not fetched_at:
            return {"status": "invalid", "fetched_at": None, "age_hours": None, "reason": "no fetched_at"}
        
        fetched_dt = datetime.fromisoformat(fetched_at.replace('Z', '+00:00'))
        now = datetime.now(timezone.utc)
        age_hours = (now - fetched_dt).total_seconds() / 3600
        
        status = "stale" if age_hours > max_age else "ok"
        return {"status": status, "fetched_at": fetched_at, "age_hours": round(age_hours, 2)}
        
    except Exception as e:
        return {"status": "invalid", "fetched_at": None, "age_hours": None, "reason": str(e)}


def validate_ticker_freshness(ticker_dir: Path, context: Dict[str, Any] = None) -> Dict[str, Any]:
    """Validate freshness of all data files for a ticker.
    
    Returns:
        {
            "ticker": str,
            "files": [{"file": str, "status": str, "fetched_at": str, "age_hours": float}],
            "hard_fail": bool,
            "all_fresh": bool
        }
    """
    policy = context.get("freshness_policy", FRESHNESS_POLICY) if context else FRESHNESS_POLICY
    hard_fail_types = policy.get("hard_fail_if_stale", ["price_history"])
    
    ticker = ticker_dir.name
    results = []
    hard_fail = False
    all_fresh = True
    
    files_to_check = [
        ("price_history.json", "price_history"),
        ("indicators.json", "indicators"),
        ("fundamentals.json", "fundamentals"),
        ("dividends.json", "dividends"),
        ("news.json", "news")
    ]
    
    for filename, file_type in files_to_check:
        file_path = ticker_dir / filename
        staleness = get_file_staleness(file_path, file_type)
        
        result = {
            "file": filename,
            "status": staleness["status"],
            "fetched_at": staleness.get("fetched_at"),
            "age_hours": staleness.get("age_hours")
        }
        
        if staleness["status"] in ["stale", "invalid"]:
            all_fresh = False
            if file_type in hard_fail_types:
                hard_fail = True
                result["hard_fail"] = True
        elif staleness["status"] == "missing":
            if file_type in hard_fail_types:
                hard_fail = True
                result["hard_fail"] = True
        
        results.append(result)
    
    return {
        "ticker": ticker,
        "files": results,
        "hard_fail": hard_fail,
        "all_fresh": all_fresh
    }


def validate_run_freshness(run_dir: Path) -> Dict[str, Any]:
    """Validate freshness of all tickers in a run.
    
    Returns freshness_report.json content.
    """
    context_path = run_dir / "context.json"
    context = {}
    if context_path.exists():
        with open(context_path) as f:
            context = json.load(f)
    
    tickers_dir = run_dir / "tickers"
    if not tickers_dir.exists():
        tickers_dir = run_dir
    
    results = []
    ticker_dirs = [d for d in tickers_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
    
    for ticker_dir in sorted(ticker_dirs):
        ticker_result = validate_ticker_freshness(ticker_dir, context)
        for file_result in ticker_result["files"]:
            results.append({
                "ticker": ticker_result["ticker"],
                "file": file_result["file"],
                "status": file_result["status"],
                "fetched_at": file_result.get("fetched_at"),
                "hard_fail": file_result.get("hard_fail", False)
            })
    
    report = {
        "run_key": run_dir.name,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "results": results,
        "summary": {
            "total_files": len(results),
            "ok": len([r for r in results if r["status"] == "ok"]),
            "stale": len([r for r in results if r["status"] == "stale"]),
            "missing": len([r for r in results if r["status"] == "missing"]),
            "invalid": len([r for r in results if r["status"] == "invalid"]),
            "hard_failures": len([r for r in results if r.get("hard_fail")])
        }
    }
    
    return report


def write_freshness_report(run_dir: Path) -> Optional[str]:
    """Generate and write freshness_report.json for a run."""
    try:
        report = validate_run_freshness(run_dir)
        path = run_dir / "freshness_report.json"
        with open(path, 'w') as f:
            json.dump(report, f, indent=2)
        logger.info(f"Wrote freshness_report.json to {path}")
        return str(path)
    except Exception as e:
        logger.error(f"Failed to write freshness_report.json: {e}")
        return None


def wrap_data_with_metadata(data: Any, source: str) -> Dict[str, Any]:
    """Wrap data with fetched_at and source metadata."""
    return {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "data": data
    }


def get_anti_hallucination_prompt() -> str:
    """Return the anti-hallucination contract for agent prompts."""
    return """ANTI-HALLUCINATION CONTRACT:
- Use ONLY the provided JSON facts.
- If a fact is missing, output "unknown".
- Never invent dividends, yields, payout ratios, EPS, revenue, or dates.
- Always cite the JSON field you used (file + key path).
- Treat context.current_date as the true current date.
- If asked for a value not present, respond: "unknown" and add warning "missing_field:<name>"."""


def get_context_prompt(context: Dict[str, Any]) -> str:
    """Generate context injection for agent prompts."""
    return f"""CONTEXT (authoritative):
- Current Date: {context.get('current_date', 'unknown')}
- Current Year: {context.get('current_year', 'unknown')}
- Next Year: {context.get('next_year', 'unknown')}
- Market Timezone: {context.get('market_timezone', 'America/New_York')}

You must treat the above dates as authoritative truth. Do not guess or infer dates."""
