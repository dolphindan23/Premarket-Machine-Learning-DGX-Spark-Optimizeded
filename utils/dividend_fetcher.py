"""
Dividend Fetcher - Fetches and structures dividend data from yfinance.

Only creates dividends.json if the stock actually pays dividends.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)


def fetch_dividend_data(ticker: str) -> Optional[Dict[str, Any]]:
    """Fetch dividend data from yfinance for a ticker.
    
    Returns None if the stock doesn't pay dividends or data is unavailable.
    """
    try:
        import yfinance as yf
        
        stock = yf.Ticker(ticker)
        info = stock.info
        dividends = stock.dividends
        
        if dividends is None or len(dividends) == 0:
            logger.info(f"{ticker}: No dividend history found")
            return None
        
        div_yield = info.get('dividendYield') or info.get('trailingAnnualDividendYield')
        div_rate = info.get('dividendRate') or info.get('trailingAnnualDividendRate')
        
        if not div_rate or div_rate == 0:
            logger.info(f"{ticker}: No dividend rate found")
            return None
        
        history = []
        recent_dividends = dividends.tail(20)
        for date, amount in recent_dividends.items():
            if amount > 0:
                history.append({
                    "ex_date": date.strftime("%Y-%m-%d"),
                    "amount": round(float(amount), 4)
                })
        
        if not history:
            logger.info(f"{ticker}: No positive dividends in history")
            return None
        
        frequency = "unknown"
        if len(history) >= 2:
            dates = [datetime.strptime(h["ex_date"], "%Y-%m-%d") for h in history[-4:]]
            if len(dates) >= 2:
                avg_days = sum((dates[i+1] - dates[i]).days for i in range(len(dates)-1)) / (len(dates)-1)
                if 80 <= avg_days <= 100:
                    frequency = "quarterly"
                elif 170 <= avg_days <= 200:
                    frequency = "semi-annual"
                elif 350 <= avg_days <= 380:
                    frequency = "annual"
                elif 25 <= avg_days <= 35:
                    frequency = "monthly"
        
        payout_ratio = info.get('payoutRatio')
        if payout_ratio is not None:
            payout_ratio = round(float(payout_ratio), 4)
        
        forward_div = info.get('forwardDividendRate')
        if forward_div:
            forward_div = round(float(forward_div), 4)
        
        data = {
            "has_dividends": True,
            "frequency": frequency,
            "ttm_dividend_per_share": round(float(div_rate), 4) if div_rate else None,
            "forward_dividend_per_share": forward_div,
            "ttm_yield": round(float(div_yield), 6) if div_yield else None,
            "payout_ratio": payout_ratio,
            "last_ex_date": history[-1]["ex_date"] if history else None,
            "history": history
        }
        
        ex_dividend_date = info.get('exDividendDate')
        if ex_dividend_date:
            try:
                if isinstance(ex_dividend_date, (int, float)):
                    data["next_ex_date"] = datetime.fromtimestamp(ex_dividend_date).strftime("%Y-%m-%d")
                else:
                    data["next_ex_date"] = str(ex_dividend_date)[:10]
            except:
                pass
        
        return data
        
    except Exception as e:
        logger.warning(f"Failed to fetch dividend data for {ticker}: {e}")
        return None


def write_dividends_json(ticker_dir: Path, ticker: str) -> Optional[str]:
    """Fetch dividends and write dividends.json if dividends exist.
    
    Returns path if written, None otherwise.
    """
    dividend_data = fetch_dividend_data(ticker)
    
    if not dividend_data:
        return None
    
    try:
        ticker_dir.mkdir(parents=True, exist_ok=True)
        
        output = {
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "source": "yahoo_finance",
            "data": dividend_data
        }
        
        path = ticker_dir / "dividends.json"
        with open(path, 'w') as f:
            json.dump(output, f, indent=2)
        
        logger.info(f"Wrote dividends.json for {ticker}")
        return str(path)
        
    except Exception as e:
        logger.error(f"Failed to write dividends.json for {ticker}: {e}")
        return None


def has_dividends(ticker_dir: Path) -> bool:
    """Check if dividends.json exists and has_dividends is true."""
    dividend_file = ticker_dir / "dividends.json"
    if not dividend_file.exists():
        return False
    
    try:
        with open(dividend_file) as f:
            data = json.load(f)
        return data.get("data", {}).get("has_dividends", False)
    except:
        return False


def get_dividend_data(ticker_dir: Path) -> Optional[Dict[str, Any]]:
    """Load dividend data from dividends.json if it exists."""
    dividend_file = ticker_dir / "dividends.json"
    if not dividend_file.exists():
        return None
    
    try:
        with open(dividend_file) as f:
            data = json.load(f)
        if data.get("data", {}).get("has_dividends"):
            return data
        return None
    except:
        return None
