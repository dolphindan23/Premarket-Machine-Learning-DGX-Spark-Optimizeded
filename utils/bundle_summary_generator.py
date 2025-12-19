"""
LLM-powered summary generator for bundle exports.
Uses Replit AI Integrations (OpenAI-compatible) to generate formatted summaries.
"""
import os
import json
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

AI_INTEGRATIONS_OPENAI_API_KEY = os.environ.get("AI_INTEGRATIONS_OPENAI_API_KEY")
AI_INTEGRATIONS_OPENAI_BASE_URL = os.environ.get("AI_INTEGRATIONS_OPENAI_BASE_URL")


def get_openai_client():
    """Get OpenAI client configured for AI Integrations."""
    try:
        from openai import OpenAI
        if AI_INTEGRATIONS_OPENAI_API_KEY and AI_INTEGRATIONS_OPENAI_BASE_URL:
            return OpenAI(
                api_key=AI_INTEGRATIONS_OPENAI_API_KEY,
                base_url=AI_INTEGRATIONS_OPENAI_BASE_URL
            )
    except ImportError:
        logger.warning("OpenAI package not available")
    return None


def generate_ticker_summary(ticker: str, analyses: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate an LLM-powered summary for a ticker based on its analysis data.
    
    Args:
        ticker: Stock ticker symbol
        analyses: Dict containing analysis results by task_type
        
    Returns:
        Dict with 'summary' text and 'overall_stance' (bullish/bearish/neutral)
    """
    client = get_openai_client()
    
    stats_data = extract_statistics(ticker, analyses)
    ai_debate_text = extract_ai_debate(analyses)
    
    if client is None:
        return generate_fallback_summary(ticker, stats_data, ai_debate_text)
    
    try:
        prompt = build_summary_prompt(ticker, stats_data, ai_debate_text)
        
        # the newest OpenAI model is "gpt-5" which was released August 7, 2025.
        # do not change this unless explicitly requested by the user
        response = client.chat.completions.create(
            model="gpt-5",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            max_completion_tokens=1024
        )
        
        result_text = response.choices[0].message.content or "{}"
        result = json.loads(result_text)
        
        return {
            "summary": result.get("summary", f"Analysis complete for {ticker}"),
            "overall_stance": result.get("overall_stance", "neutral"),
            "confidence": result.get("confidence", 0.5),
            "key_factors": result.get("key_factors", []),
            "risk_level": result.get("risk_level", "medium")
        }
        
    except Exception as e:
        logger.warning(f"LLM summary generation failed for {ticker}: {e}")
        return generate_fallback_summary(ticker, stats_data, ai_debate_text)


def extract_statistics(ticker: str, analyses: Dict[str, Any]) -> Dict[str, Any]:
    """Extract statistical data from analyses for summary generation."""
    stats = {
        "ticker": ticker,
        "current_price": None,
        "prediction_direction": None,
        "price_change_pct": None,
        "predictions": [],
        "rsi": None,
        "macd": None,
        "sma_20": None,
        "sma_50": None
    }
    
    lstm_data = analyses.get("lstm_prediction", {})
    if lstm_data:
        stats["current_price"] = lstm_data.get("current_price")
        stats["prediction_direction"] = lstm_data.get("direction")
        stats["price_change_pct"] = lstm_data.get("price_change_pct")
        stats["predictions"] = lstm_data.get("predictions", [])
        stats["model_type"] = lstm_data.get("model_type")
    
    tech_data = analyses.get("technical_analysis", {})
    if tech_data:
        indicators = tech_data.get("indicators", {})
        stats["rsi"] = indicators.get("rsi")
        stats["macd"] = indicators.get("macd")
        stats["sma_20"] = indicators.get("sma_20")
        stats["sma_50"] = indicators.get("sma_50")
        if not stats["current_price"]:
            stats["current_price"] = tech_data.get("current_price")
    
    return stats


def extract_ai_debate(analyses: Dict[str, Any]) -> Optional[str]:
    """Extract AI agent debate/analysis text from analyses."""
    for key in ["agent_debate", "agent_quick", "agent_analysis"]:
        agent_data = analyses.get(key, {})
        if agent_data:
            if isinstance(agent_data, dict):
                summary = agent_data.get("summary")
                if summary:
                    return summary
                
                result = agent_data.get("result", {})
                if isinstance(result, dict):
                    if "final_decision" in result:
                        decision = result["final_decision"]
                        if isinstance(decision, dict):
                            parts = []
                            if decision.get("action"):
                                parts.append(f"Recommendation: {decision['action']}")
                            if decision.get("confidence"):
                                parts.append(f"Confidence: {decision['confidence']:.0%}")
                            if decision.get("rationale"):
                                parts.append(f"Rationale: {decision['rationale']}")
                            if parts:
                                return " | ".join(parts)
    return None


def build_summary_prompt(ticker: str, stats: Dict[str, Any], ai_debate: Optional[str]) -> str:
    """Build the prompt for LLM summary generation."""
    prompt_parts = [
        f"Generate a JSON summary for stock ticker {ticker} based on the following analysis data.",
        "",
        "STATISTICAL DATA:"
    ]
    
    if stats.get("current_price"):
        prompt_parts.append(f"- Current Price: ${stats['current_price']:.2f}")
    
    if stats.get("prediction_direction"):
        prompt_parts.append(f"- Prediction Direction: {stats['prediction_direction']}")
    
    if stats.get("price_change_pct") is not None:
        prompt_parts.append(f"- Expected Price Change: {stats['price_change_pct']:.2f}%")
    
    if stats.get("predictions"):
        preds = stats["predictions"]
        if len(preds) > 0:
            prompt_parts.append(f"- Predicted Prices (next {len(preds)} days): {[f'${p:.2f}' for p in preds[:5]]}")
    
    if stats.get("rsi") is not None:
        prompt_parts.append(f"- RSI: {stats['rsi']:.2f}")
    
    if stats.get("macd") is not None:
        prompt_parts.append(f"- MACD: {stats['macd']:.4f}")
    
    if stats.get("sma_20") and stats.get("sma_50"):
        prompt_parts.append(f"- SMA 20: ${stats['sma_20']:.2f}, SMA 50: ${stats['sma_50']:.2f}")
    
    if ai_debate:
        prompt_parts.extend([
            "",
            "AI AGENT ANALYSIS:",
            ai_debate
        ])
    
    prompt_parts.extend([
        "",
        "Generate a JSON response with these exact fields:",
        '- "summary": A 2-3 sentence investor-friendly summary of the analysis',
        '- "overall_stance": One of "bullish", "bearish", or "neutral"',
        '- "confidence": A number between 0 and 1 indicating confidence level',
        '- "key_factors": A list of 2-3 key factors driving the stance',
        '- "risk_level": One of "low", "medium", or "high"',
        "",
        "Respond ONLY with valid JSON, no additional text."
    ])
    
    return "\n".join(prompt_parts)


def generate_fallback_summary(ticker: str, stats: Dict[str, Any], ai_debate: Optional[str]) -> Dict[str, Any]:
    """Generate a basic summary without LLM when unavailable."""
    direction = stats.get("prediction_direction", "neutral")
    price_change = stats.get("price_change_pct")
    rsi = stats.get("rsi")
    
    if direction == "bullish":
        overall_stance = "bullish"
    elif direction == "bearish":
        overall_stance = "bearish"
    else:
        overall_stance = "neutral"
    
    summary_parts = [f"{ticker} analysis complete."]
    key_factors = []
    
    if price_change is not None:
        if price_change > 0:
            summary_parts.append(f"Model predicts {price_change:.1f}% upside.")
            key_factors.append(f"Predicted {price_change:.1f}% price increase")
        elif price_change < 0:
            summary_parts.append(f"Model predicts {abs(price_change):.1f}% downside.")
            key_factors.append(f"Predicted {abs(price_change):.1f}% price decrease")
    
    if rsi is not None:
        if rsi > 70:
            summary_parts.append("RSI indicates overbought conditions.")
            key_factors.append("Overbought RSI signal")
        elif rsi < 30:
            summary_parts.append("RSI indicates oversold conditions.")
            key_factors.append("Oversold RSI signal")
        else:
            key_factors.append(f"RSI at {rsi:.0f}")
    
    if ai_debate:
        summary_parts.append("AI agents provided detailed market analysis.")
        key_factors.append("AI agent consensus")
    
    confidence = 0.5
    if price_change is not None:
        confidence = min(0.9, 0.5 + abs(price_change) / 100)
    
    risk_level = "medium"
    if rsi and (rsi > 70 or rsi < 30):
        risk_level = "high"
    elif price_change and abs(price_change) > 10:
        risk_level = "high"
    
    return {
        "summary": " ".join(summary_parts),
        "overall_stance": overall_stance,
        "confidence": confidence,
        "key_factors": key_factors[:3] if key_factors else ["Analysis data available"],
        "risk_level": risk_level
    }
