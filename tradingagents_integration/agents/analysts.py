"""
Analyst Agents

Four specialized analysts that gather and interpret market data:
- Fundamentals Analyst: Company financials and valuation
- Sentiment Analyst: Social media and investor sentiment
- News Analyst: Breaking news and macroeconomic events
- Technical Analyst: Price patterns and indicators
"""

from datetime import datetime
from typing import Dict, Any
import pandas as pd
import numpy as np

from .base import BaseAgent, AgentReport, get_last_successful_model, set_last_successful_model
from ..config import AGENT_SYSTEM_PROMPTS


class FundamentalsAnalyst(BaseAgent):
    """
    Analyzes company financials, valuation metrics, and business fundamentals.
    """
    
    def __init__(self, llm_client: Any, model: str, enable_fallback: bool = True):
        super().__init__(
            name="Fundamentals Analyst",
            agent_type="fundamentals_analyst",
            system_prompt=AGENT_SYSTEM_PROMPTS["fundamentals_analyst"],
            llm_client=llm_client,
            model=model,
            enable_fallback=enable_fallback
        )
    
    def analyze(self, symbol: str, data: Dict) -> AgentReport:
        """
        Analyze fundamental data for a stock.
        
        Expected data keys:
        - price_data: DataFrame with OHLCV
        - market_cap, pe_ratio, eps, dividend_yield (optional)
        """
        fundamental_data = self._extract_fundamentals(data)
        
        prompt = f"""
Analyze the fundamental data for {symbol}:

**Price Data Summary**:
{fundamental_data.get('price_summary', 'No price data available')}

**Key Metrics**:
- Market Cap: {fundamental_data.get('market_cap', 'N/A')}
- P/E Ratio: {fundamental_data.get('pe_ratio', 'N/A')}
- EPS: {fundamental_data.get('eps', 'N/A')}
- Dividend Yield: {fundamental_data.get('dividend_yield', 'N/A')}
- 52-Week High: {fundamental_data.get('high_52w', 'N/A')}
- 52-Week Low: {fundamental_data.get('low_52w', 'N/A')}
- Average Volume: {fundamental_data.get('avg_volume', 'N/A')}

**Price Performance**:
- 1-Month Return: {fundamental_data.get('return_1m', 'N/A')}
- 3-Month Return: {fundamental_data.get('return_3m', 'N/A')}
- YTD Return: {fundamental_data.get('return_ytd', 'N/A')}

Provide:
1. Valuation assessment (undervalued/fairly valued/overvalued)
2. Key financial strengths and weaknesses
3. Confidence level (0-100%)
4. Investment thesis summary
"""
        
        response, model_used = self.llm_client.generate_analysis_with_fallback(
            system_prompt=self.system_prompt,
            user_prompt=prompt,
            model=self.model,
            last_successful_model=get_last_successful_model()
        )
        
        if response.finish_reason in ["stop", "length"]:
            set_last_successful_model(model_used)
        
        cleaned_content = self._clean_response(response.content, symbol)
        
        report = AgentReport(
            agent_name=self.name,
            agent_type=self.agent_type,
            symbol=symbol,
            timestamp=datetime.now(),
            analysis=cleaned_content,
            confidence=self._parse_confidence(cleaned_content),
            key_points=self._extract_key_points(cleaned_content),
            metrics=fundamental_data,
            recommendation=self._extract_recommendation(cleaned_content),
            latency_ms=response.latency_ms,
            model_used=model_used
        )
        
        self.history.append(report)
        return report
    
    def _extract_fundamentals(self, data: Dict) -> Dict:
        """Extract and calculate fundamental metrics from data"""
        result = {}
        
        if 'price_data' in data and data['price_data'] is not None:
            df = data['price_data']
            if isinstance(df, pd.DataFrame) and len(df) > 0:
                close_col = 'close' if 'close' in df.columns else 'Close'
                volume_col = 'volume' if 'volume' in df.columns else 'Volume'
                
                if close_col in df.columns:
                    closes = df[close_col].dropna()
                    if len(closes) > 0:
                        current_price = closes.iloc[-1]
                        result['current_price'] = f"${current_price:.2f}"
                        result['high_52w'] = f"${closes.max():.2f}"
                        result['low_52w'] = f"${closes.min():.2f}"
                        
                        if len(closes) > 20:
                            result['return_1m'] = f"{((closes.iloc[-1] / closes.iloc[-20]) - 1) * 100:.1f}%"
                        if len(closes) > 60:
                            result['return_3m'] = f"{((closes.iloc[-1] / closes.iloc[-60]) - 1) * 100:.1f}%"
                        if len(closes) > 200:
                            result['return_ytd'] = f"{((closes.iloc[-1] / closes.iloc[0]) - 1) * 100:.1f}%"
                        
                        result['price_summary'] = f"Current: ${current_price:.2f}, Range: ${closes.min():.2f} - ${closes.max():.2f}"
                
                if volume_col in df.columns:
                    volumes = df[volume_col].dropna()
                    if len(volumes) > 0:
                        avg_vol = volumes.mean()
                        result['avg_volume'] = f"{avg_vol/1e6:.2f}M" if avg_vol > 1e6 else f"{avg_vol/1e3:.1f}K"
        
        for key in ['market_cap', 'pe_ratio', 'eps', 'dividend_yield']:
            if key in data:
                result[key] = data[key]
        
        return result


class SentimentAnalyst(BaseAgent):
    """
    Analyzes market sentiment from social media, options flow, and investor positioning.
    """
    
    def __init__(self, llm_client: Any, model: str, enable_fallback: bool = True):
        super().__init__(
            name="Sentiment Analyst",
            agent_type="sentiment_analyst",
            system_prompt=AGENT_SYSTEM_PROMPTS["sentiment_analyst"],
            llm_client=llm_client,
            model=model,
            enable_fallback=enable_fallback
        )
    
    def analyze(self, symbol: str, data: Dict) -> AgentReport:
        """
        Analyze sentiment data for a stock.
        
        Expected data keys:
        - price_data: DataFrame with OHLCV for momentum analysis
        - social_sentiment: Optional sentiment scores
        - options_data: Optional put/call ratios
        """
        sentiment_data = self._calculate_sentiment_indicators(data)
        
        prompt = f"""
Analyze the market sentiment for {symbol}:

**Price Momentum**:
{sentiment_data.get('momentum_analysis', 'No momentum data')}

**Volume Analysis**:
{sentiment_data.get('volume_analysis', 'No volume data')}

**Technical Sentiment Indicators**:
- RSI (14): {sentiment_data.get('rsi', 'N/A')}
- Price vs 20-day SMA: {sentiment_data.get('price_vs_sma20', 'N/A')}
- Price vs 50-day SMA: {sentiment_data.get('price_vs_sma50', 'N/A')}
- Recent Volume Trend: {sentiment_data.get('volume_trend', 'N/A')}

Based on these technical sentiment indicators, assess:
1. Overall sentiment (bullish/neutral/bearish)
2. Sentiment extremes or divergences
3. Potential contrarian signals
4. Confidence level (0-100%)
"""
        
        response, model_used = self.llm_client.generate_analysis_with_fallback(
            system_prompt=self.system_prompt,
            user_prompt=prompt,
            model=self.model,
            last_successful_model=get_last_successful_model()
        )
        
        if response.finish_reason in ["stop", "length"]:
            set_last_successful_model(model_used)
        
        cleaned_content = self._clean_response(response.content, symbol)
        
        report = AgentReport(
            agent_name=self.name,
            agent_type=self.agent_type,
            symbol=symbol,
            timestamp=datetime.now(),
            analysis=cleaned_content,
            confidence=self._parse_confidence(cleaned_content),
            key_points=self._extract_key_points(cleaned_content),
            metrics=sentiment_data,
            recommendation=self._extract_recommendation(cleaned_content),
            latency_ms=response.latency_ms,
            model_used=model_used
        )
        
        self.history.append(report)
        return report
    
    def _calculate_sentiment_indicators(self, data: Dict) -> Dict:
        """Calculate sentiment indicators from price data"""
        result = {}
        
        if 'price_data' in data and data['price_data'] is not None:
            df = data['price_data']
            if isinstance(df, pd.DataFrame) and len(df) > 0:
                close_col = 'close' if 'close' in df.columns else 'Close'
                volume_col = 'volume' if 'volume' in df.columns else 'Volume'
                
                if close_col in df.columns:
                    closes = df[close_col].dropna()
                    
                    if len(closes) >= 14:
                        delta = closes.diff()
                        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
                        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
                        rs = gain / loss.replace(0, np.nan)
                        rsi = 100 - (100 / (1 + rs))
                        current_rsi = rsi.iloc[-1]
                        if not np.isnan(current_rsi):
                            result['rsi'] = f"{current_rsi:.1f}"
                            if current_rsi > 70:
                                result['rsi'] += " (Overbought)"
                            elif current_rsi < 30:
                                result['rsi'] += " (Oversold)"
                    
                    if len(closes) >= 20:
                        sma20 = closes.rolling(20).mean().iloc[-1]
                        current = closes.iloc[-1]
                        diff_pct = ((current - sma20) / sma20) * 100
                        result['price_vs_sma20'] = f"{diff_pct:+.1f}% {'above' if diff_pct > 0 else 'below'}"
                    
                    if len(closes) >= 50:
                        sma50 = closes.rolling(50).mean().iloc[-1]
                        current = closes.iloc[-1]
                        diff_pct = ((current - sma50) / sma50) * 100
                        result['price_vs_sma50'] = f"{diff_pct:+.1f}% {'above' if diff_pct > 0 else 'below'}"
                    
                    if len(closes) >= 5:
                        recent_return = ((closes.iloc[-1] / closes.iloc[-5]) - 1) * 100
                        result['momentum_analysis'] = f"5-day return: {recent_return:+.2f}%"
                
                if volume_col in df.columns:
                    volumes = df[volume_col].dropna()
                    if len(volumes) >= 20:
                        recent_avg = volumes.iloc[-5:].mean()
                        historical_avg = volumes.iloc[-20:-5].mean()
                        if historical_avg > 0:
                            vol_change = ((recent_avg - historical_avg) / historical_avg) * 100
                            result['volume_trend'] = f"{vol_change:+.1f}% vs 20-day avg"
                            result['volume_analysis'] = f"Recent volume is {'higher' if vol_change > 0 else 'lower'} than average"
        
        return result


class NewsAnalyst(BaseAgent):
    """
    Analyzes news, events, and macroeconomic factors affecting the stock.
    """
    
    def __init__(self, llm_client: Any, model: str, enable_fallback: bool = True):
        super().__init__(
            name="News Analyst",
            agent_type="news_analyst",
            system_prompt=AGENT_SYSTEM_PROMPTS["news_analyst"],
            llm_client=llm_client,
            model=model,
            enable_fallback=enable_fallback
        )
    
    def analyze(self, symbol: str, data: Dict) -> AgentReport:
        """
        Analyze news and events for a stock.
        
        Expected data keys:
        - price_data: DataFrame for context
        - news: Optional list of news items
        - sector: Optional sector information
        """
        context = self._build_context(symbol, data)
        
        prompt = f"""
Analyze the market context and potential news impact for {symbol}:

**Stock Context**:
{context.get('stock_context', 'Limited data available')}

**Recent Price Action**:
{context.get('price_action', 'No recent price data')}

**Market Conditions**:
Based on the price patterns, assess:
- Any unusual price movements that might indicate news events
- Potential earnings or announcement impacts
- Sector/market correlation patterns

Without specific news feeds, focus on:
1. What the price action suggests about recent events
2. Potential catalysts based on calendar (earnings seasons, etc.)
3. Risk factors to monitor
4. Confidence level (0-100%)
"""
        
        response, model_used = self.llm_client.generate_analysis_with_fallback(
            system_prompt=self.system_prompt,
            user_prompt=prompt,
            model=self.model,
            last_successful_model=get_last_successful_model()
        )
        
        if response.finish_reason in ["stop", "length"]:
            set_last_successful_model(model_used)
        
        cleaned_content = self._clean_response(response.content, symbol)
        
        report = AgentReport(
            agent_name=self.name,
            agent_type=self.agent_type,
            symbol=symbol,
            timestamp=datetime.now(),
            analysis=cleaned_content,
            confidence=self._parse_confidence(cleaned_content),
            key_points=self._extract_key_points(cleaned_content),
            metrics=context,
            recommendation=self._extract_recommendation(cleaned_content),
            latency_ms=response.latency_ms,
            model_used=model_used
        )
        
        self.history.append(report)
        return report
    
    def _build_context(self, symbol: str, data: Dict) -> Dict:
        """Build context from available data"""
        result = {'symbol': symbol}
        
        if 'price_data' in data and data['price_data'] is not None:
            df = data['price_data']
            if isinstance(df, pd.DataFrame) and len(df) > 0:
                close_col = 'close' if 'close' in df.columns else 'Close'
                
                if close_col in df.columns:
                    closes = df[close_col].dropna()
                    if len(closes) > 0:
                        current = closes.iloc[-1]
                        result['stock_context'] = f"Current price: ${current:.2f}"
                        
                        if len(closes) >= 10:
                            recent = closes.iloc[-10:]
                            volatility = recent.std() / recent.mean() * 100
                            max_move = (recent.max() - recent.min()) / recent.min() * 100
                            result['price_action'] = f"10-day volatility: {volatility:.1f}%, Max move: {max_move:.1f}%"
                            
                            for i in range(1, min(5, len(recent))):
                                daily_change = (recent.iloc[-i] - recent.iloc[-i-1]) / recent.iloc[-i-1] * 100
                                if abs(daily_change) > 3:
                                    result['unusual_move'] = f"Unusual {daily_change:+.1f}% move detected"
                                    break
        
        if 'sector' in data:
            result['sector'] = data['sector']
        
        return result


class TechnicalAnalyst(BaseAgent):
    """
    Analyzes price patterns, indicators, and chart formations.
    """
    
    def __init__(self, llm_client: Any, model: str, enable_fallback: bool = True):
        super().__init__(
            name="Technical Analyst",
            agent_type="technical_analyst",
            system_prompt=AGENT_SYSTEM_PROMPTS["technical_analyst"],
            llm_client=llm_client,
            model=model,
            enable_fallback=enable_fallback
        )
    
    def analyze(self, symbol: str, data: Dict) -> AgentReport:
        """
        Perform technical analysis on price data.
        
        Expected data keys:
        - price_data: DataFrame with OHLCV
        """
        technicals = self._calculate_technicals(data)
        
        prompt = f"""
Perform technical analysis for {symbol}:

**Price Levels**:
- Current Price: {technicals.get('current_price', 'N/A')}
- Support Level: {technicals.get('support', 'N/A')}
- Resistance Level: {technicals.get('resistance', 'N/A')}

**Moving Averages**:
- SMA 20: {technicals.get('sma_20', 'N/A')}
- SMA 50: {technicals.get('sma_50', 'N/A')}
- SMA 200: {technicals.get('sma_200', 'N/A')}
- Trend: {technicals.get('ma_trend', 'N/A')}

**Momentum Indicators**:
- RSI (14): {technicals.get('rsi', 'N/A')}
- MACD Signal: {technicals.get('macd_signal', 'N/A')}
- Stochastic: {technicals.get('stochastic', 'N/A')}

**Volume Analysis**:
- Volume Trend: {technicals.get('volume_trend', 'N/A')}
- Volume vs Average: {technicals.get('volume_vs_avg', 'N/A')}

**Volatility**:
- ATR (14): {technicals.get('atr', 'N/A')}
- Bollinger Position: {technicals.get('bb_position', 'N/A')}

Provide:
1. Trend direction and strength
2. Key support/resistance levels
3. Entry/exit zones
4. Stop-loss recommendation
5. Confidence level (0-100%)
"""
        
        response, model_used = self.llm_client.generate_analysis_with_fallback(
            system_prompt=self.system_prompt,
            user_prompt=prompt,
            model=self.model,
            last_successful_model=get_last_successful_model()
        )
        
        if response.finish_reason in ["stop", "length"]:
            set_last_successful_model(model_used)
        
        cleaned_content = self._clean_response(response.content, symbol)
        
        report = AgentReport(
            agent_name=self.name,
            agent_type=self.agent_type,
            symbol=symbol,
            timestamp=datetime.now(),
            analysis=cleaned_content,
            confidence=self._parse_confidence(cleaned_content),
            key_points=self._extract_key_points(cleaned_content),
            metrics=technicals,
            recommendation=self._extract_recommendation(cleaned_content),
            latency_ms=response.latency_ms,
            model_used=model_used
        )
        
        self.history.append(report)
        return report
    
    def _calculate_technicals(self, data: Dict) -> Dict:
        """Calculate technical indicators from price data"""
        result = {}
        
        if 'price_data' not in data or data['price_data'] is None:
            return result
        
        df = data['price_data']
        if not isinstance(df, pd.DataFrame) or len(df) == 0:
            return result
        
        close_col = 'close' if 'close' in df.columns else 'Close'
        high_col = 'high' if 'high' in df.columns else 'High'
        low_col = 'low' if 'low' in df.columns else 'Low'
        volume_col = 'volume' if 'volume' in df.columns else 'Volume'
        
        if close_col not in df.columns:
            return result
        
        closes = df[close_col].dropna()
        if len(closes) == 0:
            return result
        
        current = closes.iloc[-1]
        result['current_price'] = f"${current:.2f}"
        
        if len(closes) >= 20:
            recent_lows = closes.iloc[-20:].nsmallest(3).mean()
            recent_highs = closes.iloc[-20:].nlargest(3).mean()
            result['support'] = f"${recent_lows:.2f}"
            result['resistance'] = f"${recent_highs:.2f}"
        
        if len(closes) >= 20:
            sma20 = closes.rolling(20).mean().iloc[-1]
            result['sma_20'] = f"${sma20:.2f}"
        
        if len(closes) >= 50:
            sma50 = closes.rolling(50).mean().iloc[-1]
            result['sma_50'] = f"${sma50:.2f}"
        
        if len(closes) >= 200:
            sma200 = closes.rolling(200).mean().iloc[-1]
            result['sma_200'] = f"${sma200:.2f}"
        
        if 'sma_20' in result and 'sma_50' in result:
            sma20_val = float(result['sma_20'].replace('$', ''))
            sma50_val = float(result['sma_50'].replace('$', ''))
            if current > sma20_val > sma50_val:
                result['ma_trend'] = "Bullish (price > SMA20 > SMA50)"
            elif current < sma20_val < sma50_val:
                result['ma_trend'] = "Bearish (price < SMA20 < SMA50)"
            else:
                result['ma_trend'] = "Mixed"
        
        if len(closes) >= 14:
            delta = closes.diff()
            gain = delta.where(delta > 0, 0).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss.replace(0, np.nan)
            rsi = 100 - (100 / (1 + rs))
            current_rsi = rsi.iloc[-1]
            if not np.isnan(current_rsi):
                status = ""
                if current_rsi > 70:
                    status = " (Overbought)"
                elif current_rsi < 30:
                    status = " (Oversold)"
                result['rsi'] = f"{current_rsi:.1f}{status}"
        
        if len(closes) >= 26:
            ema12 = closes.ewm(span=12, adjust=False).mean()
            ema26 = closes.ewm(span=26, adjust=False).mean()
            macd = ema12 - ema26
            signal = macd.ewm(span=9, adjust=False).mean()
            macd_val = macd.iloc[-1]
            signal_val = signal.iloc[-1]
            if macd_val > signal_val:
                result['macd_signal'] = f"Bullish ({macd_val:.2f} > {signal_val:.2f})"
            else:
                result['macd_signal'] = f"Bearish ({macd_val:.2f} < {signal_val:.2f})"
        
        if len(closes) >= 14:
            if high_col in df.columns and low_col in df.columns:
                highs = df[high_col].dropna()
                lows = df[low_col].dropna()
                if len(highs) >= 14 and len(lows) >= 14:
                    low14 = lows.rolling(14).min()
                    high14 = highs.rolling(14).max()
                    stoch_k = 100 * (closes - low14) / (high14 - low14)
                    stoch_val = stoch_k.iloc[-1]
                    if not np.isnan(stoch_val):
                        status = ""
                        if stoch_val > 80:
                            status = " (Overbought)"
                        elif stoch_val < 20:
                            status = " (Oversold)"
                        result['stochastic'] = f"{stoch_val:.1f}{status}"
        
        if volume_col in df.columns:
            volumes = df[volume_col].dropna()
            if len(volumes) >= 20:
                recent_vol = volumes.iloc[-5:].mean()
                avg_vol = volumes.iloc[-20:].mean()
                if avg_vol > 0:
                    vol_ratio = recent_vol / avg_vol
                    result['volume_vs_avg'] = f"{vol_ratio:.2f}x average"
                    if vol_ratio > 1.5:
                        result['volume_trend'] = "Above average (accumulation)"
                    elif vol_ratio < 0.7:
                        result['volume_trend'] = "Below average (quiet)"
                    else:
                        result['volume_trend'] = "Normal"
        
        if len(closes) >= 14 and high_col in df.columns and low_col in df.columns:
            highs = df[high_col].dropna()
            lows = df[low_col].dropna()
            if len(highs) >= 14 and len(lows) >= 14:
                tr1 = highs - lows
                tr2 = abs(highs - closes.shift())
                tr3 = abs(lows - closes.shift())
                tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
                atr = tr.rolling(14).mean().iloc[-1]
                if not np.isnan(atr):
                    result['atr'] = f"${atr:.2f} ({atr/current*100:.1f}%)"
        
        if len(closes) >= 20:
            sma20 = closes.rolling(20).mean()
            std20 = closes.rolling(20).std()
            upper_bb = sma20 + (std20 * 2)
            lower_bb = sma20 - (std20 * 2)
            current_pos = (current - lower_bb.iloc[-1]) / (upper_bb.iloc[-1] - lower_bb.iloc[-1])
            if current_pos > 0.8:
                result['bb_position'] = f"Near upper band ({current_pos:.0%})"
            elif current_pos < 0.2:
                result['bb_position'] = f"Near lower band ({current_pos:.0%})"
            else:
                result['bb_position'] = f"Middle of bands ({current_pos:.0%})"
        
        return result
