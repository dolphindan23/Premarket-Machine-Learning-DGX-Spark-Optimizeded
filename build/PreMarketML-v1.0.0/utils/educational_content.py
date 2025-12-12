"""
Educational Content Module for Stock Market AI Predictor
Provides structured "Learn More" content for each workspace section.
"""

import streamlit as st


def get_data_education():
    """Educational content about data sources and data quality."""
    return {
        "title": "Learn More: Data Sources & Quality",
        "sections": [
            {
                "heading": "Yahoo Finance vs Alpha Vantage",
                "content": """**Yahoo Finance** provides free, reliable historical stock data with good coverage of US markets. 
It's excellent for daily OHLCV data and is the default source in this application.

**Alpha Vantage** offers both free and premium tiers with additional features like intraday data, 
technical indicators, and fundamental data. The free tier has API rate limits (5 calls/minute, 500 calls/day).""",
                "tip": "For most users, Yahoo Finance provides sufficient data quality. Use Alpha Vantage when you need intraday data or pre-calculated technical indicators."
            },
            {
                "heading": "What is OHLCV Data?",
                "content": """OHLCV stands for the five essential data points in stock trading:

• **O**pen - The first traded price when the market opens
• **H**igh - The highest price reached during the trading session
• **L**ow - The lowest price reached during the trading session
• **C**lose - The final traded price when the market closes
• **V**olume - The total number of shares traded

These five values form the foundation of all technical analysis and are essential for candlestick charts, 
moving averages, and most trading indicators.""",
                "tip": "The Close price is typically the most important for analysis, as it represents the final consensus price for the day."
            },
            {
                "heading": "CSV Format Requirements",
                "content": """For successful data import, your CSV file should include:

**Required columns:**
• Date (in formats like YYYY-MM-DD, MM/DD/YYYY, etc.)
• At minimum: Close price

**Recommended columns:**
• Open, High, Low, Close, Volume (full OHLCV)
• Adjusted Close (for split/dividend adjusted prices)

**Column naming:** The AI cleaner automatically recognizes common variations like 'close', 'Close', 'CLOSE', 'Adj Close', etc.""",
                "tip": "Export data from trading platforms like TradingView, Yahoo Finance, or your broker's platform. Most export as CSV with proper OHLCV formatting."
            },
            {
                "heading": "Data Quality Tips",
                "content": """**Common issues the AI cleaner fixes:**
• Missing values (interpolated or forward-filled)
• Incorrect date formats (standardized to datetime)
• Duplicate rows (removed)
• Non-numeric price data (cleaned and converted)
• Inconsistent column naming (standardized)

**Best practices:**
• Use at least 1-2 years of historical data for reliable predictions
• Check for stock splits that might cause price discontinuities
• Prefer adjusted close prices for long-term analysis
• Verify data after major corporate events (mergers, splits)""",
                "tip": "More data isn't always better. 2-5 years of daily data typically provides the best balance between pattern recognition and relevance to current market conditions."
            },
            {
                "heading": "Understanding Data Freshness",
                "content": """**Real-time vs Delayed Data:**
• Most free data sources provide 15-20 minute delayed quotes
• End-of-day (EOD) data is typically available after market close
• Historical data accuracy is generally very high

**When to refresh data:**
• Before making trading decisions
• After market hours for the most complete daily data
• Weekly for long-term analysis and model retraining""",
                "tip": "For prediction models, end-of-day data is usually sufficient. Real-time data matters more for active day trading."
            }
        ]
    }


def get_technical_charts_education():
    """Educational content about technical indicators and chart analysis."""
    return {
        "title": "Learn More: Technical Analysis",
        "sections": [
            {
                "heading": "Moving Averages (SMA & EMA)",
                "content": """**Simple Moving Average (SMA)** calculates the average closing price over a specified period. 
Common periods are 20 (short-term), 50 (medium-term), and 200 (long-term) days.

**Exponential Moving Average (EMA)** gives more weight to recent prices, making it more responsive to new information. 
The 12-day and 26-day EMAs are used in MACD calculations.

**Key signals:**
• Price above MA = bullish trend
• Price below MA = bearish trend
• Shorter MA crossing above longer MA = "Golden Cross" (bullish)
• Shorter MA crossing below longer MA = "Death Cross" (bearish)""",
                "tip": "The 50-day and 200-day SMAs are watched by institutional traders. A Golden Cross (50 crossing above 200) often signals the start of a major uptrend."
            },
            {
                "heading": "MACD (Moving Average Convergence Divergence)",
                "content": """MACD measures the relationship between two EMAs (typically 12-day and 26-day):

**Components:**
• **MACD Line** = 12-day EMA minus 26-day EMA
• **Signal Line** = 9-day EMA of the MACD Line
• **Histogram** = MACD Line minus Signal Line

**Interpretation:**
• MACD crossing above Signal Line = bullish momentum
• MACD crossing below Signal Line = bearish momentum
• Histogram growing = strengthening trend
• Histogram shrinking = weakening trend""",
                "tip": "Look for divergence: when price makes new highs but MACD doesn't, it may signal a potential reversal."
            },
            {
                "heading": "RSI (Relative Strength Index)",
                "content": """RSI measures the speed and magnitude of price changes on a scale of 0-100:

**Zones:**
• **Above 70** = Overbought (price may be too high, potential pullback)
• **Below 30** = Oversold (price may be too low, potential bounce)
• **50 line** = Neutral momentum level

**How it works:**
RSI compares average gains to average losses over 14 periods (default), showing whether buyers or sellers have more control.""",
                "tip": "In strong trends, RSI can stay overbought/oversold for extended periods. Use RSI divergence (price vs RSI direction) for more reliable reversal signals."
            },
            {
                "heading": "Bollinger Bands",
                "content": """Bollinger Bands show volatility and potential price extremes:

**Components:**
• **Middle Band** = 20-day SMA
• **Upper Band** = Middle Band + (2 × standard deviation)
• **Lower Band** = Middle Band - (2 × standard deviation)

**Interpretation:**
• Price touching upper band = potentially overbought
• Price touching lower band = potentially oversold
• Bands widening = increasing volatility
• Bands narrowing ("squeeze") = decreasing volatility, potential breakout coming""",
                "tip": "A Bollinger Band squeeze often precedes significant price moves. Watch for breakouts when bands are at their narrowest."
            },
            {
                "heading": "Stochastic Oscillator",
                "content": """The Stochastic Oscillator compares closing price to the price range over a period:

**Components:**
• **%K** = Fast line showing current close relative to 14-period high/low range
• **%D** = 3-period SMA of %K (signal line)

**Zones (0-100 scale):**
• Above 80 = Overbought
• Below 20 = Oversold

**Signals:**
• %K crossing above %D in oversold zone = buy signal
• %K crossing below %D in overbought zone = sell signal""",
                "tip": "Stochastic works best in ranging markets. In strong trends, it may give false reversal signals."
            },
            {
                "heading": "Candlestick Patterns",
                "content": """Candlesticks visualize price action within a period:

**Anatomy:**
• **Body** = Distance between open and close
• **Wicks/Shadows** = Price extremes (high and low)
• **Green/White** = Close higher than open (bullish)
• **Red/Black** = Close lower than open (bearish)

**Common patterns:**
• **Doji** = Open ≈ Close, indecision
• **Hammer** = Small body, long lower wick, potential reversal up
• **Shooting Star** = Small body, long upper wick, potential reversal down
• **Engulfing** = Large candle completely covers previous candle""",
                "tip": "Single candlestick patterns are more reliable when they appear at key support/resistance levels or after extended trends."
            },
            {
                "heading": "Volume Analysis",
                "content": """Volume confirms price movements and reveals market conviction:

**Key principles:**
• Rising price + rising volume = strong bullish trend
• Rising price + falling volume = weakening bullish trend (potential reversal)
• Falling price + rising volume = strong bearish trend
• Falling price + falling volume = weakening bearish trend

**Volume indicators:**
• **Volume MA** = Average volume over a period
• **Volume Ratio** = Current volume ÷ Average volume""",
                "tip": "Always confirm breakouts with volume. A breakout on low volume is more likely to fail than one with volume 2x or more above average."
            },
            {
                "heading": "Support & Resistance Levels",
                "content": """Support and resistance are price levels where buying/selling pressure concentrates:

**Support:** Price level where buying interest is strong enough to prevent further decline. 
Think of it as a "floor" where buyers step in.

**Resistance:** Price level where selling pressure is strong enough to prevent further advance. 
Think of it as a "ceiling" where sellers emerge.

**Key concepts:**
• Broken resistance becomes new support (and vice versa)
• More touches = stronger level
• Round numbers often act as psychological support/resistance""",
                "tip": "Don't expect exact bounces. Support and resistance are zones, not precise lines. Look for price reactions within a range."
            }
        ]
    }


def get_predictions_education():
    """Educational content about LSTM predictions and model interpretation."""
    return {
        "title": "Learn More: AI Predictions",
        "sections": [
            {
                "heading": "What is LSTM?",
                "content": """**Long Short-Term Memory (LSTM)** is a type of neural network designed to learn patterns in sequential data like stock prices.

**Why LSTM for stocks?**
• Remembers long-term patterns (trends lasting weeks/months)
• Captures short-term dynamics (recent price movements)
• Handles the "vanishing gradient" problem that affects simpler networks

**How it works (simplified):**
LSTM processes data through "memory cells" that decide what information to keep, forget, or output. 
This mimics how a trader might remember important past events while focusing on recent price action.""",
                "tip": "LSTM excels at finding patterns in sequential data but cannot predict unexpected events (earnings surprises, geopolitical events, etc.)."
            },
            {
                "heading": "Understanding Epochs",
                "content": """An **epoch** is one complete pass through the entire training dataset.

**What happens during training:**
1. Model makes predictions on training data
2. Errors are calculated (predicted vs actual)
3. Model weights are adjusted to reduce errors
4. Process repeats for each epoch

**Choosing epochs:**
• Too few (10-20) = Model may not learn patterns fully (underfitting)
• Too many (500+) = Model may memorize noise instead of patterns (overfitting)
• Sweet spot (50-200) = Usually optimal for stock data""",
                "tip": "Watch the training loss curve. If validation loss starts increasing while training loss decreases, you're overfitting. Stop training earlier."
            },
            {
                "heading": "What is Lookback Period?",
                "content": """The **lookback period** determines how many past days the model considers when making predictions.

**Example:** With a 60-day lookback, the model uses the last 60 days of prices to predict the next day.

**Trade-offs:**
• Shorter lookback (20-30 days) = More responsive to recent changes, may miss longer patterns
• Longer lookback (90-120 days) = Captures longer trends, may be slower to adapt
• Standard (60 days) = Good balance for most stocks

**Consider your trading style:**
• Day/swing trading → shorter lookback
• Position trading → longer lookback""",
                "tip": "Match lookback to the patterns you want to capture. If the stock has strong monthly cycles, use at least 30-60 day lookback."
            },
            {
                "heading": "Monte Carlo Uncertainty",
                "content": """**Monte Carlo Dropout** provides uncertainty estimates for predictions by running multiple prediction passes with random dropout.

**How it works:**
1. Enable dropout during prediction (usually only active during training)
2. Run prediction multiple times (30-100 samples)
3. Each pass gives slightly different results due to random dropout
4. Calculate mean (predicted price) and standard deviation (uncertainty)

**Interpreting uncertainty:**
• Low uncertainty = Model is confident (consistent predictions)
• High uncertainty = Model is less sure (predictions vary widely)
• Uncertainty bands show the range of possible outcomes""",
                "tip": "High uncertainty often appears before major price moves or during volatile periods. Consider reducing position size when uncertainty is high."
            },
            {
                "heading": "Prediction Confidence",
                "content": """**Confidence metrics help evaluate prediction reliability:**

**Direction Accuracy:** Percentage of times the model correctly predicted whether price would go up or down.
• Above 55% = Better than random
• Above 60% = Good predictive power
• Above 65% = Excellent (rare for stock prediction)

**MAE (Mean Absolute Error):** Average dollar error in predictions.
• Lower is better
• Compare to stock price (1% MAE on a $100 stock = $1 average error)

**R² Score:** How much of price variation the model explains.
• Above 0.5 = Good fit
• Above 0.7 = Very good fit""",
                "tip": "No model is perfect. Use predictions as one input among many, not as the sole decision-maker."
            },
            {
                "heading": "What Predictions Mean for Trading",
                "content": """**How to use AI predictions:**

**DO:**
• Use as one factor in your analysis (combine with fundamentals, news)
• Pay attention to prediction direction more than exact price targets
• Consider uncertainty when sizing positions
• Retrain models periodically with fresh data

**DON'T:**
• Blindly follow every prediction
• Expect exact price targets to hit
• Ignore fundamental changes that the model can't see
• Use predictions for very short-term (intraday) trading

**Risk management:**
• Set stop-losses regardless of predictions
• Never risk more than you can afford to lose
• Diversify across multiple stocks""",
                "tip": "The best use of AI predictions is to confirm or challenge your existing analysis, not to replace your judgment entirely."
            },
            {
                "heading": "Multi-Day Forecasts",
                "content": """**Extended forecasts predict multiple days ahead:**

**How it works:**
1. Predict Day 1 using actual historical data
2. Add Day 1 prediction to the sequence
3. Predict Day 2 using updated sequence (including Day 1 prediction)
4. Repeat for each forecast day

**Important limitations:**
• Uncertainty compounds with each day
• 5-day forecast is much less reliable than 1-day
• Errors accumulate (one bad prediction affects all following)

**Best practices:**
• Focus on the trend direction, not exact prices
• Weight near-term predictions more heavily
• Expect wider uncertainty bands for further-out dates""",
                "tip": "For multi-day forecasts, the first 1-3 days are most reliable. Beyond 5 days, treat predictions as rough directional guidance only."
            }
        ]
    }


def get_market_insights_education():
    """Educational content about performance metrics and market analysis."""
    return {
        "title": "Learn More: Market Insights",
        "sections": [
            {
                "heading": "Sharpe Ratio",
                "content": """The **Sharpe Ratio** measures risk-adjusted return—how much excess return you receive for the volatility you endure.

**Formula:** (Return - Risk-Free Rate) ÷ Standard Deviation

**Interpretation:**
• Below 1.0 = Suboptimal risk-adjusted returns
• 1.0 - 2.0 = Good risk-adjusted returns
• 2.0 - 3.0 = Very good
• Above 3.0 = Excellent (rare)

**Example:** A stock with 15% return and 10% volatility has a Sharpe of ~1.5 (assuming 0% risk-free rate), 
while a stock with 15% return and 30% volatility has a Sharpe of ~0.5.""",
                "tip": "Compare Sharpe Ratios when choosing between investments with similar returns. Higher Sharpe = better return per unit of risk."
            },
            {
                "heading": "Maximum Drawdown",
                "content": """**Maximum Drawdown (MDD)** measures the largest peak-to-trough decline in portfolio value.

**What it tells you:**
• Worst-case historical loss you would have experienced
• How much you need to recover to break even
• Risk tolerance required to hold the investment

**Example:** If a stock dropped from $100 to $60, the MDD is -40%.
To recover, the stock needs to rise 67% ($60 × 1.67 = $100).

**Typical values:**
• S&P 500 historical MDD: ~55% (2008 financial crisis)
• Individual stocks can have 70-90% drawdowns""",
                "tip": "Ask yourself: 'Could I hold through this drawdown without panic selling?' If the answer is no, consider a smaller position size."
            },
            {
                "heading": "Volatility Metrics",
                "content": """**Volatility** measures how much prices fluctuate over time.

**Types of volatility:**
• **Historical Volatility** = Actual past price swings (standard deviation of returns)
• **Implied Volatility** = Market's expectation of future volatility (from options prices)
• **Annualized Volatility** = Daily volatility × √252 (trading days per year)

**What volatility means:**
• 20% annualized = Price typically moves within ±20% over a year (1 std dev)
• Higher volatility = Larger price swings, higher risk AND higher opportunity
• Lower volatility = Smaller swings, lower risk, often "safer" investments""",
                "tip": "Volatility is not the same as risk. A volatile stock trending up may be less 'risky' than a flat stock about to crash. Use volatility to size positions appropriately."
            },
            {
                "heading": "Bullish vs Bearish Signals",
                "content": """**Bullish signals** suggest prices may rise:
• Price above moving averages
• Golden Cross (50-day SMA crosses above 200-day)
• RSI recovering from oversold (<30)
• MACD crossing above signal line
• Higher highs and higher lows

**Bearish signals** suggest prices may fall:
• Price below moving averages
• Death Cross (50-day SMA crosses below 200-day)
• RSI falling from overbought (>70)
• MACD crossing below signal line
• Lower highs and lower lows

**Signal strength:**
Signals are stronger when multiple indicators agree (confluence).""",
                "tip": "No single signal is reliable enough on its own. Look for confluence—when 3+ indicators agree, the signal is more trustworthy."
            },
            {
                "heading": "Win Rate & Risk/Reward",
                "content": """**Win Rate** = Percentage of profitable trades

**Why win rate isn't everything:**
You can be profitable with a 40% win rate if winners are much larger than losers.

**Risk/Reward Ratio:** Potential profit ÷ Potential loss
• 2:1 means you risk $1 to potentially make $2
• With 2:1 R/R, you only need 34% win rate to break even

**The math:**
• 50% win rate + 1:1 R/R = Break even
• 50% win rate + 2:1 R/R = Profitable
• 40% win rate + 3:1 R/R = Profitable""",
                "tip": "Focus on risk/reward ratio as much as win rate. Professional traders often have 40-50% win rates but remain highly profitable through proper position sizing."
            },
            {
                "heading": "Using AI Narrative Analysis",
                "content": """**The AI narrative summarizes technical conditions in plain language:**

**What it analyzes:**
• Current price action and momentum
• Technical indicator readings (RSI, MACD, MAs)
• Volume patterns
• Support/resistance levels
• Overall market sentiment

**How to use it:**
• Quick summary when you don't have time for deep analysis
• Confirmation of your own analysis
• Identify factors you might have overlooked
• Educational tool to learn technical analysis concepts

**Limitations:**
• Based only on technical data (no fundamentals or news)
• Historical patterns may not repeat
• Should not be sole basis for trading decisions""",
                "tip": "Use the AI narrative as a starting point for analysis, not the final word. Always verify insights with your own chart review."
            },
            {
                "heading": "Sortino Ratio",
                "content": """The **Sortino Ratio** is similar to Sharpe but only penalizes downside volatility.

**Why it matters:**
Sharpe Ratio penalizes all volatility equally, but upside volatility (big gains) is actually good!
Sortino focuses only on downside risk—the volatility that actually hurts you.

**Formula:** (Return - Risk-Free Rate) ÷ Downside Deviation

**Interpretation:**
• Higher is better
• More accurate risk measure for investments with asymmetric returns
• Particularly useful for options strategies or momentum trading""",
                "tip": "For investments with potential for large upside moves, Sortino Ratio gives a more accurate picture of risk-adjusted performance than Sharpe."
            }
        ]
    }


def get_options_education():
    """Educational content about options trading."""
    return {
        "title": "Learn More: Options Trading",
        "sections": [
            {
                "heading": "Options Basics: Calls & Puts",
                "content": """**Options** are contracts giving the right (not obligation) to buy or sell stock at a specific price.

**Call Option:** Right to BUY stock at the strike price
• Buy calls when you expect price to RISE
• Profit when stock price > strike price + premium paid

**Put Option:** Right to SELL stock at the strike price
• Buy puts when you expect price to FALL
• Profit when stock price < strike price - premium paid

**Key terms:**
• **Premium** = Price you pay for the option
• **Strike Price** = Price at which you can buy/sell
• **Expiration** = Date when the option expires
• **Underlying** = The stock the option is based on""",
                "tip": "Options expire worthless if not profitable at expiration. Never buy options with money you can't afford to lose entirely."
            },
            {
                "heading": "Strike Price & Moneyness",
                "content": """The **strike price** determines at what price you can exercise the option.

**Moneyness:**
• **In-The-Money (ITM)** = Option has intrinsic value
  - Call: Stock price > Strike price
  - Put: Stock price < Strike price

• **At-The-Money (ATM)** = Stock price ≈ Strike price

• **Out-of-The-Money (OTM)** = Option has no intrinsic value
  - Call: Stock price < Strike price
  - Put: Stock price > Strike price

**Trade-offs:**
• ITM options cost more but have higher probability of profit
• OTM options are cheaper but more likely to expire worthless""",
                "tip": "For beginners, ATM or slightly ITM options offer a balance between cost and probability of success."
            },
            {
                "heading": "Expiration & Time Value",
                "content": """**Expiration date** is when the option contract ends.

**Time value** = Premium - Intrinsic value
• Represents the possibility of future profit
• Decreases as expiration approaches ("time decay")
• Gone completely at expiration

**Expiration types:**
• **Weekly** = Expires every Friday, high time decay
• **Monthly** = Standard options, 3rd Friday of month
• **LEAPS** = Long-term (1-3 years), minimal daily time decay

**Time decay acceleration:**
• Slow decay: 60+ days to expiration
• Moderate: 30-60 days
• Rapid: <30 days
• Extreme: <7 days""",
                "tip": "Option buyers fight time decay; option sellers benefit from it. If buying, give yourself enough time for your thesis to play out."
            },
            {
                "heading": "The Greeks: Delta",
                "content": """**Delta** measures how much the option price changes when the stock moves $1.

**Range:** -1.0 to +1.0
• Call delta: 0 to +1.0 (positive, moves with stock)
• Put delta: -1.0 to 0 (negative, moves opposite to stock)

**Example:** Delta of 0.50 means option gains ~$0.50 when stock rises $1

**Delta as probability:**
Delta roughly equals probability of expiring ITM:
• Delta 0.30 ≈ 30% chance of profit
• Delta 0.50 ≈ 50% chance (ATM)
• Delta 0.80 ≈ 80% chance (deep ITM)""",
                "tip": "Use delta to estimate your exposure. 2 contracts with 0.50 delta ≈ owning 100 shares of stock (2 × 0.50 × 100 = 100)."
            },
            {
                "heading": "The Greeks: Gamma",
                "content": """**Gamma** measures how fast Delta changes when the stock moves $1.

**Why it matters:**
• High gamma = Delta changes rapidly, potential for quick profits (or losses)
• Low gamma = Delta is stable, more predictable behavior

**Where gamma is highest:**
• ATM options
• Near expiration
• Low-priced stocks

**Gamma risk:**
Near expiration, ATM options can swing wildly in value. A small stock move can dramatically change your position's value.""",
                "tip": "Be cautious with high-gamma positions near expiration. They can go from profitable to worthless (or vice versa) in minutes."
            },
            {
                "heading": "The Greeks: Theta",
                "content": """**Theta** measures daily time decay—how much value the option loses each day.

**Expressed as:** Negative number (e.g., -0.05 = loses $5 per day per contract)

**Theta behavior:**
• Increases as expiration approaches
• Highest for ATM options
• Accelerates in final 30 days

**For option buyers:** Theta works against you. Every day you hold, you lose time value.

**For option sellers:** Theta works for you. You collect premium as time passes.""",
                "tip": "If buying options, ensure your expected move is large enough to overcome theta decay. A stock that 'eventually' moves won't help if theta eats your premium first."
            },
            {
                "heading": "The Greeks: Vega",
                "content": """**Vega** measures sensitivity to changes in implied volatility (IV).

**Expressed as:** Dollar change per 1% change in IV

**Why it matters:**
• IV rises → Option prices rise (both calls and puts)
• IV falls → Option prices fall

**When IV changes:**
• Before earnings: IV rises (uncertainty)
• After earnings: IV drops ("IV crush")
• Market fear: IV rises (VIX spikes)
• Calm markets: IV falls

**Vega is highest for:**
• Longer-dated options
• ATM options""",
                "tip": "Avoid buying options right before earnings unless you're prepared for IV crush. Even if you're right on direction, falling IV can hurt your position."
            },
            {
                "heading": "Implied Volatility (IV)",
                "content": """**Implied Volatility** is the market's expectation of future price movement, derived from option prices.

**What IV tells you:**
• High IV = Market expects big moves (expensive options)
• Low IV = Market expects stability (cheap options)

**IV Rank/Percentile:**
• IV Rank: Where current IV stands vs. its 52-week range
• 80% rank = IV is higher than 80% of the past year

**Trading implications:**
• High IV: Better for selling options (collect high premium)
• Low IV: Better for buying options (pay less premium)""",
                "tip": "Check IV rank before trading. Buying options when IV is at yearly highs often leads to losses even when your direction is right."
            },
            {
                "heading": "Common Strategy: Covered Calls",
                "content": """**Covered Call:** Own 100 shares + Sell 1 call option

**How it works:**
1. You own the stock
2. Sell a call with strike above current price
3. Collect premium immediately
4. If stock stays below strike: Keep stock + premium
5. If stock exceeds strike: Stock called away at strike + keep premium

**Best for:**
• Neutral to slightly bullish outlook
• Income generation
• Reducing cost basis

**Risk:** You cap your upside but still have full downside risk.""",
                "tip": "Sell covered calls on stocks you're happy to sell at the strike price. Never sell calls just for premium if you'd regret losing the shares."
            },
            {
                "heading": "Common Strategy: Protective Puts",
                "content": """**Protective Put:** Own 100 shares + Buy 1 put option

**How it works:**
1. You own the stock
2. Buy a put with strike below current price
3. Pay premium for "insurance"
4. If stock falls below strike: Put limits your loss
5. If stock rises: You keep gains (minus premium paid)

**Best for:**
• Protecting gains on winning positions
• Hedging during uncertain periods
• Long-term holdings you don't want to sell

**Think of it as:** Insurance policy on your stock position.""",
                "tip": "Buy protective puts before expected volatility events (earnings, elections) rather than during them, when IV is lower and puts are cheaper."
            },
            {
                "heading": "Common Strategy: Spreads",
                "content": """**Spreads** involve buying and selling options simultaneously to reduce cost and risk.

**Vertical Spreads:**
• **Bull Call Spread:** Buy lower strike call, sell higher strike call
  - Bullish, limited risk/reward
• **Bear Put Spread:** Buy higher strike put, sell lower strike put
  - Bearish, limited risk/reward

**Benefits of spreads:**
• Lower cost than buying options outright
• Defined maximum risk
• Reduced impact of time decay and IV changes

**Trade-off:** Capped profit potential in exchange for lower risk.""",
                "tip": "Spreads are excellent for beginners. They define your maximum loss upfront and reduce the impact of getting the timing slightly wrong."
            }
        ]
    }


def render_education_section(education_data):
    """
    Render educational content as a Streamlit expander with nice formatting.
    
    Args:
        education_data: Dictionary with 'title' and 'sections' keys
    """
    with st.expander(f"📖 {education_data['title']}", expanded=False):
        for i, section in enumerate(education_data['sections']):
            st.markdown(f"### {section['heading']}")
            st.markdown(section['content'])
            
            if 'tip' in section and section['tip']:
                st.info(f"💡 **Pro Tip:** {section['tip']}")
            
            if i < len(education_data['sections']) - 1:
                st.markdown("---")


def render_education_sidebar(education_data):
    """
    Render educational content in the sidebar with collapsible sections.
    
    Args:
        education_data: Dictionary with 'title' and 'sections' keys
    """
    with st.sidebar.expander(f"📖 {education_data['title']}", expanded=False):
        for section in education_data['sections']:
            st.markdown(f"**{section['heading']}**")
            st.caption(section['content'][:200] + "..." if len(section['content']) > 200 else section['content'])


def render_quick_tip(section):
    """
    Render a single section's tip as a quick reference.
    
    Args:
        section: Single section dictionary with 'heading', 'content', and optionally 'tip'
    """
    if 'tip' in section and section['tip']:
        st.info(f"💡 **{section['heading']}:** {section['tip']}")


def get_all_education():
    """
    Get all educational content as a dictionary.
    
    Returns:
        Dictionary with keys for each workspace area
    """
    return {
        "data": get_data_education(),
        "technical_charts": get_technical_charts_education(),
        "predictions": get_predictions_education(),
        "market_insights": get_market_insights_education(),
        "options": get_options_education()
    }


def render_glossary():
    """Render a searchable glossary of all terms across all sections."""
    all_education = get_all_education()
    
    st.markdown("### 📚 Trading & Analysis Glossary")
    
    terms = []
    for category, edu_data in all_education.items():
        for section in edu_data['sections']:
            terms.append({
                'term': section['heading'],
                'definition': section['content'][:300] + "..." if len(section['content']) > 300 else section['content'],
                'category': edu_data['title'].replace("Learn More: ", ""),
                'tip': section.get('tip', '')
            })
    
    search = st.text_input("🔍 Search terms...", key="glossary_search")
    
    if search:
        terms = [t for t in terms if search.lower() in t['term'].lower() or search.lower() in t['definition'].lower()]
    
    for term in sorted(terms, key=lambda x: x['term']):
        with st.expander(f"**{term['term']}** ({term['category']})"):
            st.markdown(term['definition'])
            if term['tip']:
                st.info(f"💡 {term['tip']}")
