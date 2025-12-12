"""
Advanced Stock Analysis Module
Provides comprehensive technical indicators, performance metrics, and AI-powered market analysis.
Adapted from ErikThiart/ai-stock-dashboard with enhancements for DGX Spark GB10.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

SKLEARN_AVAILABLE = False
try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    SKLEARN_AVAILABLE = True
except ImportError:
    RandomForestRegressor = None
    StandardScaler = None
    train_test_split = None


class StockAnalyzer:
    """Comprehensive stock analysis with technical indicators and ML predictions."""
    
    def __init__(self):
        if SKLEARN_AVAILABLE and StandardScaler:
            self.scaler = StandardScaler()
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            self.scaler = None
            self.model = None
    
    def calculate_technical_indicators(self, data):
        """Calculate comprehensive technical indicators using pure pandas/numpy."""
        df = data.copy()
        
        close_col = self._get_column(df, ['Close', 'close', 'Adj Close', 'adj_close'])
        open_col = self._get_column(df, ['Open', 'open'])
        high_col = self._get_column(df, ['High', 'high'])
        low_col = self._get_column(df, ['Low', 'low'])
        volume_col = self._get_column(df, ['Volume', 'volume'])
        
        if close_col is None:
            return df
        
        close = df[close_col]
        
        df['SMA_20'] = close.rolling(window=20).mean()
        df['SMA_50'] = close.rolling(window=50).mean()
        df['SMA_200'] = close.rolling(window=200).mean()
        
        df['EMA_12'] = close.ewm(span=12).mean()
        df['EMA_26'] = close.ewm(span=26).mean()
        
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_signal'] = df['MACD'].ewm(span=9).mean()
        df['MACD_histogram'] = df['MACD'] - df['MACD_signal']
        
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        df['BB_middle'] = close.rolling(window=20).mean()
        bb_std = close.rolling(window=20).std()
        df['BB_upper'] = df['BB_middle'] + (bb_std * 2)
        df['BB_lower'] = df['BB_middle'] - (bb_std * 2)
        
        if volume_col:
            volume = df[volume_col]
            df['Volume_SMA'] = volume.rolling(window=20).mean()
            df['Volume_ratio'] = volume / df['Volume_SMA']
        
        if high_col and low_col:
            high = df[high_col]
            low = df[low_col]
            df['High_Low_Pct'] = (high - low) / close * 100
            
            df['High_Low'] = high - low
            df['High_Close'] = np.abs(high - close.shift())
            df['Low_Close'] = np.abs(low - close.shift())
            df['True_Range'] = df[['High_Low', 'High_Close', 'Low_Close']].max(axis=1)
            df['ATR'] = df['True_Range'].rolling(window=14).mean()
            
            low_14 = low.rolling(window=14).min()
            high_14 = high.rolling(window=14).max()
            df['Stoch_K'] = 100 * ((close - low_14) / (high_14 - low_14))
            df['Stoch_D'] = df['Stoch_K'].rolling(window=3).mean()
        
        if open_col:
            open_price = df[open_col]
            df['Price_Change'] = close - open_price
            df['Price_Change_Pct'] = (close - open_price) / open_price * 100
        
        return df
    
    def calculate_performance_metrics(self, data):
        """Calculate comprehensive performance metrics."""
        df = data.copy()
        close_col = self._get_column(df, ['Close', 'close', 'Adj Close', 'adj_close'])
        
        if close_col is None:
            return {}
        
        close = df[close_col]
        
        df['Returns'] = close.pct_change()
        df['Cumulative_Returns'] = (1 + df['Returns']).cumprod() - 1
        
        df['Returns_5d'] = close.pct_change(5)
        df['Returns_10d'] = close.pct_change(10)
        df['Returns_20d'] = close.pct_change(20)
        
        df['Rolling_Volatility_10d'] = df['Returns'].rolling(10).std() * np.sqrt(252)
        df['Rolling_Volatility_20d'] = df['Returns'].rolling(20).std() * np.sqrt(252)
        
        rolling_max = close.cummax()
        df['Drawdown'] = (close - rolling_max) / rolling_max * 100
        
        total_return = (close.iloc[-1] / close.iloc[0] - 1) * 100
        
        annual_return = df['Returns'].mean() * 252 * 100
        annual_volatility = df['Returns'].std() * np.sqrt(252) * 100
        
        sharpe_ratio = (df['Returns'].mean() / df['Returns'].std()) * np.sqrt(252) if df['Returns'].std() > 0 else 0
        
        max_drawdown = df['Drawdown'].min()
        
        downside_returns = df['Returns'][df['Returns'] < 0]
        sortino_ratio = (df['Returns'].mean() / downside_returns.std()) * np.sqrt(252) if len(downside_returns) > 0 and downside_returns.std() > 0 else 0
        
        positive_days = (df['Returns'] > 0).sum()
        total_days = df['Returns'].notna().sum()
        win_rate = (positive_days / total_days * 100) if total_days > 0 else 0
        
        avg_gain = df['Returns'][df['Returns'] > 0].mean() * 100 if (df['Returns'] > 0).any() else 0
        avg_loss = df['Returns'][df['Returns'] < 0].mean() * 100 if (df['Returns'] < 0).any() else 0
        
        metrics = {
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'avg_gain': avg_gain,
            'avg_loss': avg_loss,
            'positive_days': positive_days,
            'total_days': total_days,
            'dataframe': df
        }
        
        return metrics
    
    def generate_market_analysis(self, data, symbol="Stock"):
        """Generate AI-powered market analysis narrative."""
        df = self.calculate_technical_indicators(data)
        
        close_col = self._get_column(df, ['Close', 'close', 'Adj Close', 'adj_close'])
        if close_col is None or len(df) < 2:
            return ["Insufficient data for analysis"]
        
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        
        price_change = latest[close_col] - prev[close_col]
        price_change_pct = (price_change / prev[close_col]) * 100
        
        rsi = latest.get('RSI', 50)
        sma_20 = latest.get('SMA_20', latest[close_col])
        sma_50 = latest.get('SMA_50', latest[close_col])
        bb_upper = latest.get('BB_upper', latest[close_col])
        bb_lower = latest.get('BB_lower', latest[close_col])
        macd = latest.get('MACD', 0)
        macd_signal = latest.get('MACD_signal', 0)
        
        volume_col = self._get_column(df, ['Volume', 'volume'])
        if volume_col:
            avg_volume = df[volume_col].rolling(20).mean().iloc[-1]
            volume_ratio = latest[volume_col] / avg_volume if avg_volume > 0 else 1
        else:
            volume_ratio = 1
        
        analysis = []
        
        if price_change_pct > 3:
            analysis.append(f"🚀 **{symbol}** shows exceptional bullish momentum with a **{price_change_pct:.2f}%** surge")
        elif price_change_pct > 1:
            analysis.append(f"🟢 **{symbol}** demonstrates strong upward movement (**+{price_change_pct:.2f}%**)")
        elif price_change_pct > 0:
            analysis.append(f"🟡 **{symbol}** shows modest gains (**+{price_change_pct:.2f}%**)")
        elif price_change_pct > -1:
            analysis.append(f"🟡 **{symbol}** experiences slight decline (**{price_change_pct:.2f}%**)")
        elif price_change_pct > -3:
            analysis.append(f"🔴 **{symbol}** shows moderate bearish pressure (**{price_change_pct:.2f}%**)")
        else:
            analysis.append(f"🔻 **{symbol}** faces significant selling pressure (**{price_change_pct:.2f}%**)")
        
        if pd.notna(rsi):
            if rsi > 80:
                analysis.append(f"🚨 RSI at **{rsi:.1f}** indicates severely overbought conditions - potential reversal ahead")
            elif rsi > 70:
                analysis.append(f"⚠️ RSI at **{rsi:.1f}** shows overbought territory - exercise caution")
            elif rsi < 20:
                analysis.append(f"🛒 RSI at **{rsi:.1f}** signals severely oversold - strong buying opportunity")
            elif rsi < 30:
                analysis.append(f"💡 RSI at **{rsi:.1f}** suggests oversold conditions - potential buying opportunity")
            elif 40 <= rsi <= 60:
                analysis.append(f"⚖️ RSI at **{rsi:.1f}** indicates balanced momentum")
            else:
                bias = 'bullish' if rsi > 50 else 'bearish'
                analysis.append(f"📊 RSI at **{rsi:.1f}** shows **{bias}** bias")
        
        if pd.notna(sma_20) and pd.notna(sma_50):
            if latest[close_col] > sma_20 > sma_50:
                analysis.append("📈 **Strong bullish alignment** - price above both 20 and 50-day MAs")
            elif latest[close_col] < sma_20 < sma_50:
                analysis.append("📉 **Bearish trend confirmed** - price below key moving averages")
            elif latest[close_col] > sma_20 and sma_20 < sma_50:
                analysis.append("🔄 **Mixed signals** - short-term bullish but longer-term bearish")
            else:
                analysis.append("➡️ **Consolidation phase** - awaiting directional breakout")
        
        if pd.notna(bb_upper) and pd.notna(bb_lower):
            if latest[close_col] > bb_upper:
                analysis.append("📊 Price trading **above upper Bollinger Band** - potential overbought")
            elif latest[close_col] < bb_lower:
                analysis.append("📊 Price near **lower Bollinger Band** - potential oversold bounce")
        
        if pd.notna(macd) and pd.notna(macd_signal):
            if macd > macd_signal and macd > 0:
                analysis.append("⚡ MACD shows **strong bullish momentum**")
            elif macd < macd_signal and macd < 0:
                analysis.append("⚡ MACD indicates **bearish momentum**")
            elif macd > macd_signal:
                analysis.append("⚡ MACD **bullish crossover** - momentum improving")
            else:
                analysis.append("⚡ MACD **bearish crossover** - momentum weakening")
        
        if volume_ratio > 2:
            analysis.append("🔥 **Exceptional volume surge** confirms strong conviction")
        elif volume_ratio > 1.5:
            analysis.append("📊 **High volume** validates price movement")
        elif volume_ratio < 0.5:
            analysis.append("📊 **Below-average volume** suggests weak conviction")
        else:
            analysis.append("📊 Normal volume levels")
        
        return analysis
    
    def get_signal_strength(self, data):
        """Calculate overall signal strength from technical indicators."""
        df = self.calculate_technical_indicators(data)
        
        if len(df) < 2:
            return {'score': 50, 'signal': 'Neutral', 'color': 'gray'}
        
        latest = df.iloc[-1]
        close_col = self._get_column(df, ['Close', 'close', 'Adj Close', 'adj_close'])
        
        if close_col is None:
            return {'score': 50, 'signal': 'Neutral', 'color': 'gray'}
        
        signals = []
        
        rsi = latest.get('RSI', 50)
        if pd.notna(rsi):
            if rsi > 70:
                signals.append(-1)
            elif rsi < 30:
                signals.append(1)
            elif rsi > 50:
                signals.append(0.3)
            else:
                signals.append(-0.3)
        
        sma_20 = latest.get('SMA_20')
        sma_50 = latest.get('SMA_50')
        if pd.notna(sma_20) and pd.notna(sma_50):
            if latest[close_col] > sma_20 > sma_50:
                signals.append(1)
            elif latest[close_col] < sma_20 < sma_50:
                signals.append(-1)
            else:
                signals.append(0)
        
        macd = latest.get('MACD', 0)
        macd_signal = latest.get('MACD_signal', 0)
        if pd.notna(macd) and pd.notna(macd_signal):
            if macd > macd_signal:
                signals.append(0.5 if macd > 0 else 0.3)
            else:
                signals.append(-0.5 if macd < 0 else -0.3)
        
        stoch_k = latest.get('Stoch_K')
        stoch_d = latest.get('Stoch_D')
        if pd.notna(stoch_k) and pd.notna(stoch_d):
            if stoch_k > 80:
                signals.append(-0.5)
            elif stoch_k < 20:
                signals.append(0.5)
            elif stoch_k > stoch_d:
                signals.append(0.3)
            else:
                signals.append(-0.3)
        
        if signals:
            avg_signal = sum(signals) / len(signals)
            score = int(50 + avg_signal * 50)
            score = max(0, min(100, score))
        else:
            score = 50
        
        if score >= 70:
            return {'score': score, 'signal': 'Strong Buy', 'color': '#00ff88'}
        elif score >= 55:
            return {'score': score, 'signal': 'Buy', 'color': '#7fff7f'}
        elif score >= 45:
            return {'score': score, 'signal': 'Neutral', 'color': '#ffff00'}
        elif score >= 30:
            return {'score': score, 'signal': 'Sell', 'color': '#ff7f7f'}
        else:
            return {'score': score, 'signal': 'Strong Sell', 'color': '#ff4444'}
    
    def _get_column(self, df, possible_names):
        """Find column by checking possible names."""
        for name in possible_names:
            if name in df.columns:
                return name
        return None


def create_advanced_chart(data, symbol="Stock"):
    """Create advanced multi-panel chart with technical indicators."""
    analyzer = StockAnalyzer()
    df = analyzer.calculate_technical_indicators(data)
    
    close_col = analyzer._get_column(df, ['Close', 'close', 'Adj Close', 'adj_close'])
    open_col = analyzer._get_column(df, ['Open', 'open'])
    high_col = analyzer._get_column(df, ['High', 'high'])
    low_col = analyzer._get_column(df, ['Low', 'low'])
    volume_col = analyzer._get_column(df, ['Volume', 'volume'])
    
    if close_col is None:
        return None
    
    has_volume = volume_col is not None
    has_ohlc = all([open_col, high_col, low_col])
    
    n_rows = 4 if has_volume else 3
    row_heights = [0.5, 0.15, 0.2, 0.15] if has_volume else [0.5, 0.25, 0.25]
    
    titles = [f'{symbol} Price Action & Moving Averages']
    if has_volume:
        titles.append('Volume')
    titles.extend(['MACD', 'RSI & Stochastic'])
    
    fig = make_subplots(
        rows=n_rows, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=titles,
        row_heights=row_heights
    )
    
    if has_ohlc:
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df[open_col],
                high=df[high_col],
                low=df[low_col],
                close=df[close_col],
                name='Price',
                increasing_line_color='#00ff88',
                decreasing_line_color='#ff4444'
            ),
            row=1, col=1
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[close_col],
                mode='lines',
                name='Price',
                line=dict(color='#00ff88', width=2)
            ),
            row=1, col=1
        )
    
    colors = ['#ff9500', '#007aff', '#5856d6']
    mas = [('SMA_20', 'SMA 20'), ('SMA_50', 'SMA 50'), ('SMA_200', 'SMA 200')]
    
    for i, (ma_col, ma_name) in enumerate(mas):
        if ma_col in df.columns and not df[ma_col].isna().all():
            fig.add_trace(
                go.Scatter(x=df.index, y=df[ma_col],
                          line=dict(color=colors[i], width=1.5), name=ma_name),
                row=1, col=1
            )
    
    if all(col in df.columns for col in ['BB_upper', 'BB_lower']):
        fig.add_trace(
            go.Scatter(x=df.index, y=df['BB_upper'],
                      line=dict(color='rgba(128,128,128,0.5)', width=1), name='BB Upper',
                      showlegend=False),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=df['BB_lower'],
                      line=dict(color='rgba(128,128,128,0.5)', width=1), name='BB Lower',
                      fill='tonexty', fillcolor='rgba(128,128,128,0.1)',
                      showlegend=False),
            row=1, col=1
        )
    
    current_row = 2
    
    if has_volume:
        volume_colors = ['#00ff88' if df[close_col].iloc[i] >= df[open_col].iloc[i] else '#ff4444'
                        for i in range(len(df))] if has_ohlc else ['#00ff88'] * len(df)
        fig.add_trace(
            go.Bar(x=df.index, y=df[volume_col],
                  marker_color=volume_colors, name='Volume', opacity=0.7),
            row=current_row, col=1
        )
        current_row += 1
    
    if 'MACD' in df.columns:
        fig.add_trace(
            go.Scatter(x=df.index, y=df['MACD'],
                      line=dict(color='#007aff', width=1.5), name='MACD'),
            row=current_row, col=1
        )
        if 'MACD_signal' in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df['MACD_signal'],
                          line=dict(color='#ff9500', width=1.5), name='Signal'),
                row=current_row, col=1
            )
        if 'MACD_histogram' in df.columns:
            colors = ['#00ff88' if val >= 0 else '#ff4444' for val in df['MACD_histogram']]
            fig.add_trace(
                go.Bar(x=df.index, y=df['MACD_histogram'],
                      marker_color=colors, name='Histogram', opacity=0.5),
                row=current_row, col=1
            )
    current_row += 1
    
    if 'RSI' in df.columns:
        fig.add_trace(
            go.Scatter(x=df.index, y=df['RSI'],
                      line=dict(color='#5856d6', width=1.5), name='RSI'),
            row=current_row, col=1
        )
        fig.add_hline(y=70, line_dash="dash", line_color="rgba(255,0,0,0.5)", row=current_row, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="rgba(0,255,0,0.5)", row=current_row, col=1)
    
    if 'Stoch_K' in df.columns and 'Stoch_D' in df.columns:
        fig.add_trace(
            go.Scatter(x=df.index, y=df['Stoch_K'],
                      line=dict(color='#ff9500', width=1), name='Stoch %K'),
            row=current_row, col=1
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=df['Stoch_D'],
                      line=dict(color='#007aff', width=1), name='Stoch %D'),
            row=current_row, col=1
        )
    
    fig.update_layout(
        height=800,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_rangeslider_visible=False,
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0.1)'
    )
    
    fig.update_yaxes(tickprefix="$", tickformat=",.2f", row=1, col=1)
    
    if has_volume:
        fig.update_yaxes(
            tickformat=".2s",
            row=2, col=1
        )
    
    macd_row = 3 if has_volume else 2
    rsi_row = 4 if has_volume else 3
    
    fig.update_yaxes(tickformat=".4f", row=macd_row, col=1)
    
    fig.update_yaxes(ticksuffix="%", range=[0, 100], row=rsi_row, col=1)
    
    return fig


def create_performance_charts(data, symbol="Stock"):
    """Create performance analysis charts."""
    analyzer = StockAnalyzer()
    metrics = analyzer.calculate_performance_metrics(data)
    
    if not metrics or 'dataframe' not in metrics:
        return None, None, None
    
    df = metrics['dataframe']
    close_col = analyzer._get_column(df, ['Close', 'close', 'Adj Close', 'adj_close'])
    
    if close_col is None:
        return None, None, None
    
    cumulative_fig = go.Figure()
    cumulative_fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['Cumulative_Returns'] * 100,
            mode='lines',
            name='Cumulative Returns',
            line=dict(color='#00ff88', width=2),
            fill='tozeroy',
            fillcolor='rgba(0,255,136,0.1)'
        )
    )
    cumulative_fig.update_layout(
        title=f'{symbol} Cumulative Returns',
        yaxis_title='Return (%)',
        template='plotly_dark',
        height=300,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0.1)',
        yaxis=dict(ticksuffix='%', tickformat='.1f')
    )
    
    drawdown_fig = go.Figure()
    drawdown_fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['Drawdown'],
            mode='lines',
            name='Drawdown',
            line=dict(color='#ff4444', width=2),
            fill='tozeroy',
            fillcolor='rgba(255,68,68,0.2)'
        )
    )
    drawdown_fig.update_layout(
        title=f'{symbol} Drawdown Analysis',
        yaxis_title='Drawdown (%)',
        template='plotly_dark',
        height=300,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0.1)',
        yaxis=dict(ticksuffix='%', tickformat='.1f')
    )
    
    volatility_fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                   subplot_titles=['Rolling Volatility', 'Daily Returns Distribution'],
                                   vertical_spacing=0.15)
    
    if 'Rolling_Volatility_20d' in df.columns:
        volatility_fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['Rolling_Volatility_20d'] * 100,
                mode='lines',
                name='20-Day Vol',
                line=dict(color='#ff9500', width=1.5)
            ),
            row=1, col=1
        )
    
    if 'Returns' in df.columns:
        returns = df['Returns'].dropna() * 100
        volatility_fig.add_trace(
            go.Histogram(
                x=returns,
                nbinsx=50,
                name='Daily Returns',
                marker_color='#007aff',
                opacity=0.7
            ),
            row=2, col=1
        )
    
    volatility_fig.update_layout(
        height=500,
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0.1)',
        showlegend=True
    )
    volatility_fig.update_yaxes(ticksuffix='%', tickformat='.1f', row=1, col=1)
    
    return cumulative_fig, drawdown_fig, volatility_fig


def create_returns_heatmap(data):
    """Create monthly returns heatmap."""
    analyzer = StockAnalyzer()
    close_col = analyzer._get_column(data, ['Close', 'close', 'Adj Close', 'adj_close'])
    
    if close_col is None:
        return None
    
    df = data.copy()
    
    date_col = analyzer._get_column(df, ['Date', 'date', 'Datetime', 'datetime', 'timestamp', 'Timestamp'])
    
    if date_col is not None:
        try:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
            df = df.dropna(subset=[date_col])
            if df.empty:
                return None
            df = df.set_index(date_col)
        except Exception:
            pass
    
    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index, errors='coerce')
            df = df[~df.index.isna()]
            if df.empty:
                return None
        except Exception:
            return None
    
    if len(df) == 0 or df.index.year.min() < 1980:
        return None
    
    df['Returns'] = df[close_col].pct_change()
    df['Year'] = df.index.year
    df['Month'] = df.index.month
    
    monthly_returns = df.groupby(['Year', 'Month'])['Returns'].sum() * 100
    monthly_returns = monthly_returns.unstack()
    
    if monthly_returns.empty:
        return None
    
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    monthly_returns.columns = [month_names[i-1] for i in monthly_returns.columns]
    
    fig = go.Figure(data=go.Heatmap(
        z=monthly_returns.values,
        x=monthly_returns.columns,
        y=monthly_returns.index.astype(str),
        colorscale='RdYlGn',
        zmid=0,
        text=np.round(monthly_returns.values, 1),
        texttemplate='%{text}%',
        textfont={"size": 10},
        hovertemplate='Year: %{y}<br>Month: %{x}<br>Return: %{z:.2f}%<extra></extra>'
    ))
    
    fig.update_layout(
        title='Monthly Returns Heatmap (%)',
        xaxis_title='Month',
        yaxis_title='Year',
        template='plotly_dark',
        height=400,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0.1)'
    )
    
    return fig
