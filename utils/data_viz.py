import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands

class StockVisualizer:
    def __init__(self):
        self.colors = {
            'up': '#00ff88',
            'down': '#ff4444',
            'ma': '#ffa500',
            'volume': '#4a9eff'
        }
    
    def create_candlestick(self, df, indicators=[]):
        fig = go.Figure()
        
        fig.add_trace(go.Candlestick(
            x=df['date'] if 'date' in df.columns else df.index,
            open=df['open'],
            high=df['high'],
            low=df['low'],
            close=df['close'],
            name='OHLC',
            increasing_line_color=self.colors['up'],
            decreasing_line_color=self.colors['down']
        ))
        
        self._add_indicators(fig, df, indicators)
        
        fig.update_layout(
            title='Stock Price - Candlestick Chart',
            yaxis_title='Price ($)',
            xaxis_title='Date',
            template='plotly_dark',
            height=600,
            hovermode='x unified',
            xaxis_rangeslider_visible=False,
            yaxis2=dict(
                title='Indicators',
                overlaying='y',
                side='right'
            )
        )
        
        return fig
    
    def create_line_chart(self, df, indicators=[]):
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=df['date'] if 'date' in df.columns else df.index,
            y=df['close'],
            mode='lines',
            name='Close Price',
            line=dict(color=self.colors['up'], width=2)
        ))
        
        self._add_indicators(fig, df, indicators)
        
        fig.update_layout(
            title='Stock Price - Line Chart',
            yaxis_title='Price ($)',
            xaxis_title='Date',
            template='plotly_dark',
            height=600,
            hovermode='x unified',
            yaxis2=dict(
                title='Indicators',
                overlaying='y',
                side='right'
            )
        )
        
        return fig
    
    def create_ohlc(self, df, indicators=[]):
        fig = go.Figure()
        
        fig.add_trace(go.Ohlc(
            x=df['date'] if 'date' in df.columns else df.index,
            open=df['open'],
            high=df['high'],
            low=df['low'],
            close=df['close'],
            name='OHLC',
            increasing_line_color=self.colors['up'],
            decreasing_line_color=self.colors['down']
        ))
        
        self._add_indicators(fig, df, indicators)
        
        fig.update_layout(
            title='Stock Price - OHLC Chart',
            yaxis_title='Price ($)',
            xaxis_title='Date',
            template='plotly_dark',
            height=600,
            hovermode='x unified',
            xaxis_rangeslider_visible=False,
            yaxis2=dict(
                title='Indicators',
                overlaying='y',
                side='right'
            )
        )
        
        return fig
    
    def _add_indicators(self, fig, df, indicators):
        x_data = df['date'] if 'date' in df.columns else df.index
        
        for indicator in indicators:
            if indicator == "Moving Average (20)":
                ma20 = SMAIndicator(df['close'], window=20).sma_indicator()
                fig.add_trace(go.Scatter(
                    x=x_data,
                    y=ma20,
                    mode='lines',
                    name='MA(20)',
                    line=dict(color='orange', width=1.5)
                ))
            
            elif indicator == "Moving Average (50)":
                ma50 = SMAIndicator(df['close'], window=50).sma_indicator()
                fig.add_trace(go.Scatter(
                    x=x_data,
                    y=ma50,
                    mode='lines',
                    name='MA(50)',
                    line=dict(color='purple', width=1.5)
                ))
            
            elif indicator == "SMA (100)":
                ma100 = SMAIndicator(df['close'], window=100).sma_indicator()
                fig.add_trace(go.Scatter(
                    x=x_data,
                    y=ma100,
                    mode='lines',
                    name='SMA(100)',
                    line=dict(color='#FF1493', width=1.5)
                ))
            
            elif indicator == "SMA (200)":
                ma200 = SMAIndicator(df['close'], window=200).sma_indicator()
                fig.add_trace(go.Scatter(
                    x=x_data,
                    y=ma200,
                    mode='lines',
                    name='SMA(200)',
                    line=dict(color='#00CED1', width=1.5)
                ))
            
            elif indicator == "EMA (20)":
                ema20 = EMAIndicator(df['close'], window=20).ema_indicator()
                fig.add_trace(go.Scatter(
                    x=x_data,
                    y=ema20,
                    mode='lines',
                    name='EMA(20)',
                    line=dict(color='#FFD700', width=1.5, dash='dot')
                ))
            
            elif indicator == "EMA (50)":
                ema50 = EMAIndicator(df['close'], window=50).ema_indicator()
                fig.add_trace(go.Scatter(
                    x=x_data,
                    y=ema50,
                    mode='lines',
                    name='EMA(50)',
                    line=dict(color='#9370DB', width=1.5, dash='dot')
                ))
            
            elif indicator == "Bollinger Bands":
                bb = BollingerBands(df['close'])
                fig.add_trace(go.Scatter(
                    x=x_data,
                    y=bb.bollinger_hband(),
                    mode='lines',
                    name='BB Upper',
                    line=dict(color='rgba(250, 128, 114, 0.5)', width=1, dash='dash')
                ))
                fig.add_trace(go.Scatter(
                    x=x_data,
                    y=bb.bollinger_lband(),
                    mode='lines',
                    name='BB Lower',
                    line=dict(color='rgba(250, 128, 114, 0.5)', width=1, dash='dash'),
                    fill='tonexty',
                    fillcolor='rgba(250, 128, 114, 0.1)'
                ))
            
            elif indicator == "RSI":
                if len(df) >= 14:
                    rsi = RSIIndicator(df['close']).rsi()
                    rsi_ma = rsi.rolling(window=14).mean()
                    fig.add_trace(go.Scatter(
                        x=x_data,
                        y=rsi_ma,
                        mode='lines',
                        name='RSI(14)',
                        line=dict(color='yellow', width=1.5),
                        yaxis='y2'
                    ))
            
            elif indicator == "MACD":
                if len(df) >= 26:
                    macd_indicator = MACD(df['close'])
                    macd = macd_indicator.macd()
                    signal = macd_indicator.macd_signal()
                    fig.add_trace(go.Scatter(
                        x=x_data,
                        y=macd,
                        mode='lines',
                        name='MACD',
                        line=dict(color='cyan', width=1.5),
                        yaxis='y2'
                    ))
                    fig.add_trace(go.Scatter(
                        x=x_data,
                        y=signal,
                        mode='lines',
                        name='MACD Signal',
                        line=dict(color='magenta', width=1.5, dash='dash'),
                        yaxis='y2'
                    ))
    
    def create_volume_chart(self, df):
        if 'volume' not in df.columns:
            fig = go.Figure()
            fig.add_annotation(
                text="Volume data not available in this dataset",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=20, color="gray")
            )
            fig.update_layout(
                template='plotly_dark',
                height=300,
                xaxis=dict(visible=False),
                yaxis=dict(visible=False)
            )
            return fig
        
        colors = [self.colors['up'] if df['close'].iloc[i] >= df['open'].iloc[i] 
                 else self.colors['down'] for i in range(len(df))]
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=df['date'] if 'date' in df.columns else df.index,
            y=df['volume'],
            name='Volume',
            marker_color=colors,
            opacity=0.7
        ))
        
        fig.update_layout(
            title='Trading Volume',
            yaxis_title='Volume',
            xaxis_title='Date',
            template='plotly_dark',
            height=300,
            hovermode='x unified'
        )
        
        return fig
    
    def create_technical_indicators_subplot(self, df):
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=('Price', 'RSI', 'MACD'),
            row_heights=[0.5, 0.25, 0.25]
        )
        
        x_data = df['date'] if 'date' in df.columns else df.index
        
        fig.add_trace(go.Candlestick(
            x=x_data,
            open=df['open'],
            high=df['high'],
            low=df['low'],
            close=df['close'],
            name='OHLC'
        ), row=1, col=1)
        
        rsi = RSIIndicator(df['close']).rsi()
        fig.add_trace(go.Scatter(
            x=x_data,
            y=rsi,
            mode='lines',
            name='RSI',
            line=dict(color='purple')
        ), row=2, col=1)
        
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
        
        macd_indicator = MACD(df['close'])
        macd = macd_indicator.macd()
        signal = macd_indicator.macd_signal()
        histogram = macd_indicator.macd_diff()
        
        fig.add_trace(go.Scatter(
            x=x_data,
            y=macd,
            mode='lines',
            name='MACD',
            line=dict(color='blue')
        ), row=3, col=1)
        
        fig.add_trace(go.Scatter(
            x=x_data,
            y=signal,
            mode='lines',
            name='Signal',
            line=dict(color='orange')
        ), row=3, col=1)
        
        fig.update_layout(
            template='plotly_dark',
            height=900,
            showlegend=True,
            hovermode='x unified',
            xaxis_rangeslider_visible=False
        )
        
        return fig
