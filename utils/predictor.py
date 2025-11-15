import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler

class StockPredictor:
    def __init__(self):
        self.scaler = MinMaxScaler()
    
    def predict(self, model, df, config, scaler=None, n_forward=1, mc_samples=30, progress_callback=None):
        try:
            lookback = config.get('lookback', 60)
            
            data = df[['close']].values
            
            if scaler is None:
                scaler = MinMaxScaler()
                scaler.fit(data)
            
            if not hasattr(scaler, 'n_features_in_') or scaler.n_features_in_ != 1:
                raise ValueError("Scaler must be fitted on single-feature close price data")
            
            scaled_data = scaler.transform(data)
            
            predictions = []
            uncertainties = []
            actual_prices = []
            
            total_steps = len(scaled_data) - lookback
            
            for i in range(lookback, len(scaled_data)):
                X = scaled_data[i-lookback:i, 0]
                X = np.reshape(X, (1, lookback, 1))
                
                mc_predictions = []
                for _ in range(mc_samples):
                    pred = model(X, training=True)
                    mc_predictions.append(pred.numpy()[0][0])
                
                if progress_callback:
                    progress = int(((i - lookback + 1) / total_steps) * 100)
                    progress_callback(progress)
                
                pred_mean = np.mean(mc_predictions)
                pred_std = np.std(mc_predictions)
                
                pred_price = scaler.inverse_transform([[pred_mean]])[0][0]
                
                if hasattr(scaler, 'scale_') and scaler.scale_ is not None:
                    uncertainty_in_price = pred_std / scaler.scale_[0]
                else:
                    price_range = scaler.data_max_[0] - scaler.data_min_[0]
                    uncertainty_in_price = pred_std * price_range
                
                actual_price = data[i][0]
                
                predictions.append(pred_price)
                uncertainties.append(uncertainty_in_price)
                actual_prices.append(actual_price)
            
            results_df = df.iloc[lookback:].copy()
            results_df['predicted_price'] = predictions
            results_df['uncertainty'] = uncertainties
            
            prob_up = []
            signals = []
            
            for i in range(len(predictions)):
                if i > 0:
                    current_price = actual_prices[i]
                    pred_price = predictions[i]
                    uncertainty = uncertainties[i]
                    
                    if current_price == 0 or abs(current_price) < 0.01:
                        prob_up.append(0.5)
                        signals.append('HOLD')
                        continue
                    
                    price_change_pct = (pred_price - current_price) / current_price
                    
                    relative_uncertainty = uncertainty / abs(current_price)
                    
                    if relative_uncertainty < 0.02:
                        confidence_factor = 1.0
                    elif relative_uncertainty < 0.05:
                        confidence_factor = 0.8
                    else:
                        confidence_factor = 0.6
                    
                    adjusted_change = price_change_pct * confidence_factor
                    scaling_factor = 50
                    prob = 1 / (1 + np.exp(-adjusted_change * scaling_factor))
                    prob = max(0.05, min(0.95, prob))
                    
                    prob_up.append(prob)
                    
                    if prob > 0.6 and relative_uncertainty < 0.05:
                        signals.append('BUY')
                    else:
                        signals.append('HOLD')
                else:
                    prob_up.append(0.5)
                    signals.append('HOLD')
            
            results_df['prob_up'] = prob_up
            results_df['signal'] = signals
            
            return results_df
            
        except Exception as e:
            print(f"Prediction error: {str(e)}")
            return df
    
    def plot_predictions(self, predictions_df):
        fig = go.Figure()
        
        x_data = predictions_df['date'] if 'date' in predictions_df.columns else predictions_df.index
        
        fig.add_trace(go.Scatter(
            x=x_data,
            y=predictions_df['close'],
            mode='lines',
            name='Actual Price',
            line=dict(color='#4a9eff', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=x_data,
            y=predictions_df['predicted_price'],
            mode='lines',
            name='Predicted Price',
            line=dict(color='#00ff88', width=2, dash='dash')
        ))
        
        upper_bound = predictions_df['predicted_price'] + predictions_df['uncertainty']
        lower_bound = predictions_df['predicted_price'] - predictions_df['uncertainty']
        
        fig.add_trace(go.Scatter(
            x=x_data,
            y=upper_bound,
            mode='lines',
            name='Upper Confidence',
            line=dict(color='rgba(0, 255, 136, 0.2)', width=0),
            showlegend=False
        ))
        
        fig.add_trace(go.Scatter(
            x=x_data,
            y=lower_bound,
            mode='lines',
            name='Lower Confidence',
            line=dict(color='rgba(0, 255, 136, 0.2)', width=0),
            fill='tonexty',
            fillcolor='rgba(0, 255, 136, 0.1)',
            showlegend=True
        ))
        
        buy_signals = predictions_df[predictions_df['signal'] == 'BUY']
        if len(buy_signals) > 0:
            buy_x = buy_signals['date'] if 'date' in buy_signals.columns else buy_signals.index
            fig.add_trace(go.Scatter(
                x=buy_x,
                y=buy_signals['close'],
                mode='markers',
                name='BUY Signal',
                marker=dict(
                    color='#00ff88',
                    size=10,
                    symbol='triangle-up',
                    line=dict(color='white', width=1)
                )
            ))
        
        fig.update_layout(
            title='Stock Price Predictions with Uncertainty Bands',
            xaxis_title='Date',
            yaxis_title='Price ($)',
            template='plotly_dark',
            height=600,
            hovermode='x unified',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        return fig
    
    def calculate_metrics(self, predictions_df):
        actual = predictions_df['close'].values
        predicted = predictions_df['predicted_price'].values
        
        mse = np.mean((actual - predicted) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(actual - predicted))
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
        
        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape
        }
