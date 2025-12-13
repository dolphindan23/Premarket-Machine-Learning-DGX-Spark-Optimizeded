import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Import MC Dropout utilities for uncertainty quantification
try:
    from utils.ml_trainer import mc_dropout_predict, MCDropout
except ImportError:
    mc_dropout_predict = None
    MCDropout = None


def _is_standard_scaler(scaler):
    """Check if scaler is StandardScaler (has mean_ attribute)."""
    return hasattr(scaler, 'mean_') and scaler.mean_ is not None


def _convert_uncertainty_to_price(pred_std, scaler):
    """
    Convert uncertainty from scaled space to price space.
    
    sklearn StandardScaler: X_scaled = (X - mean) / σ, where scale_ = σ (std dev)
    sklearn MinMaxScaler: X_scaled = (X - min) * scale_, where scale_ = 1/(max-min)
    
    Args:
        pred_std: Standard deviation in scaled space
        scaler: Fitted scaler (StandardScaler or MinMaxScaler)
        
    Returns:
        Uncertainty in price space
    """
    if _is_standard_scaler(scaler):
        # StandardScaler: X_scaled = (X - mean) / scale_ where scale_ = σ
        # To convert back: X = X_scaled * scale_ + mean
        # For uncertainty: multiply by σ = scale_
        return pred_std * scaler.scale_[0]
    elif hasattr(scaler, 'scale_') and scaler.scale_ is not None:
        # MinMaxScaler: scale_ = 1/(data_max - data_min)
        # To convert uncertainty back: divide by scale_ = multiply by (max-min)
        return pred_std / scaler.scale_[0]
    else:
        # Fallback for unfitted scaler
        if hasattr(scaler, 'data_max_') and hasattr(scaler, 'data_min_'):
            price_range = scaler.data_max_[0] - scaler.data_min_[0]
            return pred_std * price_range
        return pred_std  # No conversion possible


class StockPredictor:
    def __init__(self):
        self.scaler = MinMaxScaler()
    
    def predict(self, model, df, config, scaler=None, days_ahead=1, mc_samples=30, progress_callback=None):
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
            
            use_training_mode = True
            test_X = scaled_data[0:lookback, 0]
            test_X = np.reshape(test_X, (1, lookback, 1))
            try:
                test_pred = model(test_X, training=True)
                test_pred.numpy()
            except Exception as e:
                print(f"⚠️ Model does not support training=True mode, falling back to predict(): {e}")
                use_training_mode = False
            
            for i in range(lookback, len(scaled_data)):
                X = scaled_data[i-lookback:i, 0]
                X = np.reshape(X, (1, lookback, 1))
                
                mc_predictions = []
                if use_training_mode:
                    for _ in range(mc_samples):
                        pred = model(X, training=True)
                        mc_predictions.append(pred.numpy()[0][0])
                else:
                    for _ in range(mc_samples):
                        pred = model.predict(X, verbose=0)
                        mc_predictions.append(pred[0][0])
                
                if progress_callback:
                    if days_ahead == 1:
                        progress = int(((i - lookback + 1) / total_steps) * 100)
                        progress_callback(progress)
                    else:
                        progress = int(((i - lookback + 1) / total_steps) * 50)
                        progress_callback(progress)
                
                pred_mean = np.mean(mc_predictions)
                pred_std = np.std(mc_predictions)
                
                pred_price = scaler.inverse_transform([[pred_mean]])[0][0]
                
                # Convert uncertainty to price space using scaler-appropriate method
                uncertainty_in_price = _convert_uncertainty_to_price(pred_std, scaler)
                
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
            
            if days_ahead > 1:
                future_predictions = self._forecast_future(
                    model, scaled_data, scaler, lookback, days_ahead, mc_samples, progress_callback
                )
                results_df['future_forecast'] = [future_predictions] * len(results_df)
            
            return results_df
            
        except Exception as e:
            print(f"Prediction error: {str(e)}")
            return df
    
    def _forecast_future(self, model, scaled_data, scaler, lookback, days_ahead, mc_samples, progress_callback):
        future_predictions = []
        future_uncertainties = []
        
        current_sequence = scaled_data[-lookback:, 0].copy()
        
        use_training_mode = True
        test_X = np.reshape(current_sequence.copy(), (1, lookback, 1))
        try:
            test_pred = model(test_X, training=True)
            test_pred.numpy()
        except Exception as e:
            print(f"⚠️ Forecast mode: Model does not support training=True, using predict(): {e}")
            use_training_mode = False
        
        for day in range(days_ahead):
            X = np.reshape(current_sequence, (1, lookback, 1))
            
            mc_predictions = []
            if use_training_mode:
                for _ in range(mc_samples):
                    pred = model(X, training=True)
                    mc_predictions.append(pred.numpy()[0][0])
            else:
                for _ in range(mc_samples):
                    pred = model.predict(X, verbose=0)
                    mc_predictions.append(pred[0][0])
            
            if progress_callback:
                progress = 50 + int(((day + 1) / days_ahead) * 50)
                progress_callback(progress)
            
            pred_mean = np.mean(mc_predictions)
            pred_std = np.std(mc_predictions)
            
            uncertainty_growth = 1.0 + (day * 0.1)
            pred_std_adjusted = pred_std * uncertainty_growth
            
            pred_price = scaler.inverse_transform([[pred_mean]])[0][0]
            
            # Convert uncertainty to price space using scaler-appropriate method
            uncertainty_in_price = _convert_uncertainty_to_price(pred_std_adjusted, scaler)
            
            future_predictions.append(pred_price)
            future_uncertainties.append(uncertainty_in_price)
            
            current_sequence = np.roll(current_sequence, -1)
            current_sequence[-1] = pred_mean
        
        return {
            'predictions': future_predictions,
            'uncertainties': future_uncertainties,
            'days_ahead': days_ahead
        }
    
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
    
    def plot_future_forecast(self, predictions_df, last_date=None):
        """Plot future forecast with historical data"""
        if 'future_forecast' not in predictions_df.columns:
            print("Debug: No future_forecast column found")
            return None
        
        try:
            future_data = predictions_df['future_forecast'].iloc[0]
        except (IndexError, KeyError) as e:
            print(f"Debug: Error accessing future_forecast data: {e}")
            return None
        
        if future_data is None or not isinstance(future_data, dict):
            print(f"Debug: future_data is None or not dict: {type(future_data)}")
            return None
        
        if 'predictions' not in future_data or 'uncertainties' not in future_data:
            print(f"Debug: Missing required keys in future_data: {future_data.keys() if isinstance(future_data, dict) else 'N/A'}")
            return None
        
        fig = go.Figure()
        
        x_data_historical = predictions_df['date'] if 'date' in predictions_df.columns else predictions_df.index
        
        fig.add_trace(go.Scatter(
            x=x_data_historical,
            y=predictions_df['close'],
            mode='lines',
            name='Historical Price',
            line=dict(color='#4a9eff', width=2)
        ))
        
        if last_date and 'date' in predictions_df.columns:
            import pandas as pd
            try:
                future_dates = pd.date_range(
                    start=last_date + pd.Timedelta(days=1),
                    periods=future_data['days_ahead'],
                    freq='D'
                )
            except:
                future_dates = list(range(1, future_data['days_ahead'] + 1))
        else:
            future_dates = list(range(1, future_data['days_ahead'] + 1))
        
        last_price = predictions_df['close'].iloc[-1]
        
        try:
            future_x = [x_data_historical.iloc[-1]] + list(future_dates)
        except:
            future_x = [len(x_data_historical)] + list(future_dates)
        
        future_y = [last_price] + future_data['predictions']
        
        fig.add_trace(go.Scatter(
            x=future_x,
            y=future_y,
            mode='lines+markers',
            name='Future Forecast',
            line=dict(color='#00ff88', width=2, dash='dash'),
            marker=dict(size=6, color='#00ff88')
        ))
        
        future_uncertainties = [0] + future_data['uncertainties']
        upper_bound = [max(0, y + u) for y, u in zip(future_y, future_uncertainties)]
        lower_bound = [max(0, y - u) for y, u in zip(future_y, future_uncertainties)]
        
        fig.add_trace(go.Scatter(
            x=future_x,
            y=upper_bound,
            mode='lines',
            name='Upper Confidence',
            line=dict(color='rgba(0, 255, 136, 0.2)', width=0),
            showlegend=False
        ))
        
        fig.add_trace(go.Scatter(
            x=future_x,
            y=lower_bound,
            mode='lines',
            name='Confidence Band',
            line=dict(color='rgba(0, 255, 136, 0.2)', width=0),
            fill='tonexty',
            fillcolor='rgba(0, 255, 136, 0.15)',
            showlegend=True
        ))
        
        fig.update_layout(
            title=f'{future_data["days_ahead"]}-Day Future Price Forecast',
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
        
        valid_mask = (actual > 0) & ~np.isnan(actual) & ~np.isnan(predicted)
        
        if np.sum(valid_mask) > 0:
            actual_valid = actual[valid_mask]
            predicted_valid = predicted[valid_mask]
            
            mse = np.mean((actual_valid - predicted_valid) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(actual_valid - predicted_valid))
            mape = np.mean(np.abs((actual_valid - predicted_valid) / actual_valid)) * 100
        else:
            mse = None
            rmse = None
            mae = None
            mape = None
        
        if 'uncertainty' in predictions_df.columns and 'close' in predictions_df.columns:
            valid_mask_conf = (predictions_df['close'] > 0) & ~np.isnan(predictions_df['close']) & ~np.isnan(predictions_df['uncertainty'])
            valid_data = predictions_df[valid_mask_conf].copy()
            
            if len(valid_data) > 0:
                avg_uncertainty = valid_data['uncertainty'].mean()
                avg_price = valid_data['close'].mean()
                
                if avg_price > 0 and avg_uncertainty > 0 and not np.isnan(avg_uncertainty) and not np.isnan(avg_price):
                    relative_uncertainty = (avg_uncertainty / avg_price) * 100
                    
                    confidence = max(0, min(100, 100 - (relative_uncertainty * 2)))
                else:
                    confidence = None
            else:
                confidence = None
        else:
            confidence = None
        
        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'confidence': confidence
        }
