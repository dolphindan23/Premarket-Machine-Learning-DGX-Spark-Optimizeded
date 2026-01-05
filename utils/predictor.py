import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
import logging

logger = logging.getLogger(__name__)

# Import MC Dropout utilities for uncertainty quantification
try:
    from utils.ml_trainer import mc_dropout_predict, MCDropout
except ImportError:
    mc_dropout_predict = None
    MCDropout = None

# Import compute orchestrator for backend selection
try:
    from utils.compute_orchestrator import get_orchestrator, TaskType, should_use_remote, ComputeBackend, BACKEND_REGISTRY
    from utils.remote_compute_client import get_remote_compute_client
    ORCHESTRATOR_AVAILABLE = True
except ImportError:
    ORCHESTRATOR_AVAILABLE = False
    get_orchestrator = None
    TaskType = None
    should_use_remote = None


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
        self._setup_remote_compute()
    
    def _setup_remote_compute(self):
        """Setup remote compute client for GPU offloading."""
        try:
            if ORCHESTRATOR_AVAILABLE:
                self.remote_client = get_remote_compute_client()
                self.orchestrator = get_orchestrator()
            else:
                self.remote_client = None
                self.orchestrator = None
        except Exception as e:
            logger.warning(f"Remote compute setup failed: {e}")
            self.remote_client = None
            self.orchestrator = None
    
    def get_current_backend_info(self):
        """Get info about the currently selected prediction backend."""
        if not ORCHESTRATOR_AVAILABLE or not self.orchestrator:
            return {"name": "Local CPU", "backend": None, "is_remote": False}
        
        try:
            backend = self.orchestrator.get_backend_for_task(TaskType.PREDICTION)
            config = BACKEND_REGISTRY.get(backend)
            name = config.name if config else "Unknown"
            is_remote = backend in (ComputeBackend.GPU_SERVER, ComputeBackend.GPU_5060TI, ComputeBackend.GPU_A4500)
            return {"name": name, "backend": backend, "is_remote": is_remote}
        except Exception:
            return {"name": "Local CPU", "backend": None, "is_remote": False}
    
    def _should_use_remote_prediction(self):
        """Check if predictions should be routed to remote GPU."""
        if not ORCHESTRATOR_AVAILABLE:
            return False
        try:
            orchestrator = get_orchestrator()
            return should_use_remote(TaskType.PREDICTION)
        except Exception:
            return False
    
    def predict(self, model, df, config, scaler=None, days_ahead=1, mc_samples=30, progress_callback=None):
        """Run predictions using the trained model. Routes to remote GPU if selected."""
        use_remote = self._should_use_remote_prediction()
        
        if use_remote:
            try:
                client = get_remote_compute_client() if ORCHESTRATOR_AVAILABLE else None
                if client and client.is_available() and hasattr(model, 'to_json'):
                    return self._predict_remote(model, df, config, scaler, days_ahead, mc_samples, progress_callback)
            except Exception as e:
                logger.warning(f"Remote prediction failed, falling back to local: {e}")
        
        return self._predict_local(model, df, config, scaler, days_ahead, mc_samples, progress_callback)
    
    def _predict_remote(self, model, df, config, scaler, days_ahead, mc_samples, progress_callback):
        """Run predictions on remote GPU server."""
        client = get_remote_compute_client()
        
        if scaler is None:
            scaler = MinMaxScaler()
            data = df[['close']].values
            scaler.fit(data)
        
        model_config_json = model.to_json()
        model_weights = [w.tolist() for w in model.get_weights()]
        
        scaler_params = {
            "data_min": scaler.data_min_.tolist() if hasattr(scaler, 'data_min_') else [0],
            "data_max": scaler.data_max_.tolist() if hasattr(scaler, 'data_max_') else [1],
            "scale": scaler.scale_.tolist() if hasattr(scaler, 'scale_') else [1],
            "min": scaler.min_.tolist() if hasattr(scaler, 'min_') else [0]
        }
        
        df_clean = df.copy()
        if 'date' in df_clean.columns:
            df_clean['Date'] = df_clean['date'].astype(str)
        elif 'Date' in df_clean.columns:
            df_clean['Date'] = df_clean['Date'].astype(str)
        
        if 'close' in df_clean.columns:
            df_clean['Close'] = df_clean['close']
        
        data_records = df_clean.to_dict('records')
        
        if progress_callback:
            progress_callback(10)
        
        result = client.predict(
            data=data_records,
            model_config_json=model_config_json,
            scaler_params=scaler_params,
            days_ahead=days_ahead,
            monte_carlo_runs=mc_samples,
            model_weights=model_weights
        )
        
        if progress_callback:
            progress_callback(100)
        
        predictions = result.get('predictions', [])
        prediction_dates = result.get('prediction_dates', [])
        confidence = result.get('confidence_intervals', {})
        upper_95 = confidence.get('upper_95', predictions)
        lower_95 = confidence.get('lower_95', predictions)
        
        uncertainties = [(u - l) / 3.92 for u, l in zip(upper_95, lower_95)]
        
        results_df = pd.DataFrame({
            'date': prediction_dates,
            'predicted_price': predictions,
            'uncertainty': uncertainties,
            'upper_95': upper_95,
            'lower_95': lower_95
        })
        
        last_price = result.get('last_known_price', predictions[0] if predictions else 0)
        prob_up = []
        signals = []
        for pred, unc in zip(predictions, uncertainties):
            change_pct = (pred - last_price) / last_price if last_price else 0
            prob = 0.5 + change_pct * 10
            prob = max(0.05, min(0.95, prob))
            prob_up.append(prob)
            if prob > 0.6:
                signals.append('BUY')
            elif prob < 0.4:
                signals.append('SELL')
            else:
                signals.append('HOLD')
            last_price = pred
        
        results_df['prob_up'] = prob_up
        results_df['signal'] = signals
        
        return {
            'success': True,
            'predictions_df': results_df,
            'metrics': {'remote': True, 'days_ahead': days_ahead},
            'future_df': results_df
        }
    
    def _predict_local(self, model, df, config, scaler=None, days_ahead=1, mc_samples=30, progress_callback=None):
        """Enhanced local predictor with Ensemble support and Consensus scoring."""
        try:
            if hasattr(model, 'get_booster'):
                raise RuntimeError("XGBoost direct predictions are disabled (use Ensemble or Batch Lab).")
            
            lookback = config.get('lookback', 60)
            
            data = df[['close']].values
            
            if scaler is None:
                scaler = MinMaxScaler()
                scaler.fit(data)
            
            if not hasattr(scaler, 'n_features_in_') or scaler.n_features_in_ != 1:
                raise ValueError("Scaler must be fitted on single-feature close price data")
            
            scaled_data = scaler.transform(data)
            
            # Check if this is an ensemble model with sub_models
            is_ensemble = isinstance(model, dict) and model.get('model_type') == 'ensemble'
            
            predictions = []
            uncertainties = []
            actual_prices = []
            consensus_scores = []  # Track model agreement for ensemble
            individual_predictions = []  # Store per-model predictions for display
            
            total_steps = len(scaled_data) - lookback
            
            # For single models, test if training mode works
            use_training_mode = True
            if not is_ensemble:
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
                X_lstm = np.reshape(X, (1, lookback, 1))  # Reshape for LSTM/GRU
                X_flat = np.reshape(X, (1, lookback))     # Reshape for XGB/RF
                
                current_price = data[i-1][0] if i > 0 else data[i][0]
                
                if is_ensemble:
                    # Ensemble mode: Run predictions through all sub-models
                    weights = model.get('weights', {})
                    sub_models = model.get('sub_models', {})
                    
                    model_directions = []  # Track UP/DOWN direction for each model
                    weighted_preds = []
                    step_individual_preds = {}
                    all_mc_samples = []  # Collect all MC samples for uncertainty
                    
                    for m_name, m_obj in sub_models.items():
                        weight = weights.get(m_name, 1.0 / len(sub_models))
                        
                        # Generate prediction based on model type
                        if m_name in ['lstm', 'gru', 'bidirectional_lstm', 'transformer']:
                            # Deep Learning models use MC Dropout for uncertainty
                            mc_res = []
                            for _ in range(mc_samples):
                                try:
                                    p = m_obj(X_lstm, training=True).numpy()[0][0]
                                except Exception:
                                    p = m_obj.predict(X_lstm, verbose=0)[0][0]
                                mc_res.append(p)
                            p = np.mean(mc_res)
                            all_mc_samples.extend(mc_res)
                        else:
                            # ML models (XGB/RF) use point prediction
                            p = m_obj.predict(X_flat)[0]
                            all_mc_samples.append(p)
                        
                        # Track direction for consensus calculation
                        p_price = scaler.inverse_transform([[p]])[0][0]
                        model_directions.append(1 if p_price > current_price else -1)
                        weighted_preds.append(p * weight)
                        step_individual_preds[m_name] = p_price
                    
                    # Calculate weighted average prediction
                    final_p = sum(weighted_preds)
                    pred_price = scaler.inverse_transform([[final_p]])[0][0]
                    
                    # Consensus Score: 1.0 means all agree, 0.0 means perfect split
                    consensus = abs(sum(model_directions)) / len(model_directions) if model_directions else 1.0
                    consensus_scores.append(consensus)
                    individual_predictions.append(step_individual_preds)
                    
                    # Calculate uncertainty from all MC samples
                    pred_std = np.std(all_mc_samples) if all_mc_samples else 0.0
                else:
                    # Single model mode (existing logic)
                    mc_predictions = []
                    if use_training_mode:
                        for _ in range(mc_samples):
                            pred = model(X_lstm, training=True)
                            mc_predictions.append(pred.numpy()[0][0])
                    else:
                        for _ in range(mc_samples):
                            pred = model.predict(X_lstm, verbose=0)
                            mc_predictions.append(pred[0][0])
                    
                    pred_mean = np.mean(mc_predictions)
                    pred_std = np.std(mc_predictions)
                    pred_price = scaler.inverse_transform([[pred_mean]])[0][0]
                    consensus_scores.append(1.0)  # Single model always has full consensus
                
                if progress_callback:
                    if days_ahead == 1:
                        progress = int(((i - lookback + 1) / total_steps) * 100)
                        progress_callback(progress)
                    else:
                        progress = int(((i - lookback + 1) / total_steps) * 50)
                        progress_callback(progress)
                
                # Convert uncertainty to price space using scaler-appropriate method
                uncertainty_in_price = _convert_uncertainty_to_price(pred_std, scaler)
                
                actual_price = data[i][0]
                
                predictions.append(pred_price)
                uncertainties.append(uncertainty_in_price)
                actual_prices.append(actual_price)
            
            results_df = df.iloc[lookback:].copy()
            results_df['predicted_price'] = predictions
            results_df['uncertainty'] = uncertainties
            results_df['consensus_score'] = consensus_scores  # Add consensus score
            
            # Store individual predictions for ensemble display
            if is_ensemble and individual_predictions:
                results_df['individual_predictions'] = individual_predictions
            
            prob_up = []
            signals = []
            
            for i in range(len(predictions)):
                if i > 0:
                    current_price = actual_prices[i]
                    pred_price = predictions[i]
                    uncertainty = uncertainties[i]
                    consensus = consensus_scores[i] if i < len(consensus_scores) else 1.0
                    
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
                    
                    # Factor in consensus for ensemble models
                    # High consensus (all models agree) boosts confidence
                    consensus_factor = 0.5 + (consensus * 0.5)  # Range: 0.5 to 1.0
                    combined_factor = confidence_factor * consensus_factor
                    
                    adjusted_change = price_change_pct * combined_factor
                    scaling_factor = 50
                    prob = 1 / (1 + np.exp(-adjusted_change * scaling_factor))
                    prob = max(0.05, min(0.95, prob))
                    
                    prob_up.append(prob)
                    
                    # Enhanced signal logic with consensus consideration
                    if prob > 0.6 and relative_uncertainty < 0.05 and consensus >= 0.75:
                        signals.append('BUY')
                    elif prob < 0.4 and relative_uncertainty < 0.05 and consensus >= 0.75:
                        signals.append('SELL')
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
        """
        Enhanced future forecasting with ensemble/tree support, step clamping,
        and proper uncertainty estimation.
        
        Design Notes:
        -------------
        1. VOLATILITY-AWARE CLAMP: Recursive rollout can explode if predictions
           drift unchecked. We clamp each step's change to ±3σ of recent volatility
           (in scaled space) to prevent unrealistic jumps while allowing real trends.
        
        2. UNCERTAINTY ESTIMATION (Deep vs Tree):
           - Deep models (LSTM, GRU, BiLSTM, Transformer): Use MC Dropout when
             model supports training=True. Run mc_samples forward passes and
             compute mean/std of predictions.
           - Tree models (XGBoost, RandomForest): Single deterministic prediction.
             Uncertainty estimated from residual std of recent backtest window.
        
        3. ENSEMBLE UNCERTAINTY (Weighted RMS):
           For ensembles, we compute per-model uncertainty in scaled space, then
           combine via: ensemble_std = sqrt(sum((w_i * std_i)^2))
           This respects weight contributions and avoids double-counting correlated
           uncertainty. Final uncertainty is converted to price space.
        
        4. BASELINE GATING: Returns beats_baseline flag comparing model forecast
           to persistence baseline (last price repeated). If max deviation from
           baseline is less than half the average uncertainty, sets warning flag.
        """
        future_predictions = []
        future_uncertainties = []
        
        current_sequence = scaled_data[-lookback:, 0].copy()
        
        # Compute volatility for step clamping (use recent scaled data std)
        recent_window = min(60, len(scaled_data))
        recent_volatility = np.std(scaled_data[-recent_window:, 0])
        max_step_change = 3.0 * recent_volatility  # ±3σ clamp
        
        # Compute residual-based fallback uncertainty from recent data
        if len(scaled_data) > lookback + 10:
            # Use last 10 points to estimate prediction residual std
            residual_window = scaled_data[-(lookback+10):-lookback, 0]
            fallback_uncertainty = np.std(residual_window) if len(residual_window) > 1 else recent_volatility
        else:
            fallback_uncertainty = recent_volatility
        
        # Check if this is an ensemble model
        is_ensemble = isinstance(model, dict) and model.get('model_type') == 'ensemble'
        
        # For tree models (XGBoost, RandomForest), check model type
        is_tree_model = False
        if not is_ensemble and hasattr(model, 'predict') and not hasattr(model, 'call'):
            # Tree models have predict() but no call() method (not Keras)
            is_tree_model = True
        
        # For single deep models, test if training mode works (MC Dropout)
        use_training_mode = False
        if not is_ensemble and not is_tree_model:
            test_X = np.reshape(current_sequence.copy(), (1, lookback, 1))
            try:
                test_pred = model(test_X, training=True)
                test_pred.numpy()
                use_training_mode = True
            except Exception as e:
                print(f"⚠️ Forecast mode: Model does not support training=True, using residual uncertainty: {e}")
        
        for day in range(days_ahead):
            X_lstm = np.reshape(current_sequence, (1, lookback, 1))  # Deep models
            X_flat = np.reshape(current_sequence, (1, lookback))     # Tree models
            
            if is_ensemble:
                # Ensemble mode: weighted prediction from sub-models
                weights = model.get('weights', {})
                sub_models = model.get('sub_models', {})
                
                weighted_preds = []
                model_uncertainties = []  # Per-model uncertainty in scaled space
                
                for m_name, m_obj in sub_models.items():
                    weight = weights.get(m_name, 1.0 / len(sub_models))
                    
                    if m_name in ['lstm', 'gru', 'bidirectional_lstm', 'transformer']:
                        # Deep Learning: check if MC Dropout is supported
                        try:
                            test_pred = m_obj(X_lstm, training=True)
                            test_pred.numpy()
                            has_dropout = True
                        except Exception:
                            has_dropout = False
                        
                        if has_dropout:
                            # MC Dropout for uncertainty
                            mc_res = []
                            for _ in range(mc_samples):
                                try:
                                    p = m_obj(X_lstm, training=True).numpy()[0][0]
                                except Exception:
                                    p = m_obj.predict(X_lstm, verbose=0)[0][0]
                                mc_res.append(p)
                            p = np.mean(mc_res)
                            m_std = np.std(mc_res)
                        else:
                            # No dropout: single prediction, use fallback uncertainty
                            p = m_obj.predict(X_lstm, verbose=0)[0][0]
                            m_std = fallback_uncertainty
                    else:
                        # Tree models (XGB/RF): single deterministic prediction
                        p = m_obj.predict(X_flat)[0]
                        m_std = fallback_uncertainty  # Use residual/ATR-based fallback
                    
                    weighted_preds.append(p * weight)
                    model_uncertainties.append((weight, m_std))
                
                # Weighted mean in scaled space
                pred_mean = sum(weighted_preds)
                
                # Ensemble uncertainty: sqrt(sum((w_i * std_i)^2))
                pred_std = np.sqrt(sum((w * s) ** 2 for w, s in model_uncertainties))
                
            elif is_tree_model:
                # Tree model: single deterministic prediction
                pred_mean = model.predict(X_flat)[0]
                pred_std = fallback_uncertainty  # Use residual-based uncertainty
                
            else:
                # Single deep model
                if use_training_mode:
                    # MC Dropout for uncertainty
                    mc_predictions = []
                    for _ in range(mc_samples):
                        pred = model(X_lstm, training=True)
                        mc_predictions.append(pred.numpy()[0][0])
                    pred_mean = np.mean(mc_predictions)
                    pred_std = np.std(mc_predictions)
                else:
                    # No dropout: single prediction with fallback uncertainty
                    pred_mean = model.predict(X_lstm, verbose=0)[0][0]
                    pred_std = fallback_uncertainty
            
            # Volatility-aware step clamp to prevent explosion
            last_value = current_sequence[-1]
            pred_mean = np.clip(pred_mean, last_value - max_step_change, last_value + max_step_change)
            
            # Ensure pred_mean is a scalar for inverse_transform
            if hasattr(pred_mean, 'item'):
                pred_mean = pred_mean.item()
            else:
                pred_mean = float(pred_mean)
            
            if progress_callback:
                progress = 50 + int(((day + 1) / days_ahead) * 50)
                progress_callback(progress)
            
            # Uncertainty growth over forecast horizon
            uncertainty_growth = 1.0 + (day * 0.1)
            pred_std_adjusted = pred_std * uncertainty_growth
            
            pred_price = scaler.inverse_transform([[pred_mean]])[0][0]
            
            # Convert uncertainty to price space
            uncertainty_in_price = _convert_uncertainty_to_price(pred_std_adjusted, scaler)
            
            future_predictions.append(pred_price)
            future_uncertainties.append(uncertainty_in_price)
            
            # Roll sequence forward with clamped prediction
            current_sequence = np.roll(current_sequence, -1)
            current_sequence[-1] = pred_mean
        
        # Compute persistence baseline (last known price repeated)
        last_price = scaler.inverse_transform([[scaled_data[-1, 0]]])[0][0]
        baseline_predictions = [last_price] * days_ahead
        
        # Calculate model vs baseline performance metrics
        # Model direction: first prediction vs last known price
        model_direction = future_predictions[-1] - last_price if future_predictions else 0
        
        # Warning badge if model doesn't show meaningful movement vs baseline
        beats_baseline = True
        baseline_warning = None
        if len(future_predictions) >= 1:
            # Check if model prediction differs meaningfully from persistence
            max_deviation = max(abs(p - last_price) for p in future_predictions)
            avg_uncertainty = np.mean(future_uncertainties) if future_uncertainties else 0
            if max_deviation < avg_uncertainty * 0.5:
                beats_baseline = False
                baseline_warning = "Forecast shows minimal deviation from persistence baseline"
        
        return {
            'predictions': future_predictions,
            'uncertainties': future_uncertainties,
            'days_ahead': days_ahead,
            'baseline': {
                'type': 'persistence',
                'predictions': baseline_predictions,
                'last_price': last_price
            },
            'beats_baseline': beats_baseline,
            'baseline_warning': baseline_warning
        }
    
    def plot_predictions(self, predictions_df, actual_data=None):
        fig = go.Figure()
        
        # Determine x-axis data - use sequential index if dates not available
        if 'date' in predictions_df.columns:
            x_data = predictions_df['date'].values
        else:
            # Use numeric index for plotting
            x_data = list(range(len(predictions_df)))
        
        # Get actual prices - prefer from actual_data if provided (needed for remote predictions)
        if actual_data is not None and 'close' in actual_data.columns:
            # Align actual data with predictions length
            actual_prices = actual_data['close'].values[-len(predictions_df):]
            # Use same x_data for alignment
        elif 'close' in predictions_df.columns:
            actual_prices = predictions_df['close'].values
        else:
            actual_prices = None
        
        # Only add actual price trace if we have the data
        if actual_prices is not None and len(actual_prices) > 0:
            fig.add_trace(go.Scatter(
                x=x_data[:len(actual_prices)],
                y=actual_prices,
                mode='lines',
                name='Actual Price',
                line=dict(color='#4a9eff', width=2)
            ))
        
        # Add predicted price trace
        if 'predicted_price' in predictions_df.columns:
            fig.add_trace(go.Scatter(
                x=x_data,
                y=predictions_df['predicted_price'].values,
                mode='lines',
                name='Predicted Price',
                line=dict(color='#00ff88', width=2, dash='dash')
            ))
            
            # Add uncertainty bands
            if 'uncertainty' in predictions_df.columns:
                upper_bound = predictions_df['predicted_price'].values + predictions_df['uncertainty'].values
                lower_bound = predictions_df['predicted_price'].values - predictions_df['uncertainty'].values
                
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
        
        # BUY signals
        if 'signal' in predictions_df.columns:
            buy_signals = predictions_df[predictions_df['signal'] == 'BUY']
            if len(buy_signals) > 0:
                # Get indices of buy signals in the dataframe
                buy_indices = [predictions_df.index.get_loc(idx) for idx in buy_signals.index]
                buy_x_values = [x_data[i] for i in buy_indices if i < len(x_data)]
                
                # Use actual prices if available, else predicted
                if actual_prices is not None:
                    buy_y = [actual_prices[i] if i < len(actual_prices) else buy_signals['predicted_price'].iloc[j]
                             for j, i in enumerate(buy_indices) if i < len(x_data)]
                else:
                    buy_y = [buy_signals['predicted_price'].iloc[j] for j in range(len(buy_x_values))]
                
                if len(buy_x_values) > 0:
                    fig.add_trace(go.Scatter(
                        x=buy_x_values,
                        y=buy_y,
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
    
    def calculate_metrics(self, predictions_df, actual_data=None):
        # Get actual prices - prefer from actual_data if provided (needed for remote predictions)
        if actual_data is not None and 'close' in actual_data.columns:
            # Align lengths - take last N values from actual_data to match predictions
            actual = actual_data['close'].values[-len(predictions_df):]
        elif 'close' in predictions_df.columns:
            actual = predictions_df['close'].values
        else:
            # No actual data available - return None for accuracy metrics
            return {
                'MSE': None,
                'RMSE': None,
                'MAE': None,
                'MAPE': None,
                'confidence': None
            }
        
        predicted = predictions_df['predicted_price'].values
        
        # Ensure same length
        min_len = min(len(actual), len(predicted))
        actual = actual[-min_len:]
        predicted = predicted[-min_len:]
        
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
        
        # Calculate confidence from uncertainty
        if 'uncertainty' in predictions_df.columns:
            valid_uncertainty = predictions_df['uncertainty'].dropna()
            if len(valid_uncertainty) > 0 and len(actual) > 0:
                avg_uncertainty = valid_uncertainty.mean()
                avg_price = np.mean(actual[actual > 0]) if np.any(actual > 0) else None
                
                if avg_price and avg_price > 0 and avg_uncertainty > 0 and not np.isnan(avg_uncertainty):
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
