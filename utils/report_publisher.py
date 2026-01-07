"""
Report Publisher Module - Generates and writes report artifacts to disk.

Handles:
- Creating directory structure: reports/{schedule_name}/{run_key}/{TICKER}/
- Generating report.json, report.html, report.pdf per ticker
- Generating run_summary.json at run root
- Updating Postgres with file paths
"""

import json
import logging
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

REPORTS_BASE_DIR = "reports"


def get_run_dir(schedule_name: str, run_key: str) -> Path:
    """Get the directory path for a run."""
    return Path(REPORTS_BASE_DIR) / schedule_name / run_key


def get_ticker_dir(schedule_name: str, run_key: str, ticker: str) -> Path:
    """Get the directory path for a ticker within a run (using tickers/ subdirectory)."""
    return get_run_dir(schedule_name, run_key) / "tickers" / ticker.upper()


def ensure_dir(path: Path) -> bool:
    """Ensure a directory exists, creating it if necessary."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        return True
    except Exception as e:
        logger.error(f"Failed to create directory {path}: {e}")
        return False


def json_serializer(obj):
    """Custom JSON serializer for non-standard types."""
    if isinstance(obj, datetime):
        return obj.isoformat()
    if hasattr(obj, '__dict__'):
        return obj.__dict__
    return str(obj)


class ReportPublisher:
    """Handles publishing report artifacts to disk and updating Postgres paths."""
    
    def __init__(self, schedule_name: str, run_key: str, run_id: str):
        self.schedule_name = schedule_name
        self.run_key = run_key
        self.run_id = run_id
        self.run_dir = get_run_dir(schedule_name, run_key)
        self.artifacts_written = []
    
    def publish_ticker_artifact(
        self,
        ticker: str,
        task_type: str,
        result_data: Dict[str, Any],
        direction: str = None,
        confidence: float = None,
        summary: str = None
    ) -> Dict[str, str]:
        """
        Publish a single ticker artifact (report.json, report.html, report.pdf).
        
        Returns dict with paths: {json_path, html_path, pdf_path}
        """
        ticker_dir = get_ticker_dir(self.schedule_name, self.run_key, ticker)
        
        if not ensure_dir(ticker_dir):
            logger.error(f"Failed to create ticker directory: {ticker_dir}")
            return {}
        
        paths = {}
        
        normalized_report = {
            'schema_version': 1,
            'run_id': self.run_id,
            'schedule_name': self.schedule_name,
            'run_key': self.run_key,
            'ticker': ticker.upper(),
            'task_type': task_type,
            'direction': direction,
            'confidence': confidence,
            'summary': summary,
            'generated_at': datetime.utcnow().isoformat() + 'Z',
            'data': result_data
        }
        
        json_path = ticker_dir / "report.json"
        try:
            with open(json_path, 'w') as f:
                json.dump(normalized_report, f, indent=2, default=json_serializer)
            paths['json_path'] = str(json_path)
            logger.info(f"Wrote {json_path}")
        except Exception as e:
            logger.error(f"Failed to write JSON for {ticker}: {e}")
        
        html_content = self._generate_html(normalized_report)
        if html_content:
            html_path = ticker_dir / "report.html"
            try:
                with open(html_path, 'w') as f:
                    f.write(html_content)
                paths['html_path'] = str(html_path)
                logger.info(f"Wrote {html_path}")
            except Exception as e:
                logger.error(f"Failed to write HTML for {ticker}: {e}")
        
        pdf_bytes = self._generate_pdf(html_content) if html_content else None
        if pdf_bytes:
            pdf_path = ticker_dir / "report.pdf"
            try:
                with open(pdf_path, 'wb') as f:
                    f.write(pdf_bytes)
                paths['pdf_path'] = str(pdf_path)
                logger.info(f"Wrote {pdf_path}")
            except Exception as e:
                logger.error(f"Failed to write PDF for {ticker}: {e}")
        
        price_history_path = self.generate_price_history_json(ticker_dir, result_data)
        if price_history_path:
            paths['price_history_path'] = price_history_path
        
        indicators_path = self.generate_indicators_json(ticker_dir, result_data)
        if indicators_path:
            paths['indicators_path'] = indicators_path
        
        is_prediction_task = task_type.endswith('_prediction') or result_data.get('analysis_kind') == 'prediction'
        if is_prediction_task:
            model_json_path = self.generate_model_json(ticker_dir, result_data)
            if model_json_path:
                paths['model_json_path'] = model_json_path
            
            lstm_path = self.generate_lstm_json(ticker_dir, result_data)
            if lstm_path:
                paths['lstm_path'] = lstm_path
            
            chart_data_path = self.generate_chart_data_json(ticker_dir, result_data)
            if chart_data_path:
                paths['chart_data_path'] = chart_data_path
        
        if task_type in ['agent_quick', 'agent_debate', 'agent_analysis']:
            debate_path = self.generate_debate_json(ticker_dir, result_data)
            if debate_path:
                paths['debate_path'] = debate_path
        
        self.artifacts_written.append({
            'ticker': ticker,
            'task_type': task_type,
            'paths': paths,
            'result_data': result_data
        })
        
        return paths
    
    def generate_price_history_json(self, ticker_dir: Path, result_data: Dict[str, Any]) -> Optional[str]:
        """Generate price_history.json for AlphaInsight frontend."""
        try:
            price_history = result_data.get('price_history', [])
            if not price_history:
                return None
            
            last_date = price_history[-1].get('t', '') if price_history else ''
            now_utc = datetime.utcnow().isoformat() + 'Z'
            
            output = {
                'ticker': result_data.get('symbol', '').upper(),
                'fetched_at': now_utc,
                'source': result_data.get('data_source', 'kaggle:premarketml'),
                'timezone': 'America/New_York',
                'interval': '1d',
                'currency': 'USD',
                'asof': last_date[:10] if last_date else datetime.utcnow().strftime('%Y-%m-%d'),
                'candles': price_history,
                'count': len(price_history),
                'generated_at': now_utc
            }
            
            path = ticker_dir / "price_history.json"
            with open(path, 'w') as f:
                json.dump(output, f, separators=(',', ':'))
            logger.info(f"Wrote {path}")
            return str(path)
        except Exception as e:
            logger.warning(f"Failed to generate price_history.json: {e}")
            return None
    
    def generate_indicators_json(self, ticker_dir: Path, result_data: Dict[str, Any]) -> Optional[str]:
        """Generate indicators.json for AlphaInsight frontend.
        
        Outputs indicators as {t, v} time series aligned with price_history.
        """
        try:
            indicator_series = result_data.get('indicator_series', {})
            if not indicator_series:
                return None
            
            now_utc = datetime.utcnow().isoformat() + 'Z'
            
            output = {
                'ticker': result_data.get('symbol', '').upper(),
                'fetched_at': now_utc,
                'source': result_data.get('data_source', 'kaggle:premarketml'),
                'rsi14': indicator_series.get('rsi_14', []),
                'sma20': indicator_series.get('sma_20', []),
                'sma50': indicator_series.get('sma_50', []),
                'macd': indicator_series.get('macd', []),
                'macd_signal': indicator_series.get('macd_signal', []),
                'generated_at': now_utc
            }
            
            path = ticker_dir / "indicators.json"
            with open(path, 'w') as f:
                json.dump(output, f, separators=(',', ':'))
            logger.info(f"Wrote {path}")
            return str(path)
        except Exception as e:
            logger.warning(f"Failed to generate indicators.json: {e}")
            return None
    
    def generate_model_json(self, ticker_dir: Path, result_data: Dict[str, Any], as_of: datetime = None) -> Optional[str]:
        """Generate model.json for AlphaInsight frontend with full model metadata.
        
        Works for all prediction model types (LSTM, GRU, XGBoost, Random Forest, Ensemble, Transformer).
        """
        try:
            predictions = result_data.get('predictions', [])
            model_type = result_data.get('model_type', 'lstm')
            
            forecast_days = result_data.get('forecast_days', len(predictions)) if predictions else 0
            current_price = result_data.get('current_price')
            timestamp = result_data.get('timestamp', '')
            
            from datetime import timedelta
            base_date = as_of or datetime.utcnow()
            if isinstance(timestamp, str) and timestamp:
                try:
                    base_date = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                except:
                    pass
            
            forecast = []
            for i, pred in enumerate(predictions):
                future_date = base_date + timedelta(days=i + 1)
                while future_date.weekday() >= 5:
                    future_date += timedelta(days=1)
                forecast.append({
                    't': future_date.strftime('%Y-%m-%d'),
                    'y': round(float(pred), 2)
                })
            
            metrics = result_data.get('metrics', {})
            if not metrics:
                remote_metrics = result_data.get('remote_metrics', {})
                mae_raw = remote_metrics.get('mae') or result_data.get('training_loss')
                mse_raw = remote_metrics.get('mse')
                if mae_raw is not None:
                    metrics['mae'] = round(float(mae_raw), 6)
                if mse_raw is not None:
                    mse_val = float(mse_raw)
                    metrics['mse'] = round(mse_val, 8)
                    metrics['rmse'] = round(mse_val ** 0.5, 6)
            
            training = {}
            epochs = result_data.get('training_epochs')
            if epochs is not None:
                training['epochs'] = int(epochs)
            n_estimators = result_data.get('n_estimators')
            if n_estimators is not None:
                training['n_estimators'] = int(n_estimators)
            train_time = result_data.get('training_time_seconds')
            if train_time is not None:
                training['train_time_s'] = round(float(train_time), 2)
            training_loss = result_data.get('training_loss')
            if training_loss is not None:
                training['loss'] = round(float(training_loss), 10)
            
            model_id = result_data.get('model_id')
            if not model_id:
                symbol = result_data.get('symbol', 'UNKNOWN').upper()
                model_id = f"{model_type}_{symbol}_{base_date.strftime('%Y%m%d')}"
            
            backtest = result_data.get('backtest')
            backtest_summary = None
            if backtest and backtest.get('status') == 'ok' and backtest.get('count', 0) > 0:
                backtest_summary = {
                    'status': 'ok',
                    'count': backtest.get('count', 0),
                    'metrics': backtest.get('metrics', metrics)
                }
            
            now_utc = datetime.utcnow().isoformat() + 'Z'
            output = {
                'ticker': result_data.get('symbol', '').upper(),
                'fetched_at': now_utc,
                'source': f'premarketml:{model_type}',
                'model_id': model_id,
                'model_type': model_type,
                'task_type': result_data.get('task_type', f'{model_type}_prediction'),
                'analysis_kind': result_data.get('analysis_kind', 'prediction'),
                'chart_capabilities': result_data.get('chart_capabilities', ['historical']),
                'lookback_days': result_data.get('lookback_days'),
                'forecast_days': forecast_days,
                'current_price': round(float(current_price), 2) if current_price else None,
                'predictions': [round(float(p), 2) for p in predictions] if predictions else [],
                'forecast': forecast,
                'metrics': metrics if metrics else None,
                'training': training if training else None,
                'backtest_summary': backtest_summary,
                'direction': result_data.get('direction'),
                'price_change_pct': result_data.get('price_change_pct'),
                'asof': timestamp[:10] if timestamp else base_date.strftime('%Y-%m-%d'),
                'generated_at': now_utc
            }
            
            output = {k: v for k, v in output.items() if v is not None}
            
            path = ticker_dir / "model.json"
            with open(path, 'w') as f:
                json.dump(output, f, separators=(',', ':'))
            logger.info(f"Wrote {path}")
            return str(path)
        except Exception as e:
            logger.warning(f"Failed to generate model.json: {e}")
            return None
    
    def generate_lstm_json(self, ticker_dir: Path, result_data: Dict[str, Any], as_of: datetime = None) -> Optional[str]:
        """Generate prediction.json for AlphaInsight frontend with full model metadata.
        
        Note: Method name kept as 'generate_lstm_json' for backward compatibility,
        but it now generates a generic prediction.json file that works for all model types.
        """
        try:
            predictions = result_data.get('predictions', [])
            if not predictions:
                return None
            
            model_type = result_data.get('model_type')
            if not model_type:
                logger.warning("generate_lstm_json called without model_type, skipping")
                return None
            
            model_label = result_data.get('model_label')
            if not model_label:
                try:
                    from utils.model_mapping import get_model_label
                    model_label = get_model_label(model_type)
                except (ImportError, ValueError):
                    model_label = model_type.upper() if model_type else 'Unknown'
            
            forecast_days = result_data.get('forecast_days', len(predictions))
            current_price = result_data.get('current_price')
            timestamp = result_data.get('timestamp', '')
            
            from datetime import timedelta
            base_date = as_of or datetime.utcnow()
            if isinstance(timestamp, str) and timestamp:
                try:
                    base_date = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                except:
                    pass
            
            forecast = []
            for i, pred in enumerate(predictions):
                future_date = base_date + timedelta(days=i + 1)
                while future_date.weekday() >= 5:
                    future_date += timedelta(days=1)
                forecast.append({
                    't': future_date.strftime('%Y-%m-%d'),
                    'y': round(float(pred), 2)
                })
            
            remote_metrics = result_data.get('remote_metrics', {})
            mae_raw = remote_metrics.get('mae') or result_data.get('training_loss')
            mse_raw = remote_metrics.get('mse')
            
            metrics = {}
            if mae_raw is not None:
                metrics['mae'] = round(float(mae_raw), 6)
            if mse_raw is not None:
                metrics['mse'] = round(float(mse_raw), 8)
            
            training = {}
            epochs = remote_metrics.get('epochs') or result_data.get('epochs')
            if epochs is not None:
                training['epochs'] = int(epochs)
            final_loss = remote_metrics.get('final_loss') or remote_metrics.get('loss')
            if final_loss is not None:
                training['loss'] = round(float(final_loss), 10)
            train_time = remote_metrics.get('train_time_s') or result_data.get('training_time_seconds')
            if train_time is not None:
                training['train_time_s'] = round(float(train_time), 2)
            
            scaler_info = result_data.get('scaler') or remote_metrics.get('scaler')
            scaler = None
            if scaler_info:
                scaler = {
                    'type': scaler_info.get('type', 'minmax'),
                    'min': scaler_info.get('min'),
                    'max': scaler_info.get('max')
                }
            
            model_id = result_data.get('model_id') or remote_metrics.get('model_id')
            if not model_id:
                symbol = result_data.get('symbol', 'UNKNOWN').upper()
                model_id = f"{model_type}_{symbol}_{base_date.strftime('%Y%m%d')}"
            
            trained_on_points = (
                remote_metrics.get('trained_on_points') or
                remote_metrics.get('training_samples') or
                result_data.get('training_samples')
            )
            
            now_utc = datetime.utcnow().isoformat() + 'Z'
            output = {
                'ticker': result_data.get('symbol', '').upper(),
                'fetched_at': now_utc,
                'source': f'premarketml:{model_type}',
                'model_id': model_id,
                'model_type': model_type,
                'model_label': model_label,
                'analysis_kind': 'prediction',
                'lookback_days': result_data.get('lookback_days'),
                'forecast_days': forecast_days,
                'trained_on_points': int(trained_on_points) if trained_on_points else None,
                'current_price': round(float(current_price), 2) if current_price else None,
                'predictions': [round(float(p), 2) for p in predictions],
                'forecast': forecast,
                'metrics': metrics if metrics else None,
                'training': training if training else None,
                'scaler': scaler,
                'mae_usd': round(float(mae_raw), 4) if mae_raw else None,
                'asof': timestamp[:10] if timestamp else base_date.strftime('%Y-%m-%d'),
                'generated_at': now_utc
            }
            
            output = {k: v for k, v in output.items() if v is not None}
            
            path = ticker_dir / "prediction.json"
            with open(path, 'w') as f:
                json.dump(output, f, separators=(',', ':'))
            logger.info(f"Wrote {path}")
            return str(path)
        except Exception as e:
            logger.warning(f"Failed to generate prediction.json: {e}")
            return None
    
    def generate_chart_data_json(self, ticker_dir: Path, result_data: Dict[str, Any], as_of: datetime = None) -> Optional[str]:
        """Generate chart_data.json with all data needed for frontend visualization.
        
        Includes:
        - OHLCV candles (historical price data)
        - Forward predictions (forecast_days ahead)
        - Backtest traces (predictions vs actuals on test set)
        - Model metrics (MAE, MSE, RMSE)
        - Bollinger bands (pre-calculated)
        """
        try:
            now_utc = datetime.utcnow().isoformat() + 'Z'
            ticker = result_data.get('symbol', '').upper()
            
            # --- OHLCV Candles ---
            price_history = result_data.get('price_history', [])
            
            # --- Forward Predictions with dates ---
            predictions = result_data.get('predictions', [])
            forecast_days = result_data.get('forecast_days', len(predictions))
            current_price = result_data.get('current_price')
            timestamp = result_data.get('timestamp', '')
            
            from datetime import timedelta
            base_date = as_of or datetime.utcnow()
            if isinstance(timestamp, str) and timestamp:
                try:
                    base_date = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                except:
                    pass
            
            forecast = []
            for i, pred in enumerate(predictions):
                future_date = base_date + timedelta(days=i + 1)
                while future_date.weekday() >= 5:
                    future_date += timedelta(days=1)
                forecast.append({
                    't': future_date.strftime('%Y-%m-%d'),
                    'y': round(float(pred), 2)
                })
            
            # --- Backtest Traces ---
            backtest = result_data.get('backtest')
            backtest_traces = None
            if backtest and 'predictions' in backtest and 'actuals' in backtest:
                dates = backtest.get('dates', [])
                backtest_traces = []
                for i in range(backtest.get('count', 0)):
                    entry = {
                        'predicted': round(float(backtest['predictions'][i]), 2),
                        'actual': round(float(backtest['actuals'][i]), 2)
                    }
                    if dates and i < len(dates):
                        entry['t'] = dates[i]
                    backtest_traces.append(entry)
            
            # --- Model Metrics ---
            metrics = result_data.get('metrics', {})
            if not metrics:
                # Fallback to remote_metrics or training_loss
                remote_metrics = result_data.get('remote_metrics', {})
                mae_raw = remote_metrics.get('mae') or result_data.get('training_loss')
                mse_raw = remote_metrics.get('mse')
                if mae_raw is not None or mse_raw is not None:
                    metrics = {}
                    if mae_raw is not None:
                        metrics['mae'] = round(float(mae_raw), 6)
                    if mse_raw is not None:
                        metrics['mse'] = round(float(mse_raw), 8)
                        metrics['rmse'] = round(float(mse_raw ** 0.5), 6)
            
            # --- Bollinger Bands (calculate from price history) ---
            bollinger = None
            if price_history and len(price_history) >= 20:
                try:
                    import numpy as np
                    closes = [c.get('c', c.get('close', 0)) for c in price_history]
                    closes = np.array(closes, dtype=float)
                    
                    window = 20
                    sma = np.convolve(closes, np.ones(window)/window, mode='valid')
                    
                    # Calculate rolling std
                    rolling_std = []
                    for i in range(len(sma)):
                        window_data = closes[i:i+window]
                        rolling_std.append(np.std(window_data))
                    rolling_std = np.array(rolling_std)
                    
                    upper = sma + 2 * rolling_std
                    lower = sma - 2 * rolling_std
                    
                    # Align with dates from price_history
                    bollinger = []
                    for i in range(len(sma)):
                        idx = window - 1 + i
                        if idx < len(price_history):
                            t = price_history[idx].get('t', '')
                            bollinger.append({
                                't': t,
                                'sma20': round(float(sma[i]), 2),
                                'upper': round(float(upper[i]), 2),
                                'lower': round(float(lower[i]), 2)
                            })
                except Exception as e:
                    logger.warning(f"Failed to calculate Bollinger bands: {e}")
                    bollinger = None
            
            backtest_envelope = result_data.get('backtest', {})
            backtest_output = None
            if backtest_traces:
                backtest_output = {
                    'status': 'ok',
                    'data': backtest_traces,
                    'count': len(backtest_traces),
                    'metrics': backtest_envelope.get('metrics', metrics) if backtest_envelope else metrics
                }
            elif backtest_envelope and backtest_envelope.get('status') == 'empty':
                backtest_output = {
                    'status': 'empty',
                    'reason': backtest_envelope.get('reason', 'No backtest data available'),
                    'data': [],
                    'count': 0
                }
            
            model_type = result_data.get('model_type', 'lstm')
            output = {
                'ticker': ticker,
                'generated_at': now_utc,
                'source': 'premarketml',
                'model_type': model_type,
                'task_type': result_data.get('task_type', f'{model_type}_prediction'),
                'analysis_kind': result_data.get('analysis_kind', 'prediction'),
                'chart_capabilities': result_data.get('chart_capabilities', ['historical']),
                'current_price': round(float(current_price), 2) if current_price else None,
                'asof': timestamp[:10] if timestamp else base_date.strftime('%Y-%m-%d'),
                'candles': {
                    'data': price_history,
                    'count': len(price_history)
                },
                'forecast': {
                    'data': forecast,
                    'days_ahead': forecast_days
                },
                'backtest': backtest_output,
                'metrics': metrics if metrics else None,
                'bollinger': {
                    'window': 20,
                    'std_dev': 2,
                    'data': bollinger
                } if bollinger else None
            }
            
            output = {k: v for k, v in output.items() if v is not None}
            
            path = ticker_dir / "chart_data.json"
            with open(path, 'w') as f:
                json.dump(output, f, separators=(',', ':'))
            logger.info(f"Wrote {path}")
            return str(path)
        except Exception as e:
            logger.warning(f"Failed to generate chart_data.json: {e}")
            return None
    
    def generate_debate_json(self, ticker_dir: Path, result_data: Dict[str, Any]) -> Optional[str]:
        """Generate debate.json for AlphaInsight frontend with normalized 8-agent structure.
        
        Agent structure per spec:
        - fundamentals, technical, news, sentiment analysts
        - bull, bear researchers
        - trader (with trade_plan)
        - risk (with approved boolean)
        """
        try:
            agent_result = result_data.get('result', {})
            if not agent_result:
                return None
            
            agents = []
            
            role_id_map = {
                'fundamentals analyst': 'fundamentals',
                'fundamental analyst': 'fundamentals',
                'technical analyst': 'technical',
                'news analyst': 'news',
                'sentiment analyst': 'sentiment',
                'bull analyst': 'bull',
                'bull researcher': 'bull',
                'bear analyst': 'bear',
                'bear researcher': 'bear',
                'trader': 'trader',
                'risk manager': 'risk',
                'risk analyst': 'risk'
            }
            
            def normalize_role_id(role_name: str) -> str:
                """Map role name to standard ID."""
                return role_id_map.get(role_name.lower(), role_name.lower().replace(' ', '_'))
            
            analyst_reports = agent_result.get('analyst_reports', [])
            for report in analyst_reports:
                if isinstance(report, dict):
                    role = report.get('agent_name', 'Analyst')
                    agent_entry = {
                        'id': normalize_role_id(role),
                        'role': role,
                        'confidence': report.get('confidence', 0.5),
                        'recommendation': report.get('recommendation', 'HOLD'),
                        'summary': (report.get('summary', '') or '')[:200],
                        'analysis_md': report.get('detailed_analysis', '') or report.get('analysis', '')
                    }
                    agents.append(agent_entry)
            
            for report in agent_result.get('bull_reports', []):
                if isinstance(report, dict):
                    key_points = report.get('key_points', [])
                    summary = key_points[0][:200] if key_points else (report.get('summary', '') or '')[:200]
                    agents.append({
                        'id': 'bull',
                        'role': 'Bull Researcher',
                        'confidence': report.get('confidence', 0.7),
                        'recommendation': 'BUY',
                        'summary': summary,
                        'analysis_md': '\n'.join(key_points) if key_points else ''
                    })
            
            for report in agent_result.get('bear_reports', []):
                if isinstance(report, dict):
                    key_points = report.get('key_points', [])
                    summary = key_points[0][:200] if key_points else (report.get('summary', '') or '')[:200]
                    agents.append({
                        'id': 'bear',
                        'role': 'Bear Researcher',
                        'confidence': report.get('confidence', 0.7),
                        'recommendation': 'SELL',
                        'summary': summary,
                        'analysis_md': '\n'.join(key_points) if key_points else ''
                    })
            
            trader_report = agent_result.get('trader_report', {})
            if isinstance(trader_report, dict) and trader_report:
                trade_plan = trader_report.get('trade_plan', {})
                if not trade_plan:
                    trade_plan = {
                        'entry': trader_report.get('entry_price'),
                        'stop': trader_report.get('stop_loss'),
                        'target': trader_report.get('target_price'),
                        'size_pct': trader_report.get('position_size_pct', trader_report.get('size_pct'))
                    }
                    trade_plan = {k: v for k, v in trade_plan.items() if v is not None}
                
                trader_entry = {
                    'id': 'trader',
                    'role': 'Trader',
                    'confidence': trader_report.get('confidence', 0.65),
                    'recommendation': trader_report.get('action', 'HOLD').upper(),
                    'summary': (trader_report.get('summary', '') or '')[:200],
                    'analysis_md': trader_report.get('analysis', '') or trader_report.get('rationale', '')
                }
                if trade_plan:
                    trader_entry['trade_plan'] = trade_plan
                agents.append(trader_entry)
            
            final_decision = agent_result.get('final_decision', {})
            if isinstance(final_decision, dict) and final_decision.get('action'):
                action = final_decision.get('action', 'HOLD').upper()
                confidence = final_decision.get('confidence', 0.5)
                
                approved = final_decision.get('approved')
                if approved is None:
                    approved = action in ['BUY', 'SELL'] and confidence >= 0.5
                
                agents.append({
                    'id': 'risk',
                    'role': 'Risk Manager',
                    'confidence': confidence,
                    'recommendation': action,
                    'approved': approved,
                    'summary': (final_decision.get('rationale', '') or '')[:200],
                    'analysis_md': final_decision.get('risk_notes', '') or final_decision.get('analysis', '')
                })
            
            now_utc = datetime.utcnow().isoformat() + 'Z'
            output = {
                'ticker': result_data.get('symbol', '').upper(),
                'fetched_at': now_utc,
                'source': 'premarketml:agents',
                'agents': agents,
                'agent_count': len(agents),
                'final_recommendation': final_decision.get('action', 'HOLD').upper() if final_decision else 'HOLD',
                'final_confidence': final_decision.get('confidence', 0.5) if final_decision else 0.5,
                'generated_at': now_utc
            }
            
            path = ticker_dir / "debate.json"
            with open(path, 'w') as f:
                json.dump(output, f, indent=2, default=json_serializer)
            logger.info(f"Wrote {path}")
            return str(path)
        except Exception as e:
            logger.warning(f"Failed to generate debate.json: {e}")
            return None
    
    def _generate_html(self, report_data: Dict[str, Any]) -> Optional[str]:
        """Generate HTML content from report data."""
        ticker = report_data.get('ticker', 'STOCK')
        direction = report_data.get('direction', 'neutral')
        confidence = report_data.get('confidence')
        summary = report_data.get('summary', '')
        task_type = report_data.get('task_type', '')
        generated_at = report_data.get('generated_at', '')
        data = report_data.get('data', {})
        
        direction_colors = {
            'up': '#22c55e',
            'down': '#ef4444',
            'neutral': '#6b7280'
        }
        direction_color = direction_colors.get(direction, '#6b7280')
        
        data_html = self._format_data_section(data)
        
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{ticker} - {task_type.replace('_', ' ').title()} Report</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            background: #f8fafc;
            color: #1e293b;
            padding: 2rem;
        }}
        .container {{ max-width: 800px; margin: 0 auto; }}
        .header {{
            background: linear-gradient(135deg, #1e3a5f 0%, #0f172a 100%);
            color: white;
            padding: 2rem;
            border-radius: 12px;
            margin-bottom: 1.5rem;
        }}
        .header h1 {{ font-size: 2rem; margin-bottom: 0.5rem; }}
        .header .meta {{ opacity: 0.8; font-size: 0.9rem; }}
        .card {{
            background: white;
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}
        .card h2 {{
            font-size: 1.1rem;
            color: #64748b;
            margin-bottom: 1rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .direction {{
            display: inline-block;
            padding: 0.5rem 1.5rem;
            border-radius: 50px;
            font-weight: bold;
            font-size: 1.2rem;
            color: white;
            background: {direction_color};
            text-transform: uppercase;
        }}
        .confidence {{ color: #64748b; margin-top: 0.5rem; }}
        .summary {{ font-size: 1.1rem; line-height: 1.8; }}
        .data-section {{ margin-top: 1rem; }}
        .data-row {{
            display: flex;
            justify-content: space-between;
            padding: 0.75rem 0;
            border-bottom: 1px solid #e2e8f0;
        }}
        .data-row:last-child {{ border-bottom: none; }}
        .data-label {{ color: #64748b; }}
        .data-value {{ font-weight: 600; }}
        .footer {{
            text-align: center;
            color: #94a3b8;
            font-size: 0.85rem;
            margin-top: 2rem;
            padding-top: 1rem;
            border-top: 1px solid #e2e8f0;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{ticker}</h1>
            <div class="meta">
                {task_type.replace('_', ' ').title()} | {self.schedule_name} | {self.run_key}
            </div>
        </div>
        
        <div class="card">
            <h2>Signal</h2>
            <div class="direction">{direction}</div>
            {f'<div class="confidence">Confidence: {confidence:.1%}</div>' if confidence else ''}
        </div>
        
        {f'<div class="card"><h2>Summary</h2><p class="summary">{summary}</p></div>' if summary else ''}
        
        <div class="card">
            <h2>Analysis Details</h2>
            <div class="data-section">
                {data_html}
            </div>
        </div>
        
        <div class="footer">
            Generated by PreMarketML | {generated_at}
        </div>
    </div>
</body>
</html>"""
        return html
    
    def _format_data_section(self, data: Dict[str, Any], max_depth: int = 2) -> str:
        """Format data dictionary as HTML rows."""
        rows = []
        for key, value in data.items():
            if isinstance(value, dict) and max_depth > 0:
                continue
            elif isinstance(value, (list, dict)):
                display_value = f"{len(value)} items" if isinstance(value, list) else "..."
            elif isinstance(value, float):
                display_value = f"{value:.4f}" if abs(value) < 1 else f"{value:.2f}"
            else:
                display_value = str(value)[:100]
            
            label = key.replace('_', ' ').title()
            rows.append(f'<div class="data-row"><span class="data-label">{label}</span><span class="data-value">{display_value}</span></div>')
        
        return '\n'.join(rows) if rows else '<p>No additional data available.</p>'
    
    def _generate_pdf(self, html_content: str) -> Optional[bytes]:
        """Generate PDF from HTML using WeasyPrint."""
        if not html_content:
            return None
        
        try:
            from weasyprint import HTML
            from io import BytesIO
            pdf_buffer = BytesIO()
            HTML(string=html_content).write_pdf(pdf_buffer)
            return pdf_buffer.getvalue()
        except ImportError:
            logger.warning("WeasyPrint not available, skipping PDF generation")
            return None
        except Exception as e:
            logger.error(f"PDF generation failed: {e}")
            return None
    
    def generate_run_summary(
        self,
        tickers: List[str],
        highlights: Dict[str, Any] = None,
        as_of: datetime = None
    ) -> Optional[str]:
        """
        Generate run_summary.json at the run root.
        
        Returns the path to the summary file.
        """
        if not ensure_dir(self.run_dir):
            return None
        
        summary = {
            'run_id': self.run_id,
            'schedule_name': self.schedule_name,
            'run_key': self.run_key,
            'as_of': (as_of or datetime.utcnow()).isoformat() + 'Z',
            'tickers': tickers,
            'highlights': highlights or {},
            'artifact_count': len(self.artifacts_written),
            'generated_at': datetime.utcnow().isoformat() + 'Z'
        }
        
        summary_path = self.run_dir / "run_summary.json"
        try:
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2, default=json_serializer)
            logger.info(f"Wrote run summary: {summary_path}")
            return str(summary_path)
        except Exception as e:
            logger.error(f"Failed to write run summary: {e}")
            return None
    
    def generate_all_tickers_json(self, as_of: datetime = None) -> Optional[str]:
        """
        Generate all_tickers.json at bundle root with run metadata + all ticker data.
        """
        if not ensure_dir(self.run_dir):
            return None
        
        ticker_data = {}
        for artifact in self.artifacts_written:
            ticker = artifact.get('ticker', '').upper()
            if not ticker:
                continue
            
            result_data = artifact.get('result_data', {})
            
            ticker_entry = ticker_data.get(ticker, {
                'ticker': ticker,
                'task_types': [],
                'price_history': None,
                'indicators': None,
                'lstm': None,
                'debate': None
            })
            
            task_type = artifact.get('task_type', '')
            if task_type not in ticker_entry['task_types']:
                ticker_entry['task_types'].append(task_type)
            
            if result_data.get('price_history') and not ticker_entry['price_history']:
                ticker_entry['price_history'] = {
                    'candles': result_data['price_history'],
                    'count': len(result_data['price_history'])
                }
            
            if result_data.get('indicator_series') and not ticker_entry['indicators']:
                ticker_entry['indicators'] = result_data['indicator_series']
            
            is_prediction_task = task_type.endswith('_prediction') or result_data.get('analysis_kind') == 'prediction'
            if is_prediction_task and result_data.get('predictions'):
                model_type = result_data.get('model_type')
                if not model_type:
                    continue
                
                model_label = result_data.get('model_label')
                if not model_label:
                    try:
                        from utils.model_mapping import get_model_label
                        model_label = get_model_label(model_type)
                    except (ImportError, ValueError):
                        model_label = model_type.upper() if model_type else 'Unknown'
                
                prediction_entry = {
                    'current_price': result_data.get('current_price'),
                    'predictions': result_data.get('predictions'),
                    'forecast_days': result_data.get('forecast_days'),
                    'lookback_days': result_data.get('lookback_days'),
                    'direction': result_data.get('direction'),
                    'model_type': model_type,
                    'model_label': model_label,
                    'analysis_kind': result_data.get('analysis_kind', 'prediction'),
                    'chart_capabilities': result_data.get('chart_capabilities', ['historical']),
                    'backtest_status': result_data.get('backtest', {}).get('status', 'unknown')
                }
                if 'prediction' not in ticker_entry:
                    ticker_entry['prediction'] = {}
                ticker_entry['prediction'][model_type] = prediction_entry
                # Only set legacy 'lstm' key when model_type is actually 'lstm'
                if model_type == 'lstm' and not ticker_entry.get('lstm'):
                    ticker_entry['lstm'] = prediction_entry
            
            if task_type in ['agent_quick', 'agent_debate', 'agent_analysis']:
                agent_result = result_data.get('result', {})
                final_decision = agent_result.get('final_decision', {}) if agent_result else {}
                ticker_entry['debate'] = {
                    'recommendation': final_decision.get('action', 'HOLD').upper() if final_decision else 'HOLD',
                    'confidence': final_decision.get('confidence', 0.5) if final_decision else 0.5,
                    'summary': result_data.get('summary', '')[:300]
                }
            
            ticker_data[ticker] = ticker_entry
        
        output = {
            'schema_version': 2,
            'run_id': self.run_id,
            'schedule_name': self.schedule_name,
            'run_key': self.run_key,
            'as_of': (as_of or datetime.utcnow()).isoformat() + 'Z',
            'ticker_count': len(ticker_data),
            'tickers': ticker_data,
            'generated_at': datetime.utcnow().isoformat() + 'Z'
        }
        
        path = self.run_dir / "all_tickers.json"
        try:
            with open(path, 'w') as f:
                json.dump(output, f, separators=(',', ':'), default=json_serializer)
            logger.info(f"Wrote all_tickers.json: {path}")
            return str(path)
        except Exception as e:
            logger.error(f"Failed to write all_tickers.json: {e}")
            return None
    
    def get_bundle_path(self) -> str:
        """Get the bundle path (run directory) for storing in Postgres."""
        return str(self.run_dir)
    
    def validate_prediction_bundles(self) -> List[str]:
        """
        Validate prediction bundles for required fields.
        
        Checks:
        - ticker_entry['prediction'] exists and has at least one entry
        - Each prediction entry includes model_type
        - (Optional) predictions non-empty and current_price present
        
        Returns list of validation error messages.
        """
        errors = []
        
        # Read all_tickers.json if it exists
        all_tickers_path = self.run_dir / "all_tickers.json"
        if not all_tickers_path.exists():
            errors.append("all_tickers.json not found - cannot validate")
            return errors
        
        try:
            with open(all_tickers_path, 'r') as f:
                all_tickers_data = json.load(f)
        except Exception as e:
            errors.append(f"Failed to read all_tickers.json: {e}")
            return errors
        
        tickers = all_tickers_data.get('tickers', {})
        
        for ticker, ticker_entry in tickers.items():
            prediction = ticker_entry.get('prediction')
            
            # Check if any prediction task was expected
            task_types = ticker_entry.get('task_types', [])
            has_prediction_task = any(t.endswith('_prediction') for t in task_types)
            
            if has_prediction_task:
                if not prediction:
                    errors.append(f"{ticker}: prediction entry missing (expected from {task_types})")
                    continue
                
                if not isinstance(prediction, dict) or len(prediction) == 0:
                    errors.append(f"{ticker}: prediction entry empty")
                    continue
                
                for model_type, pred_entry in prediction.items():
                    if not pred_entry.get('model_type'):
                        errors.append(f"{ticker}: prediction[{model_type}] missing model_type field")
                    
                    if not pred_entry.get('predictions'):
                        errors.append(f"{ticker}: prediction[{model_type}] has empty predictions array")
                    
                    if pred_entry.get('current_price') is None:
                        errors.append(f"{ticker}: prediction[{model_type}] missing current_price")
        
        return errors
    
    def _write_validation_errors(self, errors: List[str]):
        """Write validation errors to a separate file in the run directory."""
        if not errors:
            return
        
        errors_path = self.run_dir / "validation_errors.json"
        try:
            error_data = {
                'run_id': self.run_id,
                'error_count': len(errors),
                'errors': errors,
                'generated_at': datetime.utcnow().isoformat() + 'Z'
            }
            with open(errors_path, 'w') as f:
                json.dump(error_data, f, indent=2)
            logger.info(f"Wrote {len(errors)} validation errors to {errors_path}")
        except Exception as e:
            logger.error(f"Failed to write validation errors: {e}")
    
    def _update_run_summary_with_errors(self, errors: List[str]):
        """Update run_summary.json to include validation errors."""
        if not errors:
            return
        
        summary_path = self.run_dir / "run_summary.json"
        if not summary_path.exists():
            return
        
        try:
            with open(summary_path, 'r') as f:
                summary = json.load(f)
            
            summary['validation_errors'] = errors
            summary['validation_error_count'] = len(errors)
            summary['has_validation_issues'] = True
            
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2, default=json_serializer)
            
            logger.info(f"Updated run_summary.json with {len(errors)} validation errors")
        except Exception as e:
            logger.error(f"Failed to update run_summary with errors: {e}")


def update_artifact_paths(artifact_id: str, paths: Dict[str, str]) -> bool:
    """Update the file paths for an artifact in Postgres."""
    try:
        from api.db import get_db_connection
        
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE report_artifacts 
                    SET html_path = %s, pdf_path = %s, md_path = %s
                    WHERE id = %s
                """, (
                    paths.get('html_path'),
                    paths.get('pdf_path'),
                    paths.get('json_path'),
                    artifact_id
                ))
                conn.commit()
                return cur.rowcount > 0
        finally:
            conn.close()
    except Exception as e:
        logger.error(f"Failed to update artifact paths: {e}")
        return False


def update_run_bundle_path(run_id: str, bundle_path: str) -> bool:
    """Update the bundle path for a run in Postgres."""
    try:
        from api.db import get_db_connection
        
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE report_runs 
                    SET bundle_path = %s
                    WHERE id = %s
                """, (bundle_path, run_id))
                conn.commit()
                return cur.rowcount > 0
        finally:
            conn.close()
    except Exception as e:
        logger.error(f"Failed to update run bundle path: {e}")
        return False


def publish_completed_run(run_id: str) -> Optional[str]:
    """
    Publish all artifacts for a completed run using atomic writes.
    
    Writes to a temp directory first, then renames to final path on success.
    Fetches all completed artifacts, generates files, updates paths in Postgres.
    Returns the bundle path if successful.
    """
    import shutil
    import tempfile
    
    try:
        from api.db import get_db_connection, RealDictCursor
        
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT rr.schedule_name, rr.run_key, rr.tickers, rr.as_of
                    FROM report_runs rr WHERE rr.id = %s
                """, (run_id,))
                run = cur.fetchone()
                
                if not run:
                    logger.error(f"Run not found: {run_id}")
                    return None
                
                cur.execute("""
                    SELECT id, ticker, task_type, direction, confidence, summary, result_json
                    FROM report_artifacts
                    WHERE run_id = %s AND status = 'completed'
                """, (run_id,))
                artifacts = cur.fetchall()
            
            schedule_name = run['schedule_name']
            run_key = run['run_key']
            tickers = run['tickers'] if isinstance(run['tickers'], list) else []
            as_of = run['as_of']
            
            final_run_dir = get_run_dir(schedule_name, run_key)
            complete_marker = final_run_dir / ".publish_complete"
            
            if complete_marker.exists():
                logger.info(f"Run {run_id} already published, skipping")
                return str(final_run_dir)
            
            temp_run_key = f"{run_key}_tmp_{run_id[:8]}"
            temp_run_dir = get_run_dir(schedule_name, temp_run_key)
            
            try:
                if temp_run_dir.exists():
                    shutil.rmtree(temp_run_dir)
                
                publisher = ReportPublisher(schedule_name, temp_run_key, run_id)
                
                highlights = {'up': 0, 'down': 0, 'neutral': 0, 'top_signals': []}
                
                for artifact in artifacts:
                    result_data = artifact['result_json'] or {}
                    if isinstance(result_data, str):
                        try:
                            result_data = json.loads(result_data)
                        except:
                            result_data = {}
                    
                    paths = publisher.publish_ticker_artifact(
                        ticker=artifact['ticker'],
                        task_type=artifact['task_type'],
                        result_data=result_data,
                        direction=artifact['direction'],
                        confidence=artifact['confidence'],
                        summary=artifact['summary']
                    )
                    
                    if paths:
                        final_paths = {}
                        for key, path in paths.items():
                            final_paths[key] = path.replace(temp_run_key, run_key)
                        update_artifact_paths(str(artifact['id']), final_paths)
                    
                    temp_ticker_dir = get_ticker_dir(schedule_name, temp_run_key, artifact['ticker'])
                    publisher.generate_chart_data_json(temp_ticker_dir, result_data, as_of)
                    
                    direction = artifact['direction']
                    if direction in highlights:
                        highlights[direction] += 1
                    
                    if artifact['confidence'] and artifact['confidence'] > 0.7:
                        highlights['top_signals'].append({
                            'ticker': artifact['ticker'],
                            'direction': direction,
                            'confidence': artifact['confidence']
                        })
                
                highlights['top_signals'] = sorted(
                    highlights['top_signals'], 
                    key=lambda x: x.get('confidence', 0), 
                    reverse=True
                )[:5]
                
                publisher.generate_run_summary(tickers, highlights, as_of)
                publisher.generate_all_tickers_json(as_of)
                
                # Validate prediction bundles before finalizing
                validation_errors = publisher.validate_prediction_bundles()
                if validation_errors:
                    for error in validation_errors:
                        logger.warning(f"Prediction validation: {error}")
                    # Record errors in validation_errors.json
                    publisher._write_validation_errors(validation_errors)
                    # Also update run_summary.json with validation errors
                    publisher._update_run_summary_with_errors(validation_errors)
                
                if final_run_dir.exists():
                    shutil.rmtree(final_run_dir)
                
                shutil.move(str(temp_run_dir), str(final_run_dir))
                
                complete_marker.touch()
                
                bundle_path = str(final_run_dir)
                update_run_bundle_path(run_id, bundle_path)
                
                logger.info(f"Published run {run_id} to {bundle_path} (atomic)")
                return bundle_path
                
            except Exception as e:
                if temp_run_dir.exists():
                    try:
                        shutil.rmtree(temp_run_dir)
                    except:
                        pass
                raise
            
        finally:
            conn.close()
            
    except Exception as e:
        logger.error(f"Failed to publish run {run_id}: {e}")
        return None
