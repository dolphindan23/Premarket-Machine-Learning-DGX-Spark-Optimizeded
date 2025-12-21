#!/usr/bin/env python3
"""
Batch Worker - Background processor for ML/AI analysis jobs.
Polls the batch jobs database and executes queued analysis tasks.
"""

import os
import sys
import re
import time
import json
import logging
import argparse
import traceback
import threading
from datetime import datetime
from typing import Dict, Any, Optional, List
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import httpx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.batch_jobs_db import BatchJobRepository, init_database
from utils.price_provider import get_price_provider
from utils.ohlcv_validator import validate_ohlcv, MIN_ROWS_REQUIRED

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def is_garbage_output(text: str) -> bool:
    """Detect corrupted/junk output from LLM models (e.g., phi4-mini).
    
    Returns True only for clearly corrupted outputs with escape sequences,
    control characters, or completely unintelligible content.
    """
    if not text:
        return True
    escape_count = len(re.findall(r'\\[bfnrtu]|\\x[0-9a-f]{2}|[\x00-\x1f]', text))
    if escape_count > len(text) * 0.1:
        return True
    if len(text) > 100:
        word_count = len(re.findall(r'\b[a-zA-Z]{2,}\b', text))
        if word_count < 3:
            return True
    return False


def reconcile_final_decision(result_dict: dict) -> dict:
    """Reconcile final_decision with trader/risk reports to fix missing/inconsistent data.
    
    This function extracts stop_loss, take_profit, and position_size from trader analysis
    text when the structured final_decision fields are null. It also syncs risk_approved
    with the actual risk_report decision (APPROVE/REJECT).
    """
    if not result_dict or not isinstance(result_dict, dict):
        return result_dict
    
    final_decision = result_dict.get('final_decision', {})
    trader_report = result_dict.get('trader_report', {})
    risk_report = result_dict.get('risk_report', {})
    
    if not final_decision:
        return result_dict
    
    trader_analysis = trader_report.get('analysis', '') if trader_report else ''
    
    if not final_decision.get('stop_loss') and trader_analysis:
        sl_match = re.search(r'stop\s*loss[:\s]*\$?([\d,.]+)', trader_analysis, re.IGNORECASE)
        if sl_match:
            try:
                final_decision['stop_loss'] = float(sl_match.group(1).replace(',', ''))
            except:
                pass
    
    if not final_decision.get('take_profit') and trader_analysis:
        tp_match = re.search(r'take\s*profit[:\s]*\$?([\d,.]+)', trader_analysis, re.IGNORECASE)
        if tp_match:
            try:
                final_decision['take_profit'] = float(tp_match.group(1).replace(',', ''))
            except:
                pass
    
    if trader_analysis:
        pos_match = re.search(r'position\s*size[:\s]*([\d.]+)\s*%', trader_analysis, re.IGNORECASE)
        if pos_match:
            try:
                trader_pos = float(pos_match.group(1))
                if final_decision.get('position_size_pct', 0) != trader_pos:
                    final_decision['position_size_pct'] = trader_pos
            except:
                pass
    
    if risk_report:
        risk_metrics = risk_report.get('metrics', {})
        risk_analysis = risk_report.get('analysis', '')
        
        if 'reject' in risk_analysis.lower()[:200]:
            final_decision['risk_approved'] = False
            if risk_metrics:
                risk_metrics['approved'] = False
        elif 'approve' in risk_analysis.lower()[:200]:
            final_decision['risk_approved'] = True
            if risk_metrics:
                risk_metrics['approved'] = True
    
    result_dict['final_decision'] = final_decision
    return result_dict


class BatchWorker:
    
    CACHE_CLEANUP_INTERVAL_SECONDS = 3600
    
    PARALLEL_BACKENDS = ['gpu_server', 'thor_jetson']
    
    def __init__(self, poll_interval: int = 30, max_attempts: int = 3, parallel_mode: bool = True):
        self.poll_interval = poll_interval
        self.max_attempts = max_attempts
        self.running = True
        self.parallel_mode = parallel_mode
        self.predictor = None
        self.trainer = None
        self.agents_orchestrator = None
        self.compute_orchestrator = None
        self.last_cache_cleanup = 0
        self.status_lock = threading.Lock()
        self.backend_threads = {}
        self._setup_compute_orchestrator()
    
    def _setup_compute_orchestrator(self):
        """Initialize compute orchestrator for task routing."""
        try:
            from utils.compute_orchestrator import get_orchestrator
            self.compute_orchestrator = get_orchestrator()
            logger.info(f"Compute orchestrator initialized. Environment: {self.compute_orchestrator.environment}")
        except Exception as e:
            logger.warning(f"Could not load ComputeOrchestrator: {e}")
        
    def _lazy_load_ml_components(self):
        if self.trainer is None:
            try:
                from utils.ml_trainer import ModelTrainer
                self.trainer = ModelTrainer()
                logger.info("Loaded ModelTrainer")
            except Exception as e:
                logger.warning(f"Could not load ModelTrainer: {e}")
                
        if self.predictor is None:
            try:
                from utils.predictor import StockPredictor
                self.predictor = StockPredictor()
                logger.info("Loaded StockPredictor")
            except Exception as e:
                logger.warning(f"Could not load StockPredictor: {e}")
    
    def _lazy_load_agent_components(self):
        if self.agents_orchestrator is None:
            try:
                from tradingagents_integration.orchestrator import TradingAgentsOrchestrator
                self.agents_orchestrator = TradingAgentsOrchestrator()
                logger.info("Loaded TradingAgentsOrchestrator")
            except Exception as e:
                logger.warning(f"Could not load TradingAgentsOrchestrator: {e}")
    
    def _extract_price_history(self, df: 'pd.DataFrame', max_candles: int = 150) -> list:
        """Extract OHLCV price history for AlphaInsight frontend."""
        try:
            col_map = {}
            for std, variants in [
                ('date', ['date', 'Date', 'DATE', 'timestamp', 'Timestamp']),
                ('open', ['open', 'Open', 'OPEN']),
                ('high', ['high', 'High', 'HIGH']),
                ('low', ['low', 'Low', 'LOW']),
                ('close', ['close', 'Close', 'CLOSE', 'adj_close', 'Adj Close']),
                ('volume', ['volume', 'Volume', 'VOLUME'])
            ]:
                for v in variants:
                    if v in df.columns:
                        col_map[std] = v
                        break
            
            if not all(k in col_map for k in ['date', 'open', 'high', 'low', 'close']):
                return []
            
            df_sorted = df.sort_values(col_map['date']).tail(max_candles)
            
            history = []
            for _, row in df_sorted.iterrows():
                candle = {
                    't': str(row[col_map['date']])[:10],
                    'o': float(row[col_map['open']]),
                    'h': float(row[col_map['high']]),
                    'l': float(row[col_map['low']]),
                    'c': float(row[col_map['close']])
                }
                if 'volume' in col_map:
                    candle['v'] = int(row[col_map['volume']]) if pd.notna(row[col_map['volume']]) else 0
                history.append(candle)
            
            return history
        except Exception as e:
            logger.warning(f"Failed to extract price history: {e}")
            return []
    
    def _extract_indicator_series(self, df: 'pd.DataFrame', max_points: int = 150) -> dict:
        """Extract indicator time series for AlphaInsight frontend."""
        try:
            import ta
            
            close_col = None
            date_col = None
            for col in ['close', 'Close', 'adj_close', 'Adj Close']:
                if col in df.columns:
                    close_col = col
                    break
            for col in ['date', 'Date', 'DATE', 'timestamp', 'Timestamp']:
                if col in df.columns:
                    date_col = col
                    break
            
            if not close_col or not date_col:
                return {}
            
            df_sorted = df.sort_values(date_col).tail(max_points + 50)
            
            sma_20 = df_sorted[close_col].rolling(20).mean()
            sma_50 = df_sorted[close_col].rolling(50).mean()
            rsi_14 = ta.momentum.RSIIndicator(df_sorted[close_col], window=14).rsi()
            macd_ind = ta.trend.MACD(df_sorted[close_col])
            macd_line = macd_ind.macd()
            macd_signal = macd_ind.macd_signal()
            
            df_sorted = df_sorted.tail(max_points)
            sma_20 = sma_20.tail(max_points)
            sma_50 = sma_50.tail(max_points)
            rsi_14 = rsi_14.tail(max_points)
            macd_line = macd_line.tail(max_points)
            macd_signal = macd_signal.tail(max_points)
            
            def to_tv_series(dates, values):
                return [
                    {'t': str(d)[:10], 'v': round(float(v), 4) if pd.notna(v) else None}
                    for d, v in zip(dates, values)
                    if pd.notna(v)
                ]
            
            dates = df_sorted[date_col].values
            
            return {
                'sma_20': to_tv_series(dates, sma_20.values),
                'sma_50': to_tv_series(dates, sma_50.values),
                'rsi_14': to_tv_series(dates, rsi_14.values),
                'macd': to_tv_series(dates, macd_line.values),
                'macd_signal': to_tv_series(dates, macd_signal.values)
            }
        except Exception as e:
            logger.warning(f"Failed to extract indicator series: {e}")
            return {}
    
    def _maybe_run_cache_cleanup(self):
        """Run API analysis cache cleanup if enough time has passed."""
        now = time.time()
        if now - self.last_cache_cleanup < self.CACHE_CLEANUP_INTERVAL_SECONDS:
            return
        
        try:
            from api.db import AnalysisCache
            deleted = AnalysisCache.cleanup_expired()
            if deleted > 0:
                logger.info(f"Cache cleanup: removed {deleted} expired entries")
            self.last_cache_cleanup = now
        except Exception as e:
            logger.warning(f"Cache cleanup failed: {e}")
            self.last_cache_cleanup = now - self.CACHE_CLEANUP_INTERVAL_SECONDS + 300
    
    def _check_scheduled_batches(self):
        """Activate any scheduled batches that are ready to run."""
        try:
            ready_batches = BatchJobRepository.get_scheduled_batches_ready()
            for batch in ready_batches:
                batch_id = batch['id']
                batch_name = batch.get('name', batch_id)
                scheduled_at = batch.get('scheduled_at')
                
                logger.info(f"Activating scheduled batch: {batch_name} (scheduled for {scheduled_at})")
                
                if BatchJobRepository.activate_scheduled_batch(batch_id):
                    logger.info(f"Batch {batch_name} activated and queued for processing")
                else:
                    logger.warning(f"Failed to activate batch {batch_name}")
        except Exception as e:
            logger.warning(f"Error checking scheduled batches: {e}")
    
    def _write_report_artifact(
        self,
        item: dict,
        result: dict,
        success: bool,
        error_message: str = None,
        processing_time: float = None
    ):
        """Write job result to report_artifacts table in Postgres."""
        try:
            config = json.loads(item.get('config_json', '{}') or '{}')
            report_run_id = config.get('report_run_id')
            
            if not report_run_id:
                return
            
            from api.db import ReportArtifactRepository, ReportRunRepository, normalize_direction
            
            symbol = item['symbol']
            task_type = item['task_type']
            
            action = None
            direction = None
            confidence = None
            summary = None
            engine = None
            
            if success and result:
                if task_type in ['agent_quick', 'agent_debate', 'agent_analysis']:
                    agent_result = result.get('result', {})
                    if isinstance(agent_result, dict):
                        final_decision = agent_result.get('final_decision', {})
                        if isinstance(final_decision, dict):
                            action = final_decision.get('action')
                            confidence = final_decision.get('confidence')
                    summary = result.get('summary', '')[:500] if result.get('summary') else None
                    engine = 'multi_agent_orchestrator'
                    
                elif task_type == 'lstm_prediction':
                    direction = result.get('direction')
                    summary = f"{result.get('direction', 'neutral').upper()} ({result.get('price_change_pct', 0):+.2f}%)"
                    engine = result.get('model_type', 'lstm')
                    
                elif task_type == 'technical_analysis':
                    rsi = result.get('indicators', {}).get('rsi')
                    if rsi:
                        if rsi > 70:
                            direction = 'overbought'
                        elif rsi < 30:
                            direction = 'oversold'
                        else:
                            direction = 'neutral'
                        summary = f"RSI {rsi:.1f}"
                    engine = 'technical_analysis'
            
            status = 'completed' if success else 'failed'
            mode = config.get('analysis_type', 'quick') if task_type in ['agent_quick', 'agent_debate'] else None
            
            normalized_direction = normalize_direction(direction) if direction else None
            
            ReportArtifactRepository.upsert_artifact(
                run_id=report_run_id,
                ticker=symbol,
                task_type=task_type,
                status=status,
                result_json=result if success else None,
                error_message=error_message,
                action=action,
                direction=normalized_direction,
                confidence=confidence,
                summary=summary,
                engine=engine,
                agent_version=config.get('prompt_version', 'agents_v1'),
                provider=config.get('provider'),
                processing_time_seconds=processing_time,
                batch_item_id=item.get('id'),
                mode=mode
            )
            
            if success:
                ReportRunRepository.increment_completed(report_run_id)
            else:
                ReportRunRepository.increment_failed(report_run_id)
            
            self._check_run_completion(report_run_id)
            
            logger.debug(f"Wrote artifact for {symbol}/{task_type} to report_run {report_run_id}")
            
        except Exception as e:
            logger.warning(f"Failed to write report artifact: {e}")
    
    def _check_run_completion(self, report_run_id: str):
        """Check if all items in a report run are done and update status."""
        try:
            from api.db import ReportRunRepository, ReportRunStatus
            
            run = ReportRunRepository.get_run(report_run_id)
            if not run:
                return
            
            total = run.get('total_items', 0)
            completed = run.get('completed_items', 0)
            failed = run.get('failed_items', 0)
            
            if (completed + failed) >= total and total > 0:
                if failed == 0:
                    status = ReportRunStatus.COMPLETED.value
                elif completed == 0:
                    status = ReportRunStatus.FAILED.value
                else:
                    status = ReportRunStatus.PARTIAL.value
                
                ReportRunRepository.update_run_status(
                    run_id=report_run_id,
                    status=status,
                    completed_items=completed,
                    failed_items=failed
                )
                logger.info(f"Report run {report_run_id} completed with status: {status}")
                
                if status in (ReportRunStatus.COMPLETED.value, ReportRunStatus.PARTIAL.value):
                    self._publish_run_artifacts(report_run_id)
                
        except Exception as e:
            logger.warning(f"Failed to check run completion: {e}")
    
    def _publish_run_artifacts(self, report_run_id: str):
        """Publish all artifacts for a completed run to disk."""
        try:
            from utils.report_publisher import publish_completed_run
            
            logger.info(f"Publishing artifacts for run {report_run_id}...")
            bundle_path = publish_completed_run(report_run_id)
            
            if bundle_path:
                logger.info(f"Run {report_run_id} published to: {bundle_path}")
            else:
                logger.warning(f"Failed to publish run {report_run_id}")
                
        except Exception as e:
            logger.error(f"Error publishing run artifacts: {e}")
    
    def _should_use_remote_training(self) -> bool:
        """Check if remote GPU training should be used."""
        if self.compute_orchestrator is None:
            return False
        
        try:
            from utils.compute_orchestrator import TaskType
            return self.compute_orchestrator.should_use_remote_compute(TaskType.TRAINING)
        except Exception as e:
            logger.warning(f"Could not check remote compute status: {e}")
            return False
    
    def _get_remote_compute_config(self) -> Dict[str, Any]:
        """Get remote compute URL and token."""
        url = os.environ.get("REMOTE_COMPUTE_URL", "https://gpuserv-compute.croptech.ai")
        token = os.environ.get("REMOTE_COMPUTE_TOKEN", "01d2f3bd9aa0a7a41abefb4df1f4d0c743ec6637145992ceb67f65d12789e71d")
        return {"url": url, "token": token}
    
    def _run_remote_training(self, symbol: str, df: 'pd.DataFrame', config: dict, 
                            batch_id: Optional[str] = None, gpu_index: int = 0) -> dict:
        """
        Train model on remote GPU server.
        
        Args:
            symbol: Stock symbol
            df: Stock data DataFrame
            config: Training configuration
            batch_id: Optional batch job ID
            gpu_index: Which GPU to use (0=5060 Ti primary, 1=A4500 secondary)
        """
        remote_config = self._get_remote_compute_config()
        url = remote_config["url"]
        token = remote_config["token"]
        
        if not url or not token:
            raise RuntimeError("Remote compute not configured (REMOTE_COMPUTE_URL or REMOTE_COMPUTE_TOKEN missing)")
        
        lookback = config.get('lookback_days', 60)
        forecast_days = config.get('forecast_days', 5)
        epochs = config.get('epochs', 50)
        model_type = config.get('model_type', 'lstm')
        
        close_col = None
        for col in ['close', 'Close', 'adj_close', 'Adj Close']:
            if col in df.columns:
                close_col = col
                break
        
        if close_col is None:
            raise ValueError("No close price column found in data")
        
        model_type_map = {
            'lstm': 'LSTM',
            'gru': 'GRU',
            'bidirectional_lstm': 'BiLSTM',
        }
        remote_model_type = model_type_map.get(model_type, 'LSTM')
        
        df_copy = df.copy()
        if close_col != 'Close':
            df_copy['Close'] = df_copy[close_col]
        
        if 'date' in df_copy.columns:
            df_copy['Date'] = df_copy['date'].astype(str)
        elif 'Date' not in df_copy.columns:
            df_copy['Date'] = pd.date_range(end=datetime.now(), periods=len(df_copy)).strftime('%Y-%m-%d').tolist()
        
        data_records = df_copy[['Date', 'Close']].to_dict('records')
        
        train_request = {
            "data": data_records,
            "target_column": "Close",
            "sequence_length": lookback,
            "epochs": epochs,
            "batch_size": 32,
            "model_type": remote_model_type,
            "hidden_units": config.get('lstm_units_1', 128),
            "dropout": config.get('dropout_rate', 0.2),
            "gpu_index": gpu_index
        }
        
        start_time = time.time()
        
        logger.info(f"Sending training request to remote GPU server for {symbol} (GPU {gpu_index})")
        
        try:
            with httpx.Client(timeout=600.0) as client:
                response = client.post(
                    f"{url.rstrip('/')}/train",
                    json=train_request,
                    headers={"X-API-Token": token}
                )
                
                if response.status_code != 200:
                    raise RuntimeError(f"Remote training failed: {response.status_code} - {response.text}")
                
                result = response.json()
        except httpx.TimeoutException:
            raise RuntimeError(f"Remote training timed out for {symbol}")
        except Exception as e:
            raise RuntimeError(f"Remote training request failed: {e}")
        
        training_time = time.time() - start_time
        
        if not result.get('success', False):
            raise RuntimeError(f"Remote training failed: {result.get('error', 'Unknown error')}")
        
        last_price = float(df_copy['Close'].iloc[-1])
        
        pred_prices = []
        try:
            predict_request = {
                "data": data_records,
                "model_config_json": result.get('model_config_json', ''),
                "scaler_params": result.get('scaler_params', {}),
                "model_weights": result.get('model_weights', []),
                "days_ahead": forecast_days,
                "monte_carlo_runs": 50,
                "gpu_index": gpu_index
            }
            
            with httpx.Client(timeout=120.0) as client:
                pred_response = client.post(
                    f"{url.rstrip('/')}/predict",
                    json=predict_request,
                    headers={"X-API-Token": token}
                )
                
                if pred_response.status_code == 200:
                    pred_result = pred_response.json()
                    if pred_result.get('success'):
                        pred_prices = pred_result.get('predictions', [])[:forecast_days]
        except Exception as e:
            logger.warning(f"Remote prediction failed, skipping: {e}")
        
        metrics = result.get('metrics', {})
        training_history = result.get('training_history', {})
        training_loss = training_history.get('loss', [None])[-1] if training_history.get('loss') else None
        
        model_id = f"remote_{symbol}_{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        price_history = self._extract_price_history(df_copy)
        indicator_series = self._extract_indicator_series(df_copy)
        
        return {
            'symbol': symbol,
            'task_type': 'lstm_prediction',
            'model_type': model_type,
            'timestamp': datetime.now().isoformat(),
            'current_price': last_price,
            'predictions': pred_prices,
            'forecast_days': forecast_days,
            'lookback_days': lookback,
            'training_epochs': result.get('metrics', {}).get('epochs_trained', epochs),
            'n_estimators': None,
            'training_loss': training_loss,
            'price_change_pct': ((pred_prices[-1] - last_price) / last_price * 100) if pred_prices else None,
            'direction': 'bullish' if pred_prices and pred_prices[-1] > last_price else 'bearish',
            'data_points': len(df),
            'model_id': model_id,
            'training_time_seconds': training_time,
            'remote_gpu': True,
            'gpu_index': gpu_index,
            'remote_metrics': {
                'mse': metrics.get('mse'),
                'mae': metrics.get('mae'),
                'training_time_server': result.get('training_time_seconds')
            },
            'price_history': price_history,
            'indicator_series': indicator_series
        }
    
    def _fetch_stock_data(self, symbol: str, config: dict) -> 'pd.DataFrame':
        source = config.get('data_source', 'kaggle')
        
        if source == 'csv':
            csv_file_path = config.get('csv_file_path')
            if csv_file_path and os.path.exists(csv_file_path):
                try:
                    df = pd.read_csv(csv_file_path)
                    
                    symbol_col = None
                    for col in ['symbol', 'Symbol', 'ticker', 'Ticker', 'SYMBOL', 'TICKER']:
                        if col in df.columns:
                            symbol_col = col
                            break
                    
                    if symbol_col and symbol != 'CSV_DATA':
                        df = df[df[symbol_col].str.upper() == symbol.upper()]
                    
                    col_mapping = {}
                    for std_col, variants in [
                        ('date', ['date', 'Date', 'DATE', 'timestamp', 'Timestamp']),
                        ('open', ['open', 'Open', 'OPEN']),
                        ('high', ['high', 'High', 'HIGH']),
                        ('low', ['low', 'Low', 'LOW']),
                        ('close', ['close', 'Close', 'CLOSE', 'adj_close', 'Adj Close']),
                        ('volume', ['volume', 'Volume', 'VOLUME'])
                    ]:
                        for variant in variants:
                            if variant in df.columns:
                                col_mapping[variant] = std_col
                                break
                    
                    if col_mapping:
                        df = df.rename(columns=col_mapping)
                    
                    if 'date' in df.columns:
                        df['date'] = pd.to_datetime(df['date'])
                        df = df.sort_values('date')
                    
                    if not df.empty:
                        logger.info(f"Loaded {len(df)} rows from CSV for {symbol}")
                        return df
                except Exception as e:
                    logger.warning(f"CSV read failed for {symbol}: {e}")
            else:
                logger.warning(f"CSV file not found: {csv_file_path}")
        
        if source == 'kaggle':
            try:
                from utils.kaggle_fetcher import KaggleFetcher
                fetcher = KaggleFetcher()
                
                dataset = config.get('kaggle_dataset', 'sp100')
                if dataset == 'sp100':
                    df = fetcher.get_sp100_stock(symbol)
                elif dataset == 'nasdaq':
                    df = fetcher.get_nasdaq_stock(symbol)
                elif dataset == 'maang':
                    df = fetcher.get_maang_stock(symbol)
                else:
                    df = fetcher.get_sp100_stock(symbol)
                
                if df is not None and not df.empty:
                    return df
            except Exception as e:
                logger.warning(f"Kaggle fetch failed for {symbol}: {e}")
        
        if source == 'alphavantage' or source == 'kaggle':
            try:
                from utils.alphavantage_fetcher import AlphaVantageFetcher
                fetcher = AlphaVantageFetcher()
                df = fetcher.get_daily_data(symbol)
                if df is not None and not df.empty:
                    return df
            except Exception as e:
                logger.warning(f"Alpha Vantage fetch failed for {symbol}: {e}")
        
        # Fallback: use unified price_provider (tries Kaggle, Yahoo, yfinance)
        try:
            provider = get_price_provider()
            df, result = provider.get_price_data(symbol, validate=True, min_rows=MIN_ROWS_REQUIRED)
            if df is not None and not df.empty:
                logger.info(f"Loaded {len(df)} rows from price_provider for {symbol}")
                return df
            else:
                logger.warning(f"price_provider validation failed for {symbol}: {result.errors}")
        except Exception as e:
            logger.warning(f"price_provider fetch failed for {symbol}: {e}")
        
        raise ValueError(f"Could not fetch valid OHLCV data for {symbol} from any source")
    
    def _run_lstm_prediction(self, symbol: str, df: 'pd.DataFrame', config: dict, 
                               batch_id: Optional[str] = None, gpu_index: int = 0) -> dict:
        model_type = config.get('model_type', 'lstm')
        lookback = config.get('lookback_days', 60)
        resolved_backend = config.get('_resolved_backend', 'auto')
        
        from utils.ohlcv_validator import pick_close_column
        validation = validate_ohlcv(df, min_rows=max(MIN_ROWS_REQUIRED, lookback + 10))
        if not validation.is_valid:
            error_msg = f"Invalid OHLCV data for {symbol}: {'; '.join(validation.errors)}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        neural_network_models = ['lstm', 'gru', 'bidirectional_lstm']
        
        use_remote = False
        if resolved_backend == 'gpu_server':
            use_remote = True
        elif resolved_backend == 'thor_jetson':
            use_remote = True
        else:
            if model_type in neural_network_models:
                use_remote = self._should_use_remote_training()
        
        if use_remote and model_type in neural_network_models:
            logger.info(f"Using remote GPU training for {symbol} ({model_type}, backend: {resolved_backend})")
            try:
                return self._run_remote_training(symbol, df, config, batch_id=batch_id, gpu_index=gpu_index)
            except Exception as e:
                logger.warning(f"Remote training failed for {symbol}: {e}, falling back to local")
                if resolved_backend == 'gpu_server':
                    raise
        
        self._lazy_load_ml_components()
        
        if self.trainer is None:
            raise RuntimeError("ModelTrainer not available")
        
        forecast_days = config.get('forecast_days', 5)
        epochs = config.get('epochs', 50)
        n_estimators = config.get('n_estimators', 100)
        
        # Use robust close column detection
        close_col = pick_close_column(df)
        
        if close_col is None:
            raise ValueError(f"No close price column found in data. Columns: {list(df.columns)}")
        
        if close_col != 'close':
            df = df.rename(columns={close_col: 'close'})
        
        train_config = {
            'model_type': model_type,
            'lookback': lookback,
            'epochs': epochs,
            'batch_size': 32,
            'lstm_units_1': 128,
            'lstm_units_2': 64,
            'dropout_rate': 0.2,
            'n_estimators': n_estimators
        }
        
        start_time = time.time()
        
        if model_type == 'xgboost':
            result = self.trainer.train_xgboost_model(df, train_config)
        elif model_type == 'random_forest':
            result = self.trainer.train_random_forest_model(df, train_config)
        elif model_type == 'ensemble':
            result = self.trainer.train_ensemble_model(df, train_config)
        else:
            result = self.trainer.train_model(df, train_config)
        
        training_time = time.time() - start_time
        
        if not result.get('success', False):
            raise RuntimeError(f"Training failed: {result.get('error', 'Unknown error')}")
        
        model = result['model']
        scaler = self.trainer.scaler
        history = result.get('history', {})
        
        model_id = self.trainer.save_to_registry(
            symbol=symbol,
            model=model,
            config=train_config,
            result=result,
            training_time=training_time,
            source='batch',
            batch_job_id=batch_id
        )
        logger.info(f"Saved model to registry: {model_id}")
        
        last_price = float(df['close'].iloc[-1])
        pred_prices = []
        
        if model_type in ['xgboost', 'random_forest']:
            try:
                import numpy as np
                close_data = df['close'].values
                scaled_close = scaler.transform(close_data.reshape(-1, 1))
                
                last_sequence = scaled_close[-lookback:].flatten()
                
                for _ in range(forecast_days):
                    pred_scaled = model.predict(last_sequence.reshape(1, -1))[0]
                    pred_price = scaler.inverse_transform([[pred_scaled]])[0][0]
                    pred_prices.append(float(pred_price))
                    last_sequence = np.append(last_sequence[1:], pred_scaled)
            except Exception as e:
                logger.warning(f"Prediction failed for {model_type}: {e}")
                pred_prices = []
        elif model_type == 'ensemble':
            try:
                import numpy as np
                close_data = df['close'].values
                scaled_close = scaler.transform(close_data.reshape(-1, 1))
                last_sequence = scaled_close[-lookback:].flatten()
                
                lstm_model = model.get('lstm') if isinstance(model, dict) else None
                xgb_model = model.get('xgboost') if isinstance(model, dict) else None
                
                for _ in range(forecast_days):
                    preds = []
                    if xgb_model:
                        xgb_pred = xgb_model.predict(last_sequence.reshape(1, -1))[0]
                        preds.append(xgb_pred)
                    if lstm_model:
                        lstm_input = last_sequence.reshape(1, lookback, 1)
                        lstm_pred = lstm_model.predict(lstm_input, verbose=0)[0][0]
                        preds.append(lstm_pred)
                    
                    if preds:
                        pred_scaled = sum(preds) / len(preds)
                        pred_price = scaler.inverse_transform([[pred_scaled]])[0][0]
                        pred_prices.append(float(pred_price))
                        last_sequence = np.append(last_sequence[1:], pred_scaled)
            except Exception as e:
                logger.warning(f"Ensemble prediction failed: {e}")
                pred_prices = []
        else:
            if self.predictor is None:
                from utils.predictor import StockPredictor
                self.predictor = StockPredictor()
            
            predict_result = self.predictor.predict(
                model=model,
                df=df,
                config={'lookback': lookback},
                scaler=scaler,
                days_ahead=forecast_days
            )
            
            if isinstance(predict_result, dict) and 'predictions' in predict_result:
                pred_prices = [float(p) for p in predict_result['predictions'][-forecast_days:]]
            elif hasattr(predict_result, '__iter__'):
                pred_prices = [float(p) for p in list(predict_result)[-forecast_days:]]
            else:
                pred_prices = []
        
        training_loss = None
        if history and 'loss' in history:
            training_loss = float(history['loss'][-1])
        
        price_history = self._extract_price_history(df)
        indicator_series = self._extract_indicator_series(df)
        
        return {
            'symbol': symbol,
            'task_type': 'lstm_prediction',
            'model_type': model_type,
            'timestamp': datetime.now().isoformat(),
            'current_price': last_price,
            'predictions': pred_prices,
            'forecast_days': forecast_days,
            'lookback_days': lookback,
            'training_epochs': epochs if model_type in ['lstm', 'gru', 'bidirectional_lstm', 'ensemble'] else None,
            'n_estimators': n_estimators if model_type in ['xgboost', 'random_forest', 'ensemble'] else None,
            'training_loss': training_loss,
            'price_change_pct': ((pred_prices[-1] - last_price) / last_price * 100) if pred_prices else None,
            'direction': 'bullish' if pred_prices and pred_prices[-1] > last_price else 'bearish',
            'data_points': len(df),
            'model_id': model_id,
            'training_time_seconds': training_time,
            'price_history': price_history,
            'indicator_series': indicator_series
        }
    
    def _run_agent_analysis(self, symbol: str, df: 'pd.DataFrame', config: dict) -> dict:
        self._lazy_load_agent_components()
        
        if self.agents_orchestrator is None:
            return {
                'symbol': symbol,
                'task_type': 'agent_analysis',
                'timestamp': datetime.now().isoformat(),
                'error': 'TradingAgents orchestrator not available',
                'analysis': None
            }
        
        try:
            analysis_type = config.get('analysis_type', 'quick')
            
            if analysis_type == 'quick':
                result = self.agents_orchestrator.quick_analyze(
                    symbol=symbol,
                    price_data=df
                )
            else:
                run_parallel = analysis_type != 'sequential'
                result = self.agents_orchestrator.analyze(
                    symbol=symbol,
                    price_data=df,
                    run_parallel=run_parallel
                )
            
            result_dict = result.to_dict() if hasattr(result, 'to_dict') else result
            
            summary_parts = []
            
            if hasattr(result, 'final_decision') and result.final_decision:
                decision = result.final_decision
                action_emoji = {'BUY': '🟢', 'SELL': '🔴', 'HOLD': '🟡'}.get(decision.action.upper(), '⚪')
                summary_parts.append(f"{action_emoji} **{decision.action.upper()}** (Confidence: {decision.confidence:.0%})")
                if decision.rationale:
                    summary_parts.append(f"📋 {decision.rationale[:200]}...")
                if decision.risk_approved:
                    summary_parts.append("✅ Risk Approved")
                else:
                    summary_parts.append(f"⚠️ Risk Notes: {decision.risk_notes[:100]}..." if decision.risk_notes else "⚠️ Pending Risk Review")
            
            if hasattr(result, 'analyst_reports') and result.analyst_reports:
                summary_parts.append(f"\n**Analyst Reports:** {len(result.analyst_reports)} agents contributed")
                for report in result.analyst_reports[:2]:
                    if hasattr(report, 'recommendation') and report.recommendation:
                        summary_parts.append(f"• {report.agent_name}: {report.recommendation}")
            
            if hasattr(result, 'bull_reports') and result.bull_reports:
                for report in result.bull_reports[:1]:
                    if hasattr(report, 'key_points') and report.key_points:
                        summary_parts.append(f"\n🐂 **Bull Case:** {report.key_points[0][:100]}...")
            
            if hasattr(result, 'bear_reports') and result.bear_reports:
                for report in result.bear_reports[:1]:
                    if hasattr(report, 'key_points') and report.key_points:
                        summary_parts.append(f"\n🐻 **Bear Case:** {report.key_points[0][:100]}...")
            
            summary = "\n".join(summary_parts) if summary_parts else "Analysis complete"
            
            if is_garbage_output(summary):
                logger.warning(f"Garbage output detected for {symbol} agent analysis")
                return {
                    'symbol': symbol,
                    'task_type': 'agent_analysis',
                    'timestamp': datetime.now().isoformat(),
                    'error': 'Invalid model output - analysis unavailable',
                    'analysis': None,
                    'enabled': False
                }
            
            result_dict = reconcile_final_decision(result_dict)
            
            price_history = self._extract_price_history(df)
            
            return {
                'symbol': symbol,
                'task_type': 'agent_analysis',
                'timestamp': datetime.now().isoformat(),
                'analysis_type': analysis_type,
                'result': result_dict,
                'summary': summary,
                'total_latency_ms': result.total_latency_ms if hasattr(result, 'total_latency_ms') else None,
                'price_history': price_history
            }
        except Exception as e:
            logger.error(f"Agent analysis failed for {symbol}: {e}")
            return {
                'symbol': symbol,
                'task_type': 'agent_analysis',
                'timestamp': datetime.now().isoformat(),
                'error': str(e),
                'analysis': None
            }
    
    def _run_technical_analysis(self, symbol: str, df: 'pd.DataFrame', config: dict) -> dict:
        try:
            from utils.advanced_analysis import StockAnalyzer
            analyzer = StockAnalyzer()
            
            analysis_list = analyzer.generate_market_analysis(df, symbol)
            summary = "\n".join(analysis_list) if isinstance(analysis_list, list) else str(analysis_list)
            
            close_col = None
            for col in ['close', 'Close', 'adj_close', 'Adj Close']:
                if col in df.columns:
                    close_col = col
                    break
            
            import ta
            
            rsi = ta.momentum.RSIIndicator(df[close_col]).rsi().iloc[-1] if close_col else None
            
            macd = ta.trend.MACD(df[close_col])
            macd_line = macd.macd().iloc[-1] if close_col else None
            macd_signal = macd.macd_signal().iloc[-1] if close_col else None
            
            sma_20 = df[close_col].rolling(20).mean().iloc[-1] if close_col else None
            sma_50 = df[close_col].rolling(50).mean().iloc[-1] if close_col else None
            
            current_price = float(df[close_col].iloc[-1]) if close_col else None
            
            price_history = self._extract_price_history(df)
            indicator_series = self._extract_indicator_series(df)
            
            return {
                'symbol': symbol,
                'task_type': 'technical_analysis',
                'timestamp': datetime.now().isoformat(),
                'current_price': current_price,
                'indicators': {
                    'rsi': float(rsi) if rsi else None,
                    'macd': float(macd_line) if macd_line else None,
                    'macd_signal': float(macd_signal) if macd_signal else None,
                    'sma_20': float(sma_20) if sma_20 else None,
                    'sma_50': float(sma_50) if sma_50 else None,
                },
                'summary': summary,
                'data_points': len(df),
                'price_history': price_history,
                'indicator_series': indicator_series
            }
        except Exception as e:
            logger.error(f"Technical analysis failed: {e}")
            return {
                'symbol': symbol,
                'task_type': 'technical_analysis',
                'timestamp': datetime.now().isoformat(),
                'error': str(e)
            }
    
    def _get_fallback_backends(self) -> list:
        """Get ordered list of available backends for fallback.
        
        Note: Only remote backends (gpu_server, thor_jetson) are included.
        Local backends (dgx_local, replit_cpu) are excluded from scheduled batch fallback.
        """
        backends = []
        if self.compute_orchestrator:
            try:
                from utils.compute_orchestrator import ComputeBackend
                for backend in [ComputeBackend.GPU_SERVER, ComputeBackend.THOR_JETSON]:
                    if self.compute_orchestrator.is_backend_available(backend):
                        backends.append(backend.value)
            except Exception as e:
                logger.warning(f"Error getting fallback backends: {e}")
        if not backends:
            backends = ['gpu_server']
        return backends
    
    def _resolve_compute_backend(self, config: dict) -> str:
        """
        Resolve which compute backend to use based on config and fallback chain.
        
        If backend_locked=True, only allowed_backends are considered (no local fallback).
        Fallback order for 'auto': gpu_server -> thor_jetson -> (dgx_local -> replit_cpu only if not locked)
        User's explicit selection is always honored (no fallback).
        """
        backend = config.get('compute_backend', 'auto')
        backend_locked = config.get('backend_locked', False)
        allowed_backends = config.get('allowed_backends', None)
        
        logger.debug(f"Config compute_backend='{backend}', locked={backend_locked}, allowed={allowed_backends}")
        
        if backend_locked and allowed_backends:
            from utils.compute_orchestrator import ComputeBackend
            
            backend_map = {
                'gpu_server': ComputeBackend.GPU_SERVER,
                'thor_jetson': ComputeBackend.THOR_JETSON,
                'dgx_local': ComputeBackend.DGX_LOCAL,
                'replit_cpu': ComputeBackend.REPLIT_CPU,
            }
            
            if self.compute_orchestrator:
                self.compute_orchestrator.reset_health_cache()
                
                for backend_name in allowed_backends:
                    try_backend = backend_map.get(backend_name)
                    if try_backend and self.compute_orchestrator.is_backend_available(try_backend, force_refresh=True):
                        logger.info(f"Locked backend selected: {try_backend.value} (from allowed: {allowed_backends})")
                        return try_backend.value
            
            logger.warning(f"No allowed backends available ({allowed_backends}), using first allowed: {allowed_backends[0]}")
            return allowed_backends[0]
        
        if backend == 'auto':
            if self.compute_orchestrator:
                try:
                    from utils.compute_orchestrator import ComputeBackend
                    
                    self.compute_orchestrator.reset_health_cache()
                    
                    for try_backend in [ComputeBackend.GPU_SERVER, ComputeBackend.THOR_JETSON]:
                        if self.compute_orchestrator.is_backend_available(try_backend, force_refresh=True):
                            logger.info(f"Auto-selected compute backend: {try_backend.value}")
                            return try_backend.value
                except Exception as e:
                    logger.warning(f"Error checking backend availability: {e}")
            return 'gpu_server'
        
        logger.info(f"Using explicitly selected backend: {backend}")
        return backend
    
    def _get_ollama_config_for_backend(self, config: dict) -> dict:
        """Get Ollama URL and model based on config settings."""
        llm_model = config.get('llm_model', 'qwen3:8b')
        vision_model = config.get('vision_model', 'llava:latest')
        
        from tradingagents_integration.llm_backend_manager import OLLAMA_BACKENDS
        
        return {
            'llm_url': OLLAMA_BACKENDS['gpu_serv']['base_url'],
            'llm_model': llm_model,
            'vision_url': OLLAMA_BACKENDS['thor']['base_url'],
            'vision_model': vision_model
        }
    
    def process_job_item(self, item: dict, gpu_index: int = 0) -> dict:
        symbol = item['symbol']
        task_type = item['task_type']
        batch_id = item.get('batch_id')
        config = json.loads(item.get('config_json', '{}') or '{}')
        batch_config = json.loads(item.get('batch_config', '{}') or '{}')
        
        batch_backend = batch_config.get('compute_backend', 'NOT_SET')
        item_backend = config.get('compute_backend', 'NOT_SET')
        logger.debug(f"Backend from batch_config: {batch_backend}, from item config: {item_backend}")
        
        merged_config = {**batch_config, **config}
        
        resolved_backend = self._resolve_compute_backend(merged_config)
        ollama_config = self._get_ollama_config_for_backend(merged_config)
        merged_config['_resolved_backend'] = resolved_backend
        merged_config['_ollama_config'] = ollama_config
        
        logger.info(f"Processing {task_type} for {symbol} (GPU {gpu_index}, backend: {resolved_backend})")
        
        df = self._fetch_stock_data(symbol, merged_config)
        logger.info(f"Fetched {len(df)} data points for {symbol}")
        
        if task_type == 'lstm_prediction':
            return self._run_lstm_prediction(symbol, df, merged_config, batch_id=batch_id, gpu_index=gpu_index)
        elif task_type == 'agent_analysis':
            return self._run_agent_analysis(symbol, df, merged_config)
        elif task_type == 'agent_quick':
            merged_config['analysis_type'] = 'quick'
            return self._run_agent_analysis(symbol, df, merged_config)
        elif task_type == 'agent_debate':
            merged_config['analysis_type'] = 'full'
            return self._run_agent_analysis(symbol, df, merged_config)
        elif task_type == 'technical_analysis':
            return self._run_technical_analysis(symbol, df, merged_config)
        else:
            raise ValueError(f"Unknown task type: {task_type}")
    
    def _get_queued_batch_items(self, max_items: int = 10) -> List[dict]:
        """Get multiple queued items for parallel processing."""
        items = []
        for _ in range(max_items):
            item = BatchJobRepository.get_next_queued_item()
            if item:
                items.append(item)
            else:
                break
        return items
    
    def _process_single_job(self, item: dict, gpu_index: int) -> tuple:
        """Process a single job and return (item_id, result/error, success)."""
        item_id = item['id']
        symbol = item['symbol']
        task_type = item['task_type']
        
        logger.info(f"[GPU {gpu_index}] Starting job: {item_id} ({symbol} - {task_type})")
        
        if not BatchJobRepository.start_job_item(item_id):
            logger.warning(f"Could not start job {item_id} - may have been claimed")
            return (item_id, None, False)
        
        start_time = time.time()
        
        try:
            result = self.process_job_item(item, gpu_index=gpu_index)
            processing_time = time.time() - start_time
            summary = self._generate_summary(result)
            BatchJobRepository.complete_job_item(item_id=item_id, report=result, summary=summary)
            
            self._write_report_artifact(
                item=item,
                result=result,
                success=True,
                processing_time=processing_time
            )
            
            logger.info(f"[GPU {gpu_index}] Completed job: {item_id}")
            
            if self.compute_orchestrator:
                try:
                    recovery_info = self.compute_orchestrator.post_job_recovery_check()
                    if recovery_info.get('recovered'):
                        logger.info(f"Backend recovered to: {recovery_info.get('recovered_backend')}")
                except Exception as recovery_err:
                    logger.debug(f"Post-job recovery check failed: {recovery_err}")
            
            return (item_id, result, True)
        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = f"{type(e).__name__}: {str(e)}"
            logger.error(f"[GPU {gpu_index}] Job {item_id} failed: {error_msg}")
            BatchJobRepository.fail_job_item(item_id, error_msg)
            
            self._write_report_artifact(
                item=item,
                result=None,
                success=False,
                error_message=error_msg,
                processing_time=processing_time
            )
            
            return (item_id, error_msg, False)
    
    def _process_jobs_parallel(self, items: List[dict]) -> List[tuple]:
        """
        Process multiple jobs in parallel across available GPUs.
        For 3+ jobs, distributes across both GPUs using ThreadPoolExecutor.
        """
        if not items:
            return []
        
        if self.compute_orchestrator:
            try:
                gpu_assignments = self.compute_orchestrator.get_gpus_for_parallel_batch(len(items))
                logger.info(f"GPU assignments for {len(items)} jobs: {gpu_assignments}")
            except Exception as e:
                logger.warning(f"Failed to get GPU assignments: {e}, using GPU 0")
                gpu_assignments = [0] * len(items)
        else:
            gpu_assignments = [0] * len(items)
        
        results = []
        max_workers = min(len(items), 2)
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for item, gpu_idx in zip(items, gpu_assignments):
                future = executor.submit(self._process_single_job, item, gpu_idx)
                futures[future] = item['id']
            
            for future in as_completed(futures):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    item_id = futures[future]
                    logger.error(f"Parallel job {item_id} raised exception: {e}")
                    results.append((item_id, str(e), False))
        
        return results
    
    def _process_single_backend_job(self, backend: str):
        """
        Process a single job for a specific backend.
        Called by backend worker threads.
        Includes fallback retry logic across configured backends.
        """
        item = BatchJobRepository.get_next_queued_item_for_backend(backend)
        
        if not item:
            return False
        
        item_id = item['id']
        symbol = item['symbol']
        task_type = item['task_type']
        
        logger.info(f"[{backend}] Starting job: {item_id} ({symbol} - {task_type})")
        
        if not BatchJobRepository.start_job_item(item_id):
            logger.warning(f"[{backend}] Could not start job {item_id} - may have been claimed by another worker")
            return True
        
        gpu_index = 0
        if self.compute_orchestrator and self._should_use_remote_training():
            try:
                gpu_index = self.compute_orchestrator.select_gpu_for_training()
            except Exception:
                pass
        
        start_time = time.time()
        
        result = None
        last_error = None
        fallback_backends = self._get_fallback_backends()
        
        original_config_json = item.get('config_json', '{}') or '{}'
        
        for backend_idx, try_backend in enumerate(fallback_backends):
            try:
                if backend_idx > 0:
                    logger.info(f"[{backend}] Retrying job {item_id} with fallback backend: {try_backend}")
                    working_config = json.loads(original_config_json)
                    working_config['compute_backend'] = try_backend
                    item['config_json'] = json.dumps(working_config)
                
                result = self.process_job_item(item, gpu_index=gpu_index)
                break
            except Exception as e:
                last_error = e
                error_msg = f"{type(e).__name__}: {str(e)}"
                if backend_idx < len(fallback_backends) - 1:
                    logger.warning(f"[{backend}] Job {item_id} failed on {try_backend}, trying next backend: {error_msg}")
                else:
                    logger.error(f"[{backend}] Job {item_id} failed on all backends: {error_msg}")
        
        item['config_json'] = original_config_json
        
        if result is not None:
            processing_time = time.time() - start_time
            
            if not BatchJobRepository.is_item_still_active(item_id):
                logger.warning(f"[{backend}] Job {item_id} was cancelled during processing, discarding results")
            else:
                summary = self._generate_summary(result)
                
                with self.status_lock:
                    BatchJobRepository.complete_job_item(
                        item_id=item_id,
                        report=result,
                        summary=summary
                    )
                
                self._write_report_artifact(
                    item=item,
                    result=result,
                    success=True,
                    processing_time=processing_time
                )
                
                logger.info(f"[{backend}] Completed job: {item_id} in {processing_time:.1f}s")
        else:
            processing_time = time.time() - start_time
            error_msg = f"{type(last_error).__name__}: {str(last_error)}" if last_error else "Unknown error"
            current_attempts = BatchJobRepository.get_item_attempts(item_id)
            
            if current_attempts < self.max_attempts:
                logger.warning(f"[{backend}] Job {item_id} failed (attempt {current_attempts}/{self.max_attempts}), will retry: {error_msg}")
                with self.status_lock:
                    BatchJobRepository.requeue_for_retry(item_id)
            else:
                logger.error(f"[{backend}] Job {item_id} failed after {current_attempts} attempts: {error_msg}")
                with self.status_lock:
                    BatchJobRepository.fail_job_item(item_id, error_msg)
                
                self._write_report_artifact(
                    item=item,
                    result=None,
                    success=False,
                    error_message=error_msg,
                    processing_time=processing_time
                )
        
        return True
    
    def _backend_worker_loop(self, backend: str):
        """
        Dedicated worker loop for a specific backend.
        Runs in its own thread and only processes jobs for this backend.
        """
        logger.info(f"[{backend}] Backend worker thread started")
        
        while self.running:
            try:
                processed = self._process_single_backend_job(backend)
                
                if processed:
                    time.sleep(1)
                else:
                    time.sleep(self.poll_interval)
                    
            except Exception as e:
                logger.error(f"[{backend}] Worker error: {e}")
                logger.error(traceback.format_exc())
                time.sleep(self.poll_interval)
        
        logger.info(f"[{backend}] Backend worker thread stopped")
    
    def run(self):
        logger.info(f"Batch worker started. Poll interval: {self.poll_interval}s, Parallel mode: {self.parallel_mode}")
        init_database()
        
        if self.parallel_mode:
            for backend in self.PARALLEL_BACKENDS:
                thread = threading.Thread(
                    target=self._backend_worker_loop,
                    args=(backend,),
                    name=f"BackendWorker-{backend}",
                    daemon=True
                )
                self.backend_threads[backend] = thread
                thread.start()
                logger.info(f"Started backend worker thread for: {backend}")
            
            while self.running:
                try:
                    self._maybe_run_cache_cleanup()
                    self._check_scheduled_batches()
                    
                    item = BatchJobRepository.get_next_queued_item_for_backend('auto')
                    if not item:
                        item = BatchJobRepository.get_next_queued_item_for_backend('dgx_local')
                    
                    if item:
                        item_id = item['id']
                        symbol = item['symbol']
                        task_type = item['task_type']
                        
                        logger.info(f"[main] Starting job: {item_id} ({symbol} - {task_type})")
                        
                        if not BatchJobRepository.start_job_item(item_id):
                            logger.warning(f"[main] Could not start job {item_id} - may have been claimed by another worker")
                            continue
                        
                        gpu_index = 0
                        start_time = time.time()
                        
                        result = None
                        last_error = None
                        fallback_backends = self._get_fallback_backends()
                        
                        for backend_idx, backend in enumerate(fallback_backends):
                            try:
                                if backend_idx > 0:
                                    logger.info(f"[main] Retrying job {item_id} with fallback backend: {backend}")
                                    item_config = json.loads(item.get('config_json', '{}') or '{}')
                                    item_config['compute_backend'] = backend
                                    item['config_json'] = json.dumps(item_config)
                                
                                result = self.process_job_item(item, gpu_index=gpu_index)
                                break
                            except Exception as e:
                                last_error = e
                                error_msg = f"{type(e).__name__}: {str(e)}"
                                if backend_idx < len(fallback_backends) - 1:
                                    logger.warning(f"[main] Job {item_id} failed on {backend}, trying next backend: {error_msg}")
                                else:
                                    logger.error(f"[main] Job {item_id} failed on all backends: {error_msg}")
                        
                        if result is not None:
                            processing_time = time.time() - start_time
                            
                            if not BatchJobRepository.is_item_still_active(item_id):
                                logger.warning(f"[main] Job {item_id} was cancelled during processing, discarding results")
                            else:
                                summary = self._generate_summary(result)
                                
                                with self.status_lock:
                                    BatchJobRepository.complete_job_item(
                                        item_id=item_id,
                                        report=result,
                                        summary=summary
                                    )
                                
                                self._write_report_artifact(
                                    item=item,
                                    result=result,
                                    success=True,
                                    processing_time=processing_time
                                )
                                
                                logger.info(f"[main] Completed job: {item_id}")
                        else:
                            processing_time = time.time() - start_time
                            error_msg = f"{type(last_error).__name__}: {str(last_error)}" if last_error else "Unknown error"
                            current_attempts = BatchJobRepository.get_item_attempts(item_id)
                            
                            if current_attempts < self.max_attempts:
                                logger.warning(f"[main] Job {item_id} failed (attempt {current_attempts}/{self.max_attempts}), will retry: {error_msg}")
                                with self.status_lock:
                                    BatchJobRepository.requeue_for_retry(item_id)
                            else:
                                logger.error(f"[main] Job {item_id} failed after {current_attempts} attempts: {error_msg}")
                                logger.error(traceback.format_exc())
                                with self.status_lock:
                                    BatchJobRepository.fail_job_item(item_id, error_msg)
                                
                                self._write_report_artifact(
                                    item=item,
                                    result=None,
                                    success=False,
                                    error_message=error_msg,
                                    processing_time=processing_time
                                )
                        
                        time.sleep(1)
                    else:
                        logger.debug("[main] No auto/dgx_local jobs. Sleeping...")
                        time.sleep(self.poll_interval)
                        
                except KeyboardInterrupt:
                    logger.info("Shutdown signal received")
                    self.running = False
                except Exception as e:
                    logger.error(f"[main] Worker error: {e}")
                    logger.error(traceback.format_exc())
                    time.sleep(self.poll_interval)
            
            for backend, thread in self.backend_threads.items():
                logger.info(f"Waiting for {backend} worker to finish...")
                thread.join(timeout=5)
        
        else:
            while self.running:
                try:
                    self._maybe_run_cache_cleanup()
                    
                    self._check_scheduled_batches()
                    
                    item = BatchJobRepository.get_next_queued_item()
                    
                    if item:
                        item_id = item['id']
                        symbol = item['symbol']
                        task_type = item['task_type']
                        
                        logger.info(f"Starting job: {item_id} ({symbol} - {task_type})")
                        
                        if not BatchJobRepository.start_job_item(item_id):
                            logger.warning(f"Could not start job {item_id} - may have been claimed by another worker")
                            continue
                        
                        gpu_index = 0
                        if self.compute_orchestrator and self._should_use_remote_training():
                            try:
                                gpu_index = self.compute_orchestrator.select_gpu_for_training()
                            except Exception:
                                pass
                        
                        start_time = time.time()
                        
                        result = None
                        last_error = None
                        fallback_backends = self._get_fallback_backends()
                        
                        for backend_idx, backend in enumerate(fallback_backends):
                            try:
                                if backend_idx > 0:
                                    logger.info(f"Retrying job {item_id} with fallback backend: {backend}")
                                    item_config = json.loads(item.get('config_json', '{}') or '{}')
                                    item_config['compute_backend'] = backend
                                    item['config_json'] = json.dumps(item_config)
                                
                                result = self.process_job_item(item, gpu_index=gpu_index)
                                break
                            except Exception as e:
                                last_error = e
                                error_msg = f"{type(e).__name__}: {str(e)}"
                                if backend_idx < len(fallback_backends) - 1:
                                    logger.warning(f"Job {item_id} failed on {backend}, trying next backend: {error_msg}")
                                else:
                                    logger.error(f"Job {item_id} failed on all backends: {error_msg}")
                        
                        if result is not None:
                            processing_time = time.time() - start_time
                            
                            if not BatchJobRepository.is_item_still_active(item_id):
                                logger.warning(f"Job {item_id} was cancelled during processing (batch ended early), discarding results")
                            else:
                                summary = self._generate_summary(result)
                                
                                BatchJobRepository.complete_job_item(
                                    item_id=item_id,
                                    report=result,
                                    summary=summary
                                )
                                
                                self._write_report_artifact(
                                    item=item,
                                    result=result,
                                    success=True,
                                    processing_time=processing_time
                                )
                                
                                logger.info(f"Completed job: {item_id}")
                        else:
                            processing_time = time.time() - start_time
                            error_msg = f"{type(last_error).__name__}: {str(last_error)}" if last_error else "Unknown error"
                            current_attempts = BatchJobRepository.get_item_attempts(item_id)
                            
                            if current_attempts < self.max_attempts:
                                logger.warning(f"Job {item_id} failed (attempt {current_attempts}/{self.max_attempts}), will retry: {error_msg}")
                                BatchJobRepository.requeue_for_retry(item_id)
                            else:
                                logger.error(f"Job {item_id} failed after {current_attempts} attempts: {error_msg}")
                                logger.error(traceback.format_exc())
                                BatchJobRepository.fail_job_item(item_id, error_msg)
                                
                                self._write_report_artifact(
                                    item=item,
                                    result=None,
                                    success=False,
                                    error_message=error_msg,
                                    processing_time=processing_time
                                )
                        
                        time.sleep(1)
                    else:
                        logger.debug("No queued jobs. Sleeping...")
                        time.sleep(self.poll_interval)
                        
                except KeyboardInterrupt:
                    logger.info("Shutdown signal received")
                    self.running = False
                except Exception as e:
                    logger.error(f"Worker error: {e}")
                    logger.error(traceback.format_exc())
                    time.sleep(self.poll_interval)
        
        logger.info("Batch worker stopped")
    
    def _generate_summary(self, result: dict) -> str:
        task_type = result.get('task_type', '')
        symbol = result.get('symbol', 'Unknown')
        
        if task_type == 'lstm_prediction':
            direction = result.get('direction', 'neutral')
            change_pct = result.get('price_change_pct', 0)
            return f"{symbol}: {direction.upper()} ({change_pct:+.2f}% predicted)"
        
        elif task_type == 'technical_analysis':
            rsi = result.get('indicators', {}).get('rsi')
            if rsi:
                if rsi > 70:
                    signal = 'OVERBOUGHT'
                elif rsi < 30:
                    signal = 'OVERSOLD'
                else:
                    signal = 'NEUTRAL'
                return f"{symbol}: RSI {rsi:.1f} ({signal})"
            return f"{symbol}: Technical analysis complete"
        
        elif task_type == 'agent_analysis':
            if result.get('error'):
                return f"{symbol}: Analysis failed - {result.get('error', 'unknown error')[:50]}"
            return f"{symbol}: AI analysis complete"
        
        return f"{symbol}: {task_type} complete"


def main():
    parser = argparse.ArgumentParser(description='Batch ML/AI Analysis Worker')
    parser.add_argument('--poll-interval', type=int, default=30,
                        help='Seconds between polling for new jobs (default: 30)')
    parser.add_argument('--max-attempts', type=int, default=3,
                        help='Max retry attempts before marking job as failed (default: 3)')
    parser.add_argument('--once', action='store_true',
                        help='Process one job and exit (for testing)')
    
    args = parser.parse_args()
    
    worker = BatchWorker(poll_interval=args.poll_interval, max_attempts=args.max_attempts)
    
    if args.once:
        item = BatchJobRepository.get_next_queued_item()
        if item:
            BatchJobRepository.start_job_item(item['id'])
            try:
                result = worker.process_job_item(item)
                summary = worker._generate_summary(result)
                BatchJobRepository.complete_job_item(item['id'], result, summary)
                print(f"Completed: {summary}")
            except Exception as e:
                BatchJobRepository.fail_job_item(item['id'], str(e))
                print(f"Failed: {e}")
        else:
            print("No queued jobs")
    else:
        worker.run()


if __name__ == '__main__':
    main()
