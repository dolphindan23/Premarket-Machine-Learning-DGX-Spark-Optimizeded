#!/usr/bin/env python3
"""
Batch Worker - Background processor for ML/AI analysis jobs.
Polls the batch jobs database and executes queued analysis tasks.
"""

import os
import sys
import time
import json
import logging
import argparse
import traceback
from datetime import datetime

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.batch_jobs_db import BatchJobRepository, init_database

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class BatchWorker:
    
    def __init__(self, poll_interval: int = 30):
        self.poll_interval = poll_interval
        self.running = True
        self.predictor = None
        self.trainer = None
        self.agents_orchestrator = None
        self.compute_orchestrator = None
        self._setup_compute_orchestrator()
    
    def _setup_compute_orchestrator(self):
        """Initialize compute orchestrator for task routing."""
        try:
            from utils.compute_orchestrator import get_orchestrator, TaskType, ComputeBackend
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
        if self.orchestrator is None:
            try:
                from tradingagents_integration.orchestrator import TradingAgentsOrchestrator
                self.orchestrator = TradingAgentsOrchestrator()
                logger.info("Loaded TradingAgentsOrchestrator")
            except Exception as e:
                logger.warning(f"Could not load TradingAgentsOrchestrator: {e}")
    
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
        
        raise ValueError(f"Could not fetch data for {symbol}")
    
    def _run_lstm_prediction(self, symbol: str, df: 'pd.DataFrame', config: dict, batch_id: str = None) -> dict:
        self._lazy_load_ml_components()
        
        if self.trainer is None:
            raise RuntimeError("ModelTrainer not available")
        
        lookback = config.get('lookback_days', 60)
        forecast_days = config.get('forecast_days', 5)
        epochs = config.get('epochs', 50)
        model_type = config.get('model_type', 'lstm')
        n_estimators = config.get('n_estimators', 100)
        
        close_col = None
        for col in ['close', 'Close', 'adj_close', 'Adj Close']:
            if col in df.columns:
                close_col = col
                break
        
        if close_col is None:
            raise ValueError("No close price column found in data")
        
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
            'training_time_seconds': training_time
        }
    
    def _run_pattern_detection(self, symbol: str, df: 'pd.DataFrame', config: dict) -> dict:
        try:
            from utils.pattern_detector import PatternDetector
            detector = PatternDetector()
            
            patterns = detector.detect_patterns(df)
            
            return {
                'symbol': symbol,
                'task_type': 'pattern_detection',
                'timestamp': datetime.now().isoformat(),
                'patterns_found': len(patterns) if patterns else 0,
                'patterns': patterns[:10] if patterns else [],
                'data_points': len(df)
            }
        except Exception as e:
            logger.warning(f"Pattern detection not available: {e}")
            return {
                'symbol': symbol,
                'task_type': 'pattern_detection',
                'timestamp': datetime.now().isoformat(),
                'patterns_found': 0,
                'patterns': [],
                'error': str(e),
                'note': 'YOLOv8 pattern detection not available'
            }
    
    def _run_agent_analysis(self, symbol: str, df: 'pd.DataFrame', config: dict) -> dict:
        self._lazy_load_agent_components()
        
        if self.orchestrator is None:
            return {
                'symbol': symbol,
                'task_type': 'agent_analysis',
                'timestamp': datetime.now().isoformat(),
                'error': 'TradingAgents orchestrator not available',
                'analysis': None
            }
        
        try:
            analysis_type = config.get('analysis_type', 'quick')
            
            result = self.orchestrator.analyze(
                symbol=symbol,
                data=df,
                analysis_type=analysis_type
            )
            
            return {
                'symbol': symbol,
                'task_type': 'agent_analysis',
                'timestamp': datetime.now().isoformat(),
                'analysis_type': analysis_type,
                'result': result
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
            
            summary = analyzer.generate_summary(df)
            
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
                'data_points': len(df)
            }
        except Exception as e:
            logger.error(f"Technical analysis failed: {e}")
            return {
                'symbol': symbol,
                'task_type': 'technical_analysis',
                'timestamp': datetime.now().isoformat(),
                'error': str(e)
            }
    
    def process_job_item(self, item: dict) -> dict:
        symbol = item['symbol']
        task_type = item['task_type']
        batch_id = item.get('batch_id')
        config = json.loads(item.get('config_json', '{}') or '{}')
        batch_config = json.loads(item.get('batch_config', '{}') or '{}')
        
        merged_config = {**batch_config, **config}
        
        logger.info(f"Processing {task_type} for {symbol}")
        
        df = self._fetch_stock_data(symbol, merged_config)
        logger.info(f"Fetched {len(df)} data points for {symbol}")
        
        if task_type == 'lstm_prediction':
            return self._run_lstm_prediction(symbol, df, merged_config, batch_id=batch_id)
        elif task_type == 'pattern_detection':
            return self._run_pattern_detection(symbol, df, merged_config)
        elif task_type == 'agent_analysis':
            return self._run_agent_analysis(symbol, df, merged_config)
        elif task_type == 'technical_analysis':
            return self._run_technical_analysis(symbol, df, merged_config)
        else:
            raise ValueError(f"Unknown task type: {task_type}")
    
    def run(self):
        logger.info(f"Batch worker started. Poll interval: {self.poll_interval}s")
        init_database()
        
        while self.running:
            try:
                item = BatchJobRepository.get_next_queued_item()
                
                if item:
                    item_id = item['id']
                    symbol = item['symbol']
                    task_type = item['task_type']
                    
                    logger.info(f"Starting job: {item_id} ({symbol} - {task_type})")
                    
                    if not BatchJobRepository.start_job_item(item_id):
                        logger.warning(f"Could not start job {item_id} - may have been claimed by another worker")
                        continue
                    
                    try:
                        result = self.process_job_item(item)
                        
                        summary = self._generate_summary(result)
                        
                        BatchJobRepository.complete_job_item(
                            item_id=item_id,
                            report=result,
                            summary=summary
                        )
                        
                        logger.info(f"Completed job: {item_id}")
                        
                    except Exception as e:
                        error_msg = f"{type(e).__name__}: {str(e)}"
                        logger.error(f"Job {item_id} failed: {error_msg}")
                        logger.error(traceback.format_exc())
                        
                        BatchJobRepository.fail_job_item(item_id, error_msg)
                    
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
        
        elif task_type == 'pattern_detection':
            count = result.get('patterns_found', 0)
            return f"{symbol}: {count} pattern(s) detected"
        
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
    parser.add_argument('--once', action='store_true',
                        help='Process one job and exit (for testing)')
    
    args = parser.parse_args()
    
    worker = BatchWorker(poll_interval=args.poll_interval)
    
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
