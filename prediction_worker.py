#!/usr/bin/env python3
"""
Prediction Worker - Background processor for ML training jobs from the Predictions tab.
Polls the prediction jobs database and executes queued training tasks.
Supports pause/cancel controls via Keras callbacks.
"""

import os
import sys
import time
import json
import logging
import argparse
import traceback
from datetime import datetime
from typing import Dict, Any, Optional

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.prediction_jobs_db import PredictionJobRepository, init_database
from utils.price_provider import get_price_provider

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class PredictionWorker:
    """Background worker for processing prediction training jobs."""
    
    def __init__(self, poll_interval: int = 10):
        self.poll_interval = poll_interval
        self.running = True
        self.trainer = None
        self.price_provider = None
        self._setup_components()
    
    def _setup_components(self):
        """Initialize required components."""
        try:
            from utils.compute_orchestrator import get_orchestrator
            self.orchestrator = get_orchestrator()
            logger.info(f"Compute orchestrator initialized. Environment: {self.orchestrator.environment}")
        except Exception as e:
            logger.warning(f"Could not load ComputeOrchestrator: {e}")
            self.orchestrator = None
        
        try:
            self.price_provider = get_price_provider()
            logger.info("Price provider initialized")
        except Exception as e:
            logger.warning(f"Could not load price provider: {e}")
    
    def _lazy_load_trainer(self):
        """Lazy load the ML trainer."""
        if self.trainer is None:
            try:
                from utils.ml_trainer import ModelTrainer
                self.trainer = ModelTrainer()
                logger.info("ModelTrainer loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load ModelTrainer: {e}")
                return False
        return True
    
    def _fetch_data(self, symbol: str, lookback_days: int = 365) -> Optional[pd.DataFrame]:
        """Fetch historical data for a symbol."""
        try:
            if self.price_provider:
                df = self.price_provider.get_historical_data(symbol, period="2y")
                if df is not None and len(df) > 0:
                    return df
            
            import yfinance as yf
            ticker = yf.Ticker(symbol)
            df = ticker.history(period="2y")
            if df is not None and len(df) > 0:
                df = df.reset_index()
                df.columns = [c.lower() for c in df.columns]
                return df
                
        except Exception as e:
            logger.error(f"Failed to fetch data for {symbol}: {e}")
        
        return None
    
    def process_job(self, job: Dict[str, Any]) -> bool:
        """Process a single training job using ModelTrainer orchestration."""
        job_id = job['id']
        symbol = job['symbol']
        model_type = job['model_type']
        
        try:
            config = json.loads(job.get('config_json', '{}'))
        except:
            config = {}
        
        logger.info(f"Starting job {job_id}: {model_type} for {symbol}")
        PredictionJobRepository.start_job(job_id)
        
        try:
            if not self._lazy_load_trainer():
                raise Exception("Failed to load ML trainer")
            
            df = self._fetch_data(symbol)
            if df is None or len(df) < 100:
                raise Exception(f"Insufficient data for {symbol}: need at least 100 rows")
            
            PredictionJobRepository.add_log(job_id, "info", f"Loaded {len(df)} rows for {symbol}")
            
            from utils.job_callbacks import create_job_callback
            job_callback = create_job_callback(job_id)
            
            training_config = {
                'model_type': model_type,
                'lookback': config.get('lookback', 60),
                'epochs': config.get('epochs', 50),
                'batch_size': config.get('batch_size', 32),
                'lstm_units_1': config.get('lstm_units_1', 128),
                'lstm_units_2': config.get('lstm_units_2', 64),
                'dropout_rate': config.get('dropout_rate', 0.2),
                'learning_rate': config.get('learning_rate', 0.001),
                'ticker': symbol,
                'use_time_weights': config.get('use_time_weights', True),
            }
            
            extra_callbacks = [job_callback] if job_callback else None
            
            result = self.trainer.train_model(
                df=df,
                config=training_config,
                extra_callbacks=extra_callbacks
            )
            
            if job_callback and job_callback.should_stop:
                PredictionJobRepository.cancel_job(job_id)
                logger.info(f"Job {job_id} cancelled by user")
                return True
            
            if result.get('success'):
                model_path = self._save_model(result, job_id, symbol, model_type)
                
                test_score = result.get('test_score', [0, 0])
                if isinstance(test_score, (list, tuple)) and len(test_score) >= 2:
                    test_mse, test_mae = test_score[0], test_score[1]
                else:
                    test_mse, test_mae = test_score, 0
                
                final_result = {
                    'test_mse': test_mse,
                    'test_mae': test_mae,
                    'training_history': result.get('history', {}),
                    'remote_trained': result.get('remote_trained', False),
                }
                
                PredictionJobRepository.complete_job(job_id, final_result, model_path)
                logger.info(f"Job {job_id} completed successfully")
                return True
            else:
                raise Exception(result.get('error', 'Training failed'))
                
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Job {job_id} failed: {error_msg}")
            logger.error(traceback.format_exc())
            PredictionJobRepository.fail_job(job_id, error_msg)
            return False
    
    def _save_model(
        self,
        result: Dict[str, Any],
        job_id: str,
        symbol: str,
        model_type: str
    ) -> Optional[str]:
        """Save trained model to disk."""
        try:
            models_dir = os.path.join(os.path.dirname(__file__), 'models', 'predictions')
            os.makedirs(models_dir, exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            model_path = os.path.join(models_dir, f"{symbol}_{model_type}_{job_id}_{timestamp}.keras")
            
            model = result.get('model')
            if model:
                model.save(model_path)
                logger.info(f"Model saved to {model_path}")
                return model_path
                
        except Exception as e:
            logger.warning(f"Failed to save model: {e}")
        
        return None
    
    def run(self):
        """Main worker loop."""
        logger.info(f"Prediction worker started. Poll interval: {self.poll_interval}s")
        init_database()
        
        while self.running:
            try:
                job = PredictionJobRepository.get_next_queued_job()
                
                if job:
                    self.process_job(job)
                else:
                    time.sleep(self.poll_interval)
                    
            except KeyboardInterrupt:
                logger.info("Shutdown signal received")
                self.running = False
                break
            except Exception as e:
                logger.error(f"Worker error: {e}")
                logger.error(traceback.format_exc())
                time.sleep(self.poll_interval)
        
        logger.info("Prediction worker stopped")
    
    def stop(self):
        """Stop the worker."""
        self.running = False


def main():
    parser = argparse.ArgumentParser(description='Prediction Training Worker')
    parser.add_argument(
        '--poll-interval',
        type=int,
        default=10,
        help='Polling interval in seconds (default: 10)'
    )
    args = parser.parse_args()
    
    # PyTorch GPU confirmation at startup (only in Docker container)
    try:
        import torch
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            logger.info(f"[TORCH] GPU enabled and TF32 optimized: {torch.cuda.get_device_name(0)}")
        else:
            logger.warning("[TORCH] CUDA not available, using CPU")
    except ImportError:
        logger.warning("[TORCH] PyTorch not installed - running without GPU support")
    
    # TensorFlow CPU confirmation (loaded lazily via ml_trainer)
    try:
        from utils.tf_cpu_guard import get_tf_device_info
        tf_info = get_tf_device_info()
        logger.info(f"[TF] CPU-only mode: {tf_info['cpu_only_mode']}, GPUs: {tf_info['gpus']}")
    except Exception as e:
        logger.debug(f"[TF] Device info not available: {e}")
    
    worker = PredictionWorker(poll_interval=args.poll_interval)
    
    try:
        worker.run()
    except KeyboardInterrupt:
        worker.stop()


if __name__ == '__main__':
    main()
