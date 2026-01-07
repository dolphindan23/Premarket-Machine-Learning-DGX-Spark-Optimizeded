"""
API Job Processor - Background worker for processing API-submitted jobs.
Polls api_jobs table and executes predictions/analysis using existing infrastructure.
"""

import os
import sys
import time
import logging
from datetime import datetime
from typing import Dict, Any, Optional

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.db import APIJobRepository, JobStatus, JobType, AnalysisCache

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class APIJobProcessor:
    """Processes jobs submitted via the API."""
    
    def __init__(self):
        self.trainer = None
        self.predictor = None
        self.agents_orchestrator = None
        self.compute_orchestrator = None
        self._init_compute()
    
    def _init_compute(self):
        """Initialize compute orchestrator."""
        try:
            from utils.compute_orchestrator import get_orchestrator
            self.compute_orchestrator = get_orchestrator()
            logger.info(f"Compute orchestrator: {self.compute_orchestrator.environment}")
        except Exception as e:
            logger.warning(f"Could not load ComputeOrchestrator: {e}")
    
    def _lazy_load_ml(self):
        """Lazy load ML components."""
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
    
    def _lazy_load_agents(self):
        """Lazy load TradingAgents components."""
        if self.agents_orchestrator is None:
            try:
                from tradingagents_integration.orchestrator import TradingAgentsOrchestrator
                self.agents_orchestrator = TradingAgentsOrchestrator()
                logger.info("Loaded TradingAgentsOrchestrator")
            except Exception as e:
                logger.warning(f"Could not load TradingAgentsOrchestrator: {e}")
    
    def _fetch_stock_data(self, symbol: str) -> Optional[pd.DataFrame]:
        """Fetch stock data for a symbol."""
        try:
            from utils.kaggle_fetcher import KaggleFetcher
            fetcher = KaggleFetcher()
            df = fetcher.get_sp100_stock(symbol)
            if df is not None and not df.empty:
                return df
        except Exception as e:
            logger.warning(f"Kaggle fetch failed for {symbol}: {e}")
        
        try:
            from utils.alphavantage_fetcher import AlphaVantageFetcher
            fetcher = AlphaVantageFetcher()
            df = fetcher.get_daily_data(symbol)
            if df is not None and not df.empty:
                return df
        except Exception as e:
            logger.warning(f"Alpha Vantage fetch failed for {symbol}: {e}")
        
        return None
    
    def _should_use_remote(self) -> bool:
        """Check if remote compute should be used."""
        if self.compute_orchestrator is None:
            return False
        try:
            from utils.compute_orchestrator import TaskType
            return self.compute_orchestrator.should_use_remote_compute(TaskType.TRAINING)
        except Exception:
            return False
    
    def _run_prediction(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """Run a prediction job."""
        symbol = job['symbol']
        config = job.get('config', {})
        mode = job.get('mode', 'quick')
        
        logger.info(f"Running prediction for {symbol} (mode={mode})")
        
        df = self._fetch_stock_data(symbol)
        if df is None or df.empty:
            raise ValueError(f"Could not fetch data for {symbol}")
        
        self._lazy_load_ml()
        
        if self.trainer is None:
            raise RuntimeError("ML Trainer not available")
        
        model_type = config.get('model_type')
        if not model_type:
            raise ValueError("model_type is required in job config but was not provided")
        forecast_days = config.get('forecast_days', 5)
        lookback = 60 if mode == 'quick' else 90
        epochs = 30 if mode == 'quick' else 50
        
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
            'dropout_rate': 0.2
        }
        
        start_time = time.time()
        
        if model_type == 'xgboost':
            result = self.trainer.train_xgboost_model(df, train_config)
        elif model_type == 'random_forest':
            result = self.trainer.train_random_forest_model(df, train_config)
        else:
            result = self.trainer.train_model(df, train_config)
        
        training_time = time.time() - start_time
        
        if not result.get('success', False):
            raise RuntimeError(f"Training failed: {result.get('error', 'Unknown error')}")
        
        model = result['model']
        scaler = self.trainer.scaler
        
        model_id = self.trainer.save_to_registry(
            symbol=symbol,
            model=model,
            config=train_config,
            result=result,
            training_time=training_time,
            source='api',
            batch_job_id=job['id']
        )
        
        last_price = float(df['close'].iloc[-1])
        pred_prices = []
        
        if self.predictor:
            predict_result = self.predictor.predict(
                model=model,
                df=df,
                config={'lookback': lookback},
                scaler=scaler,
                days_ahead=forecast_days
            )
            
            if isinstance(predict_result, dict) and 'predictions' in predict_result:
                pred_prices = [float(p) for p in predict_result['predictions'][-forecast_days:]]
        
        return {
            'symbol': symbol,
            'current_price': last_price,
            'predictions': pred_prices,
            'forecast_days': forecast_days,
            'model_type': model_type,
            'model_id': model_id,
            'training_time_seconds': training_time,
            'data_points': len(df),
            'direction': 'bullish' if pred_prices and pred_prices[-1] > last_price else 'bearish',
            'price_change_pct': ((pred_prices[-1] - last_price) / last_price * 100) if pred_prices else None,
            'timestamp': datetime.utcnow().isoformat()
        }
    
    def _run_agent_analysis(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """Run an AI agent analysis job with result normalization and caching."""
        from utils.result_normalizer import normalize_agent_result
        
        symbol = job['symbol']
        mode = job.get('mode', 'quick')
        config = job.get('config', {})
        skip_cache = config.get('skip_cache', False)
        
        logger.info(f"Running agent analysis for {symbol} (mode={mode})")
        
        df = self._fetch_stock_data(symbol)
        if df is None or df.empty:
            raise ValueError(f"Could not fetch data for {symbol}")
        
        as_of = None
        if hasattr(df, 'index') and len(df.index) > 0:
            last_date = df.index[-1]
            if hasattr(last_date, 'strftime'):
                as_of = last_date.strftime('%Y-%m-%d')
        
        self._lazy_load_agents()
        
        if self.agents_orchestrator is None:
            raw_result = {
                'symbol': symbol,
                'error': 'TradingAgents orchestrator not available',
                'summary': 'Analysis engine unavailable',
                'action': 'hold',
                'confidence': 0.0
            }
            return normalize_agent_result(
                raw_result,
                ticker=symbol,
                mode=mode,
                engine='unavailable',
                as_of=as_of
            )
        
        try:
            if mode == 'quick':
                result = self.agents_orchestrator.quick_analyze(
                    symbol=symbol,
                    price_data=df
                )
            else:
                result = self.agents_orchestrator.analyze(
                    symbol=symbol,
                    price_data=df,
                    run_parallel=True
                )
            
            raw_result = result.to_dict() if hasattr(result, 'to_dict') else result
            
            if hasattr(result, 'final_decision') and result.final_decision:
                decision = result.final_decision
                if hasattr(decision, 'action'):
                    raw_result['action'] = decision.action
                if hasattr(decision, 'confidence'):
                    raw_result['confidence'] = decision.confidence
                if hasattr(decision, 'rationale'):
                    raw_result['summary'] = decision.rationale
            
            normalized = normalize_agent_result(
                raw_result,
                ticker=symbol,
                mode=mode,
                engine='multi_agent_orchestrator',
                as_of=as_of
            )
            
            if not skip_cache:
                AnalysisCache.set_cached(
                    ticker=symbol,
                    mode=mode,
                    result=normalized
                )
                logger.info(f"Cached analysis result for {symbol} ({mode})")
            else:
                logger.info(f"Skipping cache for {symbol} ({mode}) as requested")
            
            return normalized
            
        except Exception as e:
            logger.error(f"Agent analysis failed for {symbol}: {e}")
            error_result = {
                'error': str(e),
                'summary': f"Analysis failed: {str(e)[:100]}",
                'action': 'hold',
                'confidence': 0.0
            }
            return normalize_agent_result(
                error_result,
                ticker=symbol,
                mode=mode,
                engine='error',
                as_of=as_of
            )
    
    def process_job(self, job: Dict[str, Any]) -> bool:
        """Process a single job."""
        job_id = job['id']
        job_type = job['job_type']
        
        logger.info(f"Processing job {job_id} (type={job_type})")
        
        APIJobRepository.update_job_status(job_id, JobStatus.PROCESSING.value)
        
        try:
            if job_type == JobType.PREDICT.value:
                result = self._run_prediction(job)
            elif job_type == JobType.AGENT_ANALYZE.value:
                result = self._run_agent_analysis(job)
            else:
                raise ValueError(f"Unknown job type: {job_type}")
            
            APIJobRepository.update_job_status(
                job_id, 
                JobStatus.COMPLETED.value,
                result=result
            )
            logger.info(f"Job {job_id} completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Job {job_id} failed: {e}")
            APIJobRepository.update_job_status(
                job_id,
                JobStatus.FAILED.value,
                error_message=str(e)
            )
            return False
    
    def poll_and_process(self, limit: int = 5) -> int:
        """Poll for pending jobs and process them."""
        jobs = APIJobRepository.get_pending_jobs(limit)
        
        if not jobs:
            return 0
        
        logger.info(f"Found {len(jobs)} pending API jobs")
        
        processed = 0
        for job in jobs:
            if self.process_job(job):
                processed += 1
        
        return processed
    
    def run_forever(self, poll_interval: int = 10):
        """Run the processor in a loop."""
        logger.info(f"Starting API job processor (poll interval: {poll_interval}s)")
        
        while True:
            try:
                processed = self.poll_and_process()
                if processed > 0:
                    logger.info(f"Processed {processed} jobs")
            except Exception as e:
                logger.error(f"Error in poll loop: {e}")
            
            time.sleep(poll_interval)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='API Job Processor')
    parser.add_argument('--poll-interval', type=int, default=10, help='Poll interval in seconds')
    parser.add_argument('--once', action='store_true', help='Process once and exit')
    args = parser.parse_args()
    
    processor = APIJobProcessor()
    
    if args.once:
        processed = processor.poll_and_process()
        print(f"Processed {processed} jobs")
    else:
        processor.run_forever(args.poll_interval)


if __name__ == "__main__":
    main()
