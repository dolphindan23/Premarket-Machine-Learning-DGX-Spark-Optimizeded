#!/usr/bin/env python3
"""
Batch Worker - Background processor for ML/AI analysis jobs.
Polls the batch jobs database and executes queued analysis tasks.

Resource-Aware Concurrency:
- TRAIN_MAX_CONCURRENCY: Max concurrent training jobs (default 1)
- PREDICT_MAX_CONCURRENCY: Max concurrent prediction jobs (default 4)
- AGENT_MAX_CONCURRENCY: Max concurrent agent/LLM jobs (default 4)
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

TRAIN_MAX_CONCURRENCY = int(os.environ.get('TRAIN_MAX_CONCURRENCY', '1'))
PREDICT_MAX_CONCURRENCY = int(os.environ.get('PREDICT_MAX_CONCURRENCY', '4'))
AGENT_MAX_CONCURRENCY = int(os.environ.get('AGENT_MAX_CONCURRENCY', '4'))

# WORKER_BACKEND is deprecated - single worker handles all job types
# Kept for backwards compatibility logging only
WORKER_BACKEND = (os.environ.get('WORKER_BACKEND') or '').strip().lower()

gpu_training_semaphore = threading.Semaphore(TRAIN_MAX_CONCURRENCY)


def _cleanup_after_job(worker_backend: str = None):
    """
    Memory cleanup between jobs to prevent GPU fragmentation.
    Call this in finally block after each job completes or fails.
    
    Single-container mode: cleans up both PyTorch GPU and TensorFlow CPU state.
    - TF: clear_session() releases Keras state (CPU memory)
    - PyTorch: empty_cache() releases cached GPU allocations
    - Always: gc.collect() for Python objects
    """
    import gc
    gc.collect()
    
    # Always try TF cleanup (CPU memory)
    try:
        from utils.ml_trainer import _tf_module
        if _tf_module is not None:
            _tf_module.keras.backend.clear_session()
            logger.debug("TF clear_session() completed")
    except Exception as e:
        logger.debug(f"TF clear_session() skipped: {e}")
    
    # Always try PyTorch GPU cleanup
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.debug("Torch cuda.empty_cache() completed")
    except Exception as e:
        logger.debug(f"Torch empty_cache() skipped: {e}")


def assert_gpu_available():
    """
    GPU assertion at worker startup.
    
    Single-container mode (3 containers, same image):
    - PyTorch uses GPU for XGBoost/RandomForest/Transformer/Ensemble
    - TensorFlow uses CPU for LSTM/GRU/BiLSTM (forced via tf_cpu_guard)
    
    Only checks PyTorch GPU availability since TF is CPU-only by design.
    """
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_count = torch.cuda.device_count()
            # Blackwell (GB10) TF32 optimization for Tensor Cores
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            logging.info(f"[GPU OK] PyTorch: {gpu_name} ({gpu_count} device(s)) - TF32 enabled")
            logging.info("[CPU MODE] TensorFlow will use CPU-only (forced in ml_trainer)")
        else:
            logging.warning(
                "[GPU WARN] PyTorch CUDA not available. "
                "XGBoost/Transformer models will run on CPU. "
                "For GPU acceleration, ensure container has --gpus all."
            )
            logging.info("[CPU MODE] TensorFlow will use CPU-only (forced in ml_trainer)")
    except ImportError:
        logging.warning("[GPU WARN] PyTorch not installed - running without GPU support")

import pandas as pd
import httpx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.dgx_config import is_dgx_only, enforce_backend_policy, normalize_backend_name
from utils.model_backend import validate_job_backend, backend_for_model
DGX_ONLY = is_dgx_only()

from utils.batch_jobs_db import BatchJobRepository, init_database
from utils.prediction_jobs_db import PredictionJobRepository, init_database as init_prediction_db
from utils.price_provider import get_price_provider
from utils.ohlcv_validator import validate_ohlcv, MIN_ROWS_REQUIRED
from utils.prediction_tracker_db import (
    PredictionTrackerRepository,
    init_database as init_prediction_tracker_db,
    log_prediction_run
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def run_self_test(args) -> int:
    """
    Self-test mode with proper exit codes for CI/scripting.
    
    Single-container mode (recommended):
    - PyTorch uses GPU for XGBoost/RandomForest/Transformer/Ensemble
    - TensorFlow uses CPU for LSTM/GRU/BiLSTM (forced via CUDA_VISIBLE_DEVICES=-1)
    
    Returns:
        0 if all critical checks pass
        1 if any critical check fails
    
    Fatal conditions (exit 1):
        - DB unreachable
        - PyTorch import fails
    
    Warn-only (exit 0):
        - TensorFlow import fails (optional, CPU-only)
        - xgboost/sklearn missing
        - PyTorch GPU not available (will use CPU)
    """
    failures = []
    warnings = []
    
    def fail(msg):
        failures.append(msg)
        print(f"[SELF-TEST][FAIL] {msg}")
    
    def warn(msg):
        warnings.append(msg)
        print(f"[SELF-TEST][WARN] {msg}")
    
    def ok(msg):
        print(f"[SELF-TEST][OK] {msg}")
    
    print("=" * 60)
    print("BATCH WORKER SELF-TEST (Single-Container Mode)")
    print("=" * 60)
    
    # 1. Environment variables display
    print("\n[ENV VARS]")
    print(f"  TRAIN_MAX_CONCURRENCY  = {TRAIN_MAX_CONCURRENCY}")
    print(f"  PREDICT_MAX_CONCURRENCY= {PREDICT_MAX_CONCURRENCY}")
    print(f"  AGENT_MAX_CONCURRENCY  = {AGENT_MAX_CONCURRENCY}")
    
    # 2. Container mode info
    print("\n[CONTAINER MODE]")
    ok("3 containers (web, batch_worker, prediction_worker), same PyTorch NGC image")
    print("    PyTorch: GPU-accelerated (XGBoost, RandomForest, Transformer, Ensemble)")
    print("    TensorFlow: CPU-only (LSTM, GRU, BiLSTM) - uses tensorflow-cpu + tf_cpu_guard")
    
    # 3. PyTorch GPU check (REQUIRED)
    print("\n[PYTORCH GPU]")
    torch_ok = False
    try:
        import torch
        torch_ok = True
        print(f"  torch.cuda.is_available() = {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            gpu_name = torch.cuda.get_device_name(0)
            gpu_count = torch.cuda.device_count()
            ok(f"PyTorch GPU enabled: {gpu_name} (count: {gpu_count})")
        else:
            warn("PyTorch CUDA not available - GPU models will run on CPU")
    except Exception as e:
        fail(f"PyTorch import failed: {e!r}")
    
    # 4. TensorFlow CPU check (should show NO GPUs)
    print("\n[TENSORFLOW CPU]")
    tf_ok = False
    try:
        from utils.tf_cpu_guard import force_tf_cpu, get_tf_device_info
        tf = force_tf_cpu()
        tf_ok = True
        
        tf_info = get_tf_device_info()
        print(f"  tf.config.list_physical_devices('GPU') = {tf_info['gpus']}")
        print(f"  tf.config.list_physical_devices('CPU') = {tf_info['cpus']}")
        
        if tf_info['cpu_only_mode']:
            ok(f"TensorFlow CPU-only mode confirmed (v{tf_info['version']})")
        else:
            warn(f"TensorFlow unexpectedly sees GPUs: {tf_info['gpus']}")
    except Exception as e:
        warn(f"TensorFlow check failed: {e!r}")
    
    # 5. Other imports (warn-only)
    print("\n[OTHER IMPORTS]")
    try:
        import xgboost
        ok(f"xgboost (v{xgboost.__version__})")
    except Exception as e:
        warn(f"xgboost import failed (optional): {e!r}")
    
    try:
        import sklearn
        ok(f"sklearn (v{sklearn.__version__})")
    except Exception as e:
        warn(f"sklearn import failed (optional): {e!r}")
    
    # 5. Database connectivity (fatal)
    print("\n[DATABASE]")
    try:
        from utils.batch_jobs_db import get_connection
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.fetchone()
            cursor.execute("SELECT COUNT(*) FROM batch_job_items WHERE status = 'queued'")
            queued_count = cursor.fetchone()[0]
            ok(f"Connection OK, queued jobs: {queued_count}")
    except Exception as e:
        fail(f"DB connectivity failed: {e!r}")
    
    # Summary
    print("\n" + "=" * 60)
    print(f"[SELF-TEST] warnings={len(warnings)} failures={len(failures)}")
    
    if failures:
        print("\nFailed checks:")
        for f in failures:
            print(f"  - {f}")
        print("\nSELF-TEST: FAILED")
        print(f"READY_TO_RUN: no")
        print(f"EXIT_CODE: 1")
        print("=" * 60)
        return 1
    
    print("SELF-TEST: PASSED")
    print(f"READY_TO_RUN: yes")
    print(f"EXIT_CODE: 0")
    print("=" * 60)
    return 0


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
    SETTLEMENT_INTERVAL_SECONDS = 300
    
    def __init__(self, poll_interval: int = 30, max_attempts: int = 3):
        self.poll_interval = poll_interval
        self.max_attempts = max_attempts
        self.running = True
        self.predictor = None
        self.trainer = None
        self.agents_orchestrator = None
        self._current_fallback_setting = None
        self._current_ollama_url = None
        self.compute_orchestrator = None
        self.last_cache_cleanup = 0
        self.last_settlement_run = 0
        self._setup_compute_orchestrator()
    
    def _setup_compute_orchestrator(self):
        """Initialize compute orchestrator for task routing."""
        try:
            from utils.compute_orchestrator import get_orchestrator
            self.compute_orchestrator = get_orchestrator()
            logger.info(f"Compute orchestrator initialized. Environment: {self.compute_orchestrator.environment}")
        except Exception as e:
            logger.warning(f"Could not load ComputeOrchestrator: {e}")
    
    def _maybe_run_settlement_worker(self):
        """
        Periodically settle prediction runs against actual prices.
        
        This worker finds predictions where target_ts has passed and y_actual is NULL,
        fetches the actual price at that date, and computes accuracy metrics.
        """
        now = time.time()
        if now - self.last_settlement_run < self.SETTLEMENT_INTERVAL_SECONDS:
            return
        
        self.last_settlement_run = now
        
        try:
            unsettled = PredictionTrackerRepository.get_unsettled_predictions(limit=50)
            
            if not unsettled:
                return
            
            logger.info(f"[Settlement] Found {len(unsettled)} predictions to settle")
            
            symbols_to_settle = {}
            for item in unsettled:
                symbol = item['symbol']
                if symbol not in symbols_to_settle:
                    symbols_to_settle[symbol] = []
                symbols_to_settle[symbol].append(item)
            
            price_provider = get_price_provider()
            settled_count = 0
            failed_count = 0
            
            for symbol, items in symbols_to_settle.items():
                try:
                    df = price_provider.get_price_data(symbol)
                    if df is None or df.empty:
                        logger.warning(f"[Settlement] No price data for {symbol}, skipping {len(items)} items")
                        failed_count += len(items)
                        continue
                    
                    df['date'] = pd.to_datetime(df['date']).dt.date
                    price_by_date = df.set_index('date')['close'].to_dict()
                    
                    for item in items:
                        try:
                            target_ts = item['target_ts']
                            if target_ts:
                                target_date = pd.to_datetime(target_ts).date()
                            else:
                                logger.warning(f"[Settlement] No target_ts for {item['run_id']}/{item['horizon']}")
                                failed_count += 1
                                continue
                            
                            y_actual = price_by_date.get(target_date)
                            
                            if y_actual is None:
                                available_dates = sorted(price_by_date.keys())
                                closest_dates = [d for d in available_dates if d <= target_date]
                                if closest_dates:
                                    y_actual = price_by_date.get(closest_dates[-1])
                            
                            if y_actual is not None:
                                success = PredictionTrackerRepository.settle_prediction(
                                    run_id=item['run_id'],
                                    horizon=item['horizon'],
                                    y_actual=float(y_actual),
                                    price_source='price_provider'
                                )
                                if success:
                                    settled_count += 1
                                else:
                                    failed_count += 1
                            else:
                                logger.debug(f"[Settlement] No price found for {symbol} at {target_date}")
                                failed_count += 1
                                
                        except Exception as e:
                            logger.warning(f"[Settlement] Failed to settle {item['run_id']}/{item['horizon']}: {e}")
                            failed_count += 1
                            
                except Exception as e:
                    logger.warning(f"[Settlement] Failed to get price data for {symbol}: {e}")
                    failed_count += len(items)
            
            if settled_count > 0:
                logger.info(f"[Settlement] Completed: {settled_count} settled, {failed_count} failed")
                
        except Exception as e:
            logger.error(f"[Settlement] Worker error: {e}")
        
    def _process_prediction_job(self, job: dict) -> bool:
        """
        Process a single prediction training job from the predictions queue.
        Uses GPU training semaphore to limit concurrent GPU training jobs.
        Returns True if job completed successfully.
        """
        job_id = job['id']
        symbol = job['symbol']
        model_type = job['model_type']
        config = json.loads(job.get('config_json', '{}') or '{}')
        
        # Diagnostic: log job keys and backend fields
        logger.info(f"[JOB] id={job_id} keys={list(job.keys())}")
        raw_backend = config.get('ml_compute_backend') or job.get('backend') or 'auto'
        logger.info(f"[JOB] raw backend: ml_compute_backend={config.get('ml_compute_backend')} job.backend={job.get('backend')} -> using={raw_backend}")
        
        backend = enforce_backend_policy(raw_backend)
        
        logger.info(f"[PredictionJob] Acquiring GPU semaphore for {job_id} (limit={TRAIN_MAX_CONCURRENCY})")
        
        try:
            from utils.spark_memory_budget import wait_for_memory, estimate_job_memory_gb
            batch_size = config.get('batch_size', 256)
            estimated_mem = estimate_job_memory_gb(model_type, batch_size)
            can_proceed, available_mem = wait_for_memory(
                threshold_gb=estimated_mem,
                update_stage_fn=PredictionJobRepository.update_stage,
                job_id=job_id
            )
            if not can_proceed:
                logger.warning(f"[PredictionJob] Memory wait timeout for {job_id}, proceeding anyway")
        except Exception as e:
            logger.debug(f"Memory check skipped: {e}")
        
        with gpu_training_semaphore:
            logger.info(f"[PredictionJob] Starting {job_id}: {symbol} ({model_type}) on {backend}")
            
            if not PredictionJobRepository.start_job(job_id):
                logger.warning(f"[PredictionJob] Could not start job {job_id}")
                return False
            
            stage_timings = {}
            job_start_time = time.time()
            
            try:
                self._lazy_load_ml_components()
                
                fetch_start = time.time()
                PredictionJobRepository.update_stage(job_id, 'fetching_data', 5.0)
                df = self._fetch_stock_data(symbol, config)
                if df is None or df.empty:
                    raise ValueError(f"No price data found for {symbol}")
                stage_timings['fetch_s'] = round(time.time() - fetch_start, 2)
                
                PredictionJobRepository.add_log(job_id, "info", f"Fetched {len(df)} data points")
                
                prep_start = time.time()
                PredictionJobRepository.update_stage(job_id, 'preparing_data', 10.0)
                
                from utils.job_callbacks import create_job_callback
                job_callback = create_job_callback(job_id)
                
                callbacks = [job_callback] if job_callback else []
                stage_timings['prep_s'] = round(time.time() - prep_start, 2)
                
                train_start = time.time()
                PredictionJobRepository.update_stage(job_id, 'training', 15.0)
                result = self.trainer.train_model(
                    df=df,
                    config=config,
                    progress_callback=None,
                    status_callback=None,
                    extra_callbacks=callbacks
                )
                stage_timings['train_s'] = round(time.time() - train_start, 2)
                
                flags = PredictionJobRepository.check_flags(job_id)
                if flags.get('cancel'):
                    PredictionJobRepository.cancel_job(job_id)
                    logger.info(f"[PredictionJob] Job {job_id} cancelled")
                    return False
                
                if result.get('success'):
                    save_start = time.time()
                    PredictionJobRepository.update_stage(job_id, 'saving_model', 90.0)
                    model_path = None
                    if result.get('model'):
                        try:
                            model_dir = f"models/prediction_jobs/{job_id}"
                            os.makedirs(model_dir, exist_ok=True)
                            model_path = os.path.join(model_dir, f"{symbol}_{model_type}.keras")
                            result['model'].save(model_path)
                        except Exception as e:
                            logger.warning(f"Could not save model: {e}")
                    stage_timings['save_s'] = round(time.time() - save_start, 2)
                    stage_timings['total_s'] = round(time.time() - job_start_time, 2)
                    
                    result_data = {
                        'success': True,
                        'run_id': job_id,
                        'symbol': symbol,
                        'model_type': model_type,
                        'history': result.get('history', {}),
                        'metrics': result.get('metrics', {}),
                        'backend': backend,
                        'batch_size_used': result.get('batch_size_used'),
                        'used_tfdata': result.get('used_tfdata'),
                        'precision_policy': result.get('precision_policy'),
                        'autotune': result.get('autotune'),
                        'stage_timings': stage_timings
                    }
                    
                    logger.info(f"[PredictionJob] {job_id} timings: fetch={stage_timings.get('fetch_s')}s, prep={stage_timings.get('prep_s')}s, train={stage_timings.get('train_s')}s, save={stage_timings.get('save_s')}s, total={stage_timings.get('total_s')}s")
                    
                    PredictionJobRepository.update_stage(job_id, 'completed', 100.0)
                    PredictionJobRepository.complete_job(job_id, result_data, model_path)
                    logger.info(f"[PredictionJob] Completed {job_id}")
                    return True
                else:
                    error_msg = result.get('error', 'Training failed')
                    PredictionJobRepository.update_stage(job_id, 'failed')
                    PredictionJobRepository.fail_job(job_id, error_msg)
                    logger.error(f"[PredictionJob] Failed {job_id}: {error_msg}")
                    return False
                    
            except Exception as e:
                error_msg = f"{type(e).__name__}: {str(e)}"
                PredictionJobRepository.fail_job(job_id, error_msg)
                logger.error(f"[PredictionJob] Error in {job_id}: {error_msg}")
                logger.error(traceback.format_exc())
                return False
    
    def _lazy_load_ml_components(self):
        if self.trainer is None:
            try:
                from utils.ml_trainer import ModelTrainer
                self.trainer = ModelTrainer()
                logger.info("Loaded ModelTrainer")
                
                # Diagnostic: Log TensorFlow GPU visibility
                try:
                    import tensorflow as tf
                    gpus = tf.config.list_physical_devices('GPU')
                    logger.info(f"[GPU] TensorFlow sees GPUs: {gpus}")
                    if gpus:
                        for gpu in gpus:
                            logger.info(f"[GPU] Device: {gpu.name}")
                    else:
                        logger.warning("[GPU] TensorFlow sees NO GPUs - will use CPU")
                except Exception as gpu_e:
                    logger.warning(f"[GPU] Could not check TF GPU status: {gpu_e}")
                    
            except Exception as e:
                logger.warning(f"Could not load ModelTrainer: {e}")
                
        if self.predictor is None:
            try:
                from utils.predictor import StockPredictor
                self.predictor = StockPredictor()
                logger.info("Loaded StockPredictor")
            except Exception as e:
                logger.warning(f"Could not load StockPredictor: {e}")
    
    def _lazy_load_agent_components(self, enable_fallback: bool = True, ollama_config: dict = None):
        from tradingagents_integration.config import DEFAULT_CONFIG
        
        needs_reload = self.agents_orchestrator is None
        
        ollama_url = ollama_config.get('base_url') if ollama_config else None
        target_url = ollama_url or DEFAULT_CONFIG.ollama_base_url
        
        if self._current_fallback_setting is not None and self._current_fallback_setting != enable_fallback:
            logger.info(f"Fallback setting changed ({self._current_fallback_setting} -> {enable_fallback}), reloading orchestrator")
            needs_reload = True
        
        if self._current_ollama_url != target_url:
            logger.info(f"Ollama URL changed ({self._current_ollama_url} -> {target_url}), reloading orchestrator")
            needs_reload = True
        
        if needs_reload:
            try:
                from tradingagents_integration.orchestrator import TradingAgentsOrchestrator
                from tradingagents_integration.config import TradingAgentsConfig
                
                deep_model = ollama_config.get('deep_model', DEFAULT_CONFIG.deep_think_model) if ollama_config else DEFAULT_CONFIG.deep_think_model
                quick_model = ollama_config.get('quick_model', DEFAULT_CONFIG.quick_think_model) if ollama_config else DEFAULT_CONFIG.quick_think_model
                
                config = TradingAgentsConfig(
                    ollama_base_url=target_url,
                    deep_think_model=deep_model,
                    quick_think_model=quick_model,
                    request_timeout=DEFAULT_CONFIG.request_timeout,
                    enable_fallback=enable_fallback
                )
                self.agents_orchestrator = TradingAgentsOrchestrator(config=config)
                self._current_fallback_setting = enable_fallback
                self._current_ollama_url = target_url
                logger.info(f"Loaded TradingAgentsOrchestrator (url={target_url}, enable_fallback={enable_fallback})")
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
                    
                elif task_type in ('lstm_prediction', 'model_prediction') or task_type.endswith('_prediction'):
                    direction = result.get('direction')
                    summary = f"{result.get('direction', 'neutral').upper()} ({result.get('price_change_pct', 0):+.2f}%)"
                    engine = result.get('model_type')  # Required - no default
                    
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
        """Get remote compute URL and token. Fails fast if not configured."""
        url = os.environ.get("REMOTE_COMPUTE_URL", "").strip()
        token = os.environ.get("REMOTE_COMPUTE_TOKEN", "").strip()
        if not url or not token:
            raise RuntimeError("REMOTE_COMPUTE_URL and REMOTE_COMPUTE_TOKEN must be set (no defaults).")
        logger.debug(f"[REMOTE] url={url[:30]}... token_len={len(token)}")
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
        model_type = config.get('model_type')
        if not model_type:
            raise ValueError("model_type is required in config but was not provided")
        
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
            'ensemble': 'ensemble',
            'xgboost': 'xgboost',
            'random_forest': 'random_forest',
        }
        remote_model_type = model_type_map.get(model_type, model_type)
        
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
            "gpu_index": gpu_index,
            "n_estimators": config.get('n_estimators', 100),
            "forecast_days": forecast_days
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
                "model_bytes": result.get('model_bytes'),
                "ensemble_weights": result.get('ensemble_weights'),
                "sub_model_bytes": result.get('sub_model_bytes'),
                "days_ahead": forecast_days,
                "monte_carlo_runs": 50,
                "gpu_index": gpu_index
            }
            
            with httpx.Client(timeout=300.0) as client:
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
        
        from utils.model_mapping import get_model_label, is_rnn_model, is_tree_model
        
        return {
            'symbol': symbol,
            'task_type': 'model_prediction',
            'model_type': model_type,
            'model_label': get_model_label(model_type),
            'analysis_kind': 'prediction',
            'timestamp': datetime.now().isoformat(),
            'current_price': last_price,
            'predictions': pred_prices,
            'forecast_days': forecast_days,
            'lookback_days': lookback,
            'training_epochs': result.get('metrics', {}).get('epochs_trained', epochs) if is_rnn_model(model_type) else None,
            'n_estimators': config.get('n_estimators', 100) if is_tree_model(model_type) else None,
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
    
    def _run_model_prediction(self, symbol: str, df: 'pd.DataFrame', config: dict, 
                               batch_id: Optional[str] = None, gpu_index: int = 0) -> dict:
        model_type = config.get('model_type')
        if not model_type:
            raise ValueError("model_type is required in config but was not provided")
        lookback = config.get('lookback_days', 60)
        resolved_backend = config.get('_resolved_backend', 'auto')
        job_timeout_s = config.get('job_timeout_s', 1800)  # 30 min default
        job_start_time = time.time()
        
        def check_timeout(stage: str):
            elapsed = time.time() - job_start_time
            if elapsed > job_timeout_s:
                raise TimeoutError(f"Job timeout ({job_timeout_s}s) exceeded at stage: {stage} (elapsed: {elapsed:.1f}s)")
        
        from utils.ohlcv_validator import pick_close_column
        validation = validate_ohlcv(df, min_rows=max(MIN_ROWS_REQUIRED, lookback + 10))
        if not validation.is_valid:
            error_msg = f"Invalid OHLCV data for {symbol}: {'; '.join(validation.errors)}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        use_remote = (resolved_backend == 'gpu_server')
        logger.debug(f"Backend decision: resolved_backend={resolved_backend}, model_type={model_type}, use_remote={use_remote}")
        
        if use_remote:
            logger.info(f"Using remote GPU training for {symbol} ({model_type}, backend: {resolved_backend})")
            return self._run_remote_training(symbol, df, config, batch_id=batch_id, gpu_index=gpu_index)
        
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
        
        multi_run_enabled = config.get('multi_run_enabled', False)
        multi_run_k = config.get('multi_run_k', 1) if multi_run_enabled else 1
        seed_base = config.get('seed_base', 42)
        
        start_time = time.time()
        
        if multi_run_enabled and multi_run_k > 1:
            from utils.seed import set_global_seed, aggregate_runs
            
            logger.info(f"MULTI_RUN_START ticker={symbol} k={multi_run_k} seed_base={seed_base}")
            run_outputs = []
            
            for run_i in range(multi_run_k):
                seed = seed_base + run_i
                set_global_seed(seed)
                logger.info(f"MULTI_RUN {run_i+1}/{multi_run_k} ticker={symbol} seed={seed}")
                
                if model_type == 'xgboost':
                    run_result = self.trainer.train_xgboost_model(df.copy(), train_config)
                elif model_type == 'random_forest':
                    run_result = self.trainer.train_random_forest_model(df.copy(), train_config)
                elif model_type == 'ensemble':
                    run_result = self.trainer.train_ensemble_model(df.copy(), train_config)
                else:
                    run_result = self.trainer.train_model(df.copy(), train_config)
                
                if run_result.get('success', False):
                    run_outputs.append({
                        'result': run_result,
                        'model': run_result['model'],
                        'scaler': self.trainer.scaler,
                        'seed': seed
                    })
            
            if not run_outputs:
                failed_count = multi_run_k - len(run_outputs)
                raise RuntimeError(
                    f"All {multi_run_k} multi-run training attempts failed for {symbol}. "
                    f"Check DISABLE_CUDNN_RNN=1 if on GB10/Blackwell GPU."
                )
            
            result = run_outputs[0]['result']
            model = run_outputs[0]['model']
            scaler = run_outputs[0]['scaler']
            history = result.get('history', {})
            
            config['_multi_run_outputs'] = run_outputs
            config['_multi_run_metadata'] = {
                'multi_run_k': multi_run_k,
                'seed_base': seed_base,
                'seeds_used': [r['seed'] for r in run_outputs]
            }
            logger.info(f"MULTI_RUN_DONE ticker={symbol} successful_runs={len(run_outputs)}/{multi_run_k}")
        else:
            if model_type == 'xgboost':
                result = self.trainer.train_xgboost_model(df, train_config)
            elif model_type == 'random_forest':
                result = self.trainer.train_random_forest_model(df, train_config)
            elif model_type == 'ensemble':
                result = self.trainer.train_ensemble_model(df, train_config)
            else:
                result = self.trainer.train_model(df, train_config)
            
            if not result.get('success', False):
                raise RuntimeError(f"Training failed: {result.get('error', 'Unknown error')}")
            
            model = result['model']
            scaler = self.trainer.scaler
            history = result.get('history', {})
        
        training_time = time.time() - start_time
        
        model_id = self.trainer.save_to_registry(
            symbol=symbol,
            model=model,
            config=train_config,
            result=result,
            training_time=training_time,
            source='batch',
            batch_job_id=batch_id
        )
        logger.info(f"TRAIN_DONE ticker={symbol} model_id={model_id} model_type={model_type} training_time={training_time:.2f}s")
        
        # POST_TRAIN: Build predictions and result payload
        logger.info(f"POST_TRAIN_START ticker={symbol} model_type={model_type}")
        check_timeout("post_train_start")
        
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
                
                # Handle both old (lstm/xgboost) and new (sub_models/weights) ensemble structure
                if isinstance(model, dict) and 'sub_models' in model:
                    # New enhanced ensemble with sub_models and weights
                    sub_models = model.get('sub_models', {})
                    weights = model.get('weights', {})
                    
                    for _ in range(forecast_days):
                        weighted_preds = []
                        for m_name, m_obj in sub_models.items():
                            weight = weights.get(m_name, 1.0 / len(sub_models))
                            
                            if m_name in ['lstm', 'gru', 'bidirectional_lstm', 'transformer']:
                                # Deep learning models need 3D input
                                lstm_input = last_sequence.reshape(1, lookback, 1)
                                try:
                                    pred = m_obj(lstm_input, training=False).numpy()[0][0]
                                except Exception:
                                    pred = m_obj.predict(lstm_input, verbose=0)[0][0]
                            else:
                                # ML models (XGBoost, Random Forest) need 2D input
                                pred = m_obj.predict(last_sequence.reshape(1, -1))[0]
                            
                            weighted_preds.append(pred * weight)
                        
                        if weighted_preds:
                            pred_scaled = sum(weighted_preds)
                            pred_price = scaler.inverse_transform([[pred_scaled]])[0][0]
                            pred_prices.append(float(pred_price))
                            last_sequence = np.append(last_sequence[1:], pred_scaled)
                else:
                    # Legacy ensemble structure (lstm + xgboost only)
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
            # LSTM/GRU/Transformer: Future-only forecasting with MC sampling
            # Only predict the next N days using the last lookback window
            # This avoids the full-dataset loop that was causing hour-long hangs
            import numpy as np
            from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
            
            mc_samples_count = max(1, config.get('mc_samples', 50))  # Ensure at least 1 MC sample
            close_data = df['close'].values
            scaled_close = scaler.transform(close_data.reshape(-1, 1))
            
            # Use only the last lookback window
            last_window = scaled_close[-lookback:].reshape(1, lookback, 1).astype(np.float32)
            
            logger.info(f"FORECAST_START ticker={symbol} model_type={model_type} forecast_days={forecast_days} mc_samples={mc_samples_count}")
            
            def run_mc_forecast():
                """Run MC forecast in a separate thread with timeout protection."""
                # Check if model supports training=True for MC dropout
                use_training_mode = True
                try:
                    test_pred = model(last_window, training=True)
                    test_pred.numpy()
                except Exception:
                    use_training_mode = False
                
                # Collect MC samples for each future day
                all_trajectories = []
                for mc_run in range(mc_samples_count):
                    window = last_window.copy()
                    trajectory = []
                    
                    for day in range(forecast_days):
                        if use_training_mode:
                            try:
                                pred = model(window, training=True).numpy()[0][0]
                            except Exception:
                                pred = model.predict(window, verbose=0)[0][0]
                        else:
                            pred = model.predict(window, verbose=0)[0][0]
                        
                        trajectory.append(float(pred))
                        # Roll window forward
                        window = np.concatenate([window[:, 1:, :], np.array([[[pred]]], dtype=np.float32)], axis=1)
                    
                    all_trajectories.append(trajectory)
                
                # Average across MC samples to get mean predictions
                trajectories_arr = np.array(all_trajectories)  # (mc_samples, forecast_days)
                mean_scaled = trajectories_arr.mean(axis=0)  # (forecast_days,)
                
                # Convert back to price space
                result_prices = []
                for scaled_val in mean_scaled:
                    price = scaler.inverse_transform([[scaled_val]])[0][0]
                    result_prices.append(float(price))
                
                return result_prices
            
            # Calculate remaining time for forecast timeout
            elapsed = time.time() - job_start_time
            forecast_timeout = max(60, job_timeout_s - elapsed - 30)  # At least 60s, leave 30s buffer
            
            try:
                executor = ThreadPoolExecutor(max_workers=1)
                future = executor.submit(run_mc_forecast)
                try:
                    pred_prices = future.result(timeout=forecast_timeout)
                    logger.info(f"FORECAST_DONE ticker={symbol} predictions={len(pred_prices)}")
                except FuturesTimeoutError:
                    logger.error(f"POST_TRAIN_FAILED ticker={symbol} model_type={model_type} error=Forecast timeout ({forecast_timeout:.0f}s)")
                    # Don't wait for blocked thread - let it die naturally
                    executor.shutdown(wait=False)
                    raise TimeoutError(f"Forecast timed out after {forecast_timeout:.0f}s for {symbol}")
                finally:
                    executor.shutdown(wait=False)
            except TimeoutError:
                raise  # Let timeout propagate to fail the job properly
            except Exception as e:
                logger.error(f"POST_TRAIN_FAILED ticker={symbol} model_type={model_type} error={e}")
                raise RuntimeError(f"Forecast failed for {model_type}: {e}")
        
        # Verify we have predictions - fail job if forecast produced nothing
        if not pred_prices:
            logger.error(f"POST_TRAIN_FAILED ticker={symbol} model_type={model_type} error=No predictions generated")
            raise RuntimeError(f"No predictions generated for {symbol} with {model_type}")
        
        multi_run_metadata = config.get('_multi_run_metadata')
        between_run_std = None
        
        if multi_run_metadata and len(config.get('_multi_run_outputs', [])) > 1:
            import numpy as np
            run_outputs = config['_multi_run_outputs']
            all_run_predictions = [pred_prices]
            
            for run_data in run_outputs[1:]:
                run_model = run_data['model']
                run_scaler = run_data['scaler']
                
                try:
                    if model_type in ['xgboost', 'random_forest']:
                        close_data = df['close'].values
                        scaled_close = run_scaler.transform(close_data.reshape(-1, 1))
                        last_seq = scaled_close[-lookback:].flatten()
                        run_preds = []
                        for _ in range(forecast_days):
                            pred_scaled = run_model.predict(last_seq.reshape(1, -1))[0]
                            pred_price = run_scaler.inverse_transform([[pred_scaled]])[0][0]
                            run_preds.append(float(pred_price))
                            last_seq = np.append(last_seq[1:], pred_scaled)
                        all_run_predictions.append(run_preds)
                    elif model_type == 'ensemble' and isinstance(run_model, dict):
                        close_data = df['close'].values
                        scaled_close = run_scaler.transform(close_data.reshape(-1, 1))
                        last_seq = scaled_close[-lookback:].flatten()
                        run_preds = []
                        
                        if 'sub_models' in run_model:
                            sub_models = run_model.get('sub_models', {})
                            weights = run_model.get('weights', {})
                            
                            for _ in range(forecast_days):
                                weighted_preds = []
                                for m_name, m_obj in sub_models.items():
                                    weight = weights.get(m_name, 1.0 / len(sub_models))
                                    
                                    if m_name in ['lstm', 'gru', 'bidirectional_lstm', 'transformer']:
                                        lstm_input = last_seq.reshape(1, lookback, 1)
                                        try:
                                            pred = m_obj(lstm_input, training=False).numpy()[0][0]
                                        except Exception:
                                            pred = m_obj.predict(lstm_input, verbose=0)[0][0]
                                    else:
                                        pred = m_obj.predict(last_seq.reshape(1, -1))[0]
                                    
                                    weighted_preds.append(pred * weight)
                                
                                if weighted_preds:
                                    pred_scaled = sum(weighted_preds)
                                    pred_price = run_scaler.inverse_transform([[pred_scaled]])[0][0]
                                    run_preds.append(float(pred_price))
                                    last_seq = np.append(last_seq[1:], pred_scaled)
                        else:
                            lstm_model = run_model.get('lstm')
                            xgb_model = run_model.get('xgboost')
                            
                            for _ in range(forecast_days):
                                preds = []
                                if xgb_model:
                                    xgb_pred = xgb_model.predict(last_seq.reshape(1, -1))[0]
                                    preds.append(xgb_pred)
                                if lstm_model:
                                    lstm_input = last_seq.reshape(1, lookback, 1)
                                    lstm_pred = lstm_model.predict(lstm_input, verbose=0)[0][0]
                                    preds.append(lstm_pred)
                                
                                if preds:
                                    pred_scaled = sum(preds) / len(preds)
                                    pred_price = run_scaler.inverse_transform([[pred_scaled]])[0][0]
                                    run_preds.append(float(pred_price))
                                    last_seq = np.append(last_seq[1:], pred_scaled)
                        
                        if run_preds:
                            all_run_predictions.append(run_preds)
                    else:
                        close_data = df['close'].values
                        scaled_close = run_scaler.transform(close_data.reshape(-1, 1))
                        last_window = scaled_close[-lookback:].reshape(1, lookback, 1).astype(np.float32)
                        run_preds = []
                        window = last_window.copy()
                        for _ in range(forecast_days):
                            try:
                                pred = run_model(window, training=False).numpy()[0][0]
                            except Exception:
                                pred = run_model.predict(window, verbose=0)[0][0]
                            pred_price = run_scaler.inverse_transform([[pred]])[0][0]
                            run_preds.append(float(pred_price))
                            window = np.concatenate([window[:, 1:, :], np.array([[[pred]]], dtype=np.float32)], axis=1)
                        all_run_predictions.append(run_preds)
                except Exception as e:
                    logger.warning(f"Multi-run prediction failed for seed {run_data['seed']}: {e}")
            
            if len(all_run_predictions) > 1:
                preds_array = np.array(all_run_predictions)
                mean_preds = preds_array.mean(axis=0)
                between_run_std = float(preds_array.std(axis=0).mean())
                pred_prices = mean_preds.tolist()
                
                multi_run_metadata['between_run_std'] = between_run_std
                multi_run_metadata['runs_aggregated'] = len(all_run_predictions)
                logger.info(f"MULTI_RUN_AGGREGATED ticker={symbol} runs={len(all_run_predictions)} between_run_std={between_run_std:.4f}")
        
        training_loss = None
        if history and 'loss' in history:
            training_loss = float(history['loss'][-1])
        
        price_history = self._extract_price_history(df)
        indicator_series = self._extract_indicator_series(df)
        
        # Extract backtest data with dates from training result
        # Only create backtest_with_dates if we have real non-empty data
        backtest_with_dates = None
        backtest = result.get('backtest')
        if (backtest and 
            backtest.get('predictions') and len(backtest.get('predictions', [])) > 0 and
            backtest.get('actuals') and len(backtest.get('actuals', [])) > 0):
            # Calculate dates for backtest data
            # Test set starts at 80% split after lookback
            split_idx = int(0.8 * (len(df) - lookback)) + lookback
            test_dates = []
            
            if 'date' in df.columns:
                date_col = df['date']
            elif hasattr(df.index, 'strftime'):
                date_col = df.index
            else:
                date_col = None
            
            if date_col is not None:
                try:
                    for i in range(backtest['count']):
                        idx = split_idx + i
                        if idx < len(df):
                            if hasattr(date_col, 'iloc'):
                                d = date_col.iloc[idx]
                            else:
                                d = date_col[idx]
                            if hasattr(d, 'strftime'):
                                test_dates.append(d.strftime('%Y-%m-%d'))
                            else:
                                test_dates.append(str(d)[:10])
                except Exception as e:
                    logger.warning(f"Failed to extract backtest dates: {e}")
                    test_dates = []
            
            backtest_predictions = backtest.get('predictions', [])
            backtest_actuals = backtest.get('actuals', [])
            backtest_count = backtest.get('count', min(len(backtest_predictions), len(backtest_actuals)))
            
            backtest_points = []
            for i in range(backtest_count):
                if i < len(backtest_predictions) and i < len(backtest_actuals):
                    point = {
                        'y_pred': round(float(backtest_predictions[i]), 4),
                        'y_true': round(float(backtest_actuals[i]), 4)
                    }
                    if test_dates and i < len(test_dates):
                        point['date'] = test_dates[i]
                    backtest_points.append(point)
            
            if backtest_points:
                backtest_with_dates = {
                    'status': 'ok',
                    'dates': test_dates if test_dates else None,
                    'predictions': backtest_predictions,
                    'actuals': backtest_actuals,
                    'points': backtest_points,
                    'count': len(backtest_points)
                }
        
        # Extract metrics from training result
        metrics = result.get('metrics', {})
        if not metrics:
            # Build metrics from test_score if not provided
            test_score = result.get('test_score', [])
            if len(test_score) >= 2:
                mse_val = float(test_score[0])
                mae_val = float(test_score[1])
                metrics = {
                    'mse': mse_val,
                    'mae': mae_val,
                    'rmse': float(mse_val ** 0.5)
                }
        
        chart_capabilities = ['historical']
        if pred_prices:
            chart_capabilities.append('forecast')
        if backtest_with_dates and backtest_with_dates.get('count', 0) > 0:
            chart_capabilities.append('backtest')
            backtest_with_dates['metrics'] = metrics
        
        from utils.model_mapping import get_model_label, is_rnn_model, is_tree_model
        
        result_payload = {
            'symbol': symbol,
            'task_type': 'model_prediction',
            'model_type': model_type,
            'model_label': get_model_label(model_type),
            'analysis_kind': 'prediction',
            'chart_capabilities': chart_capabilities,
            'timestamp': datetime.now().isoformat(),
            'current_price': last_price,
            'predictions': pred_prices,
            'forecast_days': forecast_days,
            'lookback_days': lookback,
            'training_epochs': epochs if is_rnn_model(model_type) else None,
            'n_estimators': n_estimators if is_tree_model(model_type) else None,
            'training_loss': training_loss,
            'price_change_pct': ((pred_prices[-1] - last_price) / last_price * 100) if pred_prices else None,
            'direction': 'bullish' if pred_prices and pred_prices[-1] > last_price else 'bearish',
            'data_points': len(df),
            'model_id': model_id,
            'training_time_seconds': training_time,
            'price_history': price_history,
            'indicator_series': indicator_series,
            'metrics': metrics,
            'mc_samples': config.get('mc_samples', 50)
        }
        
        if multi_run_metadata:
            result_payload['multi_run'] = multi_run_metadata
        
        if backtest_with_dates:
            result_payload['backtest'] = backtest_with_dates
        
        check_timeout("post_train_done")
        logger.info(f"POST_TRAIN_DONE ticker={symbol} model_type={model_type} predictions={len(pred_prices)}")
        
        try:
            if pred_prices and len(pred_prices) > 0:
                from datetime import timedelta
                
                last_date_str = df['date'].iloc[-1] if 'date' in df.columns else datetime.now().strftime('%Y-%m-%d')
                if isinstance(last_date_str, str):
                    last_date = pd.to_datetime(last_date_str)
                else:
                    last_date = pd.to_datetime(last_date_str)
                
                prediction_dates = []
                for i in range(len(pred_prices)):
                    pred_date = last_date + timedelta(days=i + 1)
                    while pred_date.weekday() >= 5:
                        pred_date += timedelta(days=1)
                    prediction_dates.append(pred_date.strftime('%Y-%m-%dT00:00:00Z'))
                
                default_horizons = ['1D']
                if len(pred_prices) >= 5:
                    default_horizons.append('5D')
                if len(pred_prices) >= 10:
                    default_horizons.append('10D')
                if len(pred_prices) >= 20:
                    default_horizons.append('20D')
                
                batch_job_id = config.get('batch_job_id') or config.get('_batch_id')
                
                training_duration_ms = int(training_time * 1000) if training_time else None
                
                dataset_ref = {
                    'source': 'batch_worker',
                    'data_points': len(df),
                    'date_range': {
                        'start': str(df['date'].iloc[0]) if 'date' in df.columns and len(df) > 0 else None,
                        'end': str(df['date'].iloc[-1]) if 'date' in df.columns and len(df) > 0 else None
                    }
                }
                
                run_id = log_prediction_run(
                    symbol=symbol,
                    model_type=model_type,
                    config=config,
                    predictions=pred_prices,
                    prediction_dates=prediction_dates,
                    y0=last_price,
                    current_price=last_price,
                    metrics=metrics,
                    horizons=default_horizons,
                    dataset_ref=dataset_ref,
                    compute_backend=config.get('ml_compute_backend', 'auto'),
                    training_duration_ms=training_duration_ms,
                    batch_job_id=batch_job_id,
                    tags=['batch', model_type]
                )
                
                result_payload['prediction_run_id'] = run_id
                logger.info(f"PREDICTION_TRACKED ticker={symbol} run_id={run_id} horizons={default_horizons}")
                
        except Exception as e:
            logger.warning(f"Failed to log prediction run for {symbol}: {e}")
        
        return result_payload
    
    # Backward-compatible alias
    _run_lstm_prediction = _run_model_prediction
    
    def _run_agent_analysis(self, symbol: str, df: 'pd.DataFrame', config: dict) -> dict:
        enable_fallback = config.get('allow_fallback', True)
        ollama_config = config.get('_ollama_config')
        self._lazy_load_agent_components(enable_fallback=enable_fallback, ollama_config=ollama_config)
        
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
        
        Note: Only gpu_server is used for batch processing.
        Thor/DGX are reserved for interactive one-off tests.
        """
        return ['gpu_server']
    
    def _resolve_compute_backend(self, config: dict, task_type: str = None) -> str:
        """
        Resolve which compute backend to use based on config and task type.
        
        Uses separate backend settings for ML tasks vs AI agent tasks:
        - ML tasks (lstm_prediction, technical_analysis): use ml_compute_backend
        - AI tasks (agent_analysis, agent_quick, agent_debate): use ai_compute_backend
        
        All backend names are normalized and enforced through the DGX-only policy.
        """
        is_ai_task = task_type in ['agent_analysis', 'agent_quick', 'agent_debate']
        
        if is_ai_task:
            backend = config.get('ai_compute_backend', config.get('compute_backend', 'auto'))
            logger.debug(f"AI task '{task_type}': using ai_compute_backend='{backend}'")
        else:
            backend = config.get('ml_compute_backend', config.get('compute_backend', 'auto'))
            logger.debug(f"ML task '{task_type}': using ml_compute_backend='{backend}'")
        
        # Normalize backend name (handles aliases like dgx_spark -> dgx_local)
        backend = normalize_backend_name(backend)
        
        if backend == 'auto':
            if is_ai_task:
                import os
                thor_url = os.environ.get('OLLAMA_THOR_URL', '')
                gpu_serv_url = os.environ.get('OLLAMA_GPU_SERV_URL', '')
                if gpu_serv_url:
                    logger.info(f"Auto-selecting gpu_server for AI task '{task_type}'")
                    backend = 'gpu_server'
                elif thor_url:
                    logger.info(f"Auto-selecting jetson_thor for AI task '{task_type}'")
                    backend = 'jetson_thor'
                else:
                    logger.info(f"No AI backend configured, defaulting to gpu_server for '{task_type}'")
                    backend = 'gpu_server'
            else:
                logger.info(f"Auto-selecting dgx_local for ML task '{task_type}'")
                backend = 'dgx_local'
        else:
            logger.info(f"Using explicitly selected backend '{backend}' for {task_type}")
        
        # Enforce DGX-only policy (will override to dgx_local if needed)
        return enforce_backend_policy(backend)
    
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
        
        ml_backend = batch_config.get('ml_compute_backend', config.get('ml_compute_backend', 'NOT_SET'))
        ai_backend = batch_config.get('ai_compute_backend', config.get('ai_compute_backend', 'NOT_SET'))
        logger.debug(f"Backend config - ML: {ml_backend}, AI: {ai_backend}")
        
        merged_config = {**batch_config, **config}
        
        resolved_backend = self._resolve_compute_backend(merged_config, task_type)
        ollama_config = self._get_ollama_config_for_backend(merged_config)
        merged_config['_resolved_backend'] = resolved_backend
        merged_config['_ollama_config'] = ollama_config
        
        logger.info(f"Processing {task_type} for {symbol} (GPU {gpu_index}, backend: {resolved_backend})")
        
        df = self._fetch_stock_data(symbol, merged_config)
        logger.info(f"Fetched {len(df)} data points for {symbol}")
        
        # Route ALL *_prediction task types to _run_model_prediction (which handles all model types)
        if task_type.endswith('_prediction'):
            # Extract model_type from task_type (e.g., 'xgboost_prediction' -> 'xgboost')
            inferred_model_type = task_type.replace('_prediction', '')
            if inferred_model_type == 'lstm' or inferred_model_type == 'model':
                # For 'lstm_prediction' or 'model_prediction', use config's model_type
                pass
            elif 'model_type' not in merged_config:
                merged_config['model_type'] = inferred_model_type
            logger.info(f"Processing {task_type} for {symbol} (GPU {gpu_index}, backend: {resolved_backend}, route: ml_prediction, model_type: {merged_config.get('model_type')})")
            return self._run_model_prediction(symbol, df, merged_config, batch_id=batch_id, gpu_index=gpu_index)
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
        """Get multiple queued items for parallel processing.
        
        Single-container mode: no backend filtering - worker handles all job types.
        Uses atomic claim to prevent race conditions.
        """
        items = []
        for _ in range(max_items):
            # No backend filter - single worker handles all job types
            item = BatchJobRepository.claim_next_queued_item_atomic(backend=None)
            if item:
                _config = json.loads(item.get('config_json', '{}') or '{}')
                _model_type = _config.get('model_type') or item.get('task_type', '')
                logger.info(
                    "ATOMIC_CLAIMED id=%s task_type=%s model_type=%s",
                    item.get('id'), item.get('task_type'), _model_type
                )
                items.append(item)
            else:
                break
        return items
    
    def _process_single_job(self, item: dict, gpu_index: int) -> tuple:
        """Process a single job and return (item_id, result/error, success).
        
        Note: Job is already atomically claimed by _get_queued_batch_items().
        This method validates backend and processes the job.
        """
        item_id = item['id']
        symbol = item['symbol']
        task_type = item['task_type']
        
        logger.info(f"JOB_START job_id={item_id} ticker={symbol} type={task_type} gpu={gpu_index}")
        
        # Single-container mode: no backend validation needed - worker handles all types
        # Confirm start and increment attempts
        BatchJobRepository.confirm_job_start(item_id)
        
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
            logger.info(f"BUNDLE_DONE job_id={item_id} ticker={symbol}")
            
            logger.info(f"JOB_END job_id={item_id} ticker={symbol} status=completed duration={processing_time:.2f}s")
            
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
            tb_str = traceback.format_exc()
            logger.exception(f"Job {item_id} failed: {error_msg}")
            BatchJobRepository.fail_job_item(item_id, error_msg, traceback_str=tb_str)
            
            self._write_report_artifact(
                item=item,
                result=None,
                success=False,
                error_message=error_msg,
                processing_time=processing_time
            )
            logger.info(f"JOB_END job_id={item_id} ticker={symbol} status=failed duration={processing_time:.2f}s")
            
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
    
    def run(self):
        logger.info(f"Batch worker started. Poll interval: {self.poll_interval}s")
        init_database()
        init_prediction_db()
        init_prediction_tracker_db()
        
        while self.running:
            try:
                self._maybe_run_cache_cleanup()
                
                self._maybe_run_settlement_worker()
                
                self._check_scheduled_batches()
                
                pred_job = PredictionJobRepository.get_next_queued_job()
                if pred_job:
                    self._process_prediction_job(pred_job)
                    time.sleep(1)
                    continue
                
                items = self._get_queued_batch_items(max_items=2)
                
                if len(items) >= 2:
                    any_uses_remote = False
                    for check_item in items:
                        check_config = json.loads(check_item.get('config_json', '{}') or '{}')
                        check_batch_config = json.loads(check_item.get('batch_config', '{}') or '{}')
                        check_ml_backend = check_batch_config.get('ml_compute_backend', check_config.get('ml_compute_backend', 'auto'))
                        if check_ml_backend == 'gpu_server' or (check_ml_backend == 'auto' and self._should_use_remote_training()):
                            any_uses_remote = True
                            break
                    
                    if any_uses_remote:
                        logger.info(f"Processing {len(items)} jobs in parallel across GPUs")
                        results = self._process_jobs_parallel(items)
                        logger.info(f"Parallel batch completed: {len([r for r in results if r[2]])} succeeded, {len([r for r in results if not r[2]])} failed")
                        time.sleep(1)
                        continue
                
                item = items[0] if items else None
                
                if item:
                    item_id = item['id']
                    symbol = item['symbol']
                    task_type = item['task_type']
                    
                    logger.info(f"JOB_START job_id={item_id} ticker={symbol} type={task_type}")
                    
                    # Single-container mode: no backend validation needed
                    # Confirm start and increment attempts
                    BatchJobRepository.confirm_job_start(item_id)
                    
                    start_time = time.time()
                    job_completed = False
                    
                    try:
                        gpu_index = 0
                        job_config = json.loads(item.get('config_json', '{}') or '{}')
                        job_batch_config = json.loads(item.get('batch_config', '{}') or '{}')
                        job_ml_backend = job_batch_config.get('ml_compute_backend', job_config.get('ml_compute_backend', 'auto'))
                        
                        job_uses_remote = (job_ml_backend == 'gpu_server') or (
                            job_ml_backend == 'auto' and self.compute_orchestrator and self._should_use_remote_training()
                        )
                        
                        if self.compute_orchestrator and job_uses_remote:
                            try:
                                gpu_index = self.compute_orchestrator.select_gpu_for_training()
                                logger.info(f"Selected GPU {gpu_index} for job {item_id} (ml_backend={job_ml_backend})")
                            except Exception as e:
                                logger.warning(f"GPU selection failed, using GPU 0: {e}")
                        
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
                            
                            BatchJobRepository.update_heartbeat(item_id, stage='bundling')
                            
                            if not BatchJobRepository.is_item_still_active(item_id):
                                logger.warning(f"Job {item_id} was cancelled during processing (batch ended early), discarding results")
                                job_completed = True
                            else:
                                summary = self._generate_summary(result)
                                
                                BatchJobRepository.complete_job_item(
                                    item_id=item_id,
                                    report=result,
                                    summary=summary
                                )
                                job_completed = True
                                
                                self._write_report_artifact(
                                    item=item,
                                    result=result,
                                    success=True,
                                    processing_time=processing_time
                                )
                                logger.info(f"BUNDLE_DONE job_id={item_id} ticker={symbol}")
                                
                                logger.info(f"JOB_END job_id={item_id} ticker={symbol} status=completed duration={processing_time:.2f}s")
                        else:
                            processing_time = time.time() - start_time
                            error_msg = f"{type(last_error).__name__}: {str(last_error)}" if last_error else "Unknown error"
                            current_attempts = BatchJobRepository.get_item_attempts(item_id)
                            
                            if current_attempts < self.max_attempts:
                                logger.warning(f"Job {item_id} failed (attempt {current_attempts}/{self.max_attempts}), will retry: {error_msg}")
                                BatchJobRepository.requeue_for_retry(item_id)
                                job_completed = True
                                logger.info(f"JOB_END job_id={item_id} ticker={symbol} status=requeued duration={processing_time:.2f}s")
                            else:
                                tb_str = traceback.format_exc()
                                logger.error(f"Job {item_id} failed after {current_attempts} attempts: {error_msg}")
                                logger.error(tb_str)
                                BatchJobRepository.fail_job_item(item_id, error_msg, traceback_str=tb_str)
                                job_completed = True
                                
                                self._write_report_artifact(
                                    item=item,
                                    result=None,
                                    success=False,
                                    error_message=error_msg,
                                    processing_time=processing_time
                                )
                                logger.info(f"JOB_END job_id={item_id} ticker={symbol} status=failed duration={processing_time:.2f}s")
                    
                    except Exception as e:
                        processing_time = time.time() - start_time
                        error_tb = traceback.format_exc(limit=50)
                        safe_tb = error_tb[-8000:] if len(error_tb) > 8000 else error_tb
                        error_msg = f"Post-processing exception: {type(e).__name__}: {str(e)}"
                        logger.error(f"Job {item_id} failed during post-processing: {error_msg}")
                        logger.error(safe_tb)
                        
                        try:
                            BatchJobRepository.fail_job_item(item_id, error_msg, traceback_str=safe_tb)
                            job_completed = True
                            logger.info(f"JOB_END job_id={item_id} ticker={symbol} status=failed duration={processing_time:.2f}s")
                        except Exception as db_error:
                            logger.critical(f"Failed to update job {item_id} status to failed: {db_error}")
                    
                    finally:
                        if not job_completed:
                            logger.warning(f"Job {item_id} did not reach terminal state, marking as failed")
                            try:
                                BatchJobRepository.fail_job_item(item_id, "Job did not complete - status forced to failed")
                            except Exception as final_error:
                                logger.critical(f"Failed to force-fail job {item_id}: {final_error}")
                        
                        _cleanup_after_job(WORKER_BACKEND)
                    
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
    parser.add_argument('--self-test', action='store_true',
                        help='Print effective env, imports, _make_rnn() choice, and exit')
    parser.add_argument('--legacy', action='store_true',
                        help='Legacy flag (no longer required, kept for compatibility)')
    
    args = parser.parse_args()
    
    # Self-test mode: print diagnostics and exit with appropriate code
    if args.self_test:
        rc = run_self_test(args)
        sys.exit(rc)
    
    # Single-container mode: no WORKER_BACKEND required
    # PyTorch uses GPU, TensorFlow uses CPU (forced in ml_trainer)
    logger.info("Batch worker starting (single-container mode: PyTorch GPU + TensorFlow CPU)")
    
    assert_gpu_available()
    
    # One-time migration: fix any legacy NULL backend jobs before strict claiming
    try:
        migration_results = BatchJobRepository.fix_null_backends()
        if migration_results['fixed'] > 0 or migration_results['failed'] > 0:
            logger.info(f"NULL_BACKEND_MIGRATION completed: {migration_results}")
    except Exception as e:
        logger.warning(f"NULL_BACKEND_MIGRATION skipped: {e}")
    
    worker = BatchWorker(poll_interval=args.poll_interval, max_attempts=args.max_attempts)
    
    if args.once:
        # Single-container mode: no backend filter needed
        item = BatchJobRepository.claim_next_queued_item_atomic(backend=None)
        if item:
            _config = json.loads(item.get('config_json', '{}') or '{}')
            _model_type = _config.get('model_type') or item.get('task_type', '')
            logger.info(
                "ATOMIC_CLAIMED id=%s task_type=%s model_type=%s",
                item.get('id'), item.get('task_type'), _model_type
            )
            
            # Confirm start and process
            BatchJobRepository.confirm_job_start(item['id'])
            try:
                result = worker.process_job_item(item)
                summary = worker._generate_summary(result)
                BatchJobRepository.complete_job_item(item['id'], result, summary)
                print(f"Completed: {summary}")
            except Exception as e:
                tb_str = traceback.format_exc()
                logger.exception(f"Job {item['id']} failed")
                BatchJobRepository.fail_job_item(item['id'], str(e), traceback_str=tb_str)
                print(f"Failed: {e}")
        else:
            print("No queued jobs")
    else:
        worker.run()


if __name__ == '__main__':
    main()
 