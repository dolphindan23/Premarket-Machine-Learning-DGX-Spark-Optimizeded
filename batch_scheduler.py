#!/usr/bin/env python3
"""
Batch Scheduler - Stateless scheduler for daily/hourly report generation.

Triggered by cron/systemd timer. Enqueues batch jobs using BatchJobRepository
and tracks runs in Postgres (report_runs table) for idempotency.

Usage:
    SCHEDULE_MODE=daily python batch_scheduler.py
    SCHEDULE_MODE=hourly python batch_scheduler.py
    SCHEDULE_MODE=debate python batch_scheduler.py

Environment variables:
    SCHEDULE_MODE: daily, hourly, or debate (default: daily)
    SCHEDULER_TICKERS_CSV: comma-separated list of tickers (optional)
    DATA_SOURCE: kaggle, csv, alphavantage (default: kaggle)
    KAGGLE_DATASET: sp100, nasdaq, maang (default: sp100)
    LOOKBACK_DAYS: number of days for training data (default: 365)
    FORECAST_DAYS: number of days to predict (default: 5)
    EPOCHS: training epochs for neural network models (default: 10)
    MODEL_TYPE: lstm, gru, xgboost, etc (required, no default)
"""

import os
import sys
import json
import logging
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.batch_jobs_db import BatchJobRepository, init_database

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

SCHEDULER_CONFIG_PATH = "data_cache/scheduler_config.json"

FALLBACK_DAILY_TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN",
    "META", "TSLA", "BRK-B", "UNH", "XOM",
    "JNJ", "JPM", "V", "PG", "MA",
    "HD", "CVX", "MRK", "ABBV", "LLY",
    "PEP", "KO", "AVGO", "COST", "TMO"
]

FALLBACK_DEBATE_TICKERS = ["NVDA", "TSLA", "AAPL", "META", "AMZN"]

FALLBACK_HOURLY_TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN",
    "META", "TSLA", "JPM", "V", "MA"
]


def load_scheduler_config() -> Dict[str, Any]:
    """Load scheduler configuration from JSON file."""
    try:
        with open(SCHEDULER_CONFIG_PATH, 'r') as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Could not load scheduler config: {e}, using fallbacks")
        return {
            "automation_enabled": False,
            "templates": {
                "daily_top25": {"enabled": False, "tickers": FALLBACK_DAILY_TICKERS},
                "daily_debate": {"enabled": False, "tickers": FALLBACK_DEBATE_TICKERS},
                "hourly_hotlist": {"enabled": False, "tickers": FALLBACK_HOURLY_TICKERS}
            }
        }


def get_template_tickers(template_key: str) -> List[str]:
    """Get tickers for a specific template from config."""
    config = load_scheduler_config()
    templates = config.get("templates", {})
    template = templates.get(template_key, {})
    tickers = template.get("tickers", [])
    if tickers:
        return tickers
    if template_key == "daily_top25":
        return FALLBACK_DAILY_TICKERS
    elif template_key == "daily_debate":
        return FALLBACK_DEBATE_TICKERS
    elif template_key == "hourly_hotlist":
        return FALLBACK_HOURLY_TICKERS
    return FALLBACK_DAILY_TICKERS


def is_automation_enabled() -> bool:
    """Check if automation is enabled in config."""
    config = load_scheduler_config()
    return config.get("automation_enabled", False)


def is_template_enabled(template_key: str) -> bool:
    """Check if a specific template is enabled."""
    config = load_scheduler_config()
    templates = config.get("templates", {})
    template = templates.get(template_key, {})
    return template.get("enabled", False)


def get_daily_tickers() -> List[str]:
    """Get daily tickers from config or fallback."""
    return get_template_tickers("daily_top25")

def get_debate_tickers() -> List[str]:
    """Get debate tickers from config or fallback."""
    return get_template_tickers("daily_debate")

def get_hourly_tickers() -> List[str]:
    """Get hourly tickers from config or fallback."""
    return get_template_tickers("hourly_hotlist")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def run_key_daily(dt: datetime) -> str:
    """Generate daily run key: YYYY-MM-DD"""
    return dt.strftime("%Y-%m-%d")


def run_key_hourly(dt: datetime) -> str:
    """Generate hourly run key: YYYY-MM-DDTHH"""
    return dt.strftime("%Y-%m-%dT%H")


def get_tickers_from_env(limit: int = 25, default_list: List[str] = None) -> List[str]:
    """Get tickers from SCHEDULER_TICKERS_CSV or use default list."""
    csv = os.getenv("SCHEDULER_TICKERS_CSV", "")
    if csv.strip():
        tickers = [t.strip().upper() for t in csv.split(",") if t.strip()]
        return tickers[:limit]
    return (default_list or get_daily_tickers())[:limit]


def build_batch_config() -> Dict[str, Any]:
    """Build batch configuration from environment variables.
    
    Note: Scheduled batches default to gpu_server (remote) and are LOCKED to prevent
    fallback to local DGX Spark. Only gpu_server and thor_jetson are allowed.
    
    model_type defaults to 'xgboost' for scheduled batches if MODEL_TYPE env var is not set.
    This can be overridden by template settings via apply_template_settings().
    """
    model_type = os.getenv("MODEL_TYPE") or "xgboost"
    return {
        "data_source": os.getenv("DATA_SOURCE", "kaggle"),
        "kaggle_dataset": os.getenv("KAGGLE_DATASET", "sp100"),
        "csv_file_path": os.getenv("CSV_FILE_PATH", ""),
        "lookback_days": int(os.getenv("LOOKBACK_DAYS", "365")),
        "forecast_days": int(os.getenv("FORECAST_DAYS", "5")),
        "epochs": int(os.getenv("EPOCHS", "10")),
        "model_type": model_type,
        "n_estimators": int(os.getenv("N_ESTIMATORS", "100")),
        "prompt_version": os.getenv("PROMPT_VERSION", "agents_v1"),
        "engine": os.getenv("ENGINE", "multi_agent_orchestrator"),
        "compute_backend": os.getenv("BATCH_COMPUTE_BACKEND", "gpu_server"),
        "backend_locked": True,
        "allowed_backends": ["gpu_server", "thor_jetson"],
    }


def create_report_run(
    schedule_name: str,
    run_key: str,
    tickers: List[str],
    task_types: List[str],
    config: Dict[str, Any],
    batch_id: str
) -> Optional[Dict[str, Any]]:
    """Create a report run in Postgres. Returns None if already exists (idempotency)."""
    try:
        from api.db import ReportRunRepository
        
        run = ReportRunRepository.create_run(
            schedule_name=schedule_name,
            run_key=run_key,
            as_of=utc_now(),
            tickers=tickers,
            task_types=task_types,
            config=config,
            batch_id=batch_id
        )
        return run
    except Exception as e:
        logger.warning(f"Could not create report run in Postgres: {e}")
        return None


def get_template_scheduled_times(template_key: str) -> List[str]:
    """Get scheduled run times for a template from config."""
    config = load_scheduler_config()
    templates = config.get("templates", {})
    template = templates.get(template_key, {})
    return template.get("times", ["09:30"])


def enqueue_batch(
    name: str,
    tickers: List[str],
    task_types: List[str],
    config: Dict[str, Any],
    priority: int = 50,
    schedule_name: str = None,
    run_key: str = None,
    scheduled_at: datetime = None
) -> Optional[str]:
    """Create a batch with job items and queue it.
    
    Note: model_type must be specified in config for prediction tasks (model_prediction or *_prediction).
    """
    has_prediction_task = any(t == 'model_prediction' or t.endswith('_prediction') for t in task_types)
    if has_prediction_task and not config.get('model_type'):
        logger.error(f"Prediction task requires model_type but config has: {config.get('model_type')}")
        raise ValueError("model_type is required in config for prediction tasks")
    
    report_run_id = None
    postgres_available = False
    postgres_duplicate = False
    
    if schedule_name and run_key:
        try:
            from api.db import ReportRunRepository, get_db_connection
            conn = get_db_connection()
            if conn:
                postgres_available = True
                conn.close()
                run = ReportRunRepository.create_run(
                    schedule_name=schedule_name,
                    run_key=run_key,
                    as_of=utc_now(),
                    tickers=tickers,
                    task_types=task_types,
                    config=config,
                    batch_id=None
                )
                if run is None:
                    postgres_duplicate = True
                    logger.info(f"Run already exists in Postgres for {schedule_name}/{run_key}")
                else:
                    report_run_id = str(run['id'])
                    logger.info(f"Created report_run {report_run_id} for {schedule_name}/{run_key}")
            else:
                logger.debug("Postgres unavailable, using SQLite-only idempotency")
        except Exception as e:
            logger.warning(f"Could not check/create report run: {e}")
    
    if postgres_duplicate:
        logger.info("Skipping batch creation - duplicate found in Postgres")
        return None
    
    if schedule_name and run_key:
        batch_id = BatchJobRepository.create_batch_if_not_exists(name=name, owner="scheduler", config=config, scheduled_at=scheduled_at)
        if batch_id is None:
            logger.info(f"Batch with name '{name}' already exists in SQLite - skipping")
            return None
    else:
        batch_id = BatchJobRepository.create_batch(name=name, owner="scheduler", config=config, scheduled_at=scheduled_at)
    
    if report_run_id:
        try:
            from api.db import get_db_connection
            conn = get_db_connection()
            if conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE report_runs SET batch_id = %s WHERE id = %s",
                        (batch_id, report_run_id)
                    )
                    conn.commit()
                conn.close()
        except Exception as e:
            logger.warning(f"Could not update report_run with batch_id: {e}")
    
    item_config = config.copy()
    item_config['report_run_id'] = report_run_id
    item_config['schedule_name'] = schedule_name
    item_config['run_key'] = run_key
    
    for symbol in tickers:
        for task_type in task_types:
            BatchJobRepository.add_job_item(
                batch_id=batch_id,
                symbol=symbol,
                task_type=task_type,
                config=item_config,
                priority=priority
            )
    
    BatchJobRepository.queue_batch(batch_id)
    
    logger.info(f"Queued batch {batch_id}: {name} ({len(tickers)} tickers x {len(task_types)} tasks = {len(tickers) * len(task_types)} items)")
    
    return batch_id


def apply_template_settings(batch_config: Dict[str, Any], template_key: str) -> Dict[str, Any]:
    """Apply template settings (compute_backend, epochs, etc.) to batch config."""
    scheduler_config = load_scheduler_config()
    template = scheduler_config.get("templates", {}).get(template_key, {})
    
    if template.get("compute_backend"):
        batch_config["compute_backend"] = template["compute_backend"]
    if template.get("ml_compute_backend"):
        batch_config["ml_compute_backend"] = template["ml_compute_backend"]
    if template.get("ai_compute_backend"):
        batch_config["ai_compute_backend"] = template["ai_compute_backend"]
    if template.get("backend_locked") is not None:
        batch_config["backend_locked"] = template["backend_locked"]
    if template.get("lookback_days"):
        batch_config["lookback_days"] = template["lookback_days"]
    if template.get("forecast_days"):
        batch_config["forecast_days"] = template["forecast_days"]
    if template.get("epochs"):
        batch_config["epochs"] = template["epochs"]
    if template.get("model_type"):
        batch_config["model_type"] = template["model_type"]
    if template.get("monte_carlo_samples"):
        batch_config["monte_carlo_samples"] = template["monte_carlo_samples"]
    if template.get("deep_llm_model"):
        batch_config["llm_model_deep"] = template["deep_llm_model"]
    if template.get("quick_llm_model"):
        batch_config["llm_model_quick"] = template["quick_llm_model"]
    
    return batch_config


def run_daily():
    """Run daily top 25 analysis batch."""
    dt = utc_now()
    run_key = run_key_daily(dt)
    schedule_name = "daily_top25"
    
    tickers = get_tickers_from_env(limit=25, default_list=get_daily_tickers())
    task_types = ["technical_analysis", "model_prediction", "agent_quick"]
    config = apply_template_settings(build_batch_config(), schedule_name)
    
    batch_id = enqueue_batch(
        name=f"Daily Top25 {run_key}",
        tickers=tickers,
        task_types=task_types,
        config=config,
        priority=40,
        schedule_name=schedule_name,
        run_key=run_key
    )
    
    if batch_id:
        logger.info(f"Daily run scheduled: {schedule_name}/{run_key} -> batch {batch_id}")
    else:
        logger.info(f"Daily run already exists or failed: {schedule_name}/{run_key}")


def run_daily_debate():
    """Run daily featured debate batch (premium content - top 5 tickers)."""
    dt = utc_now()
    run_key = run_key_daily(dt)
    schedule_name = "daily_debate"
    
    tickers = get_tickers_from_env(limit=5, default_list=get_debate_tickers())
    task_types = ["agent_debate"]
    config = apply_template_settings(build_batch_config(), schedule_name)
    
    batch_id = enqueue_batch(
        name=f"Daily Debate {run_key}",
        tickers=tickers,
        task_types=task_types,
        config=config,
        priority=35,
        schedule_name=schedule_name,
        run_key=run_key
    )
    
    if batch_id:
        logger.info(f"Debate run scheduled: {schedule_name}/{run_key} -> batch {batch_id}")
    else:
        logger.info(f"Debate run already exists or failed: {schedule_name}/{run_key}")


def run_hourly():
    """Run hourly hotlist refresh (light analysis for top 10)."""
    dt = utc_now()
    run_key = run_key_hourly(dt)
    schedule_name = "hourly_hotlist"
    
    tickers = get_tickers_from_env(limit=10, default_list=get_hourly_tickers())
    task_types = ["agent_quick"]
    config = apply_template_settings(build_batch_config(), schedule_name)
    
    batch_id = enqueue_batch(
        name=f"Hourly Hotlist {run_key}",
        tickers=tickers,
        task_types=task_types,
        config=config,
        priority=60,
        schedule_name=schedule_name,
        run_key=run_key
    )
    
    if batch_id:
        logger.info(f"Hourly run scheduled: {schedule_name}/{run_key} -> batch {batch_id}")
    else:
        logger.info(f"Hourly run already exists or failed: {schedule_name}/{run_key}")


def run_auto():
    """Run automation mode - creates scheduled batches based on configured times."""
    config = load_scheduler_config()
    
    if not config.get("automation_enabled", False):
        logger.info("Automation is disabled in config")
        return
    
    templates = config.get("templates", {})
    tz_name = config.get("timezone", "America/New_York")
    
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(tz_name)
    except:
        tz = None
    
    today = datetime.now(tz) if tz else datetime.now()
    
    # Handle daily templates (daily_top25, daily_debate) - scheduled at specific times
    for template_key in ["daily_top25", "daily_debate"]:
        template = templates.get(template_key, {})
        if not template.get("enabled", False):
            logger.info(f"Template {template_key} is disabled, skipping")
            continue
        
        times = template.get("times", [])
        tickers = template.get("tickers", [])
        
        if not tickers:
            logger.warning(f"No tickers configured for {template_key}")
            continue
        
        for time_str in times:
            try:
                hour, minute = map(int, time_str.split(":"))
                scheduled_dt = today.replace(hour=hour, minute=minute, second=0, microsecond=0)
                
                if scheduled_dt <= datetime.now(tz) if tz else datetime.now():
                    scheduled_dt = scheduled_dt + timedelta(days=1)
                
                run_key = f"{scheduled_dt.strftime('%Y-%m-%d')}T{time_str}"
                
                if template_key == "daily_top25":
                    task_types = template.get("task_types", ["technical_analysis", "lstm_prediction", "agent_quick"])
                    name = f"Auto Daily Top25 {run_key}"
                else:
                    task_types = template.get("task_types", ["agent_debate"])
                    name = f"Auto Daily Debate {run_key}"
                
                batch_config = apply_template_settings(build_batch_config(), template_key)
                
                batch_id = enqueue_batch(
                    name=name,
                    tickers=tickers[:25] if template_key == "daily_top25" else tickers[:5],
                    task_types=task_types,
                    config=batch_config,
                    priority=40 if template_key == "daily_top25" else 35,
                    schedule_name=template_key,
                    run_key=run_key,
                    scheduled_at=scheduled_dt
                )
                
                if batch_id:
                    logger.info(f"Created scheduled batch {batch_id} for {template_key} at {time_str}")
                else:
                    logger.info(f"Batch already exists for {template_key}/{run_key}")
                    
            except Exception as e:
                logger.error(f"Error scheduling {template_key} at {time_str}: {e}")
    
    # Handle hourly_hotlist template - runs every hour on the hour
    hourly_template = templates.get("hourly_hotlist", {})
    if hourly_template.get("enabled", False):
        tickers = hourly_template.get("tickers", [])
        if not tickers:
            tickers = get_hourly_tickers()
        
        # Schedule for the next hour
        next_hour = today.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        hour_position = hourly_template.get("hour_position", 0)  # minutes offset within the hour
        scheduled_dt = next_hour.replace(minute=hour_position)
        
        run_key = run_key_hourly(scheduled_dt)
        task_types = hourly_template.get("task_types", ["agent_quick"])
        name = f"Auto Hourly Hotlist {run_key}"
        
        batch_config = apply_template_settings(build_batch_config(), "hourly_hotlist")
        
        batch_id = enqueue_batch(
            name=name,
            tickers=tickers[:10],
            task_types=task_types,
            config=batch_config,
            priority=60,
            schedule_name="hourly_hotlist",
            run_key=run_key,
            scheduled_at=scheduled_dt
        )
        
        if batch_id:
            logger.info(f"Created scheduled batch {batch_id} for hourly_hotlist at {scheduled_dt}")
        else:
            logger.info(f"Batch already exists for hourly_hotlist/{run_key}")


def main():
    """Main entry point for the scheduler."""
    init_database()
    
    mode = os.getenv("SCHEDULE_MODE", "daily").lower()
    
    logger.info(f"Batch scheduler starting in {mode} mode")
    
    if mode == "daily":
        run_daily()
    elif mode == "debate":
        run_daily_debate()
    elif mode == "hourly":
        run_hourly()
    elif mode == "all_daily":
        run_daily()
        run_daily_debate()
    elif mode == "auto":
        run_auto()
    else:
        logger.error(f"Unknown SCHEDULE_MODE: {mode}")
        logger.info("Valid modes: daily, debate, hourly, all_daily, auto")
        sys.exit(1)
    
    logger.info("Scheduler completed")


if __name__ == "__main__":
    main()
