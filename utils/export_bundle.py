"""
Export Bundle Generator - Creates stable ZIP archives for approved report runs.

Bundle Format (v1):
  {schedule_name}_{run_key}.zip
  ├── manifest.json           # Bundle metadata
  ├── run_summary.json        # Aggregated run data
  └── {TICKER}/
      ├── report.json         # Raw prediction data
      ├── report.html         # Human-readable HTML report
      └── report.pdf          # Print-ready PDF report
"""

import json
import zipfile
import logging
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

BUNDLE_VERSION = "1.1.0"
REPORTS_BASE_DIR = "reports"
BUNDLES_BASE_DIR = "bundles"


def get_bundle_path(schedule_name: str, run_key: str) -> Path:
    """Get the path for a bundle ZIP file."""
    sanitized_name = schedule_name.replace("/", "_").replace("\\", "_")
    sanitized_key = run_key.replace("/", "_").replace("\\", "_").replace(":", "-")
    return Path(BUNDLES_BASE_DIR) / f"{sanitized_name}_{sanitized_key}.zip"


def get_run_dir(schedule_name: str, run_key: str) -> Path:
    """Get the directory path for a run's artifacts."""
    return Path(REPORTS_BASE_DIR) / schedule_name / run_key


class ExportBundleGenerator:
    """Generates stable ZIP bundles for approved report runs."""
    
    def __init__(
        self,
        run_id: str,
        schedule_name: str,
        run_key: str,
        tickers: List[str],
        task_types: List[str],
        approved_by: str,
        approved_at: datetime = None,
        config: Dict[str, Any] = None
    ):
        self.run_id = run_id
        self.schedule_name = schedule_name
        self.run_key = run_key
        self.tickers = tickers
        self.task_types = task_types
        self.approved_by = approved_by
        self.approved_at = approved_at or datetime.utcnow()
        self.config = config or {}
        
        self.run_dir = get_run_dir(schedule_name, run_key)
        self.bundle_path = get_bundle_path(schedule_name, run_key)
        
    def generate(self) -> Optional[str]:
        """
        Generate the ZIP bundle for this run.
        
        Returns the path to the generated ZIP file, or None on failure.
        """
        Path(BUNDLES_BASE_DIR).mkdir(parents=True, exist_ok=True)
        
        if not self.run_dir.exists():
            logger.error(f"Run directory does not exist: {self.run_dir}")
            return None
        
        try:
            with zipfile.ZipFile(self.bundle_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                manifest = self._create_manifest()
                zf.writestr("manifest.json", json.dumps(manifest, indent=2, default=str))
                
                run_summary_path = self.run_dir / "run_summary.json"
                if run_summary_path.exists():
                    zf.write(run_summary_path, "run_summary.json")
                else:
                    summary = self._generate_run_summary()
                    zf.writestr("run_summary.json", json.dumps(summary, indent=2, default=str))
                
                files_added = 0
                for ticker in self.tickers:
                    ticker_dir = self.run_dir / ticker.upper()
                    if not ticker_dir.exists():
                        logger.warning(f"Ticker directory missing: {ticker_dir}")
                        continue
                    
                    for artifact_file in ["report.json", "report.html", "report.pdf", "chart_data.json", "price_history.json", "indicators.json", "lstm.json"]:
                        file_path = ticker_dir / artifact_file
                        if file_path.exists():
                            arc_name = f"{ticker.upper()}/{artifact_file}"
                            zf.write(file_path, arc_name)
                            files_added += 1
                        else:
                            logger.debug(f"Artifact missing: {file_path}")
                
                logger.info(f"Bundle generated: {self.bundle_path} ({files_added} files)")
            
            return str(self.bundle_path)
            
        except Exception as e:
            logger.error(f"Failed to generate bundle: {e}")
            if self.bundle_path.exists():
                self.bundle_path.unlink()
            return None
    
    def _create_manifest(self) -> Dict[str, Any]:
        """Create the bundle manifest with complete hyperparameters."""
        from utils.training_config_schema import get_all_hyperparameters_dict
        all_hyperparams = get_all_hyperparameters_dict(self.config)
        
        return {
            "bundle_version": BUNDLE_VERSION,
            "schema_version": 2,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": "PreMarketML Export Bundle Generator",
            "run": {
                "report_run_id": self.run_id,
                "schedule_name": self.schedule_name,
                "run_key": self.run_key,
                "tickers": self.tickers,
                "task_types": self.task_types
            },
            "approval": {
                "approved_by": self.approved_by,
                "approved_at": self.approved_at.isoformat() + "Z" if self.approved_at else None
            },
            "generation": {
                "compute_backend": self.config.get("compute_backend"),
                "llm_model": self.config.get("llm_model"),
                "vision_model": self.config.get("vision_model"),
                "engine": self.config.get("engine"),
                "provider": self.config.get("provider", "ollama"),
                "prompt_version": self.config.get("prompt_version"),
                "dataset_version": self.config.get("dataset_version"),
                "data_source": self.config.get("data_source"),
                "kaggle_dataset": self.config.get("kaggle_dataset"),
                "ml_compute_backend": self.config.get("ml_compute_backend"),
                "ai_compute_backend": self.config.get("ai_compute_backend"),
            },
            "model_params": {
                "model_type": self.config.get("model_type"),
                "lookback_days": self.config.get("lookback_days", self.config.get("lookback")),
                "forecast_days": self.config.get("forecast_days"),
                "epochs": self.config.get("epochs"),
                "batch_size": self.config.get("batch_size"),
                "lstm_units": self.config.get("lstm_units"),
                "dropout_rate": self.config.get("dropout_rate"),
                "learning_rate": self.config.get("learning_rate"),
            },
            "tree_model_params": {
                "xgboost_n_estimators": self.config.get("xgboost_n_estimators"),
                "xgboost_max_depth": self.config.get("xgboost_max_depth"),
                "xgboost_learning_rate": self.config.get("xgboost_learning_rate"),
                "rf_n_estimators": self.config.get("rf_n_estimators"),
                "rf_max_depth": self.config.get("rf_max_depth"),
            },
            "ensemble_config": self.config.get("ensemble_config"),
            "hyperparameters": all_hyperparams,
            "contents": {
                "tickers": len(self.tickers),
                "expected_files_per_ticker": ["report.json", "report.html", "report.pdf", "chart_data.json", "price_history.json", "indicators.json", "lstm.json"]
            }
        }
    
    def _generate_run_summary(self) -> Dict[str, Any]:
        """Generate a run summary from individual ticker reports with complete hyperparameters."""
        from utils.training_config_schema import get_all_hyperparameters_dict
        all_hyperparams = get_all_hyperparameters_dict(self.config)
        
        summary = {
            "run_id": self.run_id,
            "schedule_name": self.schedule_name,
            "run_key": self.run_key,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "tickers": {},
            "aggregate": {
                "total_tickers": len(self.tickers),
                "bullish": 0,
                "bearish": 0,
                "neutral": 0,
                "unknown": 0
            },
            "hyperparameters": all_hyperparams,
            "training_config": {
                "model_type": self.config.get("model_type"),
                "epochs": self.config.get("epochs"),
                "batch_size": self.config.get("batch_size"),
                "lookback_days": self.config.get("lookback_days", self.config.get("lookback")),
                "forecast_days": self.config.get("forecast_days"),
                "lstm_units": self.config.get("lstm_units"),
                "dropout_rate": self.config.get("dropout_rate"),
                "learning_rate": self.config.get("learning_rate"),
                "xgboost_n_estimators": self.config.get("xgboost_n_estimators"),
                "xgboost_max_depth": self.config.get("xgboost_max_depth"),
                "xgboost_learning_rate": self.config.get("xgboost_learning_rate"),
                "rf_n_estimators": self.config.get("rf_n_estimators"),
                "rf_max_depth": self.config.get("rf_max_depth"),
                "ensemble_config": self.config.get("ensemble_config"),
            },
            "data_source": {
                "source": self.config.get("data_source"),
                "dataset": self.config.get("kaggle_dataset", self.config.get("dataset_name")),
            },
            "compute_config": {
                "ml_backend": self.config.get("ml_compute_backend", self.config.get("compute_backend")),
                "ai_backend": self.config.get("ai_compute_backend"),
                "llm_model": self.config.get("llm_model", self.config.get("deep_llm_model")),
            }
        }
        
        for ticker in self.tickers:
            ticker_upper = ticker.upper()
            report_path = self.run_dir / ticker_upper / "report.json"
            
            if report_path.exists():
                try:
                    with open(report_path, 'r') as f:
                        report_data = json.load(f)
                    
                    direction = report_data.get("direction", "unknown")
                    summary["tickers"][ticker_upper] = {
                        "direction": direction,
                        "confidence": report_data.get("confidence"),
                        "summary": report_data.get("summary"),
                        "task_type": report_data.get("task_type")
                    }
                    
                    if direction in ["bullish", "bearish", "neutral"]:
                        summary["aggregate"][direction] += 1
                    else:
                        summary["aggregate"]["unknown"] += 1
                        
                except Exception as e:
                    logger.warning(f"Failed to read report for {ticker}: {e}")
                    summary["tickers"][ticker_upper] = {"error": str(e)}
                    summary["aggregate"]["unknown"] += 1
            else:
                summary["tickers"][ticker_upper] = {"error": "No report found"}
                summary["aggregate"]["unknown"] += 1
        
        return summary


def generate_bundle_for_run(run_data: Dict[str, Any]) -> Optional[str]:
    """
    Convenience function to generate a bundle from run data.
    
    Args:
        run_data: Dictionary containing run metadata from ReportRunRepository
        
    Returns:
        Path to generated bundle, or None on failure
    """
    if not run_data.get("approved_at"):
        logger.error("Cannot generate bundle: run not approved")
        return None
    
    tickers = run_data.get("tickers", [])
    if isinstance(tickers, str):
        import json
        tickers = json.loads(tickers)
    
    task_types = run_data.get("task_types", [])
    if isinstance(task_types, str):
        import json
        task_types = json.loads(task_types)
    
    config = run_data.get("config", {})
    if isinstance(config, str):
        import json
        config = json.loads(config)
    
    generator = ExportBundleGenerator(
        run_id=str(run_data["id"]),
        schedule_name=run_data["schedule_name"],
        run_key=run_data["run_key"],
        tickers=tickers,
        task_types=task_types,
        approved_by=run_data.get("approved_by", "system"),
        approved_at=run_data.get("approved_at"),
        config=config
    )
    
    return generator.generate()


def get_bundle_info(bundle_path: str) -> Optional[Dict[str, Any]]:
    """Read the manifest from an existing bundle."""
    try:
        with zipfile.ZipFile(bundle_path, 'r') as zf:
            if "manifest.json" in zf.namelist():
                with zf.open("manifest.json") as f:
                    return json.load(f)
    except Exception as e:
        logger.error(f"Failed to read bundle info: {e}")
    return None


def list_bundles() -> List[Dict[str, Any]]:
    """List all available bundles with their metadata."""
    bundles = []
    bundle_dir = Path(BUNDLES_BASE_DIR)
    
    if not bundle_dir.exists():
        return bundles
    
    for zip_file in bundle_dir.glob("*.zip"):
        info = get_bundle_info(str(zip_file))
        if info:
            bundles.append({
                "path": str(zip_file),
                "filename": zip_file.name,
                "size_bytes": zip_file.stat().st_size,
                "manifest": info
            })
    
    return sorted(bundles, key=lambda x: x["manifest"].get("generated_at", ""), reverse=True)


def generate_prediction_history_payload(
    symbols: List[str],
    max_runs_per_symbol: int = 50,
    from_date: str = None,
    to_date: str = None
) -> Dict[str, Any]:
    """
    Generate prediction history payload for export bundle.
    
    Returns dict with:
        - index: predictions/index.json content
        - runs: dict of run_id -> run JSON content
    """
    from utils.prediction_tracker_db import PredictionTrackerRepository
    
    index_data = {
        "schema_version": "v1",
        "symbols": [],
        "runs": []
    }
    runs_data = {}
    
    for symbol in symbols:
        symbol_upper = symbol.upper()
        
        runs = PredictionTrackerRepository.list_runs(
            symbol=symbol_upper,
            limit=max_runs_per_symbol,
            from_date=from_date,
            to_date=to_date
        )
        
        if not runs:
            continue
        
        last_run = runs[0] if runs else None
        symbol_summary = {
            "symbol": symbol_upper,
            "timeframe": "1D",
            "run_count": len(runs),
            "last_run_at": last_run.get('as_of_ts') if last_run else None
        }
        index_data["symbols"].append(symbol_summary)
        
        for run in runs:
            run_id = run.get('id')
            if not run_id:
                continue
            
            run_detail = PredictionTrackerRepository.get_run_detail(run_id)
            if not run_detail:
                continue
            
            index_run = {
                "id": run_id,
                "symbol": symbol_upper,
                "timeframe": "1D",
                "as_of_ts": run_detail.get('as_of_ts'),
                "model_id": run_detail.get('model_type'),
                "model_version": run_detail.get('model_version'),
                "path": f"predictions/runs/{run_id}.json"
            }
            index_data["runs"].append(index_run)
            
            points = run_detail.get('points', [])
            formatted_points = []
            for pt in points:
                formatted_points.append({
                    "t": pt.get('t'),
                    "y_hat": pt.get('y_hat'),
                    "p10": pt.get('p10'),
                    "p50": pt.get('p50'),
                    "p90": pt.get('p90')
                })
            
            settlements = run_detail.get('settlements', [])
            formatted_settlements = []
            for s in settlements:
                formatted_settlements.append({
                    "horizon": s.get('horizon'),
                    "target_ts": s.get('target_ts'),
                    "y_actual": s.get('y_actual'),
                    "abs_err": s.get('abs_err'),
                    "pct_err": s.get('pct_err'),
                    "direction_ok": bool(s.get('direction_ok')) if s.get('direction_ok') is not None else None
                })
            
            run_json = {
                "schema_version": "v1",
                "id": run_id,
                "symbol": symbol_upper,
                "timeframe": "1D",
                "as_of_ts": run_detail.get('as_of_ts'),
                "base_price": run_detail.get('y0') or run_detail.get('current_price'),
                "model": {
                    "id": run_detail.get('model_type'),
                    "version": run_detail.get('model_version')
                },
                "points": formatted_points,
                "settlements": formatted_settlements
            }
            runs_data[run_id] = run_json
    
    return {
        "index": index_data,
        "runs": runs_data
    }


def write_prediction_history_to_zip(
    zf: zipfile.ZipFile,
    symbols: List[str],
    max_runs_per_symbol: int = 50,
    from_date: str = None,
    to_date: str = None
) -> int:
    """
    Write prediction history files to an open ZipFile.
    
    Returns number of runs written.
    """
    payload = generate_prediction_history_payload(
        symbols=symbols,
        max_runs_per_symbol=max_runs_per_symbol,
        from_date=from_date,
        to_date=to_date
    )
    
    zf.writestr("predictions/index.json", json.dumps(payload["index"], indent=2, default=str))
    
    runs_written = 0
    for run_id, run_data in payload["runs"].items():
        zf.writestr(f"predictions/runs/{run_id}.json", json.dumps(run_data, indent=2, default=str))
        runs_written += 1
    
    logger.info(f"Wrote {runs_written} prediction runs to bundle")
    return runs_written
