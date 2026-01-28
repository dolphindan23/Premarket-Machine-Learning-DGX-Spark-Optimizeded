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
