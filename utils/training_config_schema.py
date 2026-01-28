"""
Training Configuration Schema v1
Single source of truth for ML training hyperparameters shared by Predictions tab and BatchLab.
Provides versioned config, validation, migration, and help text for UI tooltips.
"""

import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List, Tuple
from enum import Enum
import logging

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0.0"


class ModelType(str, Enum):
    LSTM = "lstm"
    GRU = "gru"
    BIDIRECTIONAL_LSTM = "bidirectional_lstm"
    CONV1D_LSTM = "conv1d_lstm"
    XGBOOST = "xgboost"
    RANDOM_FOREST = "random_forest"
    TRANSFORMER = "transformer"
    ENSEMBLE = "ensemble"


class EnsembleType(str, Enum):
    VOTING = "voting"
    BAGGING = "bagging"
    STACKING = "stacking"
    BLEND = "blend"


HYPERPARAMETER_HELP = {
    'epochs': {
        'label': 'Training Epochs',
        'help': (
            "Number of complete passes through the training data. "
            "More epochs = better learning, but too many can cause overfitting. "
            "For most stocks, 50-100 epochs works well. Increase if validation loss still decreasing. "
            "Reduce if you see training loss much lower than validation loss (overfitting)."
        ),
        'min': 10,
        'max': 200,
        'default': 50,
        'step': 10
    },
    'batch_size': {
        'label': 'Batch Size',
        'help': (
            "Number of samples processed before updating model weights. "
            "Smaller batches (16-32): more frequent updates, better for noisy data, slower training. "
            "Larger batches (128-256): smoother gradients, faster training, needs more GPU memory. "
            "If you get OOM errors, reduce batch size. DGX Spark can typically handle 128-256."
        ),
        'options': [16, 32, 64, 128, 256],
        'default': 64,
        'autotune_range': [256, 512, 1024, 2048]
    },
    'lookback': {
        'label': 'Lookback Period (days)',
        'help': (
            "How many days of historical data the model sees at once. "
            "Short (30-60): best for short-term momentum patterns. "
            "Medium (60-120): good for swing trading signals. "
            "Long (120-180): captures broader trends but may dilute recent signals. "
            "⚠️ Beyond 180 days: Risk of signal dilution from old market regimes. "
            "⚠️ Beyond 365 days: LSTM gradient issues, old data may hurt predictions. "
            "Markets change - 2020 data describes a different market than 2024."
        ),
        'min': 10,
        'max_lstm': 365,
        'max_ensemble': 720,
        'default': 60,
        'step': 10,
        'warning_threshold': 180,
        'danger_threshold': 365
    },
    'forecast_days': {
        'label': 'Forecast Days',
        'help': (
            "How many days ahead to predict. "
            "Short (1-3): highest accuracy, good for day/swing trading. "
            "Medium (5-7): balanced accuracy and planning horizon. "
            "Long (10-30): lower accuracy, useful for position building. "
            "Accuracy typically decreases with longer forecast horizons."
        ),
        'min': 1,
        'max': 30,
        'default': 5,
        'step': 1
    },
    'lstm_units': {
        'label': 'LSTM Units',
        'help': (
            "Number of memory cells in LSTM layers. "
            "More units = more model capacity, but also more training time and overfitting risk. "
            "64-128: good for simple patterns, faster training. "
            "256-512: captures complex patterns, needs more data. "
            "Start with 128, increase if model underfits."
        ),
        'options': [64, 128, 256, 512],
        'default': 128
    },
    'dropout_rate': {
        'label': 'Dropout Rate',
        'help': (
            "Fraction of neurons randomly deactivated during training to prevent overfitting. "
            "0.1-0.2: mild regularization, preserves more learning capacity. "
            "0.3-0.5: stronger regularization, better for small datasets. "
            "Use higher dropout if you see large gap between training and validation loss."
        ),
        'min': 0.0,
        'max': 0.5,
        'default': 0.2,
        'step': 0.05
    },
    'learning_rate': {
        'label': 'Learning Rate',
        'help': (
            "How quickly the model adjusts weights during training. "
            "Higher (0.01): faster learning but may overshoot optimal values. "
            "Lower (0.0001): more precise but slower convergence. "
            "Default 0.001 works well for most cases. Use LR scheduling for best results."
        ),
        'min': 0.00001,
        'max': 0.01,
        'default': 0.001
    },
    'xgboost_n_estimators': {
        'label': 'XGBoost Estimators',
        'help': (
            "Number of gradient boosting rounds (trees). "
            "More trees = better fit but slower and higher overfitting risk. "
            "100-200: fast, good for prototyping. "
            "500-1000: production quality, use with early stopping."
        ),
        'min': 50,
        'max': 1000,
        'default': 200,
        'step': 50
    },
    'xgboost_max_depth': {
        'label': 'XGBoost Max Depth',
        'help': (
            "Maximum depth of each decision tree. "
            "Deeper trees capture more complex patterns but overfit faster. "
            "3-5: conservative, works with small data. "
            "6-10: captures complex interactions. "
            "Use 6 as default with early stopping."
        ),
        'min': 2,
        'max': 15,
        'default': 6,
        'step': 1
    },
    'rf_n_estimators': {
        'label': 'Random Forest Trees',
        'help': (
            "Number of decision trees in the forest. "
            "More trees = more stable predictions, diminishing returns past 300. "
            "100: fast iteration. 200-300: production. "
            "Unlike XGBoost, Random Forest doesn't overfit with more trees."
        ),
        'min': 50,
        'max': 500,
        'default': 200,
        'step': 50
    },
    'rf_max_depth': {
        'label': 'Random Forest Max Depth',
        'help': (
            "Maximum depth of each tree. None = expand until pure leaves. "
            "Deeper trees = more capacity but slower. "
            "10-20: good balance. None: if you have lots of data."
        ),
        'min': 5,
        'max': 50,
        'default': 15,
        'step': 5
    },
    'ensemble_type': {
        'label': 'Ensemble Method',
        'help': (
            "How to combine multiple models:\n"
            "• Voting: Simple average or weighted combination of predictions. Fast, robust.\n"
            "• Bagging: Train models on random subsets. Reduces variance.\n"
            "• Stacking: Use model predictions as features for a meta-model. More powerful but complex.\n"
            "• Blend: Weighted combination learned from holdout data."
        ),
        'options': ['voting', 'bagging', 'stacking', 'blend'],
        'default': 'voting'
    },
    'ensemble_voting_weights': {
        'label': 'Voting Weights',
        'help': (
            "Relative importance of each model in voting ensemble. "
            "Format: 'lstm:0.4,xgboost:0.3,rf:0.3'. "
            "Higher weights for models that perform better on your data."
        ),
        'default': 'lstm:0.4,xgboost:0.35,rf:0.25'
    },
    'ensemble_vote_type': {
        'label': 'Vote Type',
        'help': (
            "How predictions are combined:\n"
            "• Soft: Average predicted probabilities (smoother). "
            "• Hard: Majority vote on discrete predictions."
        ),
        'options': ['soft', 'hard'],
        'default': 'soft'
    },
    'bagging_n_estimators': {
        'label': 'Bagging Estimators',
        'help': "Number of base models to train on bootstrap samples.",
        'min': 5,
        'max': 50,
        'default': 10
    },
    'bagging_max_samples': {
        'label': 'Bagging Sample Fraction',
        'help': "Fraction of data used for each bootstrap sample (0.5-1.0).",
        'min': 0.5,
        'max': 1.0,
        'default': 0.8
    },
    'stacking_cv_folds': {
        'label': 'Stacking CV Folds',
        'help': "Number of cross-validation folds for generating meta-features.",
        'min': 3,
        'max': 10,
        'default': 5
    },
    'stacking_meta_model': {
        'label': 'Stacking Meta-Model',
        'help': (
            "Final model that combines base model predictions:\n"
            "• linear: Simple, interpretable, fast. "
            "• ridge: Linear with regularization. "
            "• xgboost: Captures non-linear combinations."
        ),
        'options': ['linear', 'ridge', 'xgboost'],
        'default': 'ridge'
    }
}


@dataclass
class EnsembleConfig:
    ensemble_type: str = 'voting'
    voting_weights: str = 'lstm:0.4,xgboost:0.35,rf:0.25'
    vote_type: str = 'soft'
    bagging_n_estimators: int = 10
    bagging_max_samples: float = 0.8
    bagging_bootstrap: bool = True
    stacking_base_models: List[str] = field(default_factory=lambda: ['lstm', 'xgboost', 'random_forest'])
    stacking_meta_model: str = 'ridge'
    stacking_cv_folds: int = 5
    blend_weights: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EnsembleConfig':
        known_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)


@dataclass 
class TrainingConfigSchema:
    schema_version: str = SCHEMA_VERSION
    model_type: str = 'lstm'
    epochs: int = 50
    batch_size: int = 64
    lookback: int = 60
    forecast_days: int = 5
    lstm_units: int = 128
    dropout_rate: float = 0.2
    learning_rate: float = 0.001
    xgboost_n_estimators: int = 200
    xgboost_max_depth: int = 6
    xgboost_learning_rate: float = 0.1
    rf_n_estimators: int = 200
    rf_max_depth: int = 15
    ensemble_config: EnsembleConfig = field(default_factory=EnsembleConfig)
    batch_autotune: bool = False
    selected_batch_size: Optional[int] = None
    
    def __post_init__(self):
        if isinstance(self.ensemble_config, dict):
            self.ensemble_config = EnsembleConfig.from_dict(self.ensemble_config)
    
    def validate(self) -> Tuple[bool, List[str]]:
        errors = []
        warnings = []
        
        hp = HYPERPARAMETER_HELP
        
        if not (hp['epochs']['min'] <= self.epochs <= hp['epochs']['max']):
            errors.append(f"Epochs must be between {hp['epochs']['min']} and {hp['epochs']['max']}")
        
        if self.batch_size not in hp['batch_size']['options']:
            errors.append(f"Batch size must be one of: {hp['batch_size']['options']}")
        
        is_lstm_type = self.model_type.lower() in ['lstm', 'gru', 'bidirectional_lstm', 'conv1d_lstm', 'transformer']
        max_lookback = hp['lookback']['max_lstm'] if is_lstm_type else hp['lookback']['max_ensemble']
        
        if not (hp['lookback']['min'] <= self.lookback <= max_lookback):
            errors.append(f"Lookback must be between {hp['lookback']['min']} and {max_lookback} for {self.model_type}")
        
        if self.lookback > hp['lookback']['danger_threshold']:
            warnings.append(
                f"⚠️ Lookback {self.lookback} days is very long. "
                "Old market data may not reflect current conditions. "
                "Consider using summary features instead of raw sequences."
            )
        elif self.lookback > hp['lookback']['warning_threshold']:
            warnings.append(
                f"⚠️ Lookback {self.lookback} days may include outdated market regimes. "
                "Monitor for signal dilution."
            )
        
        if not (hp['forecast_days']['min'] <= self.forecast_days <= hp['forecast_days']['max']):
            errors.append(f"Forecast days must be between {hp['forecast_days']['min']} and {hp['forecast_days']['max']}")
        
        if not (0.0 <= self.dropout_rate <= 0.5):
            errors.append("Dropout rate must be between 0.0 and 0.5")
        
        if not (0.00001 <= self.learning_rate <= 0.01):
            errors.append("Learning rate must be between 0.00001 and 0.01")
        
        is_valid = len(errors) == 0
        all_messages = errors + warnings
        
        return is_valid, all_messages
    
    def apply_safety_adjustments(self) -> List[str]:
        adjustments = []
        
        if self.lookback > 240 and self.batch_size > 64:
            old_batch = self.batch_size
            self.batch_size = 64
            adjustments.append(
                f"Auto-reduced batch size from {old_batch} to {self.batch_size} "
                f"due to long lookback ({self.lookback} days) to prevent OOM"
            )
        
        if self.lookback > 365 and self.batch_size > 32:
            old_batch = self.batch_size
            self.batch_size = 32
            adjustments.append(
                f"Auto-reduced batch size from {old_batch} to {self.batch_size} "
                f"due to very long lookback ({self.lookback} days)"
            )
        
        return adjustments
    
    def compute_config_hash(self) -> str:
        config_dict = self.to_dict()
        config_dict.pop('selected_batch_size', None)
        config_str = json.dumps(config_dict, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:12]
    
    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        if isinstance(result.get('ensemble_config'), dict):
            pass
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TrainingConfigSchema':
        data = migrate_config(data)
        
        ensemble_data = data.pop('ensemble_config', None)
        ensemble_config = EnsembleConfig.from_dict(ensemble_data) if ensemble_data else EnsembleConfig()
        
        known_fields = {f for f in cls.__dataclass_fields__ if f != 'ensemble_config'}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        
        return cls(ensemble_config=ensemble_config, **filtered)
    
    @classmethod
    def get_help_text(cls, field_name: str) -> str:
        info = HYPERPARAMETER_HELP.get(field_name, {})
        return info.get('help', '')
    
    @classmethod
    def get_field_info(cls, field_name: str) -> Dict[str, Any]:
        return HYPERPARAMETER_HELP.get(field_name, {})


def migrate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    if not config:
        return {}
    
    migrated = config.copy()
    version = migrated.get('schema_version', '0.0.0')
    
    if version == '0.0.0':
        if 'sequence_length' in migrated and 'lookback' not in migrated:
            migrated['lookback'] = migrated.pop('sequence_length')
        
        if 'prediction_days' in migrated and 'forecast_days' not in migrated:
            migrated['forecast_days'] = migrated.pop('prediction_days')
        
        if 'batch_size' not in migrated:
            migrated['batch_size'] = 64
        
        if 'ensemble_config' not in migrated and migrated.get('model_type') == 'ensemble':
            migrated['ensemble_config'] = EnsembleConfig().to_dict()
        
        migrated['schema_version'] = SCHEMA_VERSION
        logger.info(f"Migrated config from v0.0.0 to {SCHEMA_VERSION}")
    
    for field_name, field_info in HYPERPARAMETER_HELP.items():
        if field_name not in migrated and 'default' in field_info:
            migrated[field_name] = field_info['default']
    
    return migrated


def validate_config(config: Dict[str, Any]) -> Tuple[bool, List[str]]:
    try:
        schema = TrainingConfigSchema.from_dict(config)
        return schema.validate()
    except Exception as e:
        return False, [f"Config validation error: {str(e)}"]


def get_lookback_limit(model_type: str) -> int:
    is_lstm_type = model_type.lower() in ['lstm', 'gru', 'bidirectional_lstm', 'conv1d_lstm', 'transformer']
    return HYPERPARAMETER_HELP['lookback']['max_lstm'] if is_lstm_type else HYPERPARAMETER_HELP['lookback']['max_ensemble']


def get_default_config(model_type: str = 'lstm') -> TrainingConfigSchema:
    return TrainingConfigSchema(model_type=model_type)


def create_config_from_ui(
    model_type: str,
    epochs: int,
    batch_size: int,
    lookback: int,
    forecast_days: int = 5,
    **kwargs
) -> TrainingConfigSchema:
    config = TrainingConfigSchema(
        model_type=model_type,
        epochs=epochs,
        batch_size=batch_size,
        lookback=lookback,
        forecast_days=forecast_days,
        **{k: v for k, v in kwargs.items() if k in TrainingConfigSchema.__dataclass_fields__}
    )
    
    adjustments = config.apply_safety_adjustments()
    for adj in adjustments:
        logger.info(adj)
    
    return config


def format_hyperparameters_for_display(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Format hyperparameters from a batch/training config into a structured display format.
    Returns a dictionary with categorized hyperparameters for UI display.
    """
    if not config or not isinstance(config, dict):
        config = {}
    
    model_type = config.get('model_type', 'lstm').lower() if config.get('model_type') else 'lstm'
    
    display = {
        'core': {
            'Model Type': (config.get('model_type', 'N/A') or 'N/A').upper(),
            'Epochs': config.get('epochs', 'N/A'),
            'Batch Size': config.get('batch_size', 'N/A'),
            'Lookback (days)': config.get('lookback_days', config.get('lookback', 'N/A')),
            'Forecast (days)': config.get('forecast_days', 'N/A'),
        },
        'neural_network': {},
        'tree_models': {},
        'ensemble': {},
        'data_source': {
            'Data Source': config.get('data_source', 'N/A'),
            'Dataset': config.get('kaggle_dataset', config.get('dataset_name', 'N/A')),
        },
        'compute': {
            'ML Backend': config.get('ml_compute_backend', config.get('compute_backend', 'auto')),
            'AI Backend': config.get('ai_compute_backend', 'auto'),
            'LLM Model': config.get('llm_model', config.get('deep_llm_model', 'N/A')),
        }
    }
    
    if model_type in ['lstm', 'gru', 'bidirectional_lstm', 'conv1d_lstm', 'transformer']:
        display['neural_network'] = {
            'LSTM Units': config.get('lstm_units', 128),
            'Dropout Rate': config.get('dropout_rate', 0.2),
            'Learning Rate': config.get('learning_rate', 0.001),
        }
    
    if model_type in ['xgboost', 'ensemble']:
        display['tree_models']['XGBoost Estimators'] = config.get('xgboost_n_estimators', 200)
        display['tree_models']['XGBoost Max Depth'] = config.get('xgboost_max_depth', 6)
        display['tree_models']['XGBoost LR'] = config.get('xgboost_learning_rate', 0.1)
    
    if model_type in ['random_forest', 'ensemble']:
        display['tree_models']['RF Estimators'] = config.get('rf_n_estimators', 200)
        display['tree_models']['RF Max Depth'] = config.get('rf_max_depth', 15)
    
    if model_type == 'ensemble':
        ensemble_cfg = config.get('ensemble_config', {})
        if isinstance(ensemble_cfg, str):
            try:
                import json
                ensemble_cfg = json.loads(ensemble_cfg)
            except:
                ensemble_cfg = {}
        
        display['ensemble'] = {
            'Ensemble Type': (ensemble_cfg.get('ensemble_type', 'voting') or 'voting').title(),
            'Vote Type': (ensemble_cfg.get('vote_type', 'soft') or 'soft').title(),
            'Voting Weights': ensemble_cfg.get('voting_weights', 'N/A'),
        }
        
        if ensemble_cfg.get('ensemble_type') == 'stacking':
            display['ensemble']['Meta Model'] = ensemble_cfg.get('stacking_meta_model', 'ridge')
            display['ensemble']['CV Folds'] = ensemble_cfg.get('stacking_cv_folds', 5)
        elif ensemble_cfg.get('ensemble_type') == 'bagging':
            display['ensemble']['Bagging Estimators'] = ensemble_cfg.get('bagging_n_estimators', 10)
            display['ensemble']['Sample Fraction'] = ensemble_cfg.get('bagging_max_samples', 0.8)
    
    display = {k: v for k, v in display.items() if v}
    
    return display


def get_all_hyperparameters_dict(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract all hyperparameters from a config dict into a flat dictionary.
    Used for storing complete hyperparameter records in exports.
    """
    if not config or not isinstance(config, dict):
        config = {}
    
    model_type = config.get('model_type', 'lstm').lower() if config.get('model_type') else 'lstm'
    
    params = {
        'model_type': config.get('model_type', 'lstm'),
        'epochs': config.get('epochs', 50),
        'batch_size': config.get('batch_size', 64),
        'lookback_days': config.get('lookback_days', config.get('lookback', 60)),
        'forecast_days': config.get('forecast_days', 5),
        'lstm_units': config.get('lstm_units', 128),
        'dropout_rate': config.get('dropout_rate', 0.2),
        'learning_rate': config.get('learning_rate', 0.001),
        'xgboost_n_estimators': config.get('xgboost_n_estimators', 200),
        'xgboost_max_depth': config.get('xgboost_max_depth', 6),
        'xgboost_learning_rate': config.get('xgboost_learning_rate', 0.1),
        'rf_n_estimators': config.get('rf_n_estimators', 200),
        'rf_max_depth': config.get('rf_max_depth', 15),
        'batch_autotune': config.get('batch_autotune', False),
        'data_source': config.get('data_source'),
        'kaggle_dataset': config.get('kaggle_dataset', config.get('dataset_name')),
        'ml_compute_backend': config.get('ml_compute_backend', config.get('compute_backend', 'auto')),
        'ai_compute_backend': config.get('ai_compute_backend', 'auto'),
        'llm_model': config.get('llm_model', config.get('deep_llm_model')),
        'vision_model': config.get('vision_model'),
        'engine': config.get('engine'),
        'provider': config.get('provider', 'ollama'),
        'prompt_version': config.get('prompt_version'),
    }
    
    if model_type == 'ensemble':
        ensemble_cfg = config.get('ensemble_config', {})
        if isinstance(ensemble_cfg, str):
            try:
                import json
                ensemble_cfg = json.loads(ensemble_cfg)
            except:
                ensemble_cfg = {}
        
        params['ensemble_type'] = ensemble_cfg.get('ensemble_type', 'voting')
        params['voting_weights'] = ensemble_cfg.get('voting_weights')
        params['vote_type'] = ensemble_cfg.get('vote_type', 'soft')
        params['bagging_n_estimators'] = ensemble_cfg.get('bagging_n_estimators', 10)
        params['bagging_max_samples'] = ensemble_cfg.get('bagging_max_samples', 0.8)
        params['stacking_meta_model'] = ensemble_cfg.get('stacking_meta_model', 'ridge')
        params['stacking_cv_folds'] = ensemble_cfg.get('stacking_cv_folds', 5)
    
    params = {k: v for k, v in params.items() if v is not None}
    
    return params
