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

SCHEMA_VERSION = "1.1.0"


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
    },
    # === XGBoost Advanced Parameters ===
    'xgboost_subsample': {
        'label': 'XGBoost Subsample',
        'help': (
            "Fraction of training data used per boosting round. "
            "0.7-0.9: reduces overfitting by introducing randomness. "
            "Lower values = more regularization but may underfit."
        ),
        'min': 0.5,
        'max': 1.0,
        'default': 0.8,
        'step': 0.05
    },
    'xgboost_colsample_bytree': {
        'label': 'XGBoost Column Sample',
        'help': (
            "Fraction of features used per tree. "
            "0.7-0.9: helps prevent overfitting on specific features. "
            "Strongly recommended in finance to avoid overfitting to single indicators."
        ),
        'min': 0.5,
        'max': 1.0,
        'default': 0.8,
        'step': 0.05
    },
    'xgboost_gamma': {
        'label': 'XGBoost Gamma',
        'help': (
            "Minimum loss reduction to make a split. "
            "0: no constraint. 1-5: more conservative splits. "
            "Higher values make the model more conservative."
        ),
        'min': 0.0,
        'max': 5.0,
        'default': 0.0,
        'step': 0.1
    },
    'xgboost_min_child_weight': {
        'label': 'XGBoost Min Child Weight',
        'help': (
            "Minimum sum of instance weight in a child node. "
            "Higher values prevent learning very specific patterns. "
            "1-10: controls overfitting. Use 3-5 for noisy financial data."
        ),
        'min': 1,
        'max': 10,
        'default': 1,
        'step': 1
    },
    'xgboost_reg_lambda': {
        'label': 'XGBoost L2 Regularization',
        'help': (
            "L2 regularization term on weights (Ridge). "
            "0: no regularization. 1-5: moderate regularization. "
            "Helps prevent overfitting to outliers."
        ),
        'min': 0.0,
        'max': 5.0,
        'default': 1.0,
        'step': 0.5
    },
    'xgboost_reg_alpha': {
        'label': 'XGBoost L1 Regularization',
        'help': (
            "L1 regularization term on weights (Lasso). "
            "0: no regularization. Encourages sparsity. "
            "Use if you have many features and want feature selection."
        ),
        'min': 0.0,
        'max': 5.0,
        'default': 0.0,
        'step': 0.5
    },
    'xgboost_early_stopping_rounds': {
        'label': 'XGBoost Early Stopping',
        'help': (
            "Stop training if validation metric doesn't improve for N rounds. "
            "25-50: typical range. Prevents overfitting and saves time. "
            "Set to 0 to disable early stopping."
        ),
        'min': 0,
        'max': 100,
        'default': 25,
        'step': 5
    },
    # === Random Forest Advanced Parameters ===
    'rf_max_features': {
        'label': 'RF Max Features',
        'help': (
            "Number of features to consider at each split:\n"
            "• sqrt: Square root of total features (default, good for classification). "
            "• log2: Log2 of total features. "
            "• 0.5-1.0: Fraction of features."
        ),
        'options': ['sqrt', 'log2', '0.5', '0.7', '1.0'],
        'default': 'sqrt'
    },
    'rf_min_samples_leaf': {
        'label': 'RF Min Samples Leaf',
        'help': (
            "Minimum samples required at a leaf node. "
            "5-50: prevents overfitting to single 'weird' market days. "
            "Higher values = more regularization. Start with 10."
        ),
        'min': 1,
        'max': 50,
        'default': 10,
        'step': 5
    },
    'rf_min_samples_split': {
        'label': 'RF Min Samples Split',
        'help': (
            "Minimum samples required to split a node. "
            "2-20: controls tree growth. Higher = shallower trees."
        ),
        'min': 2,
        'max': 20,
        'default': 2,
        'step': 2
    },
    'rf_bootstrap': {
        'label': 'RF Bootstrap',
        'help': (
            "Whether to use bootstrap samples when building trees. "
            "True: standard Random Forest with replacement sampling. "
            "False: use entire dataset for each tree."
        ),
        'default': True
    },
    # === RNN Advanced Parameters ===
    'rnn_num_layers': {
        'label': 'RNN Layers',
        'help': (
            "Number of stacked LSTM/GRU layers. "
            "1: simple patterns, faster training. "
            "2-3: captures higher-level patterns but increases training time."
        ),
        'min': 1,
        'max': 3,
        'default': 1,
        'step': 1
    },
    'rnn_gradient_clipnorm': {
        'label': 'Gradient Clip Norm',
        'help': (
            "Maximum gradient norm for clipping. "
            "1.0: standard, prevents gradient explosion. "
            "Useful for volatile financial time series with spikes."
        ),
        'min': 0.5,
        'max': 5.0,
        'default': 1.0,
        'step': 0.5
    },
    'rnn_weight_decay': {
        'label': 'Weight Decay',
        'help': (
            "L2 penalty on weights (AdamW). "
            "0: no regularization. 1e-4 to 1e-3: typical range. "
            "Helps prevent overfitting without affecting learning rate."
        ),
        'min': 0.0,
        'max': 0.001,
        'default': 0.0
    },
    'rnn_dense_activation': {
        'label': 'Dense Layer Activation',
        'help': (
            "Activation function for dense output layers:\n"
            "• relu: Standard, good for most cases. "
            "• tanh: Bounded output, traditional for RNNs."
        ),
        'options': ['relu', 'tanh'],
        'default': 'relu'
    },
    # === LR Scheduler ===
    'lr_scheduler_enabled': {
        'label': 'LR Scheduler',
        'help': (
            "Enable learning rate scheduling. "
            "Reduces learning rate when validation loss plateaus."
        ),
        'default': True
    },
    'lr_scheduler_factor': {
        'label': 'LR Reduce Factor',
        'help': (
            "Factor to reduce learning rate by when triggered. "
            "0.5: halve the learning rate. 0.1: reduce to 10%."
        ),
        'min': 0.1,
        'max': 0.9,
        'default': 0.5,
        'step': 0.1
    },
    'lr_scheduler_patience': {
        'label': 'LR Patience',
        'help': (
            "Number of epochs without improvement before reducing LR. "
            "5-10: typical range."
        ),
        'min': 3,
        'max': 20,
        'default': 5,
        'step': 1
    },
    'lr_scheduler_min_lr': {
        'label': 'LR Minimum',
        'help': "Minimum learning rate after all reductions.",
        'min': 1e-6,
        'max': 1e-4,
        'default': 1e-5
    },
    # === Common Training Parameters ===
    'target': {
        'label': 'Prediction Target',
        'help': (
            "What to predict:\n"
            "• next_close: Next day's closing price (default). "
            "• next_return: Percentage return. "
            "• next_log_return: Log return (better for ML)."
        ),
        'options': ['next_close', 'next_return', 'next_log_return'],
        'default': 'next_close'
    },
    'scaler': {
        'label': 'Data Scaler',
        'help': (
            "Normalization method:\n"
            "• standard: Zero mean, unit variance (best for most cases). "
            "• minmax: Scale to 0-1 range. "
            "• robust: Uses median/IQR, handles outliers better. "
            "• none: No scaling (rare)."
        ),
        'options': ['standard', 'minmax', 'robust', 'none'],
        'default': 'standard'
    },
    'loss_function': {
        'label': 'Loss Function',
        'help': (
            "Training objective:\n"
            "• mse: Mean Squared Error (default). "
            "• mae: Mean Absolute Error (less sensitive to outliers). "
            "• huber: Combination, robust to outliers."
        ),
        'options': ['mse', 'mae', 'huber'],
        'default': 'mse'
    },
    'validation_metric': {
        'label': 'Validation Metric',
        'help': (
            "Metric for early stopping and model selection:\n"
            "• rmse: Root Mean Squared Error. "
            "• mae: Mean Absolute Error. "
            "• directional_accuracy: % of correct direction predictions."
        ),
        'options': ['rmse', 'mae', 'directional_accuracy'],
        'default': 'rmse'
    },
    'seed': {
        'label': 'Random Seed',
        'help': (
            "Seed for reproducibility. "
            "Same seed = same train/val splits and weight initialization."
        ),
        'min': 0,
        'max': 999999,
        'default': 42
    },
    'early_stopping_enabled': {
        'label': 'Early Stopping',
        'help': "Stop training when validation metric stops improving.",
        'default': True
    },
    'early_stopping_patience': {
        'label': 'Early Stopping Patience',
        'help': (
            "Number of epochs without improvement before stopping. "
            "10-20: typical range. Higher = train longer."
        ),
        'min': 5,
        'max': 50,
        'default': 10,
        'step': 5
    },
    'early_stopping_min_delta': {
        'label': 'Early Stopping Min Delta',
        'help': "Minimum change to qualify as improvement.",
        'min': 0.0,
        'max': 0.01,
        'default': 0.0001
    },
    # === Optuna Tuning Parameters ===
    'tuning_enabled': {
        'label': 'Auto-Tune (Optuna)',
        'help': (
            "Enable Bayesian hyperparameter optimization. "
            "Automatically finds optimal settings for your data."
        ),
        'default': False
    },
    'tuning_n_trials': {
        'label': 'Tuning Trials',
        'help': (
            "Number of hyperparameter combinations to try. "
            "20-50: quick exploration. 100-200: thorough search."
        ),
        'min': 10,
        'max': 200,
        'default': 50,
        'step': 10
    },
    'tuning_timeout_seconds': {
        'label': 'Tuning Timeout',
        'help': "Maximum time for tuning in seconds. 0 = no timeout.",
        'min': 0,
        'max': 86400,
        'default': 0
    },
    'tuning_sampler': {
        'label': 'Tuning Sampler',
        'help': (
            "Search algorithm:\n"
            "• tpe: Tree-structured Parzen Estimator (default, efficient). "
            "• random: Random search. "
            "• cmaes: Evolution strategy."
        ),
        'options': ['tpe', 'random', 'cmaes'],
        'default': 'tpe'
    },
    'tuning_pruner': {
        'label': 'Tuning Pruner',
        'help': (
            "Early termination of unpromising trials:\n"
            "• median: Stop if worse than median of completed trials. "
            "• hyperband: Aggressive early stopping. "
            "• none: Run all trials to completion."
        ),
        'options': ['median', 'hyperband', 'none'],
        'default': 'median'
    }
}


@dataclass
class LRSchedulerConfig:
    """Learning rate scheduler configuration."""
    enabled: bool = True
    factor: float = 0.5
    patience: int = 5
    min_lr: float = 1e-5
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'LRSchedulerConfig':
        if not data:
            return cls()
        known_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)


@dataclass
class EarlyStoppingConfig:
    """Early stopping configuration."""
    enabled: bool = True
    patience: int = 10
    min_delta: float = 0.0001
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EarlyStoppingConfig':
        if not data:
            return cls()
        known_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)


@dataclass
class TuningConfig:
    """Optuna hyperparameter tuning configuration."""
    enabled: bool = False
    n_trials: int = 50
    timeout_seconds: int = 0
    direction: str = 'minimize'
    sampler: str = 'tpe'
    pruner: str = 'median'
    search_space: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        if result.get('search_space') is None:
            result['search_space'] = {}
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TuningConfig':
        if not data:
            return cls()
        known_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)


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
    blend_ratio: float = 0.2
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EnsembleConfig':
        known_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)


@dataclass 
class TrainingConfigSchema:
    # === Core Parameters ===
    schema_version: str = SCHEMA_VERSION
    model_type: str = 'lstm'
    epochs: int = 50
    batch_size: int = 64
    lookback: int = 60
    forecast_days: int = 5
    
    # === Common Training Parameters ===
    target: str = 'next_close'
    scaler: str = 'standard'
    loss_function: str = 'mse'
    validation_metric: str = 'rmse'
    seed: int = 42
    
    # === RNN Parameters (LSTM/GRU/BiLSTM) ===
    lstm_units: int = 128
    dropout_rate: float = 0.2
    learning_rate: float = 0.001
    rnn_num_layers: int = 1
    rnn_gradient_clipnorm: float = 1.0
    rnn_weight_decay: float = 0.0
    rnn_dense_activation: str = 'relu'
    
    # === XGBoost Parameters ===
    xgboost_n_estimators: int = 200
    xgboost_max_depth: int = 6
    xgboost_learning_rate: float = 0.1
    xgboost_subsample: float = 0.8
    xgboost_colsample_bytree: float = 0.8
    xgboost_gamma: float = 0.0
    xgboost_min_child_weight: int = 1
    xgboost_reg_lambda: float = 1.0
    xgboost_reg_alpha: float = 0.0
    xgboost_early_stopping_rounds: int = 25
    
    # === Random Forest Parameters ===
    rf_n_estimators: int = 200
    rf_max_depth: int = 15
    rf_max_features: str = 'sqrt'
    rf_min_samples_leaf: int = 10
    rf_min_samples_split: int = 2
    rf_bootstrap: bool = True
    
    # === Nested Configs ===
    ensemble_config: EnsembleConfig = field(default_factory=EnsembleConfig)
    lr_scheduler_config: LRSchedulerConfig = field(default_factory=LRSchedulerConfig)
    early_stopping_config: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    tuning_config: TuningConfig = field(default_factory=TuningConfig)
    
    # === Runtime ===
    batch_autotune: bool = False
    selected_batch_size: Optional[int] = None
    
    def __post_init__(self):
        if isinstance(self.ensemble_config, dict):
            self.ensemble_config = EnsembleConfig.from_dict(self.ensemble_config)
        if isinstance(self.lr_scheduler_config, dict):
            self.lr_scheduler_config = LRSchedulerConfig.from_dict(self.lr_scheduler_config)
        if isinstance(self.early_stopping_config, dict):
            self.early_stopping_config = EarlyStoppingConfig.from_dict(self.early_stopping_config)
        if isinstance(self.tuning_config, dict):
            self.tuning_config = TuningConfig.from_dict(self.tuning_config)
    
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
        
        # Extract nested configs
        ensemble_data = data.pop('ensemble_config', None)
        ensemble_config = EnsembleConfig.from_dict(ensemble_data) if ensemble_data else EnsembleConfig()
        
        lr_scheduler_data = data.pop('lr_scheduler_config', None)
        lr_scheduler_config = LRSchedulerConfig.from_dict(lr_scheduler_data) if lr_scheduler_data else LRSchedulerConfig()
        
        early_stopping_data = data.pop('early_stopping_config', None)
        early_stopping_config = EarlyStoppingConfig.from_dict(early_stopping_data) if early_stopping_data else EarlyStoppingConfig()
        
        tuning_data = data.pop('tuning_config', None)
        tuning_config = TuningConfig.from_dict(tuning_data) if tuning_data else TuningConfig()
        
        # Filter to known fields
        nested_config_fields = {'ensemble_config', 'lr_scheduler_config', 'early_stopping_config', 'tuning_config'}
        known_fields = {f for f in cls.__dataclass_fields__ if f not in nested_config_fields}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        
        return cls(
            ensemble_config=ensemble_config,
            lr_scheduler_config=lr_scheduler_config,
            early_stopping_config=early_stopping_config,
            tuning_config=tuning_config,
            **filtered
        )
    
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
    
    # Migration from 0.0.0 to 1.0.0
    if version == '0.0.0':
        if 'sequence_length' in migrated and 'lookback' not in migrated:
            migrated['lookback'] = migrated.pop('sequence_length')
        
        if 'prediction_days' in migrated and 'forecast_days' not in migrated:
            migrated['forecast_days'] = migrated.pop('prediction_days')
        
        if 'batch_size' not in migrated:
            migrated['batch_size'] = 64
        
        if 'ensemble_config' not in migrated and migrated.get('model_type') == 'ensemble':
            migrated['ensemble_config'] = EnsembleConfig().to_dict()
        
        version = '1.0.0'
        logger.info(f"Migrated config from v0.0.0 to v1.0.0")
    
    # Migration from 1.0.0 to 1.1.0
    if version == '1.0.0':
        # Add new nested configs with defaults
        if 'lr_scheduler_config' not in migrated:
            migrated['lr_scheduler_config'] = LRSchedulerConfig().to_dict()
        if 'early_stopping_config' not in migrated:
            migrated['early_stopping_config'] = EarlyStoppingConfig().to_dict()
        if 'tuning_config' not in migrated:
            migrated['tuning_config'] = TuningConfig().to_dict()
        
        # Add common training params with defaults
        if 'target' not in migrated:
            migrated['target'] = 'next_close'
        if 'scaler' not in migrated:
            migrated['scaler'] = 'standard'
        if 'loss_function' not in migrated:
            migrated['loss_function'] = 'mse'
        if 'validation_metric' not in migrated:
            migrated['validation_metric'] = 'rmse'
        if 'seed' not in migrated:
            migrated['seed'] = 42
        
        # Add RNN advanced params
        if 'rnn_num_layers' not in migrated:
            migrated['rnn_num_layers'] = 1
        if 'rnn_gradient_clipnorm' not in migrated:
            migrated['rnn_gradient_clipnorm'] = 1.0
        if 'rnn_weight_decay' not in migrated:
            migrated['rnn_weight_decay'] = 0.0
        if 'rnn_dense_activation' not in migrated:
            migrated['rnn_dense_activation'] = 'relu'
        
        # Add XGBoost advanced params
        if 'xgboost_subsample' not in migrated:
            migrated['xgboost_subsample'] = 0.8
        if 'xgboost_colsample_bytree' not in migrated:
            migrated['xgboost_colsample_bytree'] = 0.8
        if 'xgboost_gamma' not in migrated:
            migrated['xgboost_gamma'] = 0.0
        if 'xgboost_min_child_weight' not in migrated:
            migrated['xgboost_min_child_weight'] = 1
        if 'xgboost_reg_lambda' not in migrated:
            migrated['xgboost_reg_lambda'] = 1.0
        if 'xgboost_reg_alpha' not in migrated:
            migrated['xgboost_reg_alpha'] = 0.0
        if 'xgboost_early_stopping_rounds' not in migrated:
            migrated['xgboost_early_stopping_rounds'] = 25
        
        # Add RF advanced params
        if 'rf_max_features' not in migrated:
            migrated['rf_max_features'] = 'sqrt'
        if 'rf_min_samples_leaf' not in migrated:
            migrated['rf_min_samples_leaf'] = 10
        if 'rf_min_samples_split' not in migrated:
            migrated['rf_min_samples_split'] = 2
        if 'rf_bootstrap' not in migrated:
            migrated['rf_bootstrap'] = True
        
        version = '1.1.0'
        logger.info(f"Migrated config from v1.0.0 to v1.1.0")
    
    migrated['schema_version'] = SCHEMA_VERSION
    
    # Fill any missing defaults from HYPERPARAMETER_HELP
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


def format_hyperparameters_for_display(config: Dict[str, Any], show_advanced: bool = False) -> Dict[str, Any]:
    """
    Format hyperparameters from a batch/training config into a structured display format.
    Returns a dictionary with categorized hyperparameters for UI display.
    
    Args:
        config: Training configuration dictionary
        show_advanced: If True, include advanced hyperparameters in the display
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
            'Target': config.get('target', 'next_close'),
            'Scaler': config.get('scaler', 'standard'),
            'Seed': config.get('seed', 42),
        },
        'neural_network': {},
        'neural_network_advanced': {},
        'tree_models': {},
        'tree_models_advanced': {},
        'ensemble': {},
        'training': {},
        'tuning': {},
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
        if show_advanced:
            display['neural_network_advanced'] = {
                'RNN Layers': config.get('rnn_num_layers', 1),
                'Gradient Clip': config.get('rnn_gradient_clipnorm', 1.0),
                'Weight Decay': config.get('rnn_weight_decay', 0.0),
                'Dense Activation': config.get('rnn_dense_activation', 'relu'),
            }
    
    if model_type in ['xgboost', 'ensemble']:
        display['tree_models']['XGBoost Estimators'] = config.get('xgboost_n_estimators', 200)
        display['tree_models']['XGBoost Max Depth'] = config.get('xgboost_max_depth', 6)
        display['tree_models']['XGBoost LR'] = config.get('xgboost_learning_rate', 0.1)
        if show_advanced:
            display['tree_models_advanced']['XGB Subsample'] = config.get('xgboost_subsample', 0.8)
            display['tree_models_advanced']['XGB Col Sample'] = config.get('xgboost_colsample_bytree', 0.8)
            display['tree_models_advanced']['XGB Gamma'] = config.get('xgboost_gamma', 0.0)
            display['tree_models_advanced']['XGB Min Child Weight'] = config.get('xgboost_min_child_weight', 1)
            display['tree_models_advanced']['XGB L2 Reg'] = config.get('xgboost_reg_lambda', 1.0)
            display['tree_models_advanced']['XGB L1 Reg'] = config.get('xgboost_reg_alpha', 0.0)
            display['tree_models_advanced']['XGB Early Stop'] = config.get('xgboost_early_stopping_rounds', 25)
    
    if model_type in ['random_forest', 'ensemble']:
        display['tree_models']['RF Estimators'] = config.get('rf_n_estimators', 200)
        display['tree_models']['RF Max Depth'] = config.get('rf_max_depth', 15)
        if show_advanced:
            display['tree_models_advanced']['RF Max Features'] = config.get('rf_max_features', 'sqrt')
            display['tree_models_advanced']['RF Min Samples Leaf'] = config.get('rf_min_samples_leaf', 10)
            display['tree_models_advanced']['RF Min Samples Split'] = config.get('rf_min_samples_split', 2)
            display['tree_models_advanced']['RF Bootstrap'] = config.get('rf_bootstrap', True)
    
    if model_type == 'ensemble':
        ensemble_cfg = config.get('ensemble_config', {})
        if isinstance(ensemble_cfg, str):
            try:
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
            display['ensemble']['Blend Ratio'] = ensemble_cfg.get('blend_ratio', 0.2)
        elif ensemble_cfg.get('ensemble_type') == 'bagging':
            display['ensemble']['Bagging Estimators'] = ensemble_cfg.get('bagging_n_estimators', 10)
            display['ensemble']['Sample Fraction'] = ensemble_cfg.get('bagging_max_samples', 0.8)
    
    # Training configs (early stopping, LR scheduler)
    if show_advanced:
        early_stop_cfg = config.get('early_stopping_config', {})
        if isinstance(early_stop_cfg, str):
            try:
                early_stop_cfg = json.loads(early_stop_cfg)
            except:
                early_stop_cfg = {}
        lr_sched_cfg = config.get('lr_scheduler_config', {})
        if isinstance(lr_sched_cfg, str):
            try:
                lr_sched_cfg = json.loads(lr_sched_cfg)
            except:
                lr_sched_cfg = {}
        
        display['training'] = {
            'Loss Function': config.get('loss_function', 'mse'),
            'Validation Metric': config.get('validation_metric', 'rmse'),
            'Early Stop Enabled': early_stop_cfg.get('enabled', True),
            'Early Stop Patience': early_stop_cfg.get('patience', 10),
            'LR Scheduler Enabled': lr_sched_cfg.get('enabled', True),
            'LR Reduce Factor': lr_sched_cfg.get('factor', 0.5),
        }
    
    # Tuning config
    tuning_cfg = config.get('tuning_config', {})
    if isinstance(tuning_cfg, str):
        try:
            tuning_cfg = json.loads(tuning_cfg)
        except:
            tuning_cfg = {}
    
    if tuning_cfg.get('enabled', False):
        display['tuning'] = {
            'Auto-Tune': 'Enabled',
            'Trials': tuning_cfg.get('n_trials', 50),
            'Sampler': tuning_cfg.get('sampler', 'tpe'),
            'Pruner': tuning_cfg.get('pruner', 'median'),
        }
    
    # Filter out empty sections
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
    
    # Core params
    params = {
        'schema_version': config.get('schema_version', SCHEMA_VERSION),
        'model_type': config.get('model_type', 'lstm'),
        'epochs': config.get('epochs', 50),
        'batch_size': config.get('batch_size', 64),
        'lookback_days': config.get('lookback_days', config.get('lookback', 60)),
        'forecast_days': config.get('forecast_days', 5),
        # Common training params
        'target': config.get('target', 'next_close'),
        'scaler': config.get('scaler', 'standard'),
        'loss_function': config.get('loss_function', 'mse'),
        'validation_metric': config.get('validation_metric', 'rmse'),
        'seed': config.get('seed', 42),
        # RNN params
        'lstm_units': config.get('lstm_units', 128),
        'dropout_rate': config.get('dropout_rate', 0.2),
        'learning_rate': config.get('learning_rate', 0.001),
        'rnn_num_layers': config.get('rnn_num_layers', 1),
        'rnn_gradient_clipnorm': config.get('rnn_gradient_clipnorm', 1.0),
        'rnn_weight_decay': config.get('rnn_weight_decay', 0.0),
        'rnn_dense_activation': config.get('rnn_dense_activation', 'relu'),
        # XGBoost params
        'xgboost_n_estimators': config.get('xgboost_n_estimators', 200),
        'xgboost_max_depth': config.get('xgboost_max_depth', 6),
        'xgboost_learning_rate': config.get('xgboost_learning_rate', 0.1),
        'xgboost_subsample': config.get('xgboost_subsample', 0.8),
        'xgboost_colsample_bytree': config.get('xgboost_colsample_bytree', 0.8),
        'xgboost_gamma': config.get('xgboost_gamma', 0.0),
        'xgboost_min_child_weight': config.get('xgboost_min_child_weight', 1),
        'xgboost_reg_lambda': config.get('xgboost_reg_lambda', 1.0),
        'xgboost_reg_alpha': config.get('xgboost_reg_alpha', 0.0),
        'xgboost_early_stopping_rounds': config.get('xgboost_early_stopping_rounds', 25),
        # Random Forest params
        'rf_n_estimators': config.get('rf_n_estimators', 200),
        'rf_max_depth': config.get('rf_max_depth', 15),
        'rf_max_features': config.get('rf_max_features', 'sqrt'),
        'rf_min_samples_leaf': config.get('rf_min_samples_leaf', 10),
        'rf_min_samples_split': config.get('rf_min_samples_split', 2),
        'rf_bootstrap': config.get('rf_bootstrap', True),
        # Runtime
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
    
    # Early stopping config
    early_stop_cfg = config.get('early_stopping_config', {})
    if isinstance(early_stop_cfg, str):
        try:
            early_stop_cfg = json.loads(early_stop_cfg)
        except:
            early_stop_cfg = {}
    if early_stop_cfg:
        params['early_stopping_enabled'] = early_stop_cfg.get('enabled', True)
        params['early_stopping_patience'] = early_stop_cfg.get('patience', 10)
        params['early_stopping_min_delta'] = early_stop_cfg.get('min_delta', 0.0001)
    
    # LR scheduler config
    lr_sched_cfg = config.get('lr_scheduler_config', {})
    if isinstance(lr_sched_cfg, str):
        try:
            lr_sched_cfg = json.loads(lr_sched_cfg)
        except:
            lr_sched_cfg = {}
    if lr_sched_cfg:
        params['lr_scheduler_enabled'] = lr_sched_cfg.get('enabled', True)
        params['lr_scheduler_factor'] = lr_sched_cfg.get('factor', 0.5)
        params['lr_scheduler_patience'] = lr_sched_cfg.get('patience', 5)
        params['lr_scheduler_min_lr'] = lr_sched_cfg.get('min_lr', 1e-5)
    
    # Tuning config
    tuning_cfg = config.get('tuning_config', {})
    if isinstance(tuning_cfg, str):
        try:
            tuning_cfg = json.loads(tuning_cfg)
        except:
            tuning_cfg = {}
    if tuning_cfg:
        params['tuning_enabled'] = tuning_cfg.get('enabled', False)
        params['tuning_n_trials'] = tuning_cfg.get('n_trials', 50)
        params['tuning_sampler'] = tuning_cfg.get('sampler', 'tpe')
        params['tuning_pruner'] = tuning_cfg.get('pruner', 'median')
    
    # Ensemble config
    if model_type == 'ensemble':
        ensemble_cfg = config.get('ensemble_config', {})
        if isinstance(ensemble_cfg, str):
            try:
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
        params['blend_ratio'] = ensemble_cfg.get('blend_ratio', 0.2)
    
    params = {k: v for k, v in params.items() if v is not None}
    
    return params
