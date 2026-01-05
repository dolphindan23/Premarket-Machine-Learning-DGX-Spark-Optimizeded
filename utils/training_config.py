"""
Training Configuration Module
XLA toggle, gradient accumulation, learning rate scheduling, and checkpointing configuration.
"""

import os
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List, Callable
import logging

logger = logging.getLogger(__name__)

ENABLE_XLA = os.environ.get('ENABLE_XLA', '0') == '1'
GRAD_ACCUM_STEPS = int(os.environ.get('GRAD_ACCUM_STEPS', 1))
LR_SCHEDULE = os.environ.get('LR_SCHEDULE', 'none')
ENABLE_CHECKPOINTING = os.environ.get('ENABLE_CHECKPOINTING', '1') == '1'
RESUME_TRAINING = os.environ.get('RESUME', '0') == '1'


def configure_xla(enable: Optional[bool] = None) -> bool:
    should_enable = enable if enable is not None else ENABLE_XLA
    
    if should_enable:
        try:
            os.environ['TF_XLA_FLAGS'] = '--tf_xla_auto_jit=2'
            os.environ['XLA_FLAGS'] = '--xla_gpu_cuda_data_dir=/usr/local/cuda'
            logger.info("XLA JIT compilation enabled")
            return True
        except Exception as e:
            logger.warning(f"Failed to enable XLA: {e}")
            return False
    else:
        logger.debug("XLA disabled")
        return False


def get_xla_status() -> Dict[str, Any]:
    return {
        'enabled': ENABLE_XLA,
        'tf_xla_flags': os.environ.get('TF_XLA_FLAGS', ''),
        'xla_flags': os.environ.get('XLA_FLAGS', '')
    }


@dataclass
class LRScheduleConfig:
    schedule_type: str = 'none'
    initial_lr: float = 0.001
    warmup_epochs: int = 5
    decay_epochs: int = 50
    min_lr: float = 1e-6
    cosine_alpha: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'LRScheduleConfig':
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def get_lr_schedule_config(model_type: str = 'lstm') -> LRScheduleConfig:
    schedule_type = LR_SCHEDULE.lower()
    
    defaults = {
        'lstm': {'initial_lr': 0.001, 'warmup_epochs': 3, 'decay_epochs': 50},
        'gru': {'initial_lr': 0.001, 'warmup_epochs': 3, 'decay_epochs': 50},
        'conv1d_lstm': {'initial_lr': 0.0005, 'warmup_epochs': 5, 'decay_epochs': 60},
        'xgboost': {'initial_lr': 0.1, 'warmup_epochs': 0, 'decay_epochs': 100},
        'random_forest': {'initial_lr': 0.0, 'warmup_epochs': 0, 'decay_epochs': 0},
        'transformer': {'initial_lr': 0.0001, 'warmup_epochs': 10, 'decay_epochs': 100}
    }
    
    model_defaults = defaults.get(model_type.lower(), defaults['lstm'])
    
    return LRScheduleConfig(
        schedule_type=schedule_type,
        **model_defaults
    )


def create_lr_scheduler(config: LRScheduleConfig, total_epochs: int):
    try:
        from utils.tf_cpu_guard import force_tf_cpu
        tf = force_tf_cpu()
    except ImportError:
        logger.warning("TensorFlow not available for LR scheduling")
        return None
    
    if config.schedule_type == 'none':
        return None
    
    if config.schedule_type == 'cosine':
        scheduler = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=config.initial_lr,
            decay_steps=total_epochs,
            alpha=config.cosine_alpha
        )
        logger.info(f"Created cosine LR schedule: {config.initial_lr} -> {config.min_lr}")
        return scheduler
    
    if config.schedule_type == 'warmup_decay':
        class WarmupDecaySchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
            def __init__(self, cfg: LRScheduleConfig, total: int):
                super().__init__()
                self.initial_lr = cfg.initial_lr
                self.warmup_epochs = cfg.warmup_epochs
                self.decay_epochs = cfg.decay_epochs
                self.min_lr = cfg.min_lr
                self.total_epochs = total
            
            def __call__(self, step):
                step = tf.cast(step, tf.float32)
                warmup = tf.cast(self.warmup_epochs, tf.float32)
                decay = tf.cast(self.decay_epochs, tf.float32)
                
                warmup_lr = self.initial_lr * (step / tf.maximum(warmup, 1.0))
                decay_progress = (step - warmup) / tf.maximum(decay - warmup, 1.0)
                decay_lr = self.initial_lr * tf.pow(0.5, decay_progress)
                decay_lr = tf.maximum(decay_lr, self.min_lr)
                
                return tf.where(step < warmup, warmup_lr, decay_lr)
            
            def get_config(self):
                return {
                    'initial_lr': self.initial_lr,
                    'warmup_epochs': self.warmup_epochs,
                    'decay_epochs': self.decay_epochs,
                    'min_lr': self.min_lr
                }
        
        scheduler = WarmupDecaySchedule(config, total_epochs)
        logger.info(f"Created warmup+decay LR schedule: warmup={config.warmup_epochs}, decay={config.decay_epochs}")
        return scheduler
    
    logger.warning(f"Unknown LR schedule type: {config.schedule_type}")
    return None


@dataclass
class GradientAccumulationConfig:
    accumulation_steps: int = 1
    enabled: bool = False
    
    def __post_init__(self):
        self.enabled = self.accumulation_steps > 1


def get_grad_accum_config() -> GradientAccumulationConfig:
    return GradientAccumulationConfig(accumulation_steps=GRAD_ACCUM_STEPS)


def create_grad_accum_optimizer(base_optimizer, accum_steps: int):
    if accum_steps <= 1:
        return base_optimizer
    
    try:
        from utils.tf_cpu_guard import force_tf_cpu
        tf = force_tf_cpu()
    except ImportError:
        logger.warning("TensorFlow not available for gradient accumulation")
        return base_optimizer
    
    class GradientAccumulatingOptimizer(tf.keras.optimizers.Optimizer):
        def __init__(self, inner_optimizer, accum_steps: int, **kwargs):
            super().__init__(**kwargs)
            self._inner_optimizer = inner_optimizer
            self._accum_steps = accum_steps
            self._step_count = tf.Variable(0, trainable=False, dtype=tf.int64)
        
        def build(self, var_list):
            super().build(var_list)
            self._inner_optimizer.build(var_list)
            self._accum_grads = [
                tf.Variable(tf.zeros_like(v), trainable=False)
                for v in var_list
            ]
        
        def apply_gradients(self, grads_and_vars, **kwargs):
            grads, vars = zip(*grads_and_vars)
            
            for accum, grad in zip(self._accum_grads, grads):
                if grad is not None:
                    accum.assign_add(grad / self._accum_steps)
            
            self._step_count.assign_add(1)
            
            def apply_accumulated():
                accum_grads_and_vars = list(zip(self._accum_grads, vars))
                self._inner_optimizer.apply_gradients(accum_grads_and_vars, **kwargs)
                for accum in self._accum_grads:
                    accum.assign(tf.zeros_like(accum))
            
            tf.cond(
                self._step_count % self._accum_steps == 0,
                apply_accumulated,
                lambda: None
            )
            
            return None
        
        @property
        def learning_rate(self):
            return self._inner_optimizer.learning_rate
        
        def get_config(self):
            return {
                'inner_optimizer': tf.keras.optimizers.serialize(self._inner_optimizer),
                'accum_steps': self._accum_steps
            }
    
    logger.info(f"Created gradient accumulating optimizer with {accum_steps} steps")
    return GradientAccumulatingOptimizer(base_optimizer, accum_steps)


@dataclass
class CheckpointConfig:
    enabled: bool = True
    checkpoint_dir: str = ""
    save_best_only: bool = True
    save_weights_only: bool = False
    monitor: str = "val_loss"
    mode: str = "min"
    resume: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_checkpoint_config(run_dir: str) -> CheckpointConfig:
    return CheckpointConfig(
        enabled=ENABLE_CHECKPOINTING,
        checkpoint_dir=os.path.join(run_dir, 'models'),
        resume=RESUME_TRAINING
    )


def create_checkpoint_callbacks(config: CheckpointConfig) -> List:
    if not config.enabled:
        return []
    
    try:
        from utils.tf_cpu_guard import force_tf_cpu
        tf = force_tf_cpu()
    except ImportError:
        logger.warning("TensorFlow not available for checkpointing")
        return []
    
    callbacks = []
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    
    best_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(config.checkpoint_dir, 'best_weights.keras'),
        monitor=config.monitor,
        mode=config.mode,
        save_best_only=True,
        save_weights_only=True,
        verbose=1
    )
    callbacks.append(best_checkpoint)
    
    latest_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(config.checkpoint_dir, 'checkpoint.keras'),
        save_best_only=False,
        save_weights_only=False,
        verbose=0
    )
    callbacks.append(latest_checkpoint)
    
    logger.info(f"Created checkpoint callbacks: {config.checkpoint_dir}")
    return callbacks


def load_checkpoint_if_exists(model, config: CheckpointConfig) -> int:
    if not config.resume or not config.enabled:
        return 0
    
    checkpoint_path = os.path.join(config.checkpoint_dir, 'checkpoint.keras')
    if not os.path.exists(checkpoint_path):
        logger.info("No checkpoint found, starting from scratch")
        return 0
    
    try:
        from utils.tf_cpu_guard import force_tf_cpu
        tf = force_tf_cpu()
        model.load_weights(checkpoint_path)
        logger.info(f"Resumed from checkpoint: {checkpoint_path}")
        
        epoch_file = os.path.join(config.checkpoint_dir, 'epoch.txt')
        if os.path.exists(epoch_file):
            with open(epoch_file, 'r') as f:
                initial_epoch = int(f.read().strip())
            logger.info(f"Resuming from epoch {initial_epoch}")
            return initial_epoch
        return 0
    except Exception as e:
        logger.warning(f"Failed to load checkpoint: {e}")
        return 0


def save_epoch_state(epoch: int, checkpoint_dir: str) -> None:
    epoch_file = os.path.join(checkpoint_dir, 'epoch.txt')
    with open(epoch_file, 'w') as f:
        f.write(str(epoch))


@dataclass
class TrainingConfig:
    xla_enabled: bool = False
    lr_schedule: LRScheduleConfig = field(default_factory=LRScheduleConfig)
    grad_accum: GradientAccumulationConfig = field(default_factory=GradientAccumulationConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'xla_enabled': self.xla_enabled,
            'lr_schedule': self.lr_schedule.to_dict(),
            'grad_accum': asdict(self.grad_accum),
            'checkpoint': self.checkpoint.to_dict()
        }


def get_full_training_config(model_type: str, run_dir: str, total_epochs: int) -> TrainingConfig:
    return TrainingConfig(
        xla_enabled=configure_xla(),
        lr_schedule=get_lr_schedule_config(model_type),
        grad_accum=get_grad_accum_config(),
        checkpoint=get_checkpoint_config(run_dir)
    )
