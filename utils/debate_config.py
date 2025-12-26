"""
Debate Configuration v1
Unified configuration for trading agent debates with token budgets, parallelism, and caching.
"""

import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List, Tuple
import logging

logger = logging.getLogger(__name__)

DEBATE_CONFIG_VERSION = "1.0.0"
PROMPT_VERSION = "1.0.0"

DEBATE_FAST_MODE = os.environ.get('DEBATE_FAST_MODE', '0') == '1'
DEBATE_PARALLEL = os.environ.get('DEBATE_PARALLEL', '1') == '1'
DEBATE_CACHE_ENABLED = os.environ.get('DEBATE_CACHE_ENABLED', '1') == '1'

TOKEN_BUDGETS = {
    'thesis': 450,
    'critique': 350, 
    'judge': 280,
    'quick_summary': 200
}

DEBATE_HELP = {
    'fast_mode': {
        'label': 'Fast Mode',
        'help': (
            "Skip the critique phase for faster results. "
            "Normal: thesis → critique → thesis → critique → judge (5 LLM calls). "
            "Fast: thesis → judge (3 LLM calls). "
            "Use fast mode for batch processing or when GPU is under load."
        )
    },
    'parallel_agents': {
        'label': 'Parallel Agents',
        'help': (
            "Run Bull and Bear researchers simultaneously. "
            "Enabled: Both analysts run at the same time (faster). "
            "Disabled: Sequential execution (uses less memory). "
            "Requires OLLAMA_NUM_PARALLEL=2 for full benefit."
        )
    },
    'num_predict_thesis': {
        'label': 'Thesis Token Budget',
        'help': (
            "Maximum tokens for each thesis argument. "
            "Higher = more detailed arguments but slower. "
            "Default 450 tokens is ~300 words."
        ),
        'min': 100,
        'max': 800,
        'default': 450
    },
    'num_predict_critique': {
        'label': 'Critique Token Budget',
        'help': (
            "Maximum tokens for critique responses. "
            "Critiques are typically shorter than initial thesis. "
            "Default 350 tokens."
        ),
        'min': 100,
        'max': 600,
        'default': 350
    },
    'num_predict_judge': {
        'label': 'Judge Token Budget',
        'help': (
            "Maximum tokens for final judgment. "
            "Should be concise with clear verdict. "
            "Default 280 tokens."
        ),
        'min': 100,
        'max': 500,
        'default': 280
    },
    'num_ctx': {
        'label': 'Context Window',
        'help': (
            "Maximum context tokens for the LLM. "
            "Higher values allow more evidence but use more memory. "
            "8192: standard (recommended). "
            "16384: extended for complex analyses."
        ),
        'options': [4096, 8192, 16384, 32768],
        'default': 8192
    },
    'keep_alive': {
        'label': 'Model Keep Alive',
        'help': (
            "How long Ollama keeps the model loaded in memory. "
            "Longer times = faster subsequent calls but uses GPU memory. "
            "30m: good for batch processing. "
            "5m: conserve memory between jobs."
        ),
        'options': ['5m', '15m', '30m', '1h', '-1'],
        'default': '30m'
    },
    'rounds': {
        'label': 'Debate Rounds',
        'help': (
            "Number of thesis/critique exchanges before judgment. "
            "1 round: Quick, basic argument. "
            "2 rounds: Full debate with rebuttals (default). "
            "More rounds may not improve quality significantly."
        ),
        'min': 1,
        'max': 3,
        'default': 2
    },
    'cache_results': {
        'label': 'Cache Debate Results',
        'help': (
            "Cache debate outputs to avoid recomputing for same inputs. "
            "Useful when running same analysis multiple times. "
            "Cache key includes: symbol, evidence hash, prompt version, config hash."
        )
    },
    'temperature': {
        'label': 'Temperature',
        'help': (
            "Controls randomness in LLM responses. "
            "0.0-0.3: focused, deterministic. "
            "0.5-0.7: balanced creativity. "
            "0.8-1.0: more varied, less predictable."
        ),
        'min': 0.0,
        'max': 1.0,
        'default': 0.7
    }
}


@dataclass
class DebateConfig:
    config_version: str = DEBATE_CONFIG_VERSION
    prompt_version: str = PROMPT_VERSION
    enabled: bool = True
    fast_mode: bool = False
    parallel_agents: bool = True
    rounds: int = 2
    num_predict_thesis: int = 450
    num_predict_critique: int = 350
    num_predict_judge: int = 280
    num_ctx: int = 8192
    keep_alive: str = '30m'
    temperature: float = 0.7
    top_p: float = 0.9
    cache_results: bool = True
    model_primary: str = 'qwen3:8b'
    model_fallback: str = 'phi4-mini-reasoning:3.8b'
    allow_fallback: bool = True
    timeout_per_call: float = 120.0
    
    def __post_init__(self):
        if DEBATE_FAST_MODE:
            self.fast_mode = True
        if not DEBATE_PARALLEL:
            self.parallel_agents = False
        if not DEBATE_CACHE_ENABLED:
            self.cache_results = False
    
    def validate(self) -> Tuple[bool, List[str]]:
        errors = []
        warnings = []
        
        if not (1 <= self.rounds <= 3):
            errors.append("Rounds must be between 1 and 3")
        
        if not (100 <= self.num_predict_thesis <= 800):
            errors.append("Thesis token budget must be between 100 and 800")
        
        if not (100 <= self.num_predict_critique <= 600):
            errors.append("Critique token budget must be between 100 and 600")
        
        if not (100 <= self.num_predict_judge <= 500):
            errors.append("Judge token budget must be between 100 and 500")
        
        if self.num_ctx not in [4096, 8192, 16384, 32768]:
            warnings.append(f"Non-standard context window: {self.num_ctx}")
        
        if not (0.0 <= self.temperature <= 1.0):
            errors.append("Temperature must be between 0.0 and 1.0")
        
        if self.fast_mode and self.rounds > 1:
            warnings.append("Fast mode ignores extra rounds - only thesis + judge run")
        
        is_valid = len(errors) == 0
        return is_valid, errors + warnings
    
    def get_token_budget(self, phase: str) -> int:
        if phase == 'thesis':
            return self.num_predict_thesis
        elif phase == 'critique':
            return self.num_predict_critique
        elif phase == 'judge':
            return self.num_predict_judge
        else:
            return TOKEN_BUDGETS.get(phase, 300)
    
    def compute_config_hash(self) -> str:
        hash_fields = {
            'fast_mode': self.fast_mode,
            'rounds': self.rounds,
            'num_predict_thesis': self.num_predict_thesis,
            'num_predict_critique': self.num_predict_critique,
            'num_predict_judge': self.num_predict_judge,
            'num_ctx': self.num_ctx,
            'temperature': self.temperature,
            'model_primary': self.model_primary
        }
        config_str = json.dumps(hash_fields, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:12]
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DebateConfig':
        data = migrate_debate_config(data)
        known_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)
    
    @classmethod
    def get_help_text(cls, field_name: str) -> str:
        info = DEBATE_HELP.get(field_name, {})
        return info.get('help', '')
    
    @classmethod
    def get_field_info(cls, field_name: str) -> Dict[str, Any]:
        return DEBATE_HELP.get(field_name, {})
    
    def get_ollama_options(self, phase: str) -> Dict[str, Any]:
        return {
            'num_predict': self.get_token_budget(phase),
            'num_ctx': self.num_ctx,
            'temperature': self.temperature,
            'top_p': self.top_p
        }
    
    def should_force_fast_mode(self, training_active: bool = False, gpu_util: float = 0.0) -> bool:
        if self.fast_mode:
            return True
        if training_active:
            return True
        if gpu_util > 80.0:
            return True
        return False


def migrate_debate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    if not config:
        return {}
    
    migrated = config.copy()
    version = migrated.get('config_version', '0.0.0')
    
    if version == '0.0.0':
        if 'max_debate_rounds' in migrated:
            migrated['rounds'] = migrated.pop('max_debate_rounds')
        
        if 'model' in migrated and 'model_primary' not in migrated:
            migrated['model_primary'] = migrated.pop('model')
        
        for field_name, field_info in DEBATE_HELP.items():
            if field_name not in migrated and 'default' in field_info:
                migrated[field_name] = field_info['default']
        
        migrated['config_version'] = DEBATE_CONFIG_VERSION
        migrated['prompt_version'] = PROMPT_VERSION
        logger.info(f"Migrated debate config from v0.0.0 to {DEBATE_CONFIG_VERSION}")
    
    return migrated


def get_default_debate_config() -> DebateConfig:
    return DebateConfig()


def create_debate_cache_key(
    symbol: str,
    evidence_hash: str,
    config: DebateConfig
) -> str:
    key_parts = {
        'symbol': symbol.upper(),
        'evidence_hash': evidence_hash,
        'prompt_version': config.prompt_version,
        'config_hash': config.compute_config_hash(),
        'model': config.model_primary,
        'fast_mode': config.fast_mode
    }
    key_str = json.dumps(key_parts, sort_keys=True)
    return hashlib.sha256(key_str.encode()).hexdigest()[:24]


def estimate_total_tokens(config: DebateConfig, evidence_tokens: int = 2000) -> int:
    if config.fast_mode:
        calls = 3
        avg_output = (config.num_predict_thesis * 2 + config.num_predict_judge) / 3
    else:
        calls = config.rounds * 2 + 1
        avg_output = (
            config.num_predict_thesis * config.rounds +
            config.num_predict_critique * config.rounds +
            config.num_predict_judge
        ) / calls
    
    input_estimate = evidence_tokens * calls
    output_estimate = avg_output * calls
    
    return int(input_estimate + output_estimate)
