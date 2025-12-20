"""
Environment Variable Validator

Validates .env files and environment variables at startup.
Provides clear error messages for missing or malformed values.
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Required environment variables and their descriptions
REQUIRED_VARS = {
    # None required for basic operation - all are optional
}

# Optional environment variables with descriptions
OPTIONAL_VARS = {
    'ALPHA_VANTAGE_API_KEY': 'Alpha Vantage API key for market data',
    'KAGGLE_USERNAME': 'Kaggle username for dataset access',
    'KAGGLE_KEY': 'Kaggle API key for dataset downloads',
    'OLLAMA_THOR_URL': 'URL for Thor Ollama server (vision models)',
    'OLLAMA_GPU_SERV_URL': 'URL for GPU server Ollama (LLM analysis)',
    'REMOTE_COMPUTE_URL': 'URL for remote compute server',
    'REMOTE_COMPUTE_TOKEN': 'Auth token for remote compute',
    'ADMIN_EMAIL': 'Email address to auto-grant admin privileges',
    'STRIPE_SECRET_KEY': 'Stripe secret key for payments',
    'STRIPE_WEBHOOK_SECRET': 'Stripe webhook signing secret',
}

# Variables that should be validated for format
FORMAT_VALIDATORS = {
    'ALPHA_VANTAGE_API_KEY': lambda v: len(v) >= 10 and v.isalnum(),
    'KAGGLE_KEY': lambda v: len(v) >= 20,
    'STRIPE_SECRET_KEY': lambda v: v.startswith('sk_'),
}


class EnvValidationResult:
    """Result of environment validation."""
    
    def __init__(self):
        self.is_valid = True
        self.missing_required: List[str] = []
        self.missing_optional: List[str] = []
        self.format_errors: Dict[str, str] = {}
        self.parse_errors: List[str] = []
        self.warnings: List[str] = []
        self.loaded_vars: Dict[str, bool] = {}  # var -> is_set
    
    def __bool__(self):
        return self.is_valid
    
    def summary(self) -> str:
        """Generate a human-readable summary."""
        lines = []
        
        if self.parse_errors:
            lines.append("PARSE ERRORS in .env file:")
            for err in self.parse_errors:
                lines.append(f"  - {err}")
        
        if self.missing_required:
            lines.append("MISSING REQUIRED variables:")
            for var in self.missing_required:
                desc = REQUIRED_VARS.get(var, 'Required for operation')
                lines.append(f"  - {var}: {desc}")
        
        if self.format_errors:
            lines.append("FORMAT ERRORS:")
            for var, msg in self.format_errors.items():
                lines.append(f"  - {var}: {msg}")
        
        if self.warnings:
            lines.append("WARNINGS:")
            for warn in self.warnings:
                lines.append(f"  - {warn}")
        
        if not lines:
            set_count = sum(1 for v in self.loaded_vars.values() if v)
            lines.append(f"Environment OK: {set_count} variables configured")
        
        return "\n".join(lines)


def parse_env_file(env_path: Path = None) -> Tuple[Dict[str, str], List[str]]:
    """
    Parse .env file with error handling for malformed lines.
    
    Returns:
        Tuple of (parsed_vars, parse_errors)
    """
    if env_path is None:
        env_path = Path('.env')
    
    parsed = {}
    errors = []
    
    if not env_path.exists():
        return parsed, errors
    
    try:
        with open(env_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                
                # Skip empty lines and comments
                if not line or line.startswith('#'):
                    continue
                
                # Check for malformed lines
                if '=' not in line:
                    if line and not line.startswith('#'):
                        errors.append(f"Line {line_num}: Missing '=' separator: {line[:50]}")
                    continue
                
                # Split on first =
                key, _, value = line.partition('=')
                key = key.strip()
                value = value.strip()
                
                # Validate key format
                if not key:
                    errors.append(f"Line {line_num}: Empty key")
                    continue
                
                if not key.replace('_', '').isalnum():
                    errors.append(f"Line {line_num}: Invalid key format: {key}")
                    continue
                
                # Remove quotes from value
                if value.startswith('"') and value.endswith('"'):
                    value = value[1:-1]
                elif value.startswith("'") and value.endswith("'"):
                    value = value[1:-1]
                
                parsed[key] = value
    
    except Exception as e:
        errors.append(f"Failed to read .env file: {e}")
    
    return parsed, errors


def validate_env(check_optional: bool = True) -> EnvValidationResult:
    """
    Validate environment variables.
    
    Args:
        check_optional: Whether to warn about missing optional vars
    
    Returns:
        EnvValidationResult with validation status and details
    """
    result = EnvValidationResult()
    
    # Parse .env file
    env_path = Path('.env')
    if env_path.exists():
        _, parse_errors = parse_env_file(env_path)
        result.parse_errors = parse_errors
        if parse_errors:
            result.is_valid = False
    
    # Check required variables
    for var, desc in REQUIRED_VARS.items():
        value = os.getenv(var)
        if not value:
            result.missing_required.append(var)
            result.loaded_vars[var] = False
            result.is_valid = False
        else:
            result.loaded_vars[var] = True
    
    # Check optional variables
    for var, desc in OPTIONAL_VARS.items():
        value = os.getenv(var)
        result.loaded_vars[var] = bool(value)
        if not value and check_optional:
            result.missing_optional.append(var)
    
    # Validate format for set variables
    for var, validator in FORMAT_VALIDATORS.items():
        value = os.getenv(var)
        if value:
            try:
                if not validator(value):
                    result.format_errors[var] = "Invalid format"
                    result.is_valid = False
            except Exception as e:
                result.format_errors[var] = f"Validation error: {e}"
    
    # Add warnings for common issues
    if not os.getenv('ALPHA_VANTAGE_API_KEY'):
        result.warnings.append("ALPHA_VANTAGE_API_KEY not set - will use Kaggle/Yahoo for market data")
    
    if not os.getenv('KAGGLE_USERNAME') or not os.getenv('KAGGLE_KEY'):
        result.warnings.append("Kaggle credentials not set - Kaggle datasets unavailable")
    
    return result


def validate_and_log() -> bool:
    """
    Validate environment and log results.
    
    Returns:
        True if validation passed, False otherwise
    """
    result = validate_env(check_optional=False)
    
    if result.parse_errors:
        for err in result.parse_errors:
            logger.error(f"ENV PARSE ERROR: {err}")
    
    if result.missing_required:
        for var in result.missing_required:
            logger.error(f"MISSING REQUIRED: {var}")
    
    if result.format_errors:
        for var, msg in result.format_errors.items():
            logger.error(f"ENV FORMAT ERROR: {var} - {msg}")
    
    if result.warnings:
        for warn in result.warnings:
            logger.warning(f"ENV: {warn}")
    
    if result.is_valid:
        set_count = sum(1 for v in result.loaded_vars.values() if v)
        logger.info(f"Environment validation passed: {set_count} variables configured")
    else:
        logger.error("Environment validation FAILED - check configuration")
    
    return result.is_valid


def get_env_status() -> Dict[str, any]:
    """
    Get environment status for display.
    
    Returns:
        Dict with environment status information
    """
    result = validate_env(check_optional=True)
    
    configured = []
    missing = []
    
    for var, is_set in result.loaded_vars.items():
        if is_set:
            configured.append(var)
        else:
            missing.append(var)
    
    return {
        'is_valid': result.is_valid,
        'configured': configured,
        'missing': missing,
        'warnings': result.warnings,
        'parse_errors': result.parse_errors,
        'summary': result.summary()
    }
