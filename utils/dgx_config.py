"""
DGX-Only Mode Configuration for PreMarketML
============================================
When PREMARKETML_DGX_ONLY=1 is set in .env:
  - Forces all compute to run locally on DGX Spark
  - Disables remote compute health checks/offload
  - Hides remote backend options in UI
  - Defaults Ollama to local URL
"""

import os

_DGX_ONLY_VALUES = ("1", "true", "yes", "on")

PREMARKETML_DGX_ONLY = os.getenv("PREMARKETML_DGX_ONLY", "0").strip().lower() in _DGX_ONLY_VALUES


def is_dgx_only() -> bool:
    """Check if running in DGX-only mode."""
    return PREMARKETML_DGX_ONLY


def get_local_ollama_url() -> str:
    """Get the local Ollama URL for DGX-only mode."""
    return os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")


# All possible backends in the system
ALL_BACKENDS = ["auto", "dgx_local", "gpu_server", "jetson_thor"]

# Backend name synonyms (old names → canonical names)
BACKEND_ALIASES = {
    "dgx_spark": "dgx_local",
    "dgx": "dgx_local",
    "local": "dgx_local",
    "thor": "jetson_thor",
    "jetson": "jetson_thor",
    "remote": "gpu_server",
    "gpu": "gpu_server",
}


def get_allowed_backends(include_auto: bool = True) -> list:
    """
    Get list of allowed backend names based on current mode.
    
    In DGX-only mode, only dgx_local is allowed.
    In normal mode, all backends are available.
    
    Args:
        include_auto: Whether to include 'auto' in the list
    
    Returns:
        List of allowed backend names
    """
    if PREMARKETML_DGX_ONLY:
        return ["dgx_local"]
    
    if include_auto:
        return ALL_BACKENDS.copy()
    else:
        return [b for b in ALL_BACKENDS if b != "auto"]


def normalize_backend_name(backend: str) -> str:
    """
    Normalize a backend name to its canonical form.
    
    Handles aliases like 'dgx_spark' → 'dgx_local', 'thor' → 'jetson_thor'.
    
    Args:
        backend: Raw backend name (may be an alias)
    
    Returns:
        Canonical backend name
    """
    if not backend:
        return "auto"
    
    backend_lower = backend.lower().strip()
    return BACKEND_ALIASES.get(backend_lower, backend_lower)


def enforce_backend_policy(backend: str, log_override: bool = True) -> str:
    """
    Enforce the backend policy based on current mode.
    
    In DGX-only mode, always returns 'dgx_local' regardless of input.
    In normal mode, normalizes the backend name and validates it.
    
    Args:
        backend: Requested backend name
        log_override: Whether to log when backend is overridden
    
    Returns:
        Enforced backend name (always valid)
    """
    import logging
    logger = logging.getLogger(__name__)
    
    normalized = normalize_backend_name(backend)
    
    if PREMARKETML_DGX_ONLY:
        if normalized != "dgx_local" and normalized != "auto":
            if log_override:
                logger.warning(
                    f"DGX-only mode: backend '{backend}' overridden to 'dgx_local'"
                )
        return "dgx_local"
    
    # In normal mode, validate the backend exists
    if normalized not in ALL_BACKENDS:
        if log_override:
            logger.warning(
                f"Unknown backend '{backend}', defaulting to 'auto'"
            )
        return "auto"
    
    return normalized


def is_backend_allowed(backend: str) -> bool:
    """
    Check if a backend is allowed in the current mode.
    
    Args:
        backend: Backend name to check
    
    Returns:
        True if allowed, False otherwise
    """
    normalized = normalize_backend_name(backend)
    return normalized in get_allowed_backends()
