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
