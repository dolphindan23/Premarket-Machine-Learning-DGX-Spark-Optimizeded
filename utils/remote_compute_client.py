"""
Remote Compute Client for PreMarketML
Connects to your personal server for GPU-accelerated ML workloads.
"""

import os
import logging
import base64
from datetime import datetime, date
from typing import Dict, List, Any, Optional
from io import BytesIO

import httpx
import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)


def _sanitize_for_json(data: Any) -> Any:
    """Convert non-JSON-serializable types (Timestamps, dates, numpy arrays) to JSON-compatible formats."""
    import numpy as np
    
    if isinstance(data, dict):
        return {k: _sanitize_for_json(v) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return [_sanitize_for_json(item) for item in data]
    elif isinstance(data, np.ndarray):
        return [_sanitize_for_json(item) for item in data.tolist()]
    elif isinstance(data, pd.Series):
        return [_sanitize_for_json(item) for item in data.tolist()]
    elif isinstance(data, pd.Timestamp):
        return data.isoformat()
    elif isinstance(data, (datetime, date)):
        return data.isoformat()
    elif isinstance(data, (np.integer, np.floating)):
        return data.item()
    elif isinstance(data, np.bool_):
        return bool(data)
    else:
        try:
            if pd.isna(data):
                return None
        except (ValueError, TypeError):
            pass
        return data


class RemoteComputeClient:
    """Client to communicate with remote compute server."""
    
    def __init__(self):
        self.base_url = os.environ.get("REMOTE_COMPUTE_URL", "").rstrip("/")
        self.api_token = os.environ.get("REMOTE_COMPUTE_TOKEN", "")
        self.timeout = 300.0
        self._available = None
        self._last_health_check: float = 0.0
        self._health_ttl_seconds: float = 10.0
    
    @property
    def is_configured(self) -> bool:
        """Check if remote compute is configured."""
        return bool(self.base_url and self.api_token)
    
    def _get_headers(self) -> Dict[str, str]:
        """Get request headers with API token."""
        return {
            "X-API-Token": self.api_token,
            "Content-Type": "application/json"
        }
    
    def check_health(self) -> Dict[str, Any]:
        """Check remote server health and GPU status."""
        if not self.is_configured:
            return {"status": "not_configured", "gpu_available": False}
        
        try:
            with httpx.Client(timeout=10.0) as client:
                response = client.get(
                    f"{self.base_url}/health",
                    headers=self._get_headers()
                )
                if response.status_code == 401:
                    return {"status": "unauthorized", "gpu_available": False, "error": "Missing API token"}
                if response.status_code == 403:
                    return {"status": "forbidden", "gpu_available": False, "error": "Invalid API token"}
                if response.status_code == 200:
                    return response.json()
                return {"status": "error", "detail": response.text, "status_code": response.status_code}
        except Exception as e:
            logger.warning(f"Remote compute health check failed: {e}")
            return {"status": "unreachable", "detail": str(e)}
    
    def is_available(self) -> bool:
        """Availability check with a small TTL so secrets/env fixes take effect."""
        if not self.is_configured:
            return False
        
        import time
        now = time.time()
        
        if self._available is not None and (now - self._last_health_check) < self._health_ttl_seconds:
            return bool(self._available)
        
        health = self.check_health()
        self._available = bool(health.get("gpu_available")) and health.get("status") in ("ok", "healthy")
        self._last_health_check = now
        return bool(self._available)
    
    def get_gpus(self) -> List[int]:
        """Query remote server for available GPU indices."""
        if not self.is_configured:
            return []
        try:
            with httpx.Client(timeout=10.0) as client:
                response = client.get(
                    f"{self.base_url}/gpus",
                    headers=self._get_headers()
                )
                if response.status_code != 200:
                    return []
                data = response.json()
                return list(data.get("gpus", []))
        except Exception:
            logger.debug("Remote compute get_gpus failed", exc_info=True)
            return []
    
    
    def train_model(
        self,
        data: List[Dict[str, Any]],
        target_column: str = "Close",
        sequence_length: int = 60,
        epochs: int = 50,
        batch_size: int = 32,
        model_type: str = "LSTM",
        hidden_units: int = 50,
        dropout: float = 0.2,
        gpu_index: int = 0,
        progress_callback=None
    ) -> Dict[str, Any]:
        """
        Train LSTM/GRU model on remote server.
        
        Returns model config, weights, and scaler params for local use.
        """
        
        if not self.is_available():
            raise RuntimeError("Remote compute server not available")
        
        payload = {
            "data": _sanitize_for_json(data),
            "target_column": target_column,
            "sequence_length": sequence_length,
            "epochs": epochs,
            "batch_size": batch_size,
            "model_type": model_type,
            "hidden_units": hidden_units,
            "dropout": dropout,
            "gpu_index": gpu_index
        }
        
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    f"{self.base_url}/train",
                    headers=self._get_headers(),
                    json=payload
                )
                
                if response.status_code != 200:
                    raise RuntimeError(f"Training failed: {response.text}")
                
                return response.json()
                
        except httpx.TimeoutException:
            raise RuntimeError("Training request timed out - model may still be training on server")
        except Exception as e:
            logger.error(f"Remote training error: {e}")
            raise
    
    def predict(
        self,
        data: List[Dict[str, Any]],
        model_config_json: str,
        scaler_params: Dict[str, Any],
        days_ahead: int = 30,
        monte_carlo_runs: int = 100,
        model_weights: Optional[List] = None
    ) -> Dict[str, Any]:
        """Generate predictions using trained model on remote server."""
        
        if not self.is_available():
            raise RuntimeError("Remote compute server not available")
        
        payload = {
            "data": _sanitize_for_json(data),
            "model_config_json": model_config_json,
            "scaler_params": _sanitize_for_json(scaler_params),
            "days_ahead": days_ahead,
            "monte_carlo_runs": monte_carlo_runs
        }
        
        if model_weights:
            payload["model_weights"] = model_weights
        
        try:
            with httpx.Client(timeout=120.0) as client:
                response = client.post(
                    f"{self.base_url}/predict",
                    headers=self._get_headers(),
                    json=payload
                )
                
                if response.status_code != 200:
                    raise RuntimeError(f"Prediction failed: {response.text}")
                
                return response.json()
                
        except Exception as e:
            logger.error(f"Remote prediction error: {e}")
            raise
    
    def detect_patterns(
        self,
        chart_image,
        timeframe: str = "daily",
        confidence_threshold: float = 0.5
    ) -> Dict[str, Any]:
        """Detect chart patterns using YOLOv8 on remote server."""
        
        if not self.is_available():
            raise RuntimeError("Remote compute server not available")
        
        if hasattr(chart_image, 'read'):
            image_bytes = chart_image.read()
        elif isinstance(chart_image, bytes):
            image_bytes = chart_image
        else:
            buffer = BytesIO()
            chart_image.save(buffer, format='PNG')
            image_bytes = buffer.getvalue()
        
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        
        payload = {
            "chart_image_base64": image_base64,
            "timeframe": timeframe,
            "confidence_threshold": confidence_threshold
        }
        
        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    f"{self.base_url}/pattern-detect",
                    headers=self._get_headers(),
                    json=payload
                )
                
                if response.status_code != 200:
                    raise RuntimeError(f"Pattern detection failed: {response.text}")
                
                return response.json()
                
        except Exception as e:
            logger.error(f"Remote pattern detection error: {e}")
            raise
    
    def ollama_chat(
        self,
        messages: List[Dict[str, str]],
        model: str = "qwen3:8b",
        temperature: float = 0.7,
        max_tokens: int = 2048
    ) -> Dict[str, Any]:
        """Send chat request to Ollama on remote server."""
        
        if not self.is_available():
            raise RuntimeError("Remote compute server not available")
        
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        try:
            with httpx.Client(timeout=120.0) as client:
                response = client.post(
                    f"{self.base_url}/ollama/chat",
                    headers=self._get_headers(),
                    json=payload
                )
                
                if response.status_code != 200:
                    raise RuntimeError(f"Ollama chat failed: {response.text}")
                
                return response.json()
                
        except httpx.TimeoutException:
            raise RuntimeError("Ollama request timed out")
        except Exception as e:
            logger.error(f"Remote Ollama error: {e}")
            raise
    
    def list_ollama_models(self) -> List[str]:
        """List available Ollama models on remote server."""
        if not self.is_available():
            return []
        
        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.get(
                    f"{self.base_url}/ollama/models",
                    headers=self._get_headers()
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return result.get("models", [])
                return []
                
        except Exception as e:
            logger.warning(f"Failed to list Ollama models: {e}")
            return []


@st.cache_resource
def get_remote_compute_client() -> RemoteComputeClient:
    """Get cached remote compute client instance."""
    return RemoteComputeClient()


def use_remote_compute() -> bool:
    """Check if remote compute should be used."""
    client = get_remote_compute_client()
    
    use_remote = st.session_state.get("use_remote_compute", True)
    
    return use_remote and client.is_available()


def render_remote_compute_status():
    """Render remote compute status in sidebar."""
    client = get_remote_compute_client()
    
    if not client.is_configured:
        return
    
    with st.sidebar.expander("🖥️ Remote Compute", expanded=False):
        health = client.check_health()
        
        if health.get("status") == "healthy":
            st.success("✅ Connected")
            
            if health.get("gpu_available"):
                st.write(f"**GPU:** {health.get('gpu_name', 'Available')}")
                st.write(f"**CUDA:** {health.get('cuda_version', 'N/A')}")
            else:
                st.write("**Mode:** CPU")
            
            use_remote = st.checkbox(
                "Use remote compute",
                value=st.session_state.get("use_remote_compute", True),
                key="remote_compute_toggle"
            )
            st.session_state["use_remote_compute"] = use_remote
            
        elif health.get("status") == "not_configured":
            st.info("Not configured")
            st.write("Set `REMOTE_COMPUTE_URL` and `REMOTE_COMPUTE_TOKEN` to enable.")
        else:
            st.error("❌ Unreachable")
            detail = health.get('detail', 'Unknown')
            # Check if detail is HTML (Cloudflare error page) and show clean message
            if detail and ('<html' in str(detail).lower() or '<!doctype' in str(detail).lower()):
                st.write("Server is offline or tunnel is down")
            else:
                # Truncate long error messages
                detail_str = str(detail)[:100] + "..." if len(str(detail)) > 100 else str(detail)
                st.write(f"Error: {detail_str}")
