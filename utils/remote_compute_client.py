"""
Remote Compute Client for PreMarketML
Connects to your personal server for GPU-accelerated ML workloads.
"""

import os
import json
import logging
import base64
from typing import Dict, List, Any, Optional
from io import BytesIO

import httpx
import streamlit as st

logger = logging.getLogger(__name__)


class RemoteComputeClient:
    """Client to communicate with remote compute server."""
    
    def __init__(self):
        self.base_url = os.environ.get("REMOTE_COMPUTE_URL", "").rstrip("/")
        self.api_token = os.environ.get("REMOTE_COMPUTE_TOKEN", "")
        self.timeout = 300.0
        self._available = None
    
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
                if response.status_code == 200:
                    return response.json()
                return {"status": "error", "detail": response.text}
        except Exception as e:
            logger.warning(f"Remote compute health check failed: {e}")
            return {"status": "unreachable", "detail": str(e)}
    
    def is_available(self) -> bool:
        """Check if remote compute is available."""
        if self._available is not None:
            return self._available
        
        if not self.is_configured:
            self._available = False
            return False
        
        health = self.check_health()
        self._available = health.get("status") == "healthy"
        return self._available
    
    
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
        progress_callback=None
    ) -> Dict[str, Any]:
        """
        Train LSTM/GRU model on remote server.
        
        Returns model config, weights, and scaler params for local use.
        """
        
        if not self.is_available():
            raise RuntimeError("Remote compute server not available")
        
        payload = {
            "data": data,
            "target_column": target_column,
            "sequence_length": sequence_length,
            "epochs": epochs,
            "batch_size": batch_size,
            "model_type": model_type,
            "hidden_units": hidden_units,
            "dropout": dropout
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
        monte_carlo_runs: int = 100
    ) -> Dict[str, Any]:
        """Generate predictions using trained model on remote server."""
        
        if not self.is_available():
            raise RuntimeError("Remote compute server not available")
        
        payload = {
            "data": data,
            "model_config_json": model_config_json,
            "scaler_params": scaler_params,
            "days_ahead": days_ahead,
            "monte_carlo_runs": monte_carlo_runs
        }
        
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


@st.cache_resource(show_spinner=False)
def get_remote_compute_client() -> RemoteComputeClient:
    """Get cached remote compute client instance."""
    return RemoteComputeClient()


def use_remote_compute() -> bool:
    """Check if remote compute should be used (legacy function for backward compat)."""
    try:
        from utils.compute_server_registry import get_compute_registry, ServerCapability
        registry = get_compute_registry()
        servers = registry.get_servers_for_capability(ServerCapability.ML_TRAINING, only_online=True)
        if servers:
            return st.session_state.get("use_remote_compute", True)
    except ImportError:
        pass
    
    client = get_remote_compute_client()
    use_remote = st.session_state.get("use_remote_compute", True)
    return use_remote and client.is_available()


def render_remote_compute_status():
    """Render remote compute status in sidebar using new registry system."""
    try:
        from utils.compute_server_registry import get_compute_registry, ServerStatus
        registry = get_compute_registry()
        
        summary = registry.get_status_summary()
        online = summary["online"]
        total = summary["total_servers"]
        
        if total == 0:
            return
        
        with st.sidebar.expander("🖥️ Remote Compute", expanded=False):
            if online == total and total > 0:
                st.success(f"✅ {online}/{total} Servers Online")
            elif online > 0:
                st.warning(f"⚠️ {online}/{total} Servers Online")
            else:
                st.error(f"❌ All {total} Servers Offline")
            
            for server_info in summary.get("servers", [])[:3]:
                status_icon = "🟢" if server_info["status"] == "online" else "🔴"
                gpu_text = f" ({server_info['gpu']})" if server_info.get('gpu') else ""
                st.caption(f"{status_icon} {server_info['name']}{gpu_text}")
            
            use_remote = st.checkbox(
                "Use remote compute",
                value=st.session_state.get("use_remote_compute", True),
                key="remote_compute_toggle"
            )
            st.session_state["use_remote_compute"] = use_remote
            
            st.caption("[Configure in Settings > Compute Servers]")
                
    except ImportError:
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
                    key="remote_compute_toggle_legacy"
                )
                st.session_state["use_remote_compute"] = use_remote
                
            elif health.get("status") == "not_configured":
                st.info("Not configured")
                st.write("Set `REMOTE_COMPUTE_URL` and `REMOTE_COMPUTE_TOKEN` to enable.")
            else:
                st.error("❌ Unreachable")
                st.write(f"Error: {health.get('detail', 'Unknown')}")
