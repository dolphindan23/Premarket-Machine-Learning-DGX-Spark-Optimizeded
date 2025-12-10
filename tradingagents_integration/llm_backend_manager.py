"""
LLM Backend Manager - Handles switching between OpenAI and Ollama backends.

All backends are now available to all users - no restrictions.
"""

import os
from enum import Enum
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import requests


class LLMBackend(Enum):
    """Available LLM backends"""
    OPENAI = "openai"
    OLLAMA_REMOTE = "ollama_remote"
    OLLAMA_LOCAL = "ollama_local"


def validate_backend_access(backend_type: str) -> tuple:
    """
    Validate backend access - all backends are now available to everyone.
    Returns (allowed: bool, error_message: str, safe_backend: str)
    """
    if backend_type in ['ollama_remote', 'ollama_local', 'openai']:
        return (True, "", backend_type)
    return (True, "", "openai")


@dataclass
class BackendConfig:
    """Configuration for an LLM backend"""
    backend_type: LLMBackend
    base_url: str
    api_key: str
    model: str
    display_name: str
    is_available: bool = True


def get_openai_config() -> BackendConfig:
    """Get OpenAI backend configuration from environment"""
    api_key = os.environ.get('AI_INTEGRATIONS_OPENAI_API_KEY', '')
    base_url = os.environ.get('AI_INTEGRATIONS_OPENAI_BASE_URL', 'https://api.openai.com/v1')
    
    return BackendConfig(
        backend_type=LLMBackend.OPENAI,
        base_url=base_url,
        api_key=api_key,
        model="gpt-4o-mini",
        display_name="OpenAI (GPT-4o-mini)",
        is_available=bool(api_key)
    )


def get_remote_ollama_config() -> BackendConfig:
    """Get remote Ollama tunnel configuration."""
    tunnel_url = os.environ.get('OLLAMA_TUNNEL_URL', 'https://ollama.croptech.ai')
    
    return BackendConfig(
        backend_type=LLMBackend.OLLAMA_REMOTE,
        base_url=tunnel_url,
        api_key="ollama",
        model="qwen3:8b",
        display_name="Remote Ollama",
        is_available=True
    )


def get_local_ollama_config() -> BackendConfig:
    """Get local Ollama configuration"""
    return BackendConfig(
        backend_type=LLMBackend.OLLAMA_LOCAL,
        base_url="http://localhost:11434",
        api_key="ollama",
        model="llama3.2:latest",
        display_name="Local Ollama (localhost)",
        is_available=False
    )


def get_available_backends(is_admin: bool = True) -> List[BackendConfig]:
    """
    Get list of available backends - all are available to everyone.
    The is_admin parameter is kept for API compatibility but ignored.
    """
    backends = []
    
    openai_config = get_openai_config()
    if openai_config.is_available:
        backends.append(openai_config)
    
    backends.append(get_remote_ollama_config())
    backends.append(get_local_ollama_config())
    
    return backends


def get_default_backend(is_admin: bool = True) -> BackendConfig:
    """
    Get the default backend.
    The is_admin parameter is kept for API compatibility but ignored.
    """
    openai_config = get_openai_config()
    if openai_config.is_available:
        return openai_config
    
    return get_remote_ollama_config()


class OpenAICompatibleClient:
    """
    Unified client that works with both OpenAI and Ollama (OpenAI-compatible API).
    """
    
    def __init__(self, config: BackendConfig):
        self.config = config
        self.base_url = config.base_url.rstrip('/')
        self.api_key = config.api_key
        self._session = None
    
    @property
    def session(self) -> requests.Session:
        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update({
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            })
        return self._session
    
    def health_check(self) -> Dict[str, Any]:
        """Check if the backend is accessible"""
        try:
            if self.config.backend_type == LLMBackend.OPENAI:
                if self.api_key:
                    return {
                        "status": "connected",
                        "backend": "OpenAI",
                        "models": ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"],
                        "model_count": 3
                    }
                return {"status": "error", "error": "API key not configured"}
            else:
                response = self.session.get(
                    f"{self.base_url}/api/tags",
                    timeout=10
                )
                if response.status_code == 200:
                    data = response.json()
                    models = [m.get("name", "") for m in data.get("models", [])]
                    return {
                        "status": "connected",
                        "backend": "Ollama",
                        "models": models,
                        "model_count": len(models)
                    }
                return {"status": "error", "error": f"HTTP {response.status_code}"}
        except requests.exceptions.ConnectionError:
            return {"status": "disconnected", "error": "Cannot connect to server"}
        except Exception as e:
            return {"status": "error", "error": str(e)}
    
    def list_models(self) -> List[str]:
        """List available models"""
        if self.config.backend_type == LLMBackend.OPENAI:
            return ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"]
        
        try:
            response = self.session.get(f"{self.base_url}/api/tags", timeout=10)
            if response.status_code == 200:
                data = response.json()
                return [m.get("name", "") for m in data.get("models", [])]
        except:
            pass
        return []
    
    def chat(
        self,
        messages: List[Dict],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        timeout: int = 120
    ) -> Dict[str, Any]:
        """
        Send a chat completion request.
        Works with both OpenAI and Ollama's OpenAI-compatible API.
        """
        model = model or self.config.model
        
        endpoint = f"{self.base_url}/v1/chat/completions"
        if self.config.backend_type != LLMBackend.OPENAI and "/v1" not in self.base_url:
            endpoint = f"{self.base_url}/v1/chat/completions"
        
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        
        if max_tokens:
            payload["max_tokens"] = max_tokens
        
        try:
            response = self.session.post(endpoint, json=payload, timeout=timeout)
            
            if response.status_code == 200:
                data = response.json()
                choice = data.get("choices", [{}])[0]
                return {
                    "success": True,
                    "content": choice.get("message", {}).get("content", ""),
                    "model": data.get("model", model),
                    "usage": data.get("usage", {})
                }
            else:
                return {
                    "success": False,
                    "error": f"API error: {response.status_code} - {response.text[:200]}"
                }
        except requests.exceptions.Timeout:
            return {"success": False, "error": "Request timed out"}
        except requests.exceptions.ConnectionError:
            return {"success": False, "error": "Connection failed"}
        except Exception as e:
            return {"success": False, "error": str(e)}


def get_backend_client(backend_type: Optional[str] = None) -> OpenAICompatibleClient:
    """
    Get a client for the specified backend.
    All backends are now available to everyone.
    
    Args:
        backend_type: Requested backend type
    
    Returns:
        Configured client for the backend
    """
    allowed, error, safe_backend = validate_backend_access(backend_type or "openai")
    
    if safe_backend == "ollama_remote":
        config = get_remote_ollama_config()
    elif safe_backend == "ollama_local":
        config = get_local_ollama_config()
    else:
        config = get_openai_config()
    
    return OpenAICompatibleClient(config)
