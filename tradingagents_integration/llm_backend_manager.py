"""
LLM Backend Manager - Handles switching between OpenAI and Ollama backends.

All backends are now available to all users - no restrictions.

Dual Ollama Backend Support:
- Thor (Jetson): Vision models, chart analysis - https://ollama.croptech.ai
- GPU Server (x86 RTX A4500): Heavy LLMs, multi-agent analysis - https://gpuserv.croptech.ai
"""

import os
from enum import Enum
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import requests


class LLMBackend(Enum):
    """Available LLM backends"""
    OPENAI = "openai"
    OLLAMA_THOR = "ollama_thor"
    OLLAMA_GPU_SERV = "ollama_gpu_serv"
    OLLAMA_LOCAL = "ollama_local"


OLLAMA_BASE_URL = os.environ.get('OLLAMA_BASE_URL', 'https://gpuserv.croptech.ai')
OLLAMA_MODEL = os.environ.get('OLLAMA_MODEL', 'qwen3:8b')
OLLAMA_THOR_URL = os.environ.get('OLLAMA_THOR_URL', 'https://ollama.croptech.ai')
OLLAMA_GPU_SERV_URL = os.environ.get('OLLAMA_GPU_SERV_URL', OLLAMA_BASE_URL)

OLLAMA_BACKENDS = {
    "thor": {
        "name": "Jetson Thor",
        "base_url": OLLAMA_THOR_URL,
        "default_model": os.environ.get("OLLAMA_THOR_DEFAULT_MODEL", "qwen3:8b"),
        "purpose": "Vision models, chart analysis, image processing",
        "models": ["llava:latest", "llava:7b", "moondream:latest"],
    },
    "gpu_serv": {
        "name": "GPU Server (RTX A4500)",
        "base_url": OLLAMA_GPU_SERV_URL,
        "default_model": OLLAMA_MODEL,
        "purpose": "Heavy LLMs, multi-agent analysis, long-context tasks",
        "models": ["qwen3:8b", "qwen2.5:14b", "llama3.1:70b", "deepseek-r1:32b", "phi4-mini-reasoning:3.8b"],
    },
}


def get_backend_for_model(model_name: str) -> str:
    """
    Return the correct Ollama base URL for a given model name.
    Routes vision/chart models to Thor, text LLMs to GPU server.
    """
    model_lower = model_name.lower()
    
    if any(x in model_lower for x in ["llava", "vision", "moondream", "chart"]):
        return OLLAMA_BACKENDS["thor"]["base_url"]
    
    return OLLAMA_BACKENDS["gpu_serv"]["base_url"]


def get_backend_key_for_model(model_name: str) -> str:
    """Return the backend key (thor or gpu_serv) for a given model."""
    model_lower = model_name.lower()
    
    if any(x in model_lower for x in ["llava", "vision", "moondream", "chart"]):
        return "thor"
    
    return "gpu_serv"


def validate_backend_access(backend_type: str) -> tuple:
    """
    Validate backend access - all backends are now available to everyone.
    Returns (allowed: bool, error_message: str, safe_backend: str)
    """
    valid_backends = ['ollama_thor', 'ollama_gpu_serv', 'ollama_local', 'openai']
    if backend_type in valid_backends:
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
        display_name="OpenAI",
        is_available=bool(api_key)
    )


def get_thor_ollama_config() -> BackendConfig:
    """Get Jetson Thor Ollama server configuration."""
    return BackendConfig(
        backend_type=LLMBackend.OLLAMA_THOR,
        base_url=OLLAMA_BACKENDS["thor"]["base_url"],
        api_key="ollama",
        model=OLLAMA_BACKENDS["thor"]["default_model"],
        display_name="Thor - Vision/Charts",
        is_available=True
    )


def get_gpu_serv_ollama_config() -> BackendConfig:
    """Get GPU Server Ollama configuration."""
    return BackendConfig(
        backend_type=LLMBackend.OLLAMA_GPU_SERV,
        base_url=OLLAMA_BACKENDS["gpu_serv"]["base_url"],
        api_key="ollama",
        model=OLLAMA_BACKENDS["gpu_serv"]["default_model"],
        display_name="GPU Server - Heavy LLMs",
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


def get_available_backends() -> List[BackendConfig]:
    """
    Get list of available backends - all are available to everyone.
    """
    backends = []
    
    openai_config = get_openai_config()
    if openai_config.is_available:
        backends.append(openai_config)
    
    backends.append(get_thor_ollama_config())
    backends.append(get_gpu_serv_ollama_config())
    backends.append(get_local_ollama_config())
    
    return backends


def get_default_backend() -> BackendConfig:
    """
    Get the default backend.
    """
    openai_config = get_openai_config()
    if openai_config.is_available:
        return openai_config
    
    return get_gpu_serv_ollama_config()


def check_ollama_health(base_url: str, timeout: int = 10) -> Dict[str, Any]:
    """
    Check health of an Ollama server by calling /api/tags.
    
    Returns dict with status, models list, and any error info.
    """
    try:
        url = base_url.rstrip('/') + '/api/tags'
        response = requests.get(url, timeout=timeout)
        
        if response.status_code == 200:
            data = response.json()
            models = [m.get("name", "") for m in data.get("models", [])]
            return {
                "status": "connected",
                "models": models,
                "model_count": len(models),
                "error": None
            }
        else:
            return {
                "status": "error",
                "models": [],
                "model_count": 0,
                "error": f"HTTP {response.status_code}"
            }
    except requests.exceptions.ConnectionError:
        return {
            "status": "disconnected",
            "models": [],
            "model_count": 0,
            "error": "Cannot connect to server"
        }
    except requests.exceptions.Timeout:
        return {
            "status": "timeout",
            "models": [],
            "model_count": 0,
            "error": "Connection timed out"
        }
    except Exception as e:
        return {
            "status": "error",
            "models": [],
            "model_count": 0,
            "error": str(e)
        }


def check_all_ollama_backends() -> Dict[str, Dict[str, Any]]:
    """
    Check health of all configured Ollama backends.
    
    Returns dict with backend key -> health status.
    """
    results = {}
    
    for key, config in OLLAMA_BACKENDS.items():
        health = check_ollama_health(config["base_url"])
        results[key] = {
            "name": config["name"],
            "base_url": config["base_url"],
            "purpose": config["purpose"],
            **health
        }
    
    return results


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
                return check_ollama_health(self.base_url)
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
        backend_type: Requested backend type (openai, ollama_thor, ollama_gpu_serv, ollama_local)
    
    Returns:
        Configured client for the backend
    """
    allowed, error, safe_backend = validate_backend_access(backend_type or "openai")
    
    if safe_backend == "ollama_thor":
        config = get_thor_ollama_config()
    elif safe_backend == "ollama_gpu_serv":
        config = get_gpu_serv_ollama_config()
    elif safe_backend == "ollama_local":
        config = get_local_ollama_config()
    else:
        config = get_openai_config()
    
    return OpenAICompatibleClient(config)


def ollama_chat(
    backend: str,
    messages: List[Dict],
    model: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    timeout: int = 600,
) -> str:
    """
    Convenience function to call one of our remote Ollama servers by key.
    
    Args:
        backend: "thor" or "gpu_serv"
        messages: List of message dicts with role and content
        model: Model name (uses backend default if not specified)
        temperature: Sampling temperature
        max_tokens: Max tokens to generate
        timeout: Request timeout in seconds
    
    Returns:
        The assistant's response content as a string
    """
    if backend not in OLLAMA_BACKENDS:
        raise ValueError(f"Unknown backend: {backend}. Use 'thor' or 'gpu_serv'")
    
    cfg = OLLAMA_BACKENDS[backend]
    base_url = cfg["base_url"].rstrip("/")
    model = model or cfg["default_model"]
    
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    
    if max_tokens:
        payload["max_tokens"] = max_tokens
    
    response = requests.post(
        f"{base_url}/v1/chat/completions",
        json=payload,
        timeout=timeout,
        headers={"Content-Type": "application/json"}
    )
    response.raise_for_status()
    data = response.json()
    
    return data["choices"][0]["message"]["content"]
