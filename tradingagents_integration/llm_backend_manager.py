"""
LLM Backend Manager - Handles switching between OpenAI and Ollama backends.

Security: The remote Ollama tunnel URL is only accessible to admin users.
Regular users use OpenAI API for AI agent analysis.

IMPORTANT: All backend selection is validated SERVER-SIDE against the 
authenticated user's role. UI hiding is NOT the security mechanism.
"""

import os
from enum import Enum
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import requests


class LLMBackend(Enum):
    """Available LLM backends"""
    OPENAI = "openai"
    OLLAMA_REMOTE = "ollama_remote"  # Admin only - Cloudflare tunnel
    OLLAMA_LOCAL = "ollama_local"    # Localhost


def _get_current_user_is_admin() -> bool:
    """
    Server-side check for admin status using the authenticated session.
    This is the authoritative check - NOT session_state which can be tampered.
    """
    try:
        from utils.admin_dashboard import is_admin
        return is_admin()
    except ImportError:
        return False


def validate_backend_access(backend_type: str) -> tuple:
    """
    Server-side validation of backend access.
    Returns (allowed: bool, error_message: str, safe_backend: str)
    
    Non-admins are ALWAYS forced to OpenAI regardless of what they request.
    """
    is_admin = _get_current_user_is_admin()
    
    if backend_type in ['ollama_remote', 'ollama_local']:
        if not is_admin:
            return (False, "Ollama backends require admin access", "openai")
        return (True, "", backend_type)
    
    # OpenAI is always allowed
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
        model="gpt-4o-mini",  # Default cost-effective model
        display_name="OpenAI (GPT-4o-mini)",
        is_available=bool(api_key)
    )


def get_remote_ollama_config() -> BackendConfig:
    """
    Get remote Ollama tunnel configuration.
    ADMIN ONLY - This should never be exposed to regular users.
    """
    tunnel_url = os.environ.get('OLLAMA_TUNNEL_URL', 'https://ollama.croptech.ai')
    
    return BackendConfig(
        backend_type=LLMBackend.OLLAMA_REMOTE,
        base_url=tunnel_url,
        api_key="ollama",  # Ollama doesn't validate API keys
        model="qwen3:8b",
        display_name="Remote Ollama (Admin)",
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
        is_available=False  # Requires local setup
    )


def get_available_backends(is_admin: bool = False) -> List[BackendConfig]:
    """
    Get list of available backends based on user role.
    
    Regular users: Only OpenAI
    Admins: OpenAI + Remote Ollama + Local Ollama
    """
    backends = []
    
    # OpenAI is available to everyone
    openai_config = get_openai_config()
    if openai_config.is_available:
        backends.append(openai_config)
    
    # Ollama options only for admins
    if is_admin:
        backends.append(get_remote_ollama_config())
        backends.append(get_local_ollama_config())
    
    return backends


def get_default_backend(is_admin: bool = False) -> BackendConfig:
    """
    Get the default backend for a user.
    
    Everyone defaults to OpenAI for consistency and security.
    """
    openai_config = get_openai_config()
    if openai_config.is_available:
        return openai_config
    
    # Fallback to remote Ollama only for admins if OpenAI unavailable
    if is_admin:
        return get_remote_ollama_config()
    
    # No backend available
    return BackendConfig(
        backend_type=LLMBackend.OPENAI,
        base_url="",
        api_key="",
        model="",
        display_name="No backend configured",
        is_available=False
    )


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
                # For OpenAI, just check if API key is set
                if self.api_key:
                    return {
                        "status": "connected",
                        "backend": "OpenAI",
                        "models": ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"],
                        "model_count": 3
                    }
                return {"status": "error", "error": "API key not configured"}
            else:
                # For Ollama, actually ping the server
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
    Get a client for the appropriate backend with SERVER-SIDE validation.
    
    SECURITY: This function validates the current user's admin status
    server-side and forces non-admins to OpenAI regardless of the
    requested backend_type. This prevents session_state tampering.
    
    Args:
        backend_type: Requested backend type (validated against user role)
    
    Returns:
        Configured client for the validated backend
    """
    # Server-side validation - cannot be bypassed by session tampering
    allowed, error, safe_backend = validate_backend_access(backend_type or "openai")
    
    if not allowed:
        # Force to safe backend (OpenAI) for non-admins
        safe_backend = "openai"
    
    # Select config based on validated backend
    if safe_backend == "ollama_remote":
        config = get_remote_ollama_config()
    elif safe_backend == "ollama_local":
        config = get_local_ollama_config()
    else:
        config = get_openai_config()
    
    return OpenAICompatibleClient(config)
