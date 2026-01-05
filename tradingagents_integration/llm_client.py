"""
Ollama LLM Client with OpenAI-Compatible API

This module provides a client for connecting to Ollama or any
OpenAI-compatible LLM backend for local inference.
"""

import json
import os
import re
import time
import requests
from typing import Dict, List, Optional, Generator, Any, Tuple
from dataclasses import dataclass

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "https://gpuserv.croptech.ai")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")


def validate_response(content: str, min_length: int = 0) -> Tuple[bool, str]:
    """
    Validate LLM response for garbage/repetition patterns.
    
    Args:
        content: The response content to validate
        min_length: Minimum acceptable length (default 0 for short answers)
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not content or len(content.strip()) == 0:
        return False, "Response is empty"
    
    if min_length > 0 and len(content.strip()) < min_length:
        return False, f"Response too short (expected at least {min_length} chars)"
    
    repeated_char = re.search(r'(.)\1{15,}', content)
    if repeated_char:
        char = repeated_char.group(1)
        return False, f"Model output corrupted (repeated '{char}' detected). Try re-pulling the model: `ollama pull <model_name>`"
    
    repeated_pattern = re.search(r'(.{2,10})\1{8,}', content)
    if repeated_pattern:
        pattern = repeated_pattern.group(1)[:10]
        return False, f"Model stuck in repetition loop ('{pattern}...'). Try a different model or lower temperature."
    
    if len(content) > 100:
        unique_chars = len(set(content.lower()))
        if unique_chars < 5:
            return False, "Model output appears corrupted (very low character diversity). The model may need to be re-downloaded."
    
    return True, ""


@dataclass
class ChatMessage:
    """Represents a chat message"""
    role: str
    content: str
    
    def to_dict(self) -> Dict:
        return {"role": self.role, "content": self.content}


@dataclass
class ChatResponse:
    """Represents a chat completion response"""
    content: str
    model: str
    finish_reason: str
    usage: Optional[Dict] = None
    latency_ms: float = 0.0


class OllamaClient:
    """
    Client for Ollama's OpenAI-compatible API.
    
    Supports chat completions, streaming, and model listing.
    Works with any OpenAI-compatible backend (Ollama, vLLM, LocalAI, etc.)
    """
    
    def __init__(
        self,
        base_url: str = None,
        timeout: int = 120,
        api_key: str = "ollama"
    ):
        """
        Initialize the Ollama client.
        
        Args:
            base_url: Base URL of the Ollama server (defaults to OLLAMA_BASE_URL env var)
            timeout: Request timeout in seconds
            api_key: API key (not validated by Ollama, but required for compatibility)
        """
        if base_url is None:
            base_url = OLLAMA_BASE_URL
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.api_key = api_key
        self._session = None
    
    @property
    def session(self) -> requests.Session:
        """Lazy-loaded requests session"""
        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update({
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            })
        return self._session
    
    def health_check(self) -> Dict[str, Any]:
        """
        Check if the Ollama server is running and accessible.
        
        Returns:
            Dict with status, available models, and server info
        """
        try:
            response = self.session.get(
                f"{self.base_url}/api/tags",
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                models = [
                    m.get("name") or m.get("model") or ""
                    for m in data.get("models", [])
                    if m.get("name") or m.get("model")
                ]
                return {
                    "status": "connected",
                    "models": models,
                    "model_count": len(models),
                    "server_url": self.base_url
                }
            else:
                return {
                    "status": "error",
                    "error": f"Server returned status {response.status_code}",
                    "server_url": self.base_url
                }
        except requests.exceptions.ConnectionError:
            return {
                "status": "disconnected",
                "error": "Cannot connect to Ollama server",
                "server_url": self.base_url
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "server_url": self.base_url
            }
    
    def list_models(self) -> List[str]:
        """
        List available models on the Ollama server.
        
        Returns:
            List of model names
        """
        try:
            response = self.session.get(
                f"{self.base_url}/api/tags",
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                return [
                    m.get("name") or m.get("model") or ""
                    for m in data.get("models", [])
                    if m.get("name") or m.get("model")
                ]
            return []
        except Exception:
            return []
    
    def unload_models(self) -> Dict[str, Any]:
        """
        Unload all models from GPU memory on the Ollama server.
        Uses keep_alive: 0 to immediately unload.
        
        Returns:
            Dict with status and any errors
        """
        try:
            response = self.session.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": "",
                    "prompt": "",
                    "keep_alive": 0
                },
                timeout=30
            )
            return {"status": "ok", "message": "Models unloaded"}
        except Exception:
            return {"status": "ok", "message": "Cache clear requested"}
    
    def warmup_model(self, model: str, timeout: int = 180, max_retries: int = 2, retry_delay: float = 5.0) -> Dict[str, Any]:
        """
        Pre-load a model into GPU memory by sending a minimal request.
        This ensures the model is ready before running actual tests.
        Includes automatic retry with backoff on failure.
        
        Args:
            model: Model name to warm up
            timeout: Timeout in seconds (default 180 for large models)
            max_retries: Maximum number of retry attempts (default 2)
            retry_delay: Seconds to wait between retries (default 5)
            
        Returns:
            Dict with status, load time, attempts, and any errors
        """
        start_time = time.time()
        last_error = None
        
        for attempt in range(max_retries + 1):
            attempt_start = time.time()
            
            try:
                response = self.session.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": model,
                        "prompt": "Hi",
                        "stream": False,
                        "options": {
                            "num_predict": 1
                        }
                    },
                    timeout=timeout
                )
                
                load_time_ms = (time.time() - start_time) * 1000
                
                if response.status_code == 200:
                    return {
                        "status": "ok",
                        "model": model,
                        "load_time_ms": load_time_ms,
                        "attempts": attempt + 1,
                        "message": f"Model loaded in {load_time_ms/1000:.1f}s" + (f" (attempt {attempt + 1})" if attempt > 0 else "")
                    }
                else:
                    last_error = f"Failed to load: HTTP {response.status_code}"
                    
            except requests.exceptions.Timeout:
                last_error = f"Timeout loading model after {timeout}s"
            except Exception as e:
                last_error = str(e)
            
            if attempt < max_retries:
                time.sleep(retry_delay)
        
        load_time_ms = (time.time() - start_time) * 1000
        return {
            "status": "error",
            "model": model,
            "error": f"{last_error} (after {max_retries + 1} attempts)",
            "load_time_ms": load_time_ms,
            "attempts": max_retries + 1
        }
    
    def chat(
        self,
        messages: List[ChatMessage],
        model: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        timeout_override: Optional[float] = None
    ) -> ChatResponse:
        """
        Send a chat completion request.
        
        Args:
            messages: List of chat messages
            model: Model name to use
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            timeout_override: Optional timeout override in seconds (uses self.timeout if None)
            
        Returns:
            ChatResponse with the model's reply
        """
        start_time = time.time()
        effective_timeout = timeout_override if timeout_override is not None else self.timeout
        
        payload = {
            "model": model,
            "messages": [m.to_dict() for m in messages],
            "temperature": temperature,
            "stream": stream
        }
        
        if max_tokens:
            payload["max_tokens"] = max_tokens
        
        try:
            if stream:
                return self._stream_chat(payload, start_time)
            else:
                response = self.session.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                    timeout=effective_timeout
                )
                
                latency_ms = (time.time() - start_time) * 1000
                
                if response.status_code == 200:
                    data = response.json()
                    choice = data.get("choices", [{}])[0]
                    message = choice.get("message", {})
                    content = message.get("content", "")
                    
                    is_valid, validation_error = validate_response(content)
                    if not is_valid:
                        return ChatResponse(
                            content=f"⚠️ {validation_error}",
                            model=data.get("model", model),
                            finish_reason="validation_error",
                            usage=data.get("usage"),
                            latency_ms=latency_ms
                        )
                    
                    return ChatResponse(
                        content=content,
                        model=data.get("model", model),
                        finish_reason=choice.get("finish_reason", "stop"),
                        usage=data.get("usage"),
                        latency_ms=latency_ms
                    )
                else:
                    error_msg = f"API error: {response.status_code} - {response.text}"
                    return ChatResponse(
                        content=error_msg,
                        model=model,
                        finish_reason="error",
                        latency_ms=latency_ms
                    )
                    
        except requests.exceptions.Timeout:
            latency_ms = (time.time() - start_time) * 1000
            return ChatResponse(
                content="Request timed out. The model may be loading or the server is busy.",
                model=model,
                finish_reason="timeout",
                latency_ms=latency_ms
            )
        except requests.exceptions.ConnectionError:
            latency_ms = (time.time() - start_time) * 1000
            return ChatResponse(
                content="Cannot connect to Ollama server. Please check the server URL.",
                model=model,
                finish_reason="connection_error",
                latency_ms=latency_ms
            )
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            return ChatResponse(
                content=f"Error: {str(e)}",
                model=model,
                finish_reason="error",
                latency_ms=latency_ms
            )
    
    def chat_with_fallback(
        self,
        messages: List[ChatMessage],
        primary_model: str,
        fallback_chain: List[str],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        last_successful_model: Optional[str] = None,
        allow_fallback: bool = True
    ) -> Tuple[ChatResponse, str]:
        """
        Send a chat request with automatic fallback to backup models on failure.
        
        This method tries the primary model first, then falls back through
        the chain until one succeeds. Optionally prioritizes a recently-successful model.
        
        Args:
            messages: List of chat messages
            primary_model: Primary model to try first
            fallback_chain: List of fallback models (in priority order)
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            stream: Whether to stream (not supported with fallback)
            last_successful_model: If set, try this model first (it worked recently)
            allow_fallback: If False, only try primary model and return error on failure
            
        Returns:
            Tuple of (ChatResponse, model_used) - the response and which model succeeded
        """
        from .config import EMERGENCY_FALLBACK_MODEL
        
        models_to_try = []
        
        # Always try the primary model FIRST - this respects the agent's intended model
        models_to_try.append(primary_model)
        
        # If fallback is disabled, only try the primary model but with extended timeout
        # to give larger models more time to load/respond
        NO_FALLBACK_TIMEOUT_MULTIPLIER = 3.0
        timeout_override = None
        if not allow_fallback:
            timeout_override = self.timeout * NO_FALLBACK_TIMEOUT_MULTIPLIER
        
        if allow_fallback:
            # Add last_successful_model as FIRST FALLBACK (not before primary)
            # This optimizes fallback by trying what worked recently
            if last_successful_model and last_successful_model != primary_model:
                models_to_try.append(last_successful_model)
            
            for fallback in fallback_chain:
                if fallback not in models_to_try:
                    models_to_try.append(fallback)
            
            if EMERGENCY_FALLBACK_MODEL not in models_to_try:
                models_to_try.append(EMERGENCY_FALLBACK_MODEL)
        
        last_error = None
        validation_errors = []
        
        for model in models_to_try:
            response = self.chat(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False,
                timeout_override=timeout_override
            )
            
            if response.finish_reason in ["stop", "length"]:
                return (response, model)
            
            if response.finish_reason == "validation_error":
                validation_errors.append((model, response.content))
                continue
            
            last_error = response.content
        
        if validation_errors:
            model_name = validation_errors[-1][0]
            error_msg = validation_errors[-1][1]
            final_response = ChatResponse(
                content=error_msg,
                model=model_name,
                finish_reason="validation_error",
                latency_ms=0
            )
            return (final_response, model_name)
        
        final_response = ChatResponse(
            content=f"All models failed. Last error: {last_error}",
            model="none",
            finish_reason="all_failed",
            latency_ms=0
        )
        return (final_response, "none")
    
    def _stream_chat(self, payload: Dict, start_time: float) -> Generator[str, None, ChatResponse]:
        """Stream chat response chunks"""
        full_content = ""
        model = payload.get("model", "unknown")
        
        try:
            response = self.session.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                stream=True,
                timeout=self.timeout
            )
            
            for line in response.iter_lines():
                if line:
                    line = line.decode("utf-8")
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str.strip() == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            delta = data.get("choices", [{}])[0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                full_content += content
                                yield content
                        except json.JSONDecodeError:
                            continue
            
            latency_ms = (time.time() - start_time) * 1000
            
            is_valid, validation_error = validate_response(full_content)
            if not is_valid:
                return ChatResponse(
                    content=f"⚠️ {validation_error}",
                    model=model,
                    finish_reason="validation_error",
                    latency_ms=latency_ms
                )
            
            return ChatResponse(
                content=full_content,
                model=model,
                finish_reason="stop",
                latency_ms=latency_ms
            )
            
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            return ChatResponse(
                content=f"Streaming error: {str(e)}",
                model=model,
                finish_reason="error",
                latency_ms=latency_ms
            )
    
    def test_model(self, model: str) -> Dict[str, Any]:
        """
        Quick test to verify a model is working properly.
        Handles reasoning models (DeepSeek-R1, etc.) that use <think> tags.
        
        Args:
            model: Model name to test
            
        Returns:
            Dict with test results including status, response quality, and any issues
        """
        test_prompt = "What is 2+2? Reply with just the number."
        
        is_reasoning_model = any(x in model.lower() for x in ['deepseek-r1', 'r1:', 'qwq', 'reasoning'])
        max_tokens = 500 if is_reasoning_model else 100
        
        try:
            response = self.chat(
                [ChatMessage(role="user", content=test_prompt)],
                model=model,
                temperature=0.1,
                max_tokens=max_tokens
            )
            
            if response.finish_reason in ["error", "timeout", "connection_error", "validation_error"]:
                return {
                    "status": "error",
                    "model": model,
                    "error": response.content,
                    "latency_ms": response.latency_ms
                }
            
            content = response.content.strip()
            
            if not content:
                return {
                    "status": "error",
                    "model": model,
                    "error": "Response is empty",
                    "latency_ms": response.latency_ms
                }
            
            final_answer = content
            if '<think>' in content.lower():
                parts = re.split(r'</think>', content, flags=re.IGNORECASE)
                if len(parts) > 1:
                    final_answer = parts[-1].strip()
            
            has_answer = (
                "4" in final_answer or 
                "four" in final_answer.lower() or
                "4" in content
            )
            
            has_coherent_response = len(content) > 0 and len(set(content.lower())) > 3
            
            if has_answer:
                return {
                    "status": "ok",
                    "model": model,
                    "response": final_answer[:100] if final_answer else content[:100],
                    "latency_ms": response.latency_ms,
                    "warning": None
                }
            elif has_coherent_response:
                return {
                    "status": "ok",
                    "model": model,
                    "response": final_answer[:100] if final_answer else content[:100],
                    "latency_ms": response.latency_ms,
                    "warning": "Model responding (answer format differs)"
                }
            else:
                return {
                    "status": "warning",
                    "model": model,
                    "response": content[:100],
                    "latency_ms": response.latency_ms,
                    "warning": "Model responded but output quality may be low"
                }
            
        except Exception as e:
            return {
                "status": "error",
                "model": model,
                "error": str(e),
                "latency_ms": 0
            }
    
    def generate_analysis(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float = 0.7
    ) -> ChatResponse:
        """
        Convenience method for generating analysis with system + user prompts.
        
        Args:
            system_prompt: System instructions for the agent
            user_prompt: User query or data to analyze
            model: Model to use
            temperature: Sampling temperature
            
        Returns:
            ChatResponse with the analysis
        """
        messages = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt)
        ]
        return self.chat(messages, model, temperature)
    
    def generate_analysis_with_fallback(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        fallback_chain: Optional[List[str]] = None,
        temperature: float = 0.7,
        last_successful_model: Optional[str] = None
    ) -> Tuple[ChatResponse, str]:
        """
        Generate analysis with automatic fallback to backup models on failure.
        
        Args:
            system_prompt: System instructions for the agent
            user_prompt: User query or data to analyze
            model: Primary model to use
            fallback_chain: List of backup models to try
            temperature: Sampling temperature
            last_successful_model: Model that worked recently (gets priority)
            
        Returns:
            Tuple of (ChatResponse, model_used)
        """
        from .config import FALLBACK_MODEL_CHAIN
        
        messages = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt)
        ]
        
        chain = fallback_chain or FALLBACK_MODEL_CHAIN
        
        return self.chat_with_fallback(
            messages=messages,
            primary_model=model,
            fallback_chain=chain,
            temperature=temperature,
            last_successful_model=last_successful_model
        )
    
    def close(self):
        """Close the session"""
        if self._session:
            self._session.close()
            self._session = None
