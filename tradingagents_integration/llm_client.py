"""
Ollama LLM Client with OpenAI-Compatible API

This module provides a client for connecting to Ollama or any
OpenAI-compatible LLM backend for local inference.
"""

import json
import time
import requests
from typing import Dict, List, Optional, Generator, Any
from dataclasses import dataclass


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
        base_url: str = "https://ollama.croptech.ai",
        timeout: int = 120,
        api_key: str = "ollama"
    ):
        """
        Initialize the Ollama client.
        
        Args:
            base_url: Base URL of the Ollama server
            timeout: Request timeout in seconds
            api_key: API key (not validated by Ollama, but required for compatibility)
        """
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
                models = [m.get("name", "") for m in data.get("models", [])]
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
                return [m.get("name", "") for m in data.get("models", [])]
            return []
        except Exception:
            return []
    
    def chat(
        self,
        messages: List[ChatMessage],
        model: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False
    ) -> ChatResponse:
        """
        Send a chat completion request.
        
        Args:
            messages: List of chat messages
            model: Model name to use
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            
        Returns:
            ChatResponse with the model's reply
        """
        start_time = time.time()
        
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
                    timeout=self.timeout
                )
                
                latency_ms = (time.time() - start_time) * 1000
                
                if response.status_code == 200:
                    data = response.json()
                    choice = data.get("choices", [{}])[0]
                    message = choice.get("message", {})
                    
                    return ChatResponse(
                        content=message.get("content", ""),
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
    
    def close(self):
        """Close the session"""
        if self._session:
            self._session.close()
            self._session = None
