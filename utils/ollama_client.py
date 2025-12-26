"""
Ollama Client Wrapper
Provides token budget enforcement, timeout handling, and keep-alive support for local LLM calls.
"""

import os
import time
import httpx
import json
import logging
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple, Generator
from contextlib import contextmanager

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = os.environ.get('OLLAMA_URL', 'http://127.0.0.1:11434')
OLLAMA_THOR_URL = os.environ.get('OLLAMA_THOR_URL', 'http://localhost:11434')
OLLAMA_GPU_SERV_URL = os.environ.get('OLLAMA_GPU_SERV_URL', 'http://localhost:11434')

DEFAULT_TIMEOUT = float(os.environ.get('OLLAMA_TIMEOUT', 120.0))
DEFAULT_KEEP_ALIVE = os.environ.get('OLLAMA_KEEP_ALIVE', '30m')
DEFAULT_NUM_CTX = int(os.environ.get('OLLAMA_NUM_CTX', 8192))

OLLAMA_NUM_PARALLEL = int(os.environ.get('OLLAMA_NUM_PARALLEL', 2))
OLLAMA_MAX_LOADED_MODELS = int(os.environ.get('OLLAMA_MAX_LOADED_MODELS', 1))


@dataclass
class OllamaResponse:
    content: str
    model: str
    done: bool
    total_duration_ns: int = 0
    load_duration_ns: int = 0
    prompt_eval_count: int = 0
    eval_count: int = 0
    finish_reason: str = 'stop'
    latency_ms: float = 0.0
    
    @property
    def tokens_generated(self) -> int:
        return self.eval_count
    
    @property
    def tokens_in_prompt(self) -> int:
        return self.prompt_eval_count
    
    @property
    def total_duration_s(self) -> float:
        return self.total_duration_ns / 1e9
    
    @property
    def tokens_per_second(self) -> float:
        if self.total_duration_s > 0:
            return self.eval_count / self.total_duration_s
        return 0.0


class OllamaClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
        keep_alive: str = DEFAULT_KEEP_ALIVE,
        num_ctx: int = DEFAULT_NUM_CTX
    ):
        self.base_url = (base_url or DEFAULT_OLLAMA_URL).rstrip('/')
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.num_ctx = num_ctx
        self._client = httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0))
        self._async_client = None
    
    def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, connect=10.0)
            )
        return self._async_client
    
    def generate(
        self,
        prompt: str,
        model: str,
        system: Optional[str] = None,
        num_predict: int = 500,
        temperature: float = 0.7,
        top_p: float = 0.9,
        num_ctx: Optional[int] = None,
        keep_alive: Optional[str] = None,
        stream: bool = False
    ) -> OllamaResponse:
        start_time = time.time()
        
        payload = {
            'model': model,
            'prompt': prompt,
            'stream': stream,
            'options': {
                'num_predict': num_predict,
                'num_ctx': num_ctx or self.num_ctx,
                'temperature': temperature,
                'top_p': top_p
            },
            'keep_alive': keep_alive or self.keep_alive
        }
        
        if system:
            payload['system'] = system
        
        try:
            logger.debug(f"Ollama request to {model}: num_predict={num_predict}, num_ctx={num_ctx or self.num_ctx}")
            
            response = self._client.post(
                f"{self.base_url}/api/generate",
                json=payload
            )
            response.raise_for_status()
            
            data = response.json()
            latency_ms = (time.time() - start_time) * 1000
            
            return OllamaResponse(
                content=data.get('response', ''),
                model=data.get('model', model),
                done=data.get('done', True),
                total_duration_ns=data.get('total_duration', 0),
                load_duration_ns=data.get('load_duration', 0),
                prompt_eval_count=data.get('prompt_eval_count', 0),
                eval_count=data.get('eval_count', 0),
                finish_reason='stop' if data.get('done') else 'length',
                latency_ms=latency_ms
            )
            
        except httpx.TimeoutException as e:
            logger.warning(f"Ollama timeout after {self.timeout}s: {e}")
            return OllamaResponse(
                content='',
                model=model,
                done=False,
                finish_reason='timeout',
                latency_ms=(time.time() - start_time) * 1000
            )
        except Exception as e:
            logger.error(f"Ollama error: {e}")
            raise
    
    async def generate_async(
        self,
        prompt: str,
        model: str,
        system: Optional[str] = None,
        num_predict: int = 500,
        temperature: float = 0.7,
        top_p: float = 0.9,
        num_ctx: Optional[int] = None,
        keep_alive: Optional[str] = None
    ) -> OllamaResponse:
        start_time = time.time()
        
        payload = {
            'model': model,
            'prompt': prompt,
            'stream': False,
            'options': {
                'num_predict': num_predict,
                'num_ctx': num_ctx or self.num_ctx,
                'temperature': temperature,
                'top_p': top_p
            },
            'keep_alive': keep_alive or self.keep_alive
        }
        
        if system:
            payload['system'] = system
        
        try:
            client = self._get_async_client()
            response = await client.post(
                f"{self.base_url}/api/generate",
                json=payload
            )
            response.raise_for_status()
            
            data = response.json()
            latency_ms = (time.time() - start_time) * 1000
            
            return OllamaResponse(
                content=data.get('response', ''),
                model=data.get('model', model),
                done=data.get('done', True),
                total_duration_ns=data.get('total_duration', 0),
                load_duration_ns=data.get('load_duration', 0),
                prompt_eval_count=data.get('prompt_eval_count', 0),
                eval_count=data.get('eval_count', 0),
                finish_reason='stop' if data.get('done') else 'length',
                latency_ms=latency_ms
            )
            
        except Exception as e:
            logger.error(f"Async Ollama error: {e}")
            raise
    
    def chat(
        self,
        messages: list,
        model: str,
        num_predict: int = 500,
        temperature: float = 0.7,
        num_ctx: Optional[int] = None,
        keep_alive: Optional[str] = None
    ) -> OllamaResponse:
        start_time = time.time()
        
        payload = {
            'model': model,
            'messages': messages,
            'stream': False,
            'options': {
                'num_predict': num_predict,
                'num_ctx': num_ctx or self.num_ctx,
                'temperature': temperature
            },
            'keep_alive': keep_alive or self.keep_alive
        }
        
        try:
            response = self._client.post(
                f"{self.base_url}/api/chat",
                json=payload
            )
            response.raise_for_status()
            
            data = response.json()
            latency_ms = (time.time() - start_time) * 1000
            
            message = data.get('message', {})
            
            return OllamaResponse(
                content=message.get('content', ''),
                model=data.get('model', model),
                done=data.get('done', True),
                total_duration_ns=data.get('total_duration', 0),
                prompt_eval_count=data.get('prompt_eval_count', 0),
                eval_count=data.get('eval_count', 0),
                finish_reason='stop' if data.get('done') else 'length',
                latency_ms=latency_ms
            )
            
        except Exception as e:
            logger.error(f"Ollama chat error: {e}")
            raise
    
    def warmup(self, model: str, keep_alive: Optional[str] = None) -> bool:
        try:
            response = self.generate(
                prompt="Hello",
                model=model,
                num_predict=1,
                keep_alive=keep_alive or self.keep_alive
            )
            logger.info(f"Model {model} warmed up, load_time={response.load_duration_ns/1e9:.2f}s")
            return response.done
        except Exception as e:
            logger.warning(f"Failed to warm up model {model}: {e}")
            return False
    
    def list_models(self) -> list:
        try:
            response = self._client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            data = response.json()
            return [m.get('name', m.get('model', str(m))) for m in data.get('models', [])]
        except Exception as e:
            logger.warning(f"Failed to list models: {e}")
            return []
    
    def is_available(self) -> bool:
        try:
            response = self._client.get(f"{self.base_url}/api/tags", timeout=5.0)
            return response.status_code == 200
        except Exception:
            return False
    
    def close(self):
        self._client.close()
        if self._async_client:
            pass
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def get_ollama_client(backend: str = 'local') -> OllamaClient:
    if backend == 'thor' or backend == 'jetson':
        url = OLLAMA_THOR_URL
    elif backend == 'gpu_server' or backend == 'remote':
        url = OLLAMA_GPU_SERV_URL
    else:
        url = DEFAULT_OLLAMA_URL
    
    return OllamaClient(base_url=url)


def warmup_debate_models(
    models: list = None,
    client: Optional[OllamaClient] = None,
    keep_alive: str = '30m'
) -> Dict[str, bool]:
    models = models or ['qwen3:8b', 'phi4-mini-reasoning:3.8b']
    client = client or OllamaClient()
    
    results = {}
    for model in models:
        logger.info(f"Warming up debate model: {model}")
        results[model] = client.warmup(model, keep_alive=keep_alive)
    
    return results


@dataclass
class DebateTimings:
    thesis_bull_s: float = 0.0
    thesis_bear_s: float = 0.0
    critique_bull_s: float = 0.0
    critique_bear_s: float = 0.0
    judge_s: float = 0.0
    total_s: float = 0.0
    tokens_generated: int = 0
    tokens_in_prompt: int = 0
    model_used: str = ''
    num_predict: int = 0
    num_ctx: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'thesis_bull_s': round(self.thesis_bull_s, 2),
            'thesis_bear_s': round(self.thesis_bear_s, 2),
            'critique_bull_s': round(self.critique_bull_s, 2),
            'critique_bear_s': round(self.critique_bear_s, 2),
            'judge_s': round(self.judge_s, 2),
            'total_s': round(self.total_s, 2),
            'tokens_generated': self.tokens_generated,
            'tokens_in_prompt': self.tokens_in_prompt,
            'tokens_per_second': round(self.tokens_generated / max(self.total_s, 0.1), 1),
            'model_used': self.model_used,
            'num_predict': self.num_predict,
            'num_ctx': self.num_ctx
        }
    
    def log_summary(self):
        logger.info(
            f"Debate timings: thesis_bull={self.thesis_bull_s:.1f}s, thesis_bear={self.thesis_bear_s:.1f}s, "
            f"critique_bull={self.critique_bull_s:.1f}s, critique_bear={self.critique_bear_s:.1f}s, "
            f"judge={self.judge_s:.1f}s, total={self.total_s:.1f}s, "
            f"tokens={self.tokens_generated}, model={self.model_used}"
        )
