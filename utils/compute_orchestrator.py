"""
Compute Orchestrator for PreMarketML
Centralized compute backend management with hierarchical fallback.

Backends:
- DGX Spark (local): Primary when running locally with GPU
- GPU Server (gpuserv-compute.croptech.ai): Remote ML training/predictions
- Thor Jetson (ollama.croptech.ai): Remote Ollama for vision/agents
- Replit CPU: Fallback when no GPU available
"""

import os
import time
import logging
from enum import Enum
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
import httpx

from utils.dgx_config import is_dgx_only

logger = logging.getLogger(__name__)

DGX_ONLY = is_dgx_only()


class ComputeBackend(Enum):
    DGX_LOCAL = "dgx_local"
    GPU_SERVER = "gpu_server"
    GPU_5060TI = "gpu_5060ti"
    GPU_A4500 = "gpu_a4500"
    THOR_JETSON = "thor_jetson"
    REPLIT_CPU = "replit_cpu"


class TaskType(Enum):
    TRAINING = "training"
    PREDICTION = "prediction"
    LLM_AGENTS = "llm_agents"
    VISION_ANALYSIS = "vision_analysis"


@dataclass
class BackendConfig:
    """Configuration for a compute backend."""
    name: str
    backend_type: ComputeBackend
    base_url: Optional[str] = None
    api_token_env: Optional[str] = None
    capabilities: List[TaskType] = field(default_factory=list)
    priority: int = 0
    is_local: bool = False
    health_endpoint: str = "/health"
    
    @property
    def api_token(self) -> Optional[str]:
        if self.api_token_env:
            return os.environ.get(self.api_token_env, "")
        return None
    
    @property
    def is_configured(self) -> bool:
        if self.is_local:
            return True
        return bool(self.base_url)


BACKEND_REGISTRY: Dict[ComputeBackend, BackendConfig] = {
    ComputeBackend.DGX_LOCAL: BackendConfig(
        name="DGX Spark (Local)",
        backend_type=ComputeBackend.DGX_LOCAL,
        capabilities=[
            TaskType.TRAINING,
            TaskType.PREDICTION,
            TaskType.LLM_AGENTS,
            TaskType.VISION_ANALYSIS
        ],
        priority=1,
        is_local=True
    ),
    ComputeBackend.THOR_JETSON: BackendConfig(
        name="Thor Jetson (128GB Unified)",
        backend_type=ComputeBackend.THOR_JETSON,
        base_url=os.environ.get("OLLAMA_THOR_URL", "https://ollama.croptech.ai"),
        capabilities=[
            TaskType.TRAINING,
            TaskType.PREDICTION,
            TaskType.LLM_AGENTS,
            TaskType.VISION_ANALYSIS
        ],
        priority=1,
        health_endpoint="/api/tags"
    ),
    ComputeBackend.GPU_SERVER: BackendConfig(
        name="GPU Server (Dual GPU)",
        backend_type=ComputeBackend.GPU_SERVER,
        base_url=os.environ.get("REMOTE_COMPUTE_URL", "https://gpuserv-compute.croptech.ai"),
        api_token_env="REMOTE_COMPUTE_TOKEN",
        capabilities=[
            TaskType.TRAINING,
            TaskType.PREDICTION,
            TaskType.LLM_AGENTS,
            TaskType.VISION_ANALYSIS
        ],
        priority=2,
        health_endpoint="/health"
    ),
    ComputeBackend.GPU_5060TI: BackendConfig(
        name="RTX 5060 Ti (Primary)",
        backend_type=ComputeBackend.GPU_5060TI,
        base_url=os.environ.get("REMOTE_COMPUTE_URL", "https://gpuserv-compute.croptech.ai"),
        api_token_env="REMOTE_COMPUTE_TOKEN",
        capabilities=[
            TaskType.TRAINING,
            TaskType.PREDICTION,
        ],
        priority=1,
        health_endpoint="/health"
    ),
    ComputeBackend.GPU_A4500: BackendConfig(
        name="GPU Server",
        backend_type=ComputeBackend.GPU_A4500,
        base_url=os.environ.get("REMOTE_COMPUTE_URL", "https://gpuserv-compute.croptech.ai"),
        api_token_env="REMOTE_COMPUTE_TOKEN",
        capabilities=[
            TaskType.TRAINING,
            TaskType.PREDICTION,
        ],
        priority=2,
        health_endpoint="/health"
    ),
    ComputeBackend.REPLIT_CPU: BackendConfig(
        name="Replit CPU (Fallback)",
        backend_type=ComputeBackend.REPLIT_CPU,
        capabilities=[
            TaskType.TRAINING,
            TaskType.PREDICTION,
            TaskType.LLM_AGENTS
        ],
        priority=99,
        is_local=True
    ),
}


class ComputeOrchestrator:
    """
    Central orchestrator for compute backend selection and routing.
    
    Detects environment (DGX local vs Replit) and routes tasks to appropriate
    backends with automatic fallback.
    """
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        # Defensive singleton init: avoid returning early if previous import left the singleton
        # half-initialized (e.g., _initialized=True but required attrs missing).
        if getattr(self, '_initialized', False) and hasattr(self, '_environment') and hasattr(self, '_health_cache'):
            return
        
        # Set safe defaults first (so object is never half-valid)
        self._health_cache: Dict[ComputeBackend, Dict[str, Any]] = {}
        self._task_overrides: Dict[TaskType, ComputeBackend] = {}
        self._default_backend: Optional[ComputeBackend] = None
        self._fallback_state: Dict[str, Any] = {}
        
        # Round-robin pointer for deterministic GPU assignment across jobs
        if not hasattr(self, '_rr_counter'):
            self._rr_counter = 0
        
        try:
            self._environment = self._detect_environment()
            self._set_default_routing()
            self._initialized = True  # Only set after successful setup
            logger.info(f"ComputeOrchestrator initialized. Environment: {self._environment}")
        except Exception:
            self._initialized = False  # Allow future init
            raise
    
    def _detect_environment(self) -> str:
        """Detect if running on DGX Spark (local GPU) or Replit (cloud)."""
        if DGX_ONLY:
            logger.info("DGX-only mode enabled: forcing dgx_local environment")
            return "dgx_local"

        gpu_name = None

        def _norm(x):
            # Ensure we always end up with a lowercase Python str
            if x is None:
                return None
            if isinstance(x, (bytes, bytearray)):
                x = x.decode("utf-8", errors="ignore")
            return str(x).strip().lower()

        # Try torch first
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = _norm(torch.cuda.get_device_name(0))
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"PyTorch GPU detection failed: {e}")

        # Fallback to pynvml
        if not gpu_name:
            try:
                import pynvml
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                gpu_name = _norm(pynvml.nvmlDeviceGetName(handle))
                pynvml.nvmlShutdown()
            except ImportError:
                pass
            except Exception as e:
                logger.debug(f"pynvml GPU detection failed: {e}")

        if gpu_name:
            if ("grace" in gpu_name) or ("blackwell" in gpu_name) or ("gb10" in gpu_name):
                logger.info(f"Detected DGX Spark environment: {gpu_name}")
                return "dgx_local"
            logger.info(f"Detected local GPU: {gpu_name}")
            return "local_gpu"

        if os.environ.get("REPL_ID") or os.environ.get("REPLIT_DEV_DOMAIN"):
            logger.info("Detected Replit environment")
            return "replit"
        
        return "unknown"
    
    def _set_default_routing(self):
        """Set default compute routing based on environment."""
        if self._environment in ("dgx_local", "local_gpu"):
            self._default_backend = ComputeBackend.DGX_LOCAL
            self._task_overrides = {}
        else:
            self._default_backend = ComputeBackend.GPU_SERVER
            self._task_overrides = {
                TaskType.TRAINING: ComputeBackend.GPU_SERVER,
                TaskType.PREDICTION: ComputeBackend.GPU_SERVER,
                TaskType.LLM_AGENTS: ComputeBackend.THOR_JETSON,
                TaskType.VISION_ANALYSIS: ComputeBackend.GPU_SERVER,
            }
    
    @property
    def environment(self) -> str:
        return self._environment
    
    @property
    def is_local_gpu_available(self) -> bool:
        return self._environment in ("dgx_local", "local_gpu")
    
    @property
    def is_replit(self) -> bool:
        return self._environment == "replit"
    
    def _get_local_gpu_info(self) -> Dict[str, Any]:
        """Get detailed local GPU information."""
        info = {"gpu_available": True}
        
        try:
            import torch
            if torch.cuda.is_available():
                info["gpu_name"] = torch.cuda.get_device_name(0)
                info["cuda_version"] = torch.version.cuda
                return info
        except:
            pass
        
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info["gpu_name"] = pynvml.nvmlDeviceGetName(handle)
            if isinstance(info["gpu_name"], (bytes, bytearray)):
                info["gpu_name"] = info["gpu_name"].decode("utf-8", errors="ignore")
            driver = pynvml.nvmlSystemGetDriverVersion()
            info["driver_version"] = driver
            pynvml.nvmlShutdown()
        except:
            pass
        
        return info
    
    def get_backend_config(self, backend: ComputeBackend) -> Optional[BackendConfig]:
        """Get configuration for a specific backend."""
        return BACKEND_REGISTRY.get(backend)
    
    def check_backend_health(self, backend: ComputeBackend, force_refresh: bool = False) -> Dict[str, Any]:
        """Check health status of a backend."""
        if DGX_ONLY and backend not in (ComputeBackend.DGX_LOCAL,):
            return {
                "status": "disabled",
                "available": False,
                "backend": backend.value,
                "name": "Disabled (DGX-only mode)",
                "detail": "Remote backends are disabled in DGX-only mode"
            }
        
        if not force_refresh and backend in self._health_cache:
            return self._health_cache[backend]
        
        config = BACKEND_REGISTRY.get(backend)
        if not config:
            return {"status": "unknown", "available": False}
        
        if config.is_local:
            if backend == ComputeBackend.DGX_LOCAL:
                available = self.is_local_gpu_available
                result = {
                    "status": "healthy" if available else "no_gpu",
                    "available": available,
                    "backend": backend.value,
                    "name": config.name
                }
                if available:
                    gpu_info = self._get_local_gpu_info()
                    result.update(gpu_info)
                return result
            else:
                return {
                    "status": "healthy",
                    "available": True,
                    "backend": backend.value,
                    "name": config.name
                }
        
        if not config.base_url or config.base_url.strip() == "":
            return {"status": "not_configured", "available": False, "backend": backend.value, "name": config.name}
        
        if config.api_token_env and not config.api_token:
            return {"status": "not_configured", "available": False, "backend": backend.value, "name": config.name, "detail": "API token not set"}
        
        try:
            headers = {}
            if config.api_token:
                headers["X-API-Token"] = config.api_token
            
            with httpx.Client(timeout=10.0) as client:
                response = client.get(
                    f"{config.base_url.rstrip('/')}{config.health_endpoint}",
                    headers=headers
                )
                
                if response.status_code == 200:
                    data = response.json()
                    result = {
                        "status": "healthy",
                        "available": True,
                        "backend": backend.value,
                        "name": config.name,
                        **data
                    }
                    self._health_cache[backend] = result
                    return result
                else:
                    return {
                        "status": "error",
                        "available": False,
                        "backend": backend.value,
                        "name": config.name,
                        "detail": response.text
                    }
        except Exception as e:
            logger.warning(f"Health check failed for {backend.value}: {e}")
            return {
                "status": "unreachable",
                "available": False,
                "backend": backend.value,
                "name": config.name,
                "detail": str(e)
            }
    
    def get_all_backend_status(self, force_refresh: bool = False) -> Dict[ComputeBackend, Dict[str, Any]]:
        """Get health status for all configured backends."""
        status = {}
        for backend in BACKEND_REGISTRY:
            status[backend] = self.check_backend_health(backend, force_refresh)
        return status
    
    def is_backend_available(self, backend: ComputeBackend, force_refresh: bool = False) -> bool:
        """Check if a specific backend is available."""
        health = self.check_backend_health(backend, force_refresh)
        return health.get("available", False)
    
    def get_backend_for_task(self, task: TaskType, preferred: Optional[ComputeBackend] = None) -> ComputeBackend:
        """
        Get the best available backend for a task.
        
        Priority:
        1. User-specified preference (if available and healthy)
        2. Task-specific override
        3. Default backend
        4. Fallback through priority order
        
        Tracks fallback state when intended backend is unavailable.
        """
        intended_backend: Optional[ComputeBackend] = None
        
        if preferred:
            config = BACKEND_REGISTRY.get(preferred)
            if config and task in config.capabilities:
                intended_backend = preferred
                health = self.check_backend_health(preferred)
                if health.get("available"):
                    if self._fallback_state.get('active'):
                        if self._fallback_state.get('intended_backend') == preferred:
                            logger.info(f"Recovered to preferred backend: {preferred.value}")
                            self._fallback_state = {}
                    return preferred
                logger.warning(f"Preferred backend {preferred.value} unavailable, falling back")
        
        if task in self._task_overrides:
            override = self._task_overrides[task]
            if intended_backend is None:
                intended_backend = override
            health = self.check_backend_health(override)
            if health.get("available"):
                if self._fallback_state.get('active') and self._fallback_state.get('intended_backend') == override:
                    logger.info(f"Recovered to task override backend: {override.value}")
                    self._fallback_state = {}
                elif intended_backend and override != intended_backend:
                    if not self._fallback_state.get('active'):
                        logger.warning(f"Intended backend {intended_backend.value} unavailable, falling back to task override {override.value}")
                        self._fallback_state = {
                            'active': True,
                            'intended_backend': intended_backend,
                            'fallback_backend': override,
                            'task': task,
                            'fallback_time': time.time()
                        }
                return override
        
        if self._default_backend:
            config = BACKEND_REGISTRY.get(self._default_backend)
            if config and task in config.capabilities:
                if intended_backend is None:
                    intended_backend = self._default_backend
                health = self.check_backend_health(self._default_backend)
                if health.get("available"):
                    if self._fallback_state.get('active') and self._fallback_state.get('intended_backend') == self._default_backend:
                        logger.info(f"Recovered to default backend: {self._default_backend.value}")
                        self._fallback_state = {}
                    elif intended_backend and self._default_backend != intended_backend:
                        if not self._fallback_state.get('active'):
                            logger.warning(f"Intended backend {intended_backend.value} unavailable, falling back to default {self._default_backend.value}")
                            self._fallback_state = {
                                'active': True,
                                'intended_backend': intended_backend,
                                'fallback_backend': self._default_backend,
                                'task': task,
                                'fallback_time': time.time()
                            }
                    return self._default_backend
        
        capable_backends = [
            (b, c) for b, c in BACKEND_REGISTRY.items()
            if task in c.capabilities
        ]
        capable_backends.sort(key=lambda x: x[1].priority)
        
        for backend, config in capable_backends:
            health = self.check_backend_health(backend)
            if health.get("available"):
                if intended_backend and backend != intended_backend:
                    if not self._fallback_state.get('active'):
                        logger.warning(f"Intended backend {intended_backend.value} unavailable, falling back to {backend.value}")
                        self._fallback_state = {
                            'active': True,
                            'intended_backend': intended_backend,
                            'fallback_backend': backend,
                            'task': task,
                            'fallback_time': time.time()
                        }
                return backend
        
        if intended_backend:
            if not self._fallback_state.get('active'):
                logger.warning(f"Intended backend {intended_backend.value} unavailable, falling back to REPLIT_CPU")
                self._fallback_state = {
                    'active': True,
                    'intended_backend': intended_backend,
                    'fallback_backend': ComputeBackend.REPLIT_CPU,
                    'task': task,
                    'fallback_time': time.time()
                }
        
        return ComputeBackend.REPLIT_CPU
    
    def set_task_override(self, task: TaskType, backend: ComputeBackend):
        """Set a specific backend for a task type."""
        self._task_overrides[task] = backend
        logger.info(f"Task override set: {task.value} -> {backend.value}")
    
    def clear_task_override(self, task: TaskType):
        """Clear task-specific override."""
        if task in self._task_overrides:
            del self._task_overrides[task]
    
    def set_default_backend(self, backend: ComputeBackend):
        """Set the default backend for all tasks."""
        self._default_backend = backend
        logger.info(f"Default backend set: {backend.value}")
    
    def get_task_overrides(self) -> Dict[TaskType, ComputeBackend]:
        """Get current task overrides."""
        return self._task_overrides.copy()
    
    def get_fallback_state(self) -> Dict[str, Any]:
        """Get current fallback state info."""
        return self._fallback_state.copy()
    
    def is_in_fallback(self) -> bool:
        """Check if currently in fallback mode."""
        return self._fallback_state.get('active', False)
    
    def check_preferred_backend_recovery(self) -> Optional[ComputeBackend]:
        """
        Check if intended backend has recovered and is available again.
        Returns the recovered backend if available, None otherwise.
        Call this after job completion to attempt recovery.
        """
        if not self._fallback_state.get('active'):
            return None
        
        intended = self._fallback_state.get('intended_backend')
        if not intended:
            return None
        
        self._health_cache.pop(intended, None)
        health = self.check_backend_health(intended, force_refresh=True)
        
        if health.get('available'):
            fallback_duration = time.time() - self._fallback_state.get('fallback_time', time.time())
            logger.info(f"Intended backend {intended.value} recovered after {fallback_duration:.1f}s")
            self._fallback_state = {}
            return intended
        
        return None
    
    def post_job_recovery_check(self, intended_backend: Optional[ComputeBackend] = None) -> Dict[str, Any]:
        """
        Post-job hook to check backend health and attempt recovery.
        Call this after each job completes.
        
        Returns dict with recovery status info.
        """
        result = {
            'was_in_fallback': self.is_in_fallback(),
            'recovered': False,
            'recovered_backend': None,
            'fallback_info': self._fallback_state.copy() if self.is_in_fallback() else None
        }
        
        if intended_backend:
            self._health_cache.pop(intended_backend, None)
            health = self.check_backend_health(intended_backend, force_refresh=True)
            if health.get('available') and self._fallback_state.get('intended_backend') == intended_backend:
                result['recovered'] = True
                result['recovered_backend'] = intended_backend
                self._fallback_state = {}
                logger.info(f"Post-job recovery: reconnected to {intended_backend.value}")
                return result
        
        recovered = self.check_preferred_backend_recovery()
        if recovered:
            result['recovered'] = True
            result['recovered_backend'] = recovered
        
        return result
    
    def get_ollama_url(self, for_vision: bool = False) -> str:
        """Get the appropriate Ollama URL for LLM/vision tasks."""
        if for_vision:
            backend = self.get_backend_for_task(TaskType.VISION_ANALYSIS)
        else:
            backend = self.get_backend_for_task(TaskType.LLM_AGENTS)
        
        if backend == ComputeBackend.THOR_JETSON:
            return os.environ.get("OLLAMA_THOR_URL", "https://ollama.croptech.ai")
        elif backend == ComputeBackend.GPU_SERVER:
            return os.environ.get("OLLAMA_GPU_SERV_URL", "https://gpuserv.croptech.ai")
        else:
            return os.environ.get("OLLAMA_BASE_URL", "https://gpuserv.croptech.ai")
    
    def get_compute_url(self) -> Optional[str]:
        """Get the URL for ML compute tasks."""
        backend = self.get_backend_for_task(TaskType.TRAINING)
        config = BACKEND_REGISTRY.get(backend)
        
        if config and not config.is_local:
            return config.base_url
        return None
    
    def should_use_remote_compute(self, task: TaskType = TaskType.TRAINING) -> bool:
        """Check if remote compute should be used for a task."""
        backend = self.get_backend_for_task(task)
        
        if backend not in (ComputeBackend.GPU_SERVER, ComputeBackend.THOR_JETSON):
            return False
        
        health = self.check_backend_health(backend)
        if not health.get("available", False):
            logger.warning(f"Remote backend {backend.value} not available, will use local")
            return False
        
        return True
    
    def reset_health_cache(self):
        """Clear cached health status."""
        self._health_cache.clear()
    
    def get_available_gpus(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        """
        Get list of available GPUs with their status.
        Returns GPUs ordered by priority (5060 Ti first, then A4500).
        """
        health = self.check_backend_health(ComputeBackend.GPU_SERVER, force_refresh)
        
        if not health.get("available"):
            return []
        
        gpus = health.get("gpus", [])
        if not gpus:
            return [{
                "index": 0,
                "name": health.get("gpu_name", "Unknown GPU"),
                "available": True,
                "backend": ComputeBackend.GPU_5060TI
            }]
        
        result = []
        for gpu in gpus:
            idx = gpu.get("index", 0)
            name = gpu.get("name", "Unknown")
            memory_free = gpu.get("memory_free_gb", 0)
            
            is_5060ti = "5060" in name.lower() or "50" in name.lower()
            is_a4500 = "a4500" in name.lower() or "a45" in name.lower()
            
            if is_5060ti:
                backend = ComputeBackend.GPU_5060TI
                priority = 1
            elif is_a4500:
                backend = ComputeBackend.GPU_A4500
                priority = 2
            else:
                backend = ComputeBackend.GPU_SERVER
                priority = 3
            
            available = memory_free >= 2.0
            
            result.append({
                "index": idx,
                "name": name,
                "memory_free_gb": memory_free,
                "available": available,
                "backend": backend,
                "priority": priority
            })
        
        result.sort(key=lambda x: x["priority"])
        return result
    
    def select_gpu_for_training(self, force_refresh: bool = False) -> int:
        """
        Select the best GPU for training.
        Priority: 5060 Ti (index typically 0) > A4500 (index typically 1)
        Returns GPU index (0 or 1).
        """
        gpus = self.get_available_gpus(force_refresh)
        
        for gpu in gpus:
            if gpu.get("available", False):
                return gpu.get("index", 0)
        
        return 0
    
    def get_gpus_for_parallel_batch(self, job_count: int, force_refresh: bool = False) -> List[int]:
        """
        Deterministically assign jobs to GPUs for a parallel batch.
        
        - Spreads jobs across GPUs when possible (2 jobs on 2 GPUs -> [0, 1])
        - Always starts at GPU 0 for predictable batch ordering
        - Jobs within a batch are distributed round-robin across available GPUs
        """
        if job_count <= 0:
            return []
        
        gpus = self.get_available_gpus(force_refresh)
        available_gpus = [g for g in gpus if g.get("available", False)]
        gpu_count = len(available_gpus)
        
        if gpu_count <= 0:
            logger.warning("No GPUs available, defaulting all jobs to GPU 0")
            return [0] * job_count
        
        gpu_indices = [g["index"] for g in available_gpus]
        
        # Always start at GPU 0 for deterministic per-batch ordering
        # 2 jobs on 2 GPUs -> [0, 1], 3 jobs on 2 GPUs -> [0, 1, 0]
        assignments = [gpu_indices[i % gpu_count] for i in range(job_count)]
        
        logger.info(f"GPU assignments: {assignments} (gpu_count={gpu_count}, gpu_indices={gpu_indices})")
        return assignments
    
    def get_gpu_assignments_for_parallel_batch(self, num_jobs: int, force_refresh: bool = False) -> List[int]:
        """Backwards-compatible alias used by batch_worker.py."""
        return self.get_gpus_for_parallel_batch(job_count=num_jobs, force_refresh=force_refresh)


_orchestrator: Optional[ComputeOrchestrator] = None


def get_orchestrator() -> ComputeOrchestrator:
    """Get the singleton ComputeOrchestrator instance."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = ComputeOrchestrator()
    return _orchestrator


def get_backend_for_task(task: TaskType, preferred: Optional[ComputeBackend] = None) -> ComputeBackend:
    """Convenience function to get backend for a task."""
    return get_orchestrator().get_backend_for_task(task, preferred)


def should_use_remote(task: TaskType = TaskType.TRAINING) -> bool:
    """Convenience function to check if remote compute should be used."""
    return get_orchestrator().should_use_remote_compute(task)


def get_ollama_url(for_vision: bool = False) -> str:
    """Convenience function to get Ollama URL."""
    return get_orchestrator().get_ollama_url(for_vision)
