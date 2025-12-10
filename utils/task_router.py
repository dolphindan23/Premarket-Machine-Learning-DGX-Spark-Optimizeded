"""
Task Router for PreMarketML

Automatically routes compute tasks (ML training, predictions, pattern detection, LLM inference)
to the optimal server based on capability, availability, and load.
"""

import logging
import base64
from typing import Dict, List, Any, Optional, Callable
from io import BytesIO
from enum import Enum

import httpx

from utils.compute_server_registry import (
    get_compute_registry,
    ComputeServer,
    ServerCapability,
    ServerStatus
)

logger = logging.getLogger(__name__)


class TaskType(Enum):
    """Types of compute tasks that can be routed"""
    ML_TRAIN_LSTM = "ml_train_lstm"
    ML_TRAIN_GRU = "ml_train_gru"
    ML_TRAIN_BILSTM = "ml_train_bilstm"
    ML_TRAIN_XGBOOST = "ml_train_xgboost"
    ML_TRAIN_RANDOM_FOREST = "ml_train_rf"
    ML_TRAIN_ENSEMBLE = "ml_train_ensemble"
    ML_PREDICT = "ml_predict"
    PATTERN_DETECT = "pattern_detect"
    LLM_CHAT = "llm_chat"
    LLM_COMPLETE = "llm_complete"


TASK_TO_CAPABILITY = {
    TaskType.ML_TRAIN_LSTM: ServerCapability.ML_TRAINING,
    TaskType.ML_TRAIN_GRU: ServerCapability.ML_TRAINING,
    TaskType.ML_TRAIN_BILSTM: ServerCapability.ML_TRAINING,
    TaskType.ML_TRAIN_XGBOOST: ServerCapability.ML_TRAINING,
    TaskType.ML_TRAIN_RANDOM_FOREST: ServerCapability.ML_TRAINING,
    TaskType.ML_TRAIN_ENSEMBLE: ServerCapability.ML_TRAINING,
    TaskType.ML_PREDICT: ServerCapability.ML_PREDICTION,
    TaskType.PATTERN_DETECT: ServerCapability.YOLOV8_DETECTION,
    TaskType.LLM_CHAT: ServerCapability.OLLAMA_LLM,
    TaskType.LLM_COMPLETE: ServerCapability.OLLAMA_LLM,
}


class TaskRouter:
    """
    Routes compute tasks to optimal servers.
    Handles failover, retries, and load balancing.
    """
    
    def __init__(self):
        self.registry = get_compute_registry()
        self.max_retries = 2
        self.default_timeout = 300.0
    
    def _get_headers(self, server: ComputeServer) -> Dict[str, str]:
        """Build request headers for a server"""
        headers = {"Content-Type": "application/json"}
        if server.api_token:
            headers["X-API-Token"] = server.api_token
        return headers
    
    def get_available_servers(self, task_type: TaskType) -> List[ComputeServer]:
        """Get servers that can handle a specific task type"""
        capability = TASK_TO_CAPABILITY.get(task_type)
        if not capability:
            return []
        return self.registry.get_servers_for_capability(capability, only_online=True)
    
    def get_best_server(self, task_type: TaskType) -> Optional[ComputeServer]:
        """Get the best server for a task"""
        servers = self.get_available_servers(task_type)
        
        if not servers:
            return None
        
        if task_type in [TaskType.ML_TRAIN_LSTM, TaskType.ML_TRAIN_GRU, 
                         TaskType.ML_TRAIN_BILSTM, TaskType.ML_TRAIN_XGBOOST]:
            gpu_servers = [s for s in servers if s.gpu_info and s.gpu_info.memory_free_gb > 2]
            if gpu_servers:
                return min(gpu_servers, key=lambda s: s.gpu_info.utilization_pct)
        
        return servers[0]
    
    def route_ml_training(
        self,
        data: List[Dict[str, Any]],
        model_type: str = "LSTM",
        epochs: int = 50,
        batch_size: int = 32,
        sequence_length: int = 60,
        hidden_units: int = 50,
        dropout: float = 0.2,
        target_column: str = "close",
        server_id: Optional[str] = None,
        progress_callback: Optional[Callable] = None
    ) -> Dict[str, Any]:
        """
        Route ML training to the best available server.
        
        Args:
            data: Training data as list of dicts
            model_type: LSTM, GRU, BiLSTM, XGBoost, RandomForest, Ensemble
            epochs: Training epochs
            batch_size: Batch size
            sequence_length: Lookback period
            hidden_units: LSTM/GRU units
            dropout: Dropout rate
            target_column: Target column name
            server_id: Force specific server
            progress_callback: Optional progress callback
            
        Returns:
            Training result with model config and metrics
        """
        task_type_map = {
            "LSTM": TaskType.ML_TRAIN_LSTM,
            "GRU": TaskType.ML_TRAIN_GRU,
            "BiLSTM": TaskType.ML_TRAIN_BILSTM,
            "XGBoost": TaskType.ML_TRAIN_XGBOOST,
            "RandomForest": TaskType.ML_TRAIN_RANDOM_FOREST,
            "Ensemble": TaskType.ML_TRAIN_ENSEMBLE
        }
        task_type = task_type_map.get(model_type, TaskType.ML_TRAIN_LSTM)
        
        if server_id:
            server = self.registry.get_server_by_id(server_id)
            if not server or server.status != ServerStatus.ONLINE:
                return {"success": False, "error": f"Server {server_id} not available"}
        else:
            server = self.get_best_server(task_type)
        
        if not server:
            return {"success": False, "error": "No available servers for ML training", "use_local": True}
        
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
        
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.default_timeout) as client:
                    response = client.post(
                        f"{server.base_url.rstrip('/')}/train",
                        headers=self._get_headers(server),
                        json=payload
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        result["server_used"] = server.name
                        result["server_id"] = server.id
                        return result
                    else:
                        return {
                            "success": False,
                            "error": f"Server returned HTTP {response.status_code}: {response.text}",
                            "server_used": server.name
                        }
                        
            except httpx.TimeoutException:
                if attempt < self.max_retries:
                    continue
                return {
                    "success": False,
                    "error": "Training request timed out",
                    "use_local": True
                }
            except Exception as e:
                if attempt < self.max_retries:
                    continue
                return {
                    "success": False,
                    "error": str(e),
                    "use_local": True
                }
        
        return {"success": False, "error": "All retry attempts failed", "use_local": True}
    
    def route_prediction(
        self,
        data: List[Dict[str, Any]],
        model_config_json: str,
        scaler_params: Dict[str, Any],
        days_ahead: int = 30,
        monte_carlo_runs: int = 100,
        server_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Route prediction task to best server"""
        
        if server_id:
            server = self.registry.get_server_by_id(server_id)
        else:
            server = self.get_best_server(TaskType.ML_PREDICT)
        
        if not server:
            return {"success": False, "error": "No available servers for prediction", "use_local": True}
        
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
                    f"{server.base_url.rstrip('/')}/predict",
                    headers=self._get_headers(server),
                    json=payload
                )
                
                if response.status_code == 200:
                    result = response.json()
                    result["server_used"] = server.name
                    return result
                else:
                    return {"success": False, "error": response.text}
                    
        except Exception as e:
            return {"success": False, "error": str(e), "use_local": True}
    
    def route_pattern_detection(
        self,
        chart_image,
        timeframe: str = "daily",
        confidence_threshold: float = 0.5,
        server_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Route YOLOv8 pattern detection to best server"""
        
        if server_id:
            server = self.registry.get_server_by_id(server_id)
        else:
            server = self.get_best_server(TaskType.PATTERN_DETECT)
        
        if not server:
            return {"success": False, "error": "No available servers for pattern detection"}
        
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
                    f"{server.base_url.rstrip('/')}/pattern-detect",
                    headers=self._get_headers(server),
                    json=payload
                )
                
                if response.status_code == 200:
                    result = response.json()
                    result["server_used"] = server.name
                    return result
                else:
                    return {"success": False, "error": response.text}
                    
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def route_llm_chat(
        self,
        messages: List[Dict[str, str]],
        model: str = "qwen3:8b",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        server_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Route LLM chat to Ollama server"""
        
        if server_id:
            server = self.registry.get_server_by_id(server_id)
        else:
            server = self.get_best_server(TaskType.LLM_CHAT)
        
        if not server:
            return {"success": False, "error": "No available LLM servers"}
        
        if model not in server.ollama_models and server.ollama_models:
            available_models = server.ollama_models
            if "qwen3:8b" in available_models:
                model = "qwen3:8b"
            elif "llama3.2:latest" in available_models:
                model = "llama3.2:latest"
            elif available_models:
                model = available_models[0]
        
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }
        
        try:
            with httpx.Client(timeout=120.0) as client:
                response = client.post(
                    f"{server.base_url.rstrip('/')}/api/chat",
                    headers=self._get_headers(server),
                    json=payload
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return {
                        "success": True,
                        "message": result.get("message", {}),
                        "content": result.get("message", {}).get("content", ""),
                        "model": model,
                        "server_used": server.name
                    }
                else:
                    return {"success": False, "error": response.text}
                    
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def list_ollama_models(self, server_id: Optional[str] = None) -> List[str]:
        """List available Ollama models"""
        if server_id:
            server = self.registry.get_server_by_id(server_id)
        else:
            server = self.get_best_server(TaskType.LLM_CHAT)
        
        if not server:
            return []
        
        return server.ollama_models
    
    def get_routing_info(self, task_type: TaskType) -> Dict[str, Any]:
        """Get information about how a task would be routed"""
        servers = self.get_available_servers(task_type)
        best = self.get_best_server(task_type)
        
        return {
            "task_type": task_type.value,
            "available_servers": [
                {
                    "id": s.id,
                    "name": s.name,
                    "priority": s.priority,
                    "response_time_ms": s.response_time_ms,
                    "gpu": s.gpu_info.name if s.gpu_info else None
                }
                for s in servers
            ],
            "selected_server": best.name if best else None,
            "selected_server_id": best.id if best else None,
            "fallback_to_local": len(servers) == 0
        }


def get_task_router() -> TaskRouter:
    """Get task router instance"""
    return TaskRouter()
