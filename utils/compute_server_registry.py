"""
Compute Server Registry for PreMarketML

Manages multiple remote compute servers with automatic health checks,
capability detection, and intelligent task routing.

Supports:
- Multiple GPU servers (x86 RTX, ARM Jetson, etc.)
- Ollama LLM servers via Cloudflare Tunnel
- Automatic failover and load balancing
"""

import os
import json
import time
import logging
import threading
from enum import Enum
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime

import httpx
import streamlit as st

logger = logging.getLogger(__name__)


class ServerCapability(Enum):
    """Capabilities a compute server can provide"""
    ML_TRAINING = "ml_training"
    ML_PREDICTION = "ml_prediction"
    YOLOV8_DETECTION = "yolov8_detection"
    OLLAMA_LLM = "ollama_llm"


class ServerStatus(Enum):
    """Server connection status"""
    ONLINE = "online"
    OFFLINE = "offline"
    DEGRADED = "degraded"
    UNKNOWN = "unknown"


@dataclass
class GPUInfo:
    """GPU information from a server"""
    name: str = ""
    memory_total_gb: float = 0.0
    memory_used_gb: float = 0.0
    cuda_version: str = ""
    compute_capability: str = ""
    
    @property
    def memory_free_gb(self) -> float:
        return max(0, self.memory_total_gb - self.memory_used_gb)
    
    @property
    def utilization_pct(self) -> float:
        if self.memory_total_gb == 0:
            return 0
        return (self.memory_used_gb / self.memory_total_gb) * 100


@dataclass
class ComputeServer:
    """Configuration and state for a single compute server"""
    id: str
    name: str
    base_url: str
    api_token: str = ""
    description: str = ""
    capabilities: List[ServerCapability] = field(default_factory=list)
    priority: int = 1
    status: ServerStatus = ServerStatus.UNKNOWN
    gpu_info: Optional[GPUInfo] = None
    ollama_models: List[str] = field(default_factory=list)
    last_health_check: Optional[datetime] = None
    last_error: str = ""
    response_time_ms: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for storage"""
        return {
            "id": self.id,
            "name": self.name,
            "base_url": self.base_url,
            "api_token": self.api_token,
            "description": self.description,
            "capabilities": [c.value for c in self.capabilities],
            "priority": self.priority
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ComputeServer":
        """Deserialize from dictionary"""
        caps = [ServerCapability(c) for c in data.get("capabilities", [])]
        return cls(
            id=data["id"],
            name=data["name"],
            base_url=data["base_url"],
            api_token=data.get("api_token", ""),
            description=data.get("description", ""),
            capabilities=caps,
            priority=data.get("priority", 1)
        )


class ComputeServerRegistry:
    """
    Central registry for managing multiple compute servers.
    Handles health checks, capability discovery, and server selection.
    """
    
    CONFIG_FILE = "compute_servers.json"
    HEALTH_CHECK_INTERVAL = 60
    
    def __init__(self):
        self.servers: Dict[str, ComputeServer] = {}
        self._health_check_thread: Optional[threading.Thread] = None
        self._stop_health_checks = threading.Event()
        self._lock = threading.Lock()
        self._load_config()
        self._load_from_env()
    
    def _load_from_env(self):
        """Load servers from environment variables (legacy support + new format)"""
        legacy_url = os.environ.get("REMOTE_COMPUTE_URL", "")
        legacy_token = os.environ.get("REMOTE_COMPUTE_TOKEN", "")
        if legacy_url and "legacy_remote" not in self.servers:
            self.add_server(ComputeServer(
                id="legacy_remote",
                name="Remote Compute (Legacy)",
                base_url=legacy_url,
                api_token=legacy_token,
                capabilities=[
                    ServerCapability.ML_TRAINING,
                    ServerCapability.ML_PREDICTION,
                    ServerCapability.YOLOV8_DETECTION
                ],
                priority=5
            ))
        
        ollama_tunnel = os.environ.get("OLLAMA_TUNNEL_URL", "")
        if ollama_tunnel and "ollama_tunnel" not in self.servers:
            self.add_server(ComputeServer(
                id="ollama_tunnel",
                name="Ollama (Cloudflare Tunnel)",
                base_url=ollama_tunnel,
                capabilities=[ServerCapability.OLLAMA_LLM],
                priority=1
            ))
        
        thor_api = os.environ.get("THOR_API_URL", "https://api.croptech.ai")
        if thor_api and "thor_api" not in self.servers:
            self.add_server(ComputeServer(
                id="thor_api",
                name="Thor API (Jetson)",
                base_url=thor_api,
                capabilities=[
                    ServerCapability.ML_TRAINING,
                    ServerCapability.ML_PREDICTION,
                    ServerCapability.YOLOV8_DETECTION,
                    ServerCapability.OLLAMA_LLM
                ],
                priority=2
            ))
        
        for i in range(1, 6):
            server_url = os.environ.get(f"COMPUTE_SERVER_{i}_URL", "")
            server_token = os.environ.get(f"COMPUTE_SERVER_{i}_TOKEN", "")
            server_name = os.environ.get(f"COMPUTE_SERVER_{i}_NAME", f"Compute Server {i}")
            
            if server_url and f"env_server_{i}" not in self.servers:
                caps_str = os.environ.get(f"COMPUTE_SERVER_{i}_CAPS", "ml_training,ml_prediction")
                caps = []
                for cap_str in caps_str.split(","):
                    cap_str = cap_str.strip()
                    try:
                        caps.append(ServerCapability(cap_str))
                    except ValueError:
                        pass
                
                self.add_server(ComputeServer(
                    id=f"env_server_{i}",
                    name=server_name,
                    base_url=server_url,
                    api_token=server_token,
                    capabilities=caps if caps else [ServerCapability.ML_TRAINING, ServerCapability.ML_PREDICTION],
                    priority=i
                ))
    
    def _load_config(self):
        """Load server configurations from file"""
        try:
            if os.path.exists(self.CONFIG_FILE):
                with open(self.CONFIG_FILE, "r") as f:
                    data = json.load(f)
                    for server_data in data.get("servers", []):
                        server = ComputeServer.from_dict(server_data)
                        self.servers[server.id] = server
        except Exception as e:
            logger.error(f"Failed to load compute server config: {e}")
    
    def save_config(self):
        """Save current server configurations to file"""
        try:
            with self._lock:
                data = {
                    "servers": [s.to_dict() for s in self.servers.values()],
                    "updated_at": datetime.now().isoformat()
                }
            with open(self.CONFIG_FILE, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save compute server config: {e}")
    
    def add_server(self, server: ComputeServer) -> bool:
        """Add a new compute server to the registry"""
        with self._lock:
            self.servers[server.id] = server
            self.save_config()
            return True
    
    def remove_server(self, server_id: str) -> bool:
        """Remove a server from the registry"""
        with self._lock:
            if server_id in self.servers:
                del self.servers[server_id]
                self.save_config()
                return True
            return False
    
    def update_server(self, server_id: str, **kwargs) -> bool:
        """Update server configuration"""
        with self._lock:
            if server_id not in self.servers:
                return False
            
            server = self.servers[server_id]
            for key, value in kwargs.items():
                if hasattr(server, key):
                    setattr(server, key, value)
            
            self.save_config()
            return True
    
    def check_server_health(self, server: ComputeServer) -> Dict[str, Any]:
        """Check health of a single server"""
        start_time = time.time()
        result = {
            "status": ServerStatus.OFFLINE,
            "gpu_info": None,
            "ollama_models": [],
            "error": "",
            "response_time_ms": 0
        }
        
        headers = {"Content-Type": "application/json"}
        if server.api_token:
            headers["X-API-Token"] = server.api_token
        
        try:
            with httpx.Client(timeout=10.0) as client:
                if ServerCapability.OLLAMA_LLM in server.capabilities:
                    response = client.get(
                        f"{server.base_url.rstrip('/')}/api/tags",
                        headers=headers
                    )
                    if response.status_code == 200:
                        data = response.json()
                        models = [m.get("name", "") for m in data.get("models", [])]
                        result["ollama_models"] = models
                        result["status"] = ServerStatus.ONLINE
                else:
                    response = client.get(
                        f"{server.base_url.rstrip('/')}/health",
                        headers=headers
                    )
                    
                    if response.status_code == 200:
                        data = response.json()
                        result["status"] = ServerStatus.ONLINE
                        
                        if data.get("gpu_available"):
                            result["gpu_info"] = GPUInfo(
                                name=data.get("gpu_name", "Unknown GPU"),
                                memory_total_gb=data.get("gpu_memory_total_gb", 0),
                                memory_used_gb=data.get("gpu_memory_used_gb", 0),
                                cuda_version=data.get("cuda_version", ""),
                                compute_capability=data.get("compute_capability", "")
                            )
                    else:
                        result["status"] = ServerStatus.DEGRADED
                        result["error"] = f"HTTP {response.status_code}"
                        
        except httpx.TimeoutException:
            result["status"] = ServerStatus.OFFLINE
            result["error"] = "Connection timeout"
        except Exception as e:
            result["status"] = ServerStatus.OFFLINE
            result["error"] = str(e)
        
        result["response_time_ms"] = (time.time() - start_time) * 1000
        return result
    
    def refresh_all_health(self):
        """Check health of all registered servers"""
        with self._lock:
            servers_to_check = list(self.servers.items())
        
        for server_id, server in servers_to_check:
            health = self.check_server_health(server)
            
            with self._lock:
                if server_id in self.servers:
                    self.servers[server_id].status = health["status"]
                    self.servers[server_id].gpu_info = health["gpu_info"]
                    self.servers[server_id].ollama_models = health["ollama_models"]
                    self.servers[server_id].last_error = health["error"]
                    self.servers[server_id].response_time_ms = health["response_time_ms"]
                    self.servers[server_id].last_health_check = datetime.now()
    
    def start_background_health_checks(self):
        """Start background thread for periodic health checks"""
        if self._health_check_thread and self._health_check_thread.is_alive():
            return
        
        self._stop_health_checks.clear()
        
        def health_check_loop():
            while not self._stop_health_checks.is_set():
                try:
                    self.refresh_all_health()
                except Exception as e:
                    logger.error(f"Health check error: {e}")
                self._stop_health_checks.wait(self.HEALTH_CHECK_INTERVAL)
        
        self._health_check_thread = threading.Thread(target=health_check_loop, daemon=True)
        self._health_check_thread.start()
    
    def stop_background_health_checks(self):
        """Stop background health check thread"""
        self._stop_health_checks.set()
        if self._health_check_thread:
            self._health_check_thread.join(timeout=5)
    
    def get_servers_for_capability(
        self,
        capability: ServerCapability,
        only_online: bool = True
    ) -> List[ComputeServer]:
        """Get servers that support a specific capability, sorted by priority"""
        with self._lock:
            servers = []
            for server in self.servers.values():
                if capability in server.capabilities:
                    if only_online and server.status != ServerStatus.ONLINE:
                        continue
                    servers.append(server)
        
        servers.sort(key=lambda s: (s.priority, s.response_time_ms))
        return servers
    
    def get_best_server_for_capability(
        self,
        capability: ServerCapability
    ) -> Optional[ComputeServer]:
        """Get the best available server for a capability"""
        servers = self.get_servers_for_capability(capability, only_online=True)
        return servers[0] if servers else None
    
    def get_all_servers(self) -> List[ComputeServer]:
        """Get all registered servers"""
        with self._lock:
            return list(self.servers.values())
    
    def get_server_by_id(self, server_id: str) -> Optional[ComputeServer]:
        """Get a specific server by ID"""
        with self._lock:
            return self.servers.get(server_id)
    
    def get_online_server_count(self) -> int:
        """Count of currently online servers"""
        with self._lock:
            return sum(1 for s in self.servers.values() if s.status == ServerStatus.ONLINE)
    
    def get_status_summary(self) -> Dict[str, Any]:
        """Get summary of all server statuses"""
        with self._lock:
            servers_copy = list(self.servers.values())
        
        total = len(servers_copy)
        online = sum(1 for s in servers_copy if s.status == ServerStatus.ONLINE)
        offline = sum(1 for s in servers_copy if s.status == ServerStatus.OFFLINE)
        degraded = sum(1 for s in servers_copy if s.status == ServerStatus.DEGRADED)
        
        capabilities_available = set()
        for server in servers_copy:
            if server.status == ServerStatus.ONLINE:
                capabilities_available.update(server.capabilities)
        
        return {
            "total_servers": total,
            "online": online,
            "offline": offline,
            "degraded": degraded,
            "capabilities_available": [c.value for c in capabilities_available],
            "servers": [
                {
                    "id": s.id,
                    "name": s.name,
                    "status": s.status.value,
                    "response_time_ms": s.response_time_ms,
                    "capabilities": [c.value for c in s.capabilities],
                    "gpu": s.gpu_info.name if s.gpu_info else None
                }
                for s in servers_copy
            ]
        }


@st.cache_resource
def get_compute_registry() -> ComputeServerRegistry:
    """Get singleton registry instance"""
    registry = ComputeServerRegistry()
    registry.start_background_health_checks()
    return registry


def render_server_status_widget():
    """Render a compact server status widget for the sidebar"""
    registry = get_compute_registry()
    summary = registry.get_status_summary()
    
    online = summary["online"]
    total = summary["total_servers"]
    
    if online == 0 and total > 0:
        st.sidebar.error(f"⚠️ 0/{total} Compute Servers Online")
    elif online < total:
        st.sidebar.warning(f"🔶 {online}/{total} Compute Servers Online")
    elif online > 0:
        st.sidebar.success(f"✅ {online}/{total} Compute Servers Online")
    else:
        st.sidebar.info("ℹ️ No compute servers configured")
