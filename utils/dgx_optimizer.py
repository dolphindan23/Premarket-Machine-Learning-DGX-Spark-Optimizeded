"""
DGX Spark Optimizer Module
Optimized parallel processing for NVIDIA DGX Spark GB10.

Based on: https://docs.nvidia.com/dgx/dgx-spark-porting-guide/optimization.html
         https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/software-requirements.html

DGX Spark GB10 Hardware Specifications:
- CPU: 20-core ARM Grace (10 P-cores @ 4.175GHz + 10 E-cores @ 2.8GHz)
- GPU: Blackwell architecture iGPU (compute capability 12.1)
- Memory: 128GB LPDDR5x unified memory (273GB/s bandwidth)
- OS: Ubuntu 24.04 (DGX OS) with Linux v6.11 kernel
- CUDA: 13.0 toolkit with cuDNN 9.11+ and TensorRT-LLM
- RAPIDS stack: cuDF, cuML, cuGraph, XGBoost (v25.10+)

Key optimizations:
- Parallel file I/O using ThreadPoolExecutor (I/O bound tasks)
- Optional CuPy/cuDF GPU acceleration for compute-heavy operations
- Batch processing with optimal chunk sizes for unified memory
- NumPy vectorization for CPU calculations
- Architecture-aware optimizations for ARM64 Grace CPU
- Unified Memory Architecture (UMA) for zero-copy CPU/GPU data sharing
- Hybrid core scheduling awareness (P-cores for heavy tasks, E-cores for background)
"""

import os
import time
import logging
import platform
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Architecture detection for DGX Spark (ARM64 Grace CPU)
ARCH = platform.machine().lower()
IS_ARM64 = ARCH in ('aarch64', 'arm64')
IS_X86_64 = ARCH in ('x86_64', 'amd64')

# GPU detection flags
GPU_AVAILABLE = False
CUPY_AVAILABLE = False
CUDF_AVAILABLE = False
CUML_AVAILABLE = False  # GPU-accelerated scikit-learn
CUDA_VERSION = None
GPU_NAME = None
GPU_MEMORY_GB = 0
COMPUTE_CAPABILITY = None
IS_BLACKWELL = False  # Compute capability 12.x (DGX Spark GB10 is CC 12.1)
IS_HOPPER = False     # Compute capability 9.x
IS_AMPERE = False     # Compute capability 8.x
UNIFIED_MEMORY_AVAILABLE = False  # Will be detected dynamically
UNIFIED_MEMORY_GB = 0  # Will be detected if available

# DGX Spark GB10 Hardware Constants
DGX_SPARK_SPECS = {
    'cpu_cores': 20,
    'p_cores': 10,  # High-performance cores (Cortex-X925) @ 4.175GHz
    'e_cores': 10,  # High-efficiency cores (Cortex-A725) @ 2.8GHz
    'p_core_freq_ghz': 4.175,
    'e_core_freq_ghz': 2.8,
    'memory_gb': 128,
    'memory_type': 'LPDDR5x',
    'memory_bandwidth_gbs': 273,
    'memory_interface_bits': 256,
    'compute_capability': (12, 1),  # CC 12.1 for Blackwell on DGX Spark
    'cuda_min_version': '13.0',
    'cudnn_min_version': '9.11',
    'os': 'Ubuntu 24.04 (DGX OS)',
    'kernel': 'Linux v6.11',
}

# DGX Spark detection - must verify with GPU info, not just ARM64
# DGX Spark has ARM Grace CPU + Blackwell GPU (CC 12.x)
IS_DGX_SPARK = False  # Will be set true only if we detect the full stack

if IS_ARM64:
    logger.info("Running on ARM64 architecture (DGX Spark compatible CPU)")
elif IS_X86_64:
    logger.info("Running on x86_64 architecture")
else:
    logger.info(f"Running on {ARCH} architecture")

# Try to detect GPU via PyTorch first (more reliable for DGX Spark)
try:
    import torch
    if torch.cuda.is_available():
        GPU_AVAILABLE = True
        GPU_NAME = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        GPU_MEMORY_GB = props.total_memory / (1024**3)
        COMPUTE_CAPABILITY = (props.major, props.minor)
        
        # Detect GPU generation based on compute capability
        # DGX Spark GB10 uses Blackwell iGPU with CC 12.1
        if props.major >= 12:
            IS_BLACKWELL = True
            logger.info(f"Blackwell GPU detected: {GPU_NAME} (CC {props.major}.{props.minor})")
        elif props.major >= 9:
            IS_HOPPER = True
            logger.info(f"Hopper GPU detected: {GPU_NAME} (CC {props.major}.{props.minor})")
        elif props.major >= 8:
            IS_AMPERE = True
            logger.info(f"Ampere GPU detected: {GPU_NAME} (CC {props.major}.{props.minor})")
        else:
            logger.info(f"GPU detected: {GPU_NAME} (CC {props.major}.{props.minor})")
        
        logger.info(f"GPU Memory: {GPU_MEMORY_GB:.1f}GB")
        
        # Try to get CUDA version
        if hasattr(torch.version, 'cuda'):
            CUDA_VERSION = torch.version.cuda
            logger.info(f"CUDA Version: {CUDA_VERSION}")
        
        # Detect DGX Spark: ARM64 + Blackwell GPU = DGX Spark
        # Also check for unified memory capability
        if IS_ARM64 and IS_BLACKWELL:
            IS_DGX_SPARK = True
            # DGX Spark has 128GB unified memory
            UNIFIED_MEMORY_GB = 128
            UNIFIED_MEMORY_AVAILABLE = True
            logger.info("DGX Spark configuration detected (ARM Grace + Blackwell GPU)")
            logger.info(f"Unified Memory: {UNIFIED_MEMORY_GB}GB available")
        elif IS_ARM64 and (IS_HOPPER or IS_AMPERE):
            # Grace Hopper or other ARM+NVIDIA configurations
            UNIFIED_MEMORY_AVAILABLE = True
            # Estimate unified memory from GPU memory (typically shared)
            UNIFIED_MEMORY_GB = int(GPU_MEMORY_GB) if GPU_MEMORY_GB > 0 else 0
            logger.info(f"ARM64 + NVIDIA GPU detected (unified memory may be available)")
except ImportError:
    pass
except Exception as e:
    logger.debug(f"PyTorch GPU detection failed: {e}")

# Try CuPy for GPU acceleration
try:
    import cupy as cp
    CUPY_AVAILABLE = True
    if not GPU_AVAILABLE:
        try:
            device = cp.cuda.Device(0)
            cc = device.compute_capability
            COMPUTE_CAPABILITY = (int(cc[0]), int(cc[1]))
            GPU_AVAILABLE = True
            if COMPUTE_CAPABILITY[0] >= 12:
                IS_BLACKWELL = True
            elif COMPUTE_CAPABILITY[0] >= 9:
                IS_HOPPER = True
            elif COMPUTE_CAPABILITY[0] >= 8:
                IS_AMPERE = True
            logger.info("CuPy GPU acceleration available")
        except:
            logger.info("CuPy installed but no GPU detected")
    else:
        logger.info("CuPy GPU acceleration available")
except ImportError:
    pass

# Try RAPIDS cuDF for GPU-accelerated DataFrames
try:
    import cudf
    CUDF_AVAILABLE = True
    logger.info("cuDF (RAPIDS) available for GPU-accelerated DataFrames")
except ImportError:
    pass

# Try RAPIDS cuML for GPU-accelerated machine learning
try:
    import cuml
    CUML_AVAILABLE = True
    logger.info("cuML (RAPIDS) available for GPU-accelerated ML")
except ImportError:
    pass


def get_gpu_info() -> Dict:
    """Get detailed GPU information for DGX Spark optimization"""
    return {
        'available': GPU_AVAILABLE,
        'name': GPU_NAME,
        'memory_gb': GPU_MEMORY_GB,
        'compute_capability': COMPUTE_CAPABILITY,
        'cuda_version': CUDA_VERSION,
        'is_blackwell': IS_BLACKWELL,
        'is_hopper': IS_HOPPER,
        'is_ampere': IS_AMPERE,
        'cupy_available': CUPY_AVAILABLE,
        'cudf_available': CUDF_AVAILABLE,
        'cuml_available': CUML_AVAILABLE,
        'unified_memory_available': UNIFIED_MEMORY_AVAILABLE,
        'unified_memory_gb': UNIFIED_MEMORY_GB,
        'architecture': ARCH,
        'is_arm64': IS_ARM64,
        'is_dgx_spark': IS_DGX_SPARK,
        'dgx_spark_specs': DGX_SPARK_SPECS if IS_DGX_SPARK else None
    }


def get_uma_allocatable_memory() -> Dict:
    """
    Get accurate allocatable memory on UMA (Unified Memory Architecture) systems.
    
    On DGX Spark and other UMA systems, cudaMemGetInfo may underreport available
    memory because it doesn't account for memory that can be reclaimed from the
    OS page cache and swap. This function provides a more accurate estimate.
    
    Based on: https://docs.nvidia.com/dgx/dgx-spark-porting-guide/optimization.html
    
    Returns:
        Dict with:
        - available_memory_gb: Memory available without swapping
        - available_with_swap_gb: Memory available with swapping
        - cuda_reported_gb: What cudaMemGetInfo reports (may be lower)
        - is_uma: Whether this is a UMA system
    """
    import os
    
    result = {
        'available_memory_gb': 0,
        'available_with_swap_gb': 0,
        'cuda_reported_gb': GPU_MEMORY_GB,
        'is_uma': IS_DGX_SPARK or (IS_ARM64 and GPU_AVAILABLE)
    }
    
    if not result['is_uma']:
        # On discrete GPU systems, cudaMemGetInfo is accurate
        result['available_memory_gb'] = GPU_MEMORY_GB
        result['available_with_swap_gb'] = GPU_MEMORY_GB
        return result
    
    try:
        # Read /proc/meminfo for accurate memory info on Linux
        if os.path.exists('/proc/meminfo'):
            meminfo = {}
            with open('/proc/meminfo', 'r') as f:
                for line in f:
                    parts = line.split(':')
                    if len(parts) == 2:
                        key = parts[0].strip()
                        value = parts[1].strip().split()[0]  # Get numeric part
                        meminfo[key] = int(value) / (1024 * 1024)  # Convert kB to GB
            
            # MemAvailable accounts for reclaimable memory
            available_gb = meminfo.get('MemAvailable', 0)
            free_swap_gb = meminfo.get('SwapFree', 0)
            
            result['available_memory_gb'] = round(available_gb, 1)
            result['available_with_swap_gb'] = round(available_gb + free_swap_gb, 1)
        else:
            # Fallback to unified memory value
            result['available_memory_gb'] = UNIFIED_MEMORY_GB
            result['available_with_swap_gb'] = UNIFIED_MEMORY_GB
    except Exception as e:
        logger.debug(f"Error reading memory info: {e}")
        result['available_memory_gb'] = UNIFIED_MEMORY_GB
        result['available_with_swap_gb'] = UNIFIED_MEMORY_GB
    
    return result


def get_optimal_workers(task_type: str = "io") -> int:
    """
    Determine optimal number of worker threads for DGX Spark.
    
    DGX Spark has hybrid architecture organized as two clusters:
    - Cluster 1: 5 P-cores (Cortex-X925) + 5 E-cores (Cortex-A725)
    - Cluster 2: 5 P-cores (Cortex-X925) + 5 E-cores (Cortex-A725)
    
    Based on: https://docs.nvidia.com/dgx/dgx-spark-porting-guide/optimization.html
    
    Args:
        task_type: "io" for I/O bound tasks (more threads), 
                   "compute" for CPU-bound (match P-cores),
                   "mixed" for balanced workloads
    
    Returns:
        Optimal number of worker threads
    """
    cpu_count = os.cpu_count() or 4
    
    if IS_DGX_SPARK or IS_ARM64:
        # DGX Spark specific optimization
        p_cores = DGX_SPARK_SPECS.get('p_cores', 10)
        e_cores = DGX_SPARK_SPECS.get('e_cores', 10)
        
        if task_type == "io":
            # I/O bound: use more threads, leverage both P and E cores
            return min(cpu_count * 2, 40)
        elif task_type == "compute":
            # CPU-intensive: focus on P-cores for max performance
            return p_cores
        else:  # mixed
            # Balance across all cores
            return cpu_count
    else:
        # Generic x86_64 optimization
        if task_type == "io":
            return min(cpu_count * 2, 32)
        else:
            return cpu_count


# Cache line size for DGX Spark (ARM64) - 64 bytes
# Used for memory alignment and avoiding false sharing between cores
CACHE_LINE_SIZE = 64

def get_optimal_batch_size(data_size: int, element_size: int = 8) -> int:
    """
    Calculate optimal batch size for processing, aligned to cache lines.
    
    On DGX Spark, cache lines are 64 bytes. Aligning batch boundaries
    to cache lines helps avoid false sharing between cores in different clusters.
    
    Based on: https://docs.nvidia.com/dgx/dgx-spark-porting-guide/optimization.html
    
    Args:
        data_size: Total number of elements to process
        element_size: Size of each element in bytes (default 8 for float64)
        
    Returns:
        Optimal batch size aligned to cache lines
    """
    # Elements per cache line
    elements_per_cache_line = CACHE_LINE_SIZE // element_size
    
    # Target batch size (aim for ~1000 elements minimum for efficiency)
    target_batch = max(1000, data_size // get_optimal_workers("compute"))
    
    # Round up to cache line boundary
    aligned_batch = ((target_batch + elements_per_cache_line - 1) 
                     // elements_per_cache_line * elements_per_cache_line)
    
    return aligned_batch


def process_csv_file(csv_path: Path) -> Optional[Dict]:
    """
    Process a single CSV file to extract price change data.
    Optimized for minimal I/O and memory usage.
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        Dict with symbol, latest price, and change data, or None if invalid
    """
    try:
        symbol = csv_path.stem
        
        if not symbol or len(symbol) > 5:
            return None
        if not (symbol.isalpha() or symbol.replace('.', '').replace('-', '').isalnum()):
            return None
        
        df = pd.read_csv(
            csv_path,
            usecols=['Date', 'Close'],
            parse_dates=['Date'],
            nrows=5
        )
        
        if len(df) < 2:
            return None
        
        df = df.sort_values('Date', ascending=False)
        latest_close = float(df.iloc[0]['Close'])
        prev_close = float(df.iloc[1]['Close'])
        
        if prev_close <= 0 or latest_close <= 0:
            return None
        
        if latest_close < 1.0:
            return None
        
        change = latest_close - prev_close
        change_pct = ((latest_close / prev_close) - 1) * 100
        
        if abs(change_pct) > 50:
            return None
        
        return {
            'Symbol': symbol,
            'Name': symbol,
            'Latest': latest_close,
            'Change': change,
            'Change %': change_pct
        }
    except Exception:
        return None


def parallel_process_nasdaq_files(
    csv_files: List[Path],
    max_workers: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None
) -> List[Dict]:
    """
    Process NASDAQ CSV files in parallel using ThreadPoolExecutor.
    Optimized for DGX Spark's hybrid CPU architecture.
    
    Args:
        csv_files: List of CSV file paths
        max_workers: Maximum number of worker threads (auto-detected if None)
        progress_callback: Optional callback(processed, total) for progress updates
        
    Returns:
        List of processed stock data dictionaries
    """
    if max_workers is None:
        max_workers = get_optimal_workers()
    
    results = []
    total = len(csv_files)
    processed = 0
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_file = {
            executor.submit(process_csv_file, csv_path): csv_path 
            for csv_path in csv_files
        }
        
        for future in as_completed(future_to_file):
            processed += 1
            
            if progress_callback and processed % 500 == 0:
                progress_callback(processed, total)
            
            result = future.result()
            if result is not None:
                results.append(result)
    
    return results


def calculate_top_movers_vectorized(
    data: List[Dict],
    n: int = 5
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """
    Calculate top gainers and losers using vectorized NumPy operations.
    
    Args:
        data: List of stock data dictionaries
        n: Number of top movers to return
        
    Returns:
        Tuple of (gainers_df, losers_df)
    """
    if not data:
        return None, None
    
    df = pd.DataFrame(data)
    
    change_pct = df['Change %'].values
    
    top_n_indices = np.argpartition(change_pct, -n)[-n:]
    top_n_indices = top_n_indices[np.argsort(change_pct[top_n_indices])[::-1]]
    
    bottom_n_indices = np.argpartition(change_pct, n)[:n]
    bottom_n_indices = bottom_n_indices[np.argsort(change_pct[bottom_n_indices])]
    
    gainers = df.iloc[top_n_indices][['Symbol', 'Name', 'Latest', 'Change', 'Change %']]
    losers = df.iloc[bottom_n_indices][['Symbol', 'Name', 'Latest', 'Change', 'Change %']]
    
    return gainers.reset_index(drop=True), losers.reset_index(drop=True)


def calculate_top_movers_gpu(
    data: List[Dict],
    n: int = 5
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """
    Calculate top gainers and losers using CuPy GPU acceleration.
    Falls back to CPU if GPU not available.
    
    Args:
        data: List of stock data dictionaries
        n: Number of top movers to return
        
    Returns:
        Tuple of (gainers_df, losers_df)
    """
    if not data:
        return None, None
    
    if not GPU_AVAILABLE or not CUPY_AVAILABLE:
        return calculate_top_movers_vectorized(data, n)
    
    try:
        import cupy as cp
        
        df = pd.DataFrame(data)
        
        change_pct = cp.asarray(df['Change %'].values)
        
        top_n_indices = cp.argpartition(change_pct, -n)[-n:]
        top_n_indices = top_n_indices[cp.argsort(change_pct[top_n_indices])[::-1]]
        
        bottom_n_indices = cp.argpartition(change_pct, n)[:n]
        bottom_n_indices = bottom_n_indices[cp.argsort(change_pct[bottom_n_indices])]
        
        top_n_indices_cpu = cp.asnumpy(top_n_indices)
        bottom_n_indices_cpu = cp.asnumpy(bottom_n_indices)
        
        gainers = df.iloc[top_n_indices_cpu][['Symbol', 'Name', 'Latest', 'Change', 'Change %']]
        losers = df.iloc[bottom_n_indices_cpu][['Symbol', 'Name', 'Latest', 'Change', 'Change %']]
        
        return gainers.reset_index(drop=True), losers.reset_index(drop=True)
        
    except Exception as e:
        logger.warning(f"GPU calculation failed, falling back to CPU: {e}")
        return calculate_top_movers_vectorized(data, n)


class NASDAQOptimizedProcessor:
    """
    Optimized NASDAQ data processor for DGX Spark GB10.
    Uses parallel I/O and optional GPU acceleration.
    
    Optimization strategy based on NVIDIA DGX Spark Porting Guide:
    - Parallel file I/O leveraging both P-cores and E-cores
    - Cache-line aligned batch processing to avoid false sharing
    - Optional GPU acceleration via CuPy/RAPIDS for compute operations
    """
    
    def __init__(self, use_gpu: bool = True, max_workers: Optional[int] = None):
        """
        Initialize the optimized processor.
        
        Args:
            use_gpu: Whether to use GPU acceleration when available
            max_workers: Maximum worker threads (auto-detected if None)
        """
        self.use_gpu = use_gpu and GPU_AVAILABLE
        # File I/O is I/O bound, so use more workers
        self.max_workers = max_workers or get_optimal_workers("io")
        self._last_process_time = None
        self._last_file_count = 0
    
    def get_top_movers(
        self,
        nasdaq_path: Path,
        n: int = 5,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """
        Calculate top gainers and losers from NASDAQ stocks.
        Uses parallel processing and optional GPU acceleration.
        
        Args:
            nasdaq_path: Path to NASDAQ data directory
            n: Number of top movers to return
            progress_callback: Optional progress callback
            
        Returns:
            Tuple of (gainers_df, losers_df)
        """
        import time
        start_time = time.time()
        
        csv_files = list(Path(nasdaq_path).glob("*.csv"))
        
        if not csv_files:
            return None, None
        
        self._last_file_count = len(csv_files)
        
        results = parallel_process_nasdaq_files(
            csv_files,
            max_workers=self.max_workers,
            progress_callback=progress_callback
        )
        
        if self.use_gpu:
            gainers, losers = calculate_top_movers_gpu(results, n)
        else:
            gainers, losers = calculate_top_movers_vectorized(results, n)
        
        self._last_process_time = time.time() - start_time
        
        return gainers, losers
    
    def get_stats(self) -> Dict:
        """Get processing statistics"""
        return {
            'gpu_available': GPU_AVAILABLE,
            'cupy_available': CUPY_AVAILABLE,
            'cudf_available': CUDF_AVAILABLE,
            'using_gpu': self.use_gpu,
            'max_workers': self.max_workers,
            'last_process_time_seconds': self._last_process_time,
            'last_file_count': self._last_file_count,
            'files_per_second': (
                self._last_file_count / self._last_process_time 
                if self._last_process_time and self._last_process_time > 0 
                else None
            )
        }


_processor_instance = None

def get_nasdaq_processor(use_gpu: bool = True) -> NASDAQOptimizedProcessor:
    """Get singleton NASDAQ processor instance"""
    global _processor_instance
    if _processor_instance is None:
        _processor_instance = NASDAQOptimizedProcessor(use_gpu=use_gpu)
    return _processor_instance


def get_optimization_summary() -> Dict:
    """
    Get a comprehensive summary of DGX Spark optimization status.
    
    Useful for diagnostics and verifying optimization configuration.
    Based on: https://docs.nvidia.com/dgx/dgx-spark-porting-guide/optimization.html
    
    Returns:
        Dict with optimization status and recommendations
    """
    uma_info = get_uma_allocatable_memory()
    gpu_info = get_gpu_info()
    
    summary = {
        'platform': {
            'architecture': ARCH,
            'is_dgx_spark': IS_DGX_SPARK,
            'is_arm64': IS_ARM64,
            'cpu_cores': os.cpu_count(),
        },
        'gpu': {
            'available': GPU_AVAILABLE,
            'name': GPU_NAME,
            'compute_capability': COMPUTE_CAPABILITY,
            'generation': 'Blackwell' if IS_BLACKWELL else 'Hopper' if IS_HOPPER else 'Ampere' if IS_AMPERE else 'Other',
            'cuda_version': CUDA_VERSION,
        },
        'memory': {
            'is_uma': uma_info['is_uma'],
            'available_gb': uma_info['available_memory_gb'],
            'available_with_swap_gb': uma_info['available_with_swap_gb'],
            'cuda_reported_gb': uma_info['cuda_reported_gb'],
        },
        'acceleration': {
            'cupy_available': CUPY_AVAILABLE,
            'cudf_available': CUDF_AVAILABLE,
            'cuml_available': CUML_AVAILABLE,
        },
        'optimization': {
            'io_workers': get_optimal_workers("io"),
            'compute_workers': get_optimal_workers("compute"),
            'cache_line_size': CACHE_LINE_SIZE,
        },
        'recommendations': []
    }
    
    # Add recommendations based on current state
    if IS_DGX_SPARK:
        if not CUPY_AVAILABLE:
            summary['recommendations'].append(
                "Install CuPy for GPU-accelerated numerical operations"
            )
        if not CUDF_AVAILABLE:
            summary['recommendations'].append(
                "Install RAPIDS cuDF for GPU-accelerated DataFrame operations"
            )
        if not CUML_AVAILABLE:
            summary['recommendations'].append(
                "Install RAPIDS cuML for GPU-accelerated machine learning"
            )
    elif IS_ARM64 and not IS_DGX_SPARK:
        summary['recommendations'].append(
            "ARM64 system detected - some DGX Spark optimizations active"
        )
    
    if uma_info['is_uma'] and uma_info['cuda_reported_gb'] < uma_info['available_memory_gb'] * 0.5:
        summary['recommendations'].append(
            f"UMA system: {uma_info['available_memory_gb']:.1f}GB available (CUDA reports {uma_info['cuda_reported_gb']:.1f}GB)"
        )
    
    return summary


def print_optimization_status():
    """Print a human-readable optimization status summary."""
    summary = get_optimization_summary()
    
    print("=" * 60)
    print("DGX Spark Optimization Status")
    print("=" * 60)
    
    print(f"\nPlatform: {summary['platform']['architecture'].upper()}")
    print(f"DGX Spark Detected: {'Yes' if summary['platform']['is_dgx_spark'] else 'No'}")
    print(f"CPU Cores: {summary['platform']['cpu_cores']}")
    
    print(f"\nGPU: {summary['gpu']['name'] or 'Not available'}")
    if summary['gpu']['available']:
        print(f"  Compute Capability: {summary['gpu']['compute_capability']}")
        print(f"  Generation: {summary['gpu']['generation']}")
        print(f"  CUDA Version: {summary['gpu']['cuda_version']}")
    
    print(f"\nMemory (UMA: {'Yes' if summary['memory']['is_uma'] else 'No'}):")
    print(f"  Available: {summary['memory']['available_gb']:.1f} GB")
    print(f"  With Swap: {summary['memory']['available_with_swap_gb']:.1f} GB")
    
    print(f"\nAcceleration Libraries:")
    print(f"  CuPy: {'Available' if summary['acceleration']['cupy_available'] else 'Not installed'}")
    print(f"  cuDF: {'Available' if summary['acceleration']['cudf_available'] else 'Not installed'}")
    print(f"  cuML: {'Available' if summary['acceleration']['cuml_available'] else 'Not installed'}")
    
    print(f"\nOptimal Workers:")
    print(f"  I/O Tasks: {summary['optimization']['io_workers']} threads")
    print(f"  Compute Tasks: {summary['optimization']['compute_workers']} threads")
    
    if summary['recommendations']:
        print("\nRecommendations:")
        for rec in summary['recommendations']:
            print(f"  - {rec}")
    
    print("=" * 60)
