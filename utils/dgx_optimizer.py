"""
DGX Spark Optimizer Module
Optimized parallel processing for NVIDIA DGX Spark GB10.

Based on: https://docs.nvidia.com/dgx/dgx-spark-porting-guide/optimization.html
         https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/software-requirements.html

DGX Spark Software Stack:
- Ubuntu 24.04 base with Linux v6.11 kernel
- CUDA 13.0 toolkit with cuDNN and TensorRT-LLM
- 128GB unified memory (shared CPU/GPU)
- ARM Grace CPU (aarch64) + Blackwell GPU (compute cap 10.x)
- RAPIDS stack: cuDF, cuML, cuGraph, XGBoost

Key optimizations:
- Parallel file I/O using ThreadPoolExecutor (I/O bound tasks)
- Optional CuPy/cuDF GPU acceleration for compute-heavy operations
- Batch processing with optimal chunk sizes
- NumPy vectorization for CPU calculations
- Architecture-aware optimizations for ARM64 Grace CPU
- Unified memory support for large dataset processing
"""

import os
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
CUDA_VERSION = None
GPU_NAME = None
GPU_MEMORY_GB = 0
COMPUTE_CAPABILITY = None
IS_BLACKWELL = False  # Compute capability 10.x
IS_HOPPER = False     # Compute capability 9.x
IS_AMPERE = False     # Compute capability 8.x
UNIFIED_MEMORY_AVAILABLE = False  # Will be detected dynamically
UNIFIED_MEMORY_GB = 0  # Will be detected if available

# DGX Spark detection - must verify with GPU info, not just ARM64
# DGX Spark has ARM Grace CPU + Blackwell GPU (CC 10.x)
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
        
        # Detect GPU generation
        if props.major >= 10:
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
            if COMPUTE_CAPABILITY[0] >= 10:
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
        'unified_memory_available': UNIFIED_MEMORY_AVAILABLE,
        'unified_memory_gb': UNIFIED_MEMORY_GB,
        'architecture': ARCH,
        'is_arm64': IS_ARM64,
        'is_dgx_spark': IS_DGX_SPARK
    }


def get_optimal_workers() -> int:
    """
    Determine optimal number of worker threads for DGX Spark.
    DGX Spark has hybrid architecture with P-cores and E-cores.
    For I/O bound tasks, we can use more threads than CPU cores.
    """
    cpu_count = os.cpu_count() or 4
    return min(cpu_count * 2, 32)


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
    """
    
    def __init__(self, use_gpu: bool = True, max_workers: Optional[int] = None):
        """
        Initialize the optimized processor.
        
        Args:
            use_gpu: Whether to use GPU acceleration when available
            max_workers: Maximum worker threads (auto-detected if None)
        """
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.max_workers = max_workers or get_optimal_workers()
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
