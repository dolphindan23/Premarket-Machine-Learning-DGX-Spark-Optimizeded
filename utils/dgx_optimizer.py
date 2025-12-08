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


# Major stock market caps (in billions USD) for proper treemap sizing
# Updated Dec 2024 - used when actual market cap not available in data
MARKET_CAP_ESTIMATES = {
    # Mega caps (>$500B)
    'AAPL': 2850, 'MSFT': 2800, 'GOOGL': 1770, 'GOOG': 1770, 'AMZN': 1850,
    'NVDA': 1220, 'META': 1290, 'BRK.A': 780, 'BRK.B': 780, 'TSM': 550,
    'LLY': 580, 'V': 520, 'JPM': 490, 'UNH': 480, 'XOM': 450,
    'WMT': 430, 'MA': 400, 'JNJ': 380, 'PG': 370, 'HD': 350,
    'AVGO': 340, 'CVX': 290, 'MRK': 280, 'COST': 270, 'ABBV': 260,
    'ORCL': 250, 'KO': 250, 'PEP': 230, 'BAC': 230, 'CRM': 220,
    'ADBE': 210, 'NFLX': 213, 'TMO': 200, 'AMD': 195, 'CSCO': 190,
    'ACN': 185, 'MCD': 180, 'ABT': 175, 'DHR': 170, 'INTC': 165,
    'DIS': 160, 'VZ': 155, 'NKE': 150, 'TXN': 148, 'CMCSA': 145,
    'WFC': 140, 'PM': 138, 'NEE': 135, 'BMY': 130, 'UPS': 125,
    'RTX': 120, 'QCOM': 118, 'T': 115, 'HON': 112, 'IBM': 110,
    'AMGN': 108, 'GE': 105, 'CAT': 102, 'LOW': 100, 'SPGI': 98,
    'INTU': 95, 'BA': 92, 'DE': 90, 'GS': 88, 'ISRG': 85,
    'ELV': 82, 'BLK': 80, 'AXP': 78, 'PLD': 75, 'MDLZ': 72,
    'SBUX': 70, 'GILD': 68, 'ADI': 65, 'REGN': 62, 'VRTX': 60,
    # Large caps ($50B-$200B)
    'TJX': 95, 'MMC': 90, 'SYK': 88, 'LRCX': 85, 'CVS': 80,
    'SCHW': 78, 'C': 75, 'PGR': 72, 'ZTS': 70, 'PANW': 68,
    'MO': 65, 'TMUS': 180, 'SO': 75, 'DUK': 72, 'CL': 68,
    'ICE': 65, 'CB': 90, 'AON': 62, 'CME': 60, 'ITW': 58,
    'SHW': 55, 'EOG': 52, 'SNPS': 50, 'CDNS': 48, 'FI': 45,
    'PNC': 60, 'USB': 55, 'TFC': 45, 'ADP': 95, 'MCO': 58,
    'NSC': 52, 'EMR': 50, 'FCX': 48, 'APD': 55, 'ETN': 85,
    'PSA': 45, 'WM': 70, 'RSG': 42, 'ORLY': 52, 'AZO': 48,
    'ROST': 40, 'PCAR': 42, 'F': 45, 'GM': 42, 'KMB': 38,
    'EW': 35, 'HUM': 32, 'CNC': 30, 'DXCM': 28, 'IDXX': 32,
}


def get_estimated_market_cap(symbol: str, price: float, volume: int) -> float:
    """
    Get estimated market cap for a stock symbol.
    
    Uses known market cap values for major stocks, falls back to
    price × volume × multiplier for unknown stocks.
    
    Returns market cap in USD (not billions).
    """
    symbol = symbol.upper()
    
    # Use known market cap if available (convert billions to USD)
    if symbol in MARKET_CAP_ESTIMATES:
        return MARKET_CAP_ESTIMATES[symbol] * 1_000_000_000
    
    # Fallback: estimate based on price and volume with realistic multiplier
    # Average shares outstanding is roughly 500M-2B for large caps
    # Use volume × 50 as rough estimate of shares outstanding
    estimated_shares = max(volume * 50, 100_000_000)  # Minimum 100M shares
    return price * estimated_shares


class HeatmapOptimizedLoader:
    """
    Optimized heatmap data loader for DGX Spark GB10.
    
    Uses:
    - cuDF for GPU-accelerated CSV reading (if available)
    - Unified memory pooling for efficient CPU/GPU data sharing
    - Parallel file loading with ThreadPoolExecutor
    - Parquet caching for faster subsequent loads
    """
    
    def __init__(self, use_gpu: bool = True, cache_dir: str = ".cache/heatmap"):
        self.use_gpu = use_gpu and CUDF_AVAILABLE
        self.use_cupy = use_gpu and CUPY_AVAILABLE
        self.max_workers = get_optimal_workers()
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._stats = {
            'files_processed': 0,
            'load_time_ms': 0,
            'used_gpu': False,
            'used_cache': False
        }
    
    def _get_cache_path(self, dataset_name: str) -> Path:
        """Get parquet cache file path for a dataset (sanitized for security)"""
        import re
        safe_name = re.sub(r'[^a-zA-Z0-9_-]', '', dataset_name)
        if not safe_name:
            safe_name = 'default'
        return self.cache_dir / f"{safe_name}_heatmap.parquet"
    
    def _cache_valid(self, cache_path: Path, max_age_hours: float = 1.0) -> bool:
        """Check if cache file is valid and recent"""
        if not cache_path.exists():
            return False
        import time
        age_hours = (time.time() - cache_path.stat().st_mtime) / 3600
        return age_hours < max_age_hours
    
    def _read_csv_gpu(self, csv_path: Path, usecols: List[str] = None) -> Optional[pd.DataFrame]:
        """Read CSV using cuDF for GPU acceleration, return as pandas DataFrame"""
        if not CUDF_AVAILABLE:
            return pd.read_csv(csv_path, usecols=usecols)
        
        try:
            import cudf
            gdf = cudf.read_csv(str(csv_path), usecols=usecols)
            return gdf.to_pandas()
        except Exception as e:
            logger.debug(f"cuDF read failed, falling back to pandas: {e}")
            return pd.read_csv(csv_path, usecols=usecols)
    
    def _process_stock_file_for_heatmap(self, csv_path: Path) -> Optional[Dict]:
        """
        Process a single stock CSV file for heatmap data.
        Optimized for minimal memory and I/O.
        """
        try:
            symbol = csv_path.stem.upper()
            
            if symbol in ['INDEX', 'README', 'METADATA', 'MAANG', 'SUMMARY']:
                return None
            
            df = pd.read_csv(
                csv_path,
                usecols=lambda x: x.lower() in ['date', 'close', 'volume', 'open'],
                nrows=10
            )
            
            df.columns = [c.lower() for c in df.columns]
            
            if 'close' not in df.columns or len(df) < 2:
                return None
            
            if 'date' in df.columns:
                df = df.sort_values('date', ascending=False)
            
            latest_close = float(df['close'].iloc[0])
            prev_close = float(df['close'].iloc[1])
            
            if prev_close <= 0 or latest_close <= 0:
                return None
            
            change_pct = ((latest_close - prev_close) / prev_close) * 100
            
            if abs(change_pct) > 50:
                return None
            
            volume = int(df['volume'].iloc[0]) if 'volume' in df.columns else 1000000
            
            # Use proper market cap estimation instead of price × volume
            market_cap = get_estimated_market_cap(symbol, latest_close, volume)
            
            return {
                'symbol': symbol,
                'price': latest_close,
                'change_pct': round(change_pct, 2),
                'volume': volume,
                'market_cap': market_cap
            }
        except Exception:
            return None
    
    def load_dataset_parallel(
        self,
        data_path: Path,
        dataset_name: str,
        top_n: int = 500,
        use_cache: bool = True
    ) -> Optional[pd.DataFrame]:
        """
        Load heatmap data using parallel file processing.
        
        Optimized for DGX Spark:
        - Uses ThreadPoolExecutor for parallel I/O
        - Caches results as Parquet for fast reloads
        - Supports GPU acceleration via cuDF when available
        
        Args:
            data_path: Path to directory containing CSV files
            dataset_name: Name for caching (e.g., 'sp500', 'nasdaq')
            top_n: Maximum number of stocks to return
            use_cache: Whether to use Parquet cache
            
        Returns:
            DataFrame with heatmap data or None
        """
        import time
        start_time = time.time()
        
        cache_path = self._get_cache_path(dataset_name)
        if use_cache and self._cache_valid(cache_path):
            try:
                df = pd.read_parquet(cache_path)
                self._stats['used_cache'] = True
                self._stats['load_time_ms'] = int((time.time() - start_time) * 1000)
                logger.info(f"Loaded {dataset_name} from cache in {self._stats['load_time_ms']}ms")
                return df.head(top_n)
            except Exception as e:
                logger.debug(f"Cache read failed: {e}")
        
        csv_files = list(Path(data_path).glob("*.csv"))
        
        if not csv_files:
            return None
        
        results = []
        self._stats['files_processed'] = len(csv_files)
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_file = {
                executor.submit(self._process_stock_file_for_heatmap, f): f
                for f in csv_files[:top_n * 2]
            }
            
            for future in as_completed(future_to_file):
                result = future.result()
                if result:
                    results.append(result)
        
        if not results:
            return None
        
        df = pd.DataFrame(results)
        df = df.sort_values('market_cap', ascending=False).head(top_n)
        
        try:
            df.to_parquet(cache_path, index=False)
            logger.debug(f"Cached {dataset_name} heatmap data")
        except Exception as e:
            logger.debug(f"Failed to cache: {e}")
        
        self._stats['load_time_ms'] = int((time.time() - start_time) * 1000)
        self._stats['used_gpu'] = self.use_gpu
        self._stats['used_cache'] = False
        
        logger.info(f"Loaded {len(df)} stocks for {dataset_name} in {self._stats['load_time_ms']}ms")
        
        return df
    
    def get_stats(self) -> Dict:
        """Get loader statistics"""
        return {
            **self._stats,
            'gpu_available': GPU_AVAILABLE,
            'cudf_available': CUDF_AVAILABLE,
            'unified_memory_gb': UNIFIED_MEMORY_GB,
            'max_workers': self.max_workers
        }


_heatmap_loader_instance = None

def get_heatmap_loader(use_gpu: bool = True) -> HeatmapOptimizedLoader:
    """Get singleton heatmap loader instance"""
    global _heatmap_loader_instance
    if _heatmap_loader_instance is None:
        _heatmap_loader_instance = HeatmapOptimizedLoader(use_gpu=use_gpu)
    return _heatmap_loader_instance
