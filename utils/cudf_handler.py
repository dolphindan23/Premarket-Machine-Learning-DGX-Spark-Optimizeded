"""
Hybrid cuDF Preprocessing Handler
GPU-accelerated DataFrame operations with zero-copy device array handoff.
Falls back to pandas when cuDF is unavailable.
"""

import os
import traceback
from typing import Optional, Tuple, Any, Union
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

USE_CUDF = os.environ.get('USE_CUDF', '0') == '1'
COPY_DETECT = os.environ.get('COPY_DETECT', '0') == '1'
CUDF_MIN_ROWS = int(os.environ.get('CUDF_MIN_ROWS', 10000))

_cudf_available = False
_cupy_available = False

try:
    import cudf
    _cudf_available = True
    logger.info("cuDF available")
except ImportError:
    cudf = None
    logger.debug("cuDF not available, using pandas")

try:
    import cupy as cp
    _cupy_available = True
    logger.info("CuPy available")
except ImportError:
    cp = None
    logger.debug("CuPy not available")


def is_cudf_enabled() -> bool:
    return USE_CUDF and _cudf_available


def is_cupy_available() -> bool:
    return _cupy_available


def get_backend_info() -> dict:
    return {
        'cudf_enabled': is_cudf_enabled(),
        'cudf_available': _cudf_available,
        'cupy_available': _cupy_available,
        'min_rows_threshold': CUDF_MIN_ROWS,
        'copy_detect_enabled': COPY_DETECT
    }


def _log_copy_detected(operation: str):
    if COPY_DETECT:
        stack = ''.join(traceback.format_stack()[:-1])
        logger.warning(f"COPY DETECTED during {operation}:\n{stack}")


def pandas_to_cudf(df: pd.DataFrame) -> Any:
    if not is_cudf_enabled():
        return df
    
    if len(df) < CUDF_MIN_ROWS:
        logger.debug(f"DataFrame too small for cuDF ({len(df)} < {CUDF_MIN_ROWS})")
        return df
    
    try:
        gdf = cudf.DataFrame.from_pandas(df)
        logger.debug(f"Converted pandas to cuDF: {len(df)} rows")
        return gdf
    except Exception as e:
        logger.warning(f"Failed to convert to cuDF: {e}")
        return df


def cudf_to_pandas(gdf: Any) -> pd.DataFrame:
    if isinstance(gdf, pd.DataFrame):
        return gdf
    
    if is_cudf_enabled() and hasattr(gdf, 'to_pandas'):
        _log_copy_detected("cudf_to_pandas")
        return gdf.to_pandas()
    
    return gdf


def load_parquet_gpu(file_path: str) -> Any:
    if not is_cudf_enabled():
        return pd.read_parquet(file_path)
    
    try:
        gdf = cudf.read_parquet(file_path)
        logger.debug(f"Loaded Parquet with cuDF: {file_path}")
        return gdf
    except Exception as e:
        logger.warning(f"cuDF Parquet load failed, falling back to pandas: {e}")
        return pd.read_parquet(file_path)


def to_device_array(series_or_array: Any) -> Any:
    if not _cupy_available:
        if hasattr(series_or_array, 'values'):
            return series_or_array.values
        return np.asarray(series_or_array)
    
    if is_cudf_enabled() and hasattr(series_or_array, '__cuda_array_interface__'):
        arr = cp.asarray(series_or_array)
        logger.debug("Zero-copy cuDF series to CuPy array")
        return arr
    
    if hasattr(series_or_array, 'to_cupy'):
        arr = series_or_array.to_cupy()
        logger.debug("Direct to_cupy() conversion")
        return arr
    
    if hasattr(series_or_array, '_column'):
        try:
            arr = cp.asarray(series_or_array._column.data_array_view(mode='read'))
            logger.debug("Zero-copy via cuDF column view")
            return arr
        except Exception:
            pass
    
    _log_copy_detected("to_device_array fallback")
    if hasattr(series_or_array, 'values'):
        return cp.asarray(series_or_array.values)
    return cp.asarray(series_or_array)


def to_numpy_array(arr: Any) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    
    if _cupy_available and hasattr(arr, 'get'):
        _log_copy_detected("cupy_to_numpy")
        return arr.get()
    
    if hasattr(arr, 'to_numpy'):
        _log_copy_detected("to_numpy")
        return arr.to_numpy()
    
    if hasattr(arr, 'values'):
        return arr.values
    
    return np.asarray(arr)


def dataframe_to_device_arrays(df: Any, columns: list) -> dict:
    arrays = {}
    for col in columns:
        if col in df.columns:
            arrays[col] = to_device_array(df[col])
    return arrays


def device_arrays_to_numpy(arrays: dict) -> dict:
    return {k: to_numpy_array(v) for k, v in arrays.items()}


class HybridDataFrame:
    def __init__(self, df: Union[pd.DataFrame, Any]):
        self._is_gpu = is_cudf_enabled() and hasattr(df, '__cuda_array_interface__')
        if isinstance(df, pd.DataFrame) and is_cudf_enabled() and len(df) >= CUDF_MIN_ROWS:
            self._df = pandas_to_cudf(df)
            self._is_gpu = True
        else:
            self._df = df
            self._is_gpu = is_cudf_enabled() and not isinstance(df, pd.DataFrame)
    
    @property
    def is_gpu(self) -> bool:
        return self._is_gpu
    
    @property
    def df(self) -> Any:
        return self._df
    
    def to_pandas(self) -> pd.DataFrame:
        return cudf_to_pandas(self._df)
    
    def to_device_arrays(self, columns: list) -> dict:
        return dataframe_to_device_arrays(self._df, columns)
    
    def to_numpy_arrays(self, columns: list) -> dict:
        arrays = self.to_device_arrays(columns)
        return device_arrays_to_numpy(arrays)
    
    def __len__(self) -> int:
        return len(self._df)
    
    def __getitem__(self, key):
        return self._df[key]
    
    @property
    def columns(self):
        return self._df.columns
    
    @property
    def index(self):
        return self._df.index


def compute_rolling_gpu(series: Any, window: int, func: str = 'mean') -> Any:
    if not is_cudf_enabled() or not hasattr(series, 'rolling'):
        if hasattr(series, 'rolling'):
            roller = series.rolling(window=window)
            return getattr(roller, func)()
        return series
    
    try:
        roller = series.rolling(window=window)
        return getattr(roller, func)()
    except Exception as e:
        logger.warning(f"cuDF rolling failed: {e}")
        if hasattr(series, 'to_pandas'):
            pdf = series.to_pandas()
            result = getattr(pdf.rolling(window=window), func)()
            return pandas_to_cudf(result.to_frame()).iloc[:, 0] if is_cudf_enabled() else result
        return series


def compute_ewm_gpu(series: Any, span: int) -> Any:
    if not is_cudf_enabled():
        if hasattr(series, 'ewm'):
            return series.ewm(span=span).mean()
        return series
    
    try:
        return series.ewm(span=span).mean()
    except Exception as e:
        logger.warning(f"cuDF EWM failed: {e}")
        if hasattr(series, 'to_pandas'):
            pdf = series.to_pandas()
            result = pdf.ewm(span=span).mean()
            return pandas_to_cudf(result.to_frame()).iloc[:, 0] if is_cudf_enabled() else result
        return series


def merge_gpu(left: Any, right: Any, **kwargs) -> Any:
    if not is_cudf_enabled():
        return pd.merge(left, right, **kwargs)
    
    try:
        return cudf.merge(left, right, **kwargs)
    except Exception as e:
        logger.warning(f"cuDF merge failed: {e}")
        left_pd = cudf_to_pandas(left) if hasattr(left, 'to_pandas') else left
        right_pd = cudf_to_pandas(right) if hasattr(right, 'to_pandas') else right
        return pd.merge(left_pd, right_pd, **kwargs)


def concat_gpu(dfs: list, **kwargs) -> Any:
    if not is_cudf_enabled():
        return pd.concat(dfs, **kwargs)
    
    try:
        return cudf.concat(dfs, **kwargs)
    except Exception as e:
        logger.warning(f"cuDF concat failed: {e}")
        pandas_dfs = [cudf_to_pandas(df) if hasattr(df, 'to_pandas') else df for df in dfs]
        return pd.concat(pandas_dfs, **kwargs)
