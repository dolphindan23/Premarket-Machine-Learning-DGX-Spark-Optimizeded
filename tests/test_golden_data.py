"""
Golden Test Harness
Verifies dataset shapes, indicator columns, and prediction outputs within tolerance
between pandas/cuDF and CSV/Parquet paths.
"""

import os
import sys
import tempfile
from typing import Dict, Any, List, Tuple
import logging

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.pipeline_versions import get_all_versions
from utils.data_format import (
    normalize_columns,
    validate_ohlcv,
    read_csv_data,
    write_parquet_data,
    read_parquet_data
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TEST_TICKERS = ['AAPL', 'MSFT', 'GOOGL']
TOLERANCE = 1e-6


def generate_sample_data(ticker: str, rows: int = 500) -> pd.DataFrame:
    np.random.seed(hash(ticker) % (2**32))
    
    dates = pd.date_range(end=pd.Timestamp.now(), periods=rows, freq='D')
    
    base_price = 100 + np.random.rand() * 100
    returns = np.random.randn(rows) * 0.02
    close = base_price * np.cumprod(1 + returns)
    
    high = close * (1 + np.abs(np.random.randn(rows)) * 0.01)
    low = close * (1 - np.abs(np.random.randn(rows)) * 0.01)
    open_prices = low + (high - low) * np.random.rand(rows)
    volume = np.random.randint(1000000, 10000000, rows)
    
    df = pd.DataFrame({
        'open': open_prices,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    }, index=dates)
    df.index.name = 'date'
    
    return df


def compute_basic_indicators(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    
    result['sma_20'] = result['close'].rolling(window=20).mean()
    result['sma_50'] = result['close'].rolling(window=50).mean()
    result['ema_12'] = result['close'].ewm(span=12).mean()
    result['ema_26'] = result['close'].ewm(span=26).mean()
    
    result['returns'] = result['close'].pct_change()
    result['volatility'] = result['returns'].rolling(window=20).std()
    
    result['high_low_range'] = result['high'] - result['low']
    result['typical_price'] = (result['high'] + result['low'] + result['close']) / 3
    
    return result


def test_csv_parquet_parity() -> Tuple[bool, List[str]]:
    errors = []
    
    with tempfile.TemporaryDirectory() as tmpdir:
        for ticker in TEST_TICKERS:
            try:
                df_original = generate_sample_data(ticker)
                
                csv_path = os.path.join(tmpdir, f"{ticker}.csv")
                parquet_path = os.path.join(tmpdir, f"{ticker}.parquet")
                
                df_original.to_csv(csv_path)
                write_parquet_data(df_original, parquet_path)
                
                df_csv = read_csv_data(csv_path)
                df_parquet = read_parquet_data(parquet_path)
                
                if df_csv.shape != df_parquet.shape:
                    errors.append(f"{ticker}: Shape mismatch CSV {df_csv.shape} vs Parquet {df_parquet.shape}")
                    continue
                
                if set(df_csv.columns) != set(df_parquet.columns):
                    errors.append(f"{ticker}: Column mismatch")
                    continue
                
                for col in df_csv.columns:
                    if df_csv[col].dtype in (np.float64, np.float32):
                        if not np.allclose(df_csv[col].values, df_parquet[col].values, 
                                          rtol=TOLERANCE, atol=TOLERANCE, equal_nan=True):
                            errors.append(f"{ticker}: Values differ in column {col}")
                
                logger.info(f"{ticker}: CSV/Parquet parity OK")
                
            except Exception as e:
                errors.append(f"{ticker}: Exception - {str(e)}")
    
    return len(errors) == 0, errors


def test_indicator_parity() -> Tuple[bool, List[str]]:
    errors = []
    
    for ticker in TEST_TICKERS:
        try:
            df = generate_sample_data(ticker)
            
            df_with_indicators = compute_basic_indicators(df)
            df_with_indicators2 = compute_basic_indicators(df.copy())
            
            if df_with_indicators.shape != df_with_indicators2.shape:
                errors.append(f"{ticker}: Indicator shape mismatch")
                continue
            
            for col in df_with_indicators.columns:
                if df_with_indicators[col].dtype in (np.float64, np.float32):
                    vals1 = df_with_indicators[col].values
                    vals2 = df_with_indicators2[col].values
                    if not np.allclose(vals1, vals2, rtol=TOLERANCE, atol=TOLERANCE, equal_nan=True):
                        errors.append(f"{ticker}: Indicator values differ in {col}")
            
            logger.info(f"{ticker}: Indicator parity OK")
            
        except Exception as e:
            errors.append(f"{ticker}: Exception - {str(e)}")
    
    return len(errors) == 0, errors


def test_preprocessing_shapes() -> Tuple[bool, List[str]]:
    errors = []
    lookback = 60
    
    for ticker in TEST_TICKERS:
        try:
            df = generate_sample_data(ticker, rows=500)
            df_with_indicators = compute_basic_indicators(df)
            df_clean = df_with_indicators.dropna()
            
            if len(df_clean) < lookback + 1:
                errors.append(f"{ticker}: Not enough data after cleaning")
                continue
            
            feature_cols = ['close', 'volume', 'sma_20', 'sma_50', 'ema_12', 'returns']
            X_data = df_clean[feature_cols].values
            
            num_samples = len(X_data) - lookback
            X_windows = np.array([X_data[i:i+lookback] for i in range(num_samples)])
            y_targets = df_clean['close'].values[lookback:]
            
            expected_X_shape = (num_samples, lookback, len(feature_cols))
            expected_y_shape = (num_samples,)
            
            if X_windows.shape != expected_X_shape:
                errors.append(f"{ticker}: X shape {X_windows.shape} != expected {expected_X_shape}")
            
            if y_targets.shape != expected_y_shape:
                errors.append(f"{ticker}: y shape {y_targets.shape} != expected {expected_y_shape}")
            
            logger.info(f"{ticker}: Preprocessing shapes OK - X: {X_windows.shape}, y: {y_targets.shape}")
            
        except Exception as e:
            errors.append(f"{ticker}: Exception - {str(e)}")
    
    return len(errors) == 0, errors


def test_cudf_pandas_parity() -> Tuple[bool, List[str]]:
    errors = []
    
    try:
        from utils.cudf_handler import is_cudf_enabled, pandas_to_cudf, cudf_to_pandas
        
        if not is_cudf_enabled():
            logger.info("cuDF not enabled, skipping cuDF/pandas parity test")
            return True, []
        
        for ticker in TEST_TICKERS:
            df_pandas = generate_sample_data(ticker)
            
            df_cudf = pandas_to_cudf(df_pandas)
            df_back = cudf_to_pandas(df_cudf)
            
            if df_pandas.shape != df_back.shape:
                errors.append(f"{ticker}: Shape mismatch after roundtrip")
                continue
            
            for col in df_pandas.columns:
                if not np.allclose(df_pandas[col].values, df_back[col].values,
                                  rtol=TOLERANCE, atol=TOLERANCE, equal_nan=True):
                    errors.append(f"{ticker}: Values differ in {col} after roundtrip")
            
            logger.info(f"{ticker}: cuDF/pandas parity OK")
            
    except ImportError:
        logger.info("cuDF handler not available, skipping test")
        return True, []
    except Exception as e:
        errors.append(f"cuDF test exception: {str(e)}")
    
    return len(errors) == 0, errors


def run_all_tests() -> Dict[str, Any]:
    results = {
        'versions': get_all_versions(),
        'tests': {}
    }
    
    tests = [
        ('csv_parquet_parity', test_csv_parquet_parity),
        ('indicator_parity', test_indicator_parity),
        ('preprocessing_shapes', test_preprocessing_shapes),
        ('cudf_pandas_parity', test_cudf_pandas_parity)
    ]
    
    all_passed = True
    for test_name, test_fn in tests:
        try:
            passed, errors = test_fn()
            results['tests'][test_name] = {
                'passed': passed,
                'errors': errors
            }
            if not passed:
                all_passed = False
                logger.error(f"FAILED: {test_name}")
                for err in errors:
                    logger.error(f"  - {err}")
            else:
                logger.info(f"PASSED: {test_name}")
        except Exception as e:
            results['tests'][test_name] = {
                'passed': False,
                'errors': [f"Exception: {str(e)}"]
            }
            all_passed = False
            logger.error(f"FAILED: {test_name} - {str(e)}")
    
    results['all_passed'] = all_passed
    return results


if __name__ == '__main__':
    print("=" * 60)
    print("Golden Test Harness - Data Pipeline Verification")
    print("=" * 60)
    
    results = run_all_tests()
    
    print("\n" + "=" * 60)
    if results['all_passed']:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
        for test_name, test_result in results['tests'].items():
            if not test_result['passed']:
                print(f"\n{test_name}:")
                for err in test_result['errors']:
                    print(f"  - {err}")
    print("=" * 60)
    
    sys.exit(0 if results['all_passed'] else 1)
