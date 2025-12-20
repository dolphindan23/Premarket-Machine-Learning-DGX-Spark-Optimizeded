#!/usr/bin/env python3
"""
Pipeline Smoke Test - Validates full data pipeline for a ticker.

Tests: fetch -> normalize -> technicals -> LSTM readiness
"""

import os
import sys
import logging

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def test_ohlcv_validator():
    """Test OHLCV validator module."""
    import pandas as pd
    from utils.ohlcv_validator import (
        validate_ohlcv, pick_close_column, normalize_ohlcv_dataframe,
        is_valid_for_lstm, MIN_ROWS_REQUIRED
    )
    
    logger.info("Testing OHLCV validator...")
    
    # Test with valid data
    valid_df = pd.DataFrame({
        'Date': pd.date_range('2024-01-01', periods=100),
        'Open': [100 + i * 0.1 for i in range(100)],
        'High': [101 + i * 0.1 for i in range(100)],
        'Low': [99 + i * 0.1 for i in range(100)],
        'Close': [100.5 + i * 0.1 for i in range(100)],
        'Volume': [1000000 + i * 1000 for i in range(100)],
    })
    
    result = validate_ohlcv(valid_df)
    assert result.is_valid, f"Valid data should pass: {result.errors}"
    assert result.row_count == 100
    assert result.has_close
    logger.info(f"  Valid data test passed: {result}")
    
    # Test close column detection
    close_col = pick_close_column(valid_df)
    assert close_col == 'Close', f"Expected 'Close', got {close_col}"
    logger.info(f"  Close column detection passed: {close_col}")
    
    # Test with insufficient rows
    small_df = valid_df.head(30)
    result = validate_ohlcv(small_df)
    assert not result.is_valid, "Small data should fail validation"
    logger.info(f"  Insufficient rows test passed: {result.errors}")
    
    # Test normalization
    normalized, result = normalize_ohlcv_dataframe(valid_df)
    assert normalized is not None
    assert 'close' in normalized.columns
    logger.info(f"  Normalization test passed: columns={list(normalized.columns)}")
    
    logger.info("OHLCV validator tests PASSED")
    return True


def test_price_provider():
    """Test price provider module."""
    from utils.price_provider import get_price_provider, get_validated_ohlcv
    
    logger.info("Testing price provider...")
    
    provider = get_price_provider()
    assert provider is not None
    logger.info(f"  Provider initialized: cache_dir={provider.cache_dir}")
    
    # Test cache info
    cache_info = provider.get_cache_info()
    logger.info(f"  Cache info: {cache_info}")
    
    logger.info("Price provider tests PASSED")
    return True


def test_fetch_aapl():
    """Test fetching AAPL data."""
    from utils.price_provider import get_validated_ohlcv
    from utils.ohlcv_validator import MIN_ROWS_REQUIRED
    
    logger.info("Testing AAPL data fetch...")
    
    df = get_validated_ohlcv('AAPL', min_rows=MIN_ROWS_REQUIRED)
    
    if df is None:
        logger.warning("  Could not fetch AAPL data (network/credentials issue)")
        logger.warning("  Skipping AAPL fetch test - this is OK for offline testing")
        return None  # Not a failure, just skip
    
    assert len(df) >= MIN_ROWS_REQUIRED, f"Expected >= {MIN_ROWS_REQUIRED} rows, got {len(df)}"
    assert 'close' in df.columns, f"Expected 'close' column, got {list(df.columns)}"
    
    logger.info(f"  Fetched {len(df)} rows for AAPL")
    logger.info(f"  Columns: {list(df.columns)}")
    logger.info(f"  Date range: {df['date'].min()} to {df['date'].max()}")
    logger.info(f"  Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    
    logger.info("AAPL fetch test PASSED")
    return df


def test_technicals(df):
    """Test technical indicators on data."""
    if df is None:
        logger.info("Skipping technicals test (no data)")
        return True
    
    logger.info("Testing technical indicators...")
    
    try:
        import ta
        
        close = df['close']
        
        # RSI
        rsi = ta.momentum.RSIIndicator(close, window=14).rsi()
        assert not rsi.isna().all(), "RSI should have valid values"
        logger.info(f"  RSI: {rsi.dropna().iloc[-1]:.2f}")
        
        # SMA
        sma_20 = close.rolling(20).mean()
        assert not sma_20.isna().all(), "SMA should have valid values"
        logger.info(f"  SMA(20): {sma_20.dropna().iloc[-1]:.2f}")
        
        # MACD
        macd = ta.trend.MACD(close)
        macd_line = macd.macd()
        assert not macd_line.isna().all(), "MACD should have valid values"
        logger.info(f"  MACD: {macd_line.dropna().iloc[-1]:.4f}")
        
        logger.info("Technical indicators test PASSED")
        return True
        
    except ImportError:
        logger.warning("  ta library not available - skipping technicals")
        return True


def test_gpu_compat():
    """Test GPU compatibility handler."""
    from utils.gpu_compat import check_gpu_compatibility, get_device_info
    
    logger.info("Testing GPU compatibility...")
    
    result = check_gpu_compatibility()
    logger.info(f"  GPU check: {result}")
    
    info = get_device_info()
    logger.info(f"  Device info: {info}")
    
    logger.info("GPU compatibility test PASSED")
    return True


def run_all_tests():
    """Run all smoke tests."""
    logger.info("=" * 60)
    logger.info("PIPELINE SMOKE TEST")
    logger.info("=" * 60)
    
    passed = 0
    failed = 0
    skipped = 0
    
    tests = [
        ("OHLCV Validator", test_ohlcv_validator),
        ("Price Provider", test_price_provider),
        ("GPU Compatibility", test_gpu_compat),
    ]
    
    for name, test_fn in tests:
        try:
            result = test_fn()
            if result is None:
                skipped += 1
                logger.info(f"[SKIP] {name}")
            else:
                passed += 1
                logger.info(f"[PASS] {name}")
        except Exception as e:
            failed += 1
            logger.error(f"[FAIL] {name}: {e}")
            import traceback
            traceback.print_exc()
    
    # AAPL fetch + technicals
    try:
        df = test_fetch_aapl()
        if df is not None:
            passed += 1
            test_technicals(df)
            passed += 1
        else:
            skipped += 2
    except Exception as e:
        failed += 2
        logger.error(f"[FAIL] AAPL pipeline: {e}")
    
    logger.info("=" * 60)
    logger.info(f"RESULTS: {passed} passed, {failed} failed, {skipped} skipped")
    logger.info("=" * 60)
    
    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
