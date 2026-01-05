#!/usr/bin/env python3
"""
Smoke test for PyTorch worker container.

Validates:
1. PyTorch is available with CUDA
2. TensorFlow is NOT available (prevents misrouting)
3. XGBoost works
4. Required packages are installed

Run inside the torch container to verify setup.
"""

import sys

def check_pytorch():
    """Verify PyTorch with CUDA support."""
    print("[1/4] Checking PyTorch...")
    try:
        import torch
        print(f"  PyTorch version: {torch.__version__}")
        
        if not torch.cuda.is_available():
            print("  FAIL: CUDA not available!")
            return False
        
        gpu_count = torch.cuda.device_count()
        print(f"  CUDA available: Yes, {gpu_count} GPU(s)")
        
        for i in range(gpu_count):
            print(f"    GPU {i}: {torch.cuda.get_device_name(i)}")
        
        x = torch.zeros(1).cuda()
        print(f"  CUDA tensor test: {x.device}")
        print("  PASS")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        return False


def check_no_tensorflow():
    """Verify TensorFlow is NOT installed (to catch misrouting)."""
    print("[2/4] Verifying TensorFlow is NOT installed...")
    try:
        import tensorflow
        print(f"  FAIL: TensorFlow IS installed: {tensorflow.__version__}")
        print("  This torch worker container should NOT have TensorFlow!")
        print("  This can cause job misrouting and import conflicts.")
        return False
    except ImportError:
        print("  TensorFlow not found (as expected)")
        print("  PASS")
        return True


def check_xgboost():
    """Verify XGBoost is available."""
    print("[3/4] Checking XGBoost...")
    try:
        import xgboost as xgb
        print(f"  XGBoost version: {xgb.__version__}")
        
        import numpy as np
        X = np.random.randn(100, 5)
        y = np.random.randn(100)
        
        dtrain = xgb.DMatrix(X, label=y)
        params = {'max_depth': 2, 'eta': 0.1, 'objective': 'reg:squarederror'}
        model = xgb.train(params, dtrain, num_boost_round=10)
        preds = model.predict(dtrain)
        
        print(f"  Quick train test: {len(preds)} predictions")
        print("  PASS")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        return False


def check_required_packages():
    """Verify required packages are available."""
    print("[4/4] Checking required packages...")
    
    packages = [
        'pandas',
        'numpy',
        'sklearn',
        'httpx',
    ]
    
    all_ok = True
    for pkg in packages:
        try:
            __import__(pkg)
            print(f"  {pkg}: OK")
        except ImportError as e:
            print(f"  {pkg}: MISSING - {e}")
            all_ok = False
    
    if all_ok:
        print("  PASS")
    else:
        print("  FAIL")
    
    return all_ok


def main():
    print("=" * 60)
    print("PyTorch Worker Container Smoke Test")
    print("=" * 60)
    print()
    
    results = [
        ("PyTorch + CUDA", check_pytorch()),
        ("No TensorFlow", check_no_tensorflow()),
        ("XGBoost", check_xgboost()),
        ("Required packages", check_required_packages()),
    ]
    
    print()
    print("=" * 60)
    print("Summary:")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    print()
    if all_passed:
        print("All checks passed! Container is ready for PyTorch jobs.")
        sys.exit(0)
    else:
        print("Some checks failed. Review the output above.")
        sys.exit(1)


if __name__ == '__main__':
    main()
