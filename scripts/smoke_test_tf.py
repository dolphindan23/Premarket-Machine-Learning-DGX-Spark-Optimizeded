#!/usr/bin/env python3
"""
Smoke test for TensorFlow worker container.

Validates:
1. TensorFlow is available with GPU support
2. Keras can be imported
3. NumPy compatibility (must be < 2.0)
4. Required packages are installed

Run inside the TF container to verify setup.
"""

import sys

def check_numpy():
    """Verify NumPy version is compatible (<2.0)."""
    print("[1/5] Checking NumPy version...")
    try:
        import numpy as np
        version = np.__version__
        print(f"  NumPy version: {version}")
        
        major_version = int(version.split('.')[0])
        if major_version >= 2:
            print(f"  FAIL: NumPy {version} is not compatible with TF NGC 25.02")
            print("  Must use numpy<2.0")
            return False
        
        print("  PASS")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        return False


def check_tensorflow():
    """Verify TensorFlow with GPU support."""
    print("[2/5] Checking TensorFlow...")
    try:
        import tensorflow as tf
        print(f"  TensorFlow version: {tf.__version__}")
        
        gpus = tf.config.list_physical_devices('GPU')
        if not gpus:
            print("  FAIL: No GPUs found!")
            return False
        
        print(f"  GPU devices: {len(gpus)}")
        for gpu in gpus:
            print(f"    {gpu}")
        
        print("  PASS")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        return False


def check_keras():
    """Verify Keras can be imported and models can be created."""
    print("[3/5] Checking Keras...")
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
        
        print(f"  Keras version: {keras.__version__}")
        
        model = keras.Sequential([
            layers.Dense(10, activation='relu', input_shape=(5,)),
            layers.Dense(1)
        ])
        
        print(f"  Model creation: OK ({model.count_params()} params)")
        print("  PASS")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        return False


def check_lstm_model():
    """Verify LSTM model can be created (the primary use case)."""
    print("[4/5] Checking LSTM model creation...")
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
        
        model = keras.Sequential([
            layers.LSTM(50, return_sequences=True, input_shape=(60, 5)),
            layers.LSTM(50),
            layers.Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse')
        print(f"  LSTM model: OK ({model.count_params()} params)")
        print("  PASS")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        return False


def check_required_packages():
    """Verify required packages are available."""
    print("[5/5] Checking required packages...")
    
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
    print("TensorFlow Worker Container Smoke Test")
    print("=" * 60)
    print()
    
    results = [
        ("NumPy version", check_numpy()),
        ("TensorFlow + GPU", check_tensorflow()),
        ("Keras import", check_keras()),
        ("LSTM model", check_lstm_model()),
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
        print("All checks passed! Container is ready for TensorFlow jobs.")
        sys.exit(0)
    else:
        print("Some checks failed. Review the output above.")
        sys.exit(1)


if __name__ == '__main__':
    main()
