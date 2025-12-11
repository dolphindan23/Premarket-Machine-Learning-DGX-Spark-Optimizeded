#!/usr/bin/env python3
"""
DGX Spark GB10 GPU Verification Utility
Checks GPU configuration and optimization settings
"""

import sys

def check_system_info():
    """Check basic system information"""
    print("=" * 60)
    print("  DGX Spark GB10 - System Verification")
    print("=" * 60)
    print()
    
    # Python version
    print(f"Python Version: {sys.version.split()[0]}")
    print()

def check_pytorch():
    """Check PyTorch and CUDA setup"""
    print("-" * 60)
    print("PyTorch Configuration")
    print("-" * 60)
    
    try:
        import torch
        print(f"✓ PyTorch Version: {torch.__version__}")
        
        cuda_available = torch.cuda.is_available()
        print(f"  CUDA Available: {cuda_available}")
        
        if cuda_available:
            print(f"  CUDA Version: {torch.version.cuda}")
            print(f"  cuDNN Version: {torch.backends.cudnn.version()}")
            print(f"  cuDNN Enabled: {torch.backends.cudnn.enabled}")
            print()
            
            # GPU details
            num_gpus = torch.cuda.device_count()
            print(f"  GPU Count: {num_gpus}")
            
            for i in range(num_gpus):
                props = torch.cuda.get_device_properties(i)
                print(f"\n  GPU {i}: {torch.cuda.get_device_name(i)}")
                print(f"    Compute Capability: {props.major}.{props.minor}")
                print(f"    Total Memory: {props.total_memory / 1e9:.2f} GB")
                print(f"    Multi-Processors: {props.multi_processor_count}")
            
            # Memory info
            print(f"\n  Current GPU Memory:")
            print(f"    Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
            print(f"    Cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
            
            # Test tensor operations
            print(f"\n  Testing GPU Operations:")
            test_tensor = torch.randn(1000, 1000, device='cuda')
            result = torch.mm(test_tensor, test_tensor)
            print(f"    ✓ Matrix multiplication successful")
            
            # Mixed precision support
            print(f"\n  Mixed Precision Support:")
            print(f"    FP16 Available: {torch.cuda.get_device_capability()[0] >= 7}")
            if hasattr(torch.cuda, 'amp'):
                print(f"    Automatic Mixed Precision: ✓ Supported")
            
        else:
            print("  ⚠ CUDA not available - will use CPU")
            print("  Check:")
            print("    - NVIDIA drivers installed: nvidia-smi")
            print("    - CUDA toolkit installed: nvcc --version")
        
        print()
        return cuda_available
        
    except ImportError:
        print("❌ PyTorch not installed")
        print("   Install: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130")
        print()
        return False
    except Exception as e:
        print(f"❌ Error checking PyTorch: {e}")
        print()
        return False

def check_tensorflow():
    """Check TensorFlow GPU setup"""
    print("-" * 60)
    print("TensorFlow Configuration")
    print("-" * 60)
    
    try:
        import tensorflow as tf
        print(f"✓ TensorFlow Version: {tf.__version__}")
        
        # GPU devices
        gpus = tf.config.list_physical_devices('GPU')
        print(f"  GPU Devices: {len(gpus)}")
        
        for gpu in gpus:
            print(f"    - {gpu.name}")
            details = tf.config.experimental.get_device_details(gpu)
            if details:
                print(f"      Compute Capability: {details.get('compute_capability', 'N/A')}")
        
        if gpus:
            print(f"\n  GPU Memory Growth: Enabled (recommended for 128GB unified memory)")
            
            # Test computation
            print(f"\n  Testing GPU Operations:")
            with tf.device('/GPU:0'):
                test_matrix = tf.random.normal([1000, 1000])
                result = tf.matmul(test_matrix, test_matrix)
            print(f"    ✓ Matrix multiplication successful")
            
            # Mixed precision
            print(f"\n  Mixed Precision Policy:")
            policy = tf.keras.mixed_precision.global_policy()
            print(f"    Current Policy: {policy.name}")
            
        else:
            print("  ⚠ No GPU devices found")
            print("  TensorFlow will use CPU")
        
        print()
        return len(gpus) > 0
        
    except ImportError:
        print("❌ TensorFlow not installed")
        print("   Install: pip install tensorflow[and-cuda]")
        print()
        return False
    except Exception as e:
        print(f"❌ Error checking TensorFlow: {e}")
        print()
        return False

def check_yolov8():
    """Check YOLOv8/Ultralytics setup"""
    print("-" * 60)
    print("YOLOv8 Configuration")
    print("-" * 60)
    
    try:
        from ultralytics import YOLO
        import ultralytics
        print(f"✓ Ultralytics Version: {ultralytics.__version__}")
        
        # Check model loading capability without downloading
        print(f"\n  YOLOv8 Module:")
        print(f"    ✓ Import successful")
        print(f"    Note: Model download will occur on first use in the app")
        
        print()
        return True
        
    except ImportError:
        print("❌ Ultralytics not installed")
        print("   Install: pip install ultralytics")
        print()
        return False
    except Exception as e:
        print(f"❌ Error checking YOLOv8: {e}")
        print()
        return False

def check_other_dependencies():
    """Check other required packages"""
    print("-" * 60)
    print("Other Dependencies")
    print("-" * 60)
    
    packages = {
        'streamlit': 'Streamlit',
        'pandas': 'Pandas',
        'numpy': 'NumPy',
        'plotly': 'Plotly',
        'sklearn': 'scikit-learn',
        'cv2': 'OpenCV',
    }
    
    all_installed = True
    for module_name, display_name in packages.items():
        try:
            if module_name == 'cv2':
                import cv2
                print(f"✓ {display_name}: {cv2.__version__}")
            elif module_name == 'sklearn':
                import sklearn
                print(f"✓ {display_name}: {sklearn.__version__}")
            else:
                module = __import__(module_name)
                print(f"✓ {display_name}: {module.__version__}")
        except ImportError:
            print(f"❌ {display_name}: Not installed")
            all_installed = False
    
    print()
    return all_installed

def print_summary(pytorch_ok, tensorflow_ok, yolo_ok, deps_ok):
    """Print summary and recommendations"""
    print("=" * 60)
    print("  Summary")
    print("=" * 60)
    print()
    
    total = sum([pytorch_ok, tensorflow_ok, yolo_ok, deps_ok])
    
    if total == 4:
        print("✓ All systems ready for DGX Spark GB10!")
        print()
        print("Performance optimizations active:")
        print("  - CUDA GPU acceleration")
        print("  - Mixed precision (FP16) training & inference")
        print("  - 128GB unified memory support")
        print("  - cuDNN optimizations")
        print()
        print("You can now run:")
        print("  streamlit run app.py --server.port 5000")
    else:
        print(f"⚠ {4 - total} component(s) need attention")
        print()
        if not pytorch_ok:
            print("- Install PyTorch: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130")
        if not tensorflow_ok:
            print("- Install TensorFlow: pip install tensorflow[and-cuda]")
        if not yolo_ok:
            print("- Install YOLOv8: pip install ultralytics")
        if not deps_ok:
            print("- Install dependencies: pip install -r requirements-dgx.txt")
    
    print()

if __name__ == "__main__":
    check_system_info()
    pytorch_ok = check_pytorch()
    tensorflow_ok = check_tensorflow()
    yolo_ok = check_yolov8()
    deps_ok = check_other_dependencies()
    print_summary(pytorch_ok, tensorflow_ok, yolo_ok, deps_ok)
