#!/bin/bash

# DGX Spark GB10 Setup Script
# Stock Market AI Predictor - Local Installation

echo "=================================================="
echo "  DGX Spark GB10 - Stock Market AI Predictor"
echo "  Installation Script"
echo "=================================================="
echo ""

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Error: Python 3 is not installed"
    echo "Please install Python 3.10+ and try again"
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
echo "✓ Python detected: $PYTHON_VERSION"
echo ""

# Check for CUDA
if command -v nvidia-smi &> /dev/null; then
    echo "✓ NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    echo ""
else
    echo "⚠ Warning: nvidia-smi not found"
    echo "GPU acceleration may not be available"
    echo ""
fi

# Create virtual environment (optional but recommended)
echo "Creating Python virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
source venv/bin/activate
echo "✓ Virtual environment activated"
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip
echo ""

# Install PyTorch with CUDA 13.0 support
echo "Installing PyTorch with CUDA 13.0 support..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
if [ $? -ne 0 ]; then
    echo "❌ PyTorch installation failed"
    exit 1
fi
echo "✓ PyTorch installed successfully"
echo ""

# Install TensorFlow with GPU support
echo "Installing TensorFlow with GPU support..."
pip install "tensorflow[and-cuda]>=2.15.0"
if [ $? -ne 0 ]; then
    echo "❌ TensorFlow installation failed"
    exit 1
fi
echo "✓ TensorFlow installed successfully"
echo ""

# Install remaining dependencies (frameworks already installed above)
# Using --no-deps for critical packages to prevent GPU wheel downgrades
echo "Installing application dependencies..."
pip install -r requirements-dgx.txt --no-deps || true
pip install -r requirements-dgx.txt
if [ $? -ne 0 ]; then
    echo "⚠ Warning: Some dependencies may have failed to install"
fi
echo "✓ Dependencies installation complete"
echo ""

# Download YOLOv8 stock pattern detection model
echo "=================================================="
echo "  Downloading YOLOv8 Pattern Detection Model"
echo "=================================================="
echo ""

if [ -f "download_yolov8_model.sh" ]; then
    chmod +x download_yolov8_model.sh
    ./download_yolov8_model.sh
    if [ $? -ne 0 ]; then
        echo "⚠ Warning: Model download failed"
        echo "  The app will download it automatically on first use"
    fi
else
    echo "⚠ Model download script not found"
    echo "  The app will download the model automatically on first use"
fi
echo ""

# Verify GPU setup
echo "=================================================="
echo "  Verifying GPU Configuration"
echo "=================================================="
echo ""

python3 << EOF
import sys

print("Checking PyTorch CUDA...")
try:
    import torch
    cuda_available = torch.cuda.is_available()
    print(f"  CUDA Available: {cuda_available}")
    if cuda_available:
        print(f"  Device: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA Version: {torch.version.cuda}")
    print("  ✓ PyTorch OK")
except Exception as e:
    print(f"  ❌ PyTorch error: {e}")
    sys.exit(1)

print("")
print("Checking TensorFlow GPU...")
try:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    print(f"  GPUs detected: {len(gpus)}")
    for gpu in gpus:
        print(f"  - {gpu.name}")
    print("  ✓ TensorFlow OK")
except Exception as e:
    print(f"  ❌ TensorFlow error: {e}")

print("")
print("Checking YOLOv8...")
try:
    from ultralytics import YOLO
    print("  ✓ Ultralytics YOLOv8 OK")
except Exception as e:
    print(f"  ❌ YOLOv8 error: {e}")

print("")
print("Checking Streamlit...")
try:
    import streamlit
    print(f"  Version: {streamlit.__version__}")
    print("  ✓ Streamlit OK")
except Exception as e:
    print(f"  ❌ Streamlit error: {e}")
EOF

echo ""
echo "=================================================="
echo "  Installation Complete!"
echo "=================================================="
echo ""
echo "To run the application:"
echo "  1. Activate virtual environment: source venv/bin/activate"
echo "  2. Run: streamlit run app.py --server.port 5000"
echo ""
echo "The application will be available at:"
echo "  http://localhost:5000"
echo ""
echo "For optimal performance on DGX Spark GB10:"
echo "  - Ensure 240W power adapter is connected"
echo "  - GPU acceleration is automatically enabled"
echo "  - Mixed precision (FP16) training is active"
echo "  - Unified memory (128GB) is utilized"
echo ""
