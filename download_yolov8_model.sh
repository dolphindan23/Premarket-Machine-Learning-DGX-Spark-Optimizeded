#!/bin/bash
# Download YOLOv8 Stock Pattern Detection Model for DGX Spark
# Source: https://huggingface.co/foduucom/stockmarket-pattern-detection-yolov8

set -e

echo "============================================================"
echo "  YOLOv8 Stock Pattern Detection Model Downloader"
echo "  for DGX Spark GB10"
echo "============================================================"
echo ""

# Create models directory
mkdir -p models/yolov8_stock_patterns
cd models/yolov8_stock_patterns

echo "📥 Downloading YOLOv8 stock pattern detection model..."
echo "   Model: foduucom/stockmarket-pattern-detection-yolov8"
echo "   Accuracy: 93.2% mAP@0.5"
echo ""

# Check if Hugging Face CLI is installed
if ! command -v huggingface-cli &> /dev/null; then
    echo "⚠ Hugging Face CLI not found. Installing..."
    curl -LsSf https://hf.co/cli/install.sh | bash
    
    # Add to PATH for current session
    export PATH="$HOME/.local/bin:$PATH"
    
    echo "✓ Hugging Face CLI installed"
    echo ""
fi

# Method 1: Try using hf download
if command -v huggingface-cli &> /dev/null; then
    echo "Using Hugging Face CLI to download..."
    huggingface-cli download foduucom/stockmarket-pattern-detection-yolov8 --local-dir . --local-dir-use-symlinks False
    echo "✓ Model downloaded successfully using HF CLI"
else
    # Method 2: Fallback to git clone
    echo "Using git clone as fallback..."
    
    # Check if git-lfs is installed
    if ! command -v git-lfs &> /dev/null; then
        echo "Installing git-lfs for large file support..."
        sudo apt-get update && sudo apt-get install -y git-lfs
        git lfs install
    fi
    
    # Clone the repository
    cd ..
    rm -rf yolov8_stock_patterns
    git clone https://huggingface.co/foduucom/stockmarket-pattern-detection-yolov8 yolov8_stock_patterns
    cd yolov8_stock_patterns
    
    echo "✓ Model downloaded successfully using git clone"
fi

echo ""
echo "============================================================"
echo "  Download Complete!"
echo "============================================================"
echo ""
echo "Model location: models/yolov8_stock_patterns/best.pt"
echo ""

# Verify the model file exists (check both possible names)
if [ -f "best.pt" ]; then
    MODEL_SIZE=$(du -h best.pt | cut -f1)
    echo "✓ Model file verified: best.pt ($MODEL_SIZE)"
    
    # Copy to main directory for easier access
    echo "  Copying to main directory for simpler path..."
    cp best.pt ../../model.pt
    echo "✓ Model available at: model.pt (main directory)"
    
elif [ -f "model.pt" ]; then
    MODEL_SIZE=$(du -h model.pt | cut -f1)
    echo "✓ Model file verified: model.pt ($MODEL_SIZE)"
    
    # Copy to main directory for easier access
    echo "  Copying to main directory for simpler path..."
    cp model.pt ../../model.pt
    echo "✓ Model available at: model.pt (main directory)"
else
    echo "⚠ Warning: Neither best.pt nor model.pt found after download"
    echo "  The application will download the model automatically on first use"
fi

echo ""
echo "Detected patterns:"
echo "  - Head and Shoulders (bearish reversal)"
echo "  - M_Head/Double Top (bearish reversal)"
echo "  - W_Bottom/Double Bottom (bullish reversal)"
echo "  - Triangle (continuation/breakout)"
echo "  - StockLine (trend lines)"
echo ""
echo "Ready for use on DGX Spark GB10!"
echo ""
echo "NOTE: Model is now in main directory (model.pt) for simplest access"
