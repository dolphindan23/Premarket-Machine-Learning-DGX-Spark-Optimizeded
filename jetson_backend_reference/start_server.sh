#!/bin/bash
# Quick start script for PreMarketML API server

echo "========================================="
echo "PreMarketML API Server Startup"
echo "========================================="
echo ""

# Activate conda environment if exists
if command -v conda &> /dev/null; then
    echo "Activating conda environment: premarketml-api"
    eval "$(conda shell.bash hook)"
    conda activate premarketml-api
fi

# Check if running on Jetson
if [ -f /etc/nv_tegra_release ]; then
    echo "✓ Detected NVIDIA Jetson device"
    cat /etc/nv_tegra_release
else
    echo "⚠ Not running on Jetson - GPU features may not work"
fi

echo ""
echo "Starting uvicorn server..."
echo "API will be available at: http://0.0.0.0:8008"
echo "Press Ctrl+C to stop"
echo ""

python -m uvicorn api:app --host 0.0.0.0 --port 8008 --reload
