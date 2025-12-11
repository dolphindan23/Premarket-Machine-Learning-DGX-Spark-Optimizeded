# DGX Spark GB10 - Installation Checklist

## Pre-Installation

- [ ] DGX Spark GB10 powered on with 240W adapter connected
- [ ] NVIDIA drivers installed (`nvidia-smi` works)
- [ ] CUDA 13.0+ installed (`nvcc --version` works)
- [ ] Python 3.10+ installed (`python3 --version`)
- [ ] Internet connection available for package downloads

## Installation Steps

- [ ] Extracted `stock-predictor-dgx-spark.zip`
- [ ] Changed to project directory
- [ ] Made setup script executable: `chmod +x setup_dgx_spark.sh`
- [ ] Ran setup script: `./setup_dgx_spark.sh`
- [ ] Setup completed without errors

## Verification

- [ ] Virtual environment created (`venv/` directory exists)
- [ ] PyTorch CUDA available: `python3 -c "import torch; print(torch.cuda.is_available())"`
- [ ] TensorFlow GPU detected: `python3 -c "import tensorflow as tf; print(len(tf.config.list_physical_devices('GPU')))"`
- [ ] YOLOv8 installed: `python3 -c "from ultralytics import YOLO; print('OK')"`
- [ ] GPU verification passed: `python3 check_dgx_spark_gpu.py`

## Running the Application

- [ ] Activated virtual environment: `source venv/bin/activate`
- [ ] Started application: `streamlit run app.py --server.port 5000`
- [ ] Application accessible at `http://localhost:5000`
- [ ] GPU status shows "Ready" in Vision Prediction Tools tab

## Performance Verification

- [ ] ML Training uses GPU (check "GPU detected" message)
- [ ] Pattern detection shows Blackwell GPU in system status
- [ ] `nvidia-smi` shows GPU utilization when training/inferring
- [ ] Mixed precision (FP16) enabled messages appear in logs

## Troubleshooting Completed

If you encountered issues, check which ones you resolved:

- [ ] Fixed CUDA not available (driver/toolkit issue)
- [ ] Fixed TensorFlow GPU not detected (reinstalled with [and-cuda])
- [ ] Fixed YOLOv8 not available (installed ultralytics)
- [ ] Fixed low performance (verified 240W adapter)
- [ ] Fixed memory errors (reduced batch size)

## Application Features Tested

- [ ] Data upload works (CSV file loaded successfully)
- [ ] Data explorer shows charts with technical indicators
- [ ] ML training completes successfully with GPU
- [ ] Predictions generate with confidence intervals
- [ ] Pattern detection analyzes charts (Vision tab)
- [ ] Can save and load trained models

## Notes & Observations

Write any observations or issues you encountered:

```
[Your notes here]
```

## Performance Metrics (Optional)

Record your performance for reference:

- ML Training Speed: ____ seconds/epoch (typical: 15-20s for LSTM)
- Pattern Detection: ____ ms/image (typical: 50-150ms)
- GPU Memory Usage: ____ GB (visible in nvidia-smi)
- GPU Utilization: ____% (visible in nvidia-smi)

---

**Status**: [ ] Installation Complete & Verified

**Date**: _______________
