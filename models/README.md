# Models Directory

This directory contains pre-trained models for the Stock Market AI Predictor.

## YOLOv8 Stock Pattern Detection Model

### Model Information
- **Name**: foduucom/stockmarket-pattern-detection-yolov8
- **Source**: https://huggingface.co/foduucom/stockmarket-pattern-detection-yolov8
- **mAP@0.5**: 93.2%
- **Patterns Detected**: Head and Shoulders, M_Head, W_Bottom, Triangle, StockLine

### Installation on DGX Spark

#### Option 1: Using Hugging Face CLI (Recommended)

```bash
# Install Hugging Face CLI
curl -LsSf https://hf.co/cli/install.sh | bash

# Download the model to the correct location
cd models/yolov8_stock_patterns
hf download foduucom/stockmarket-pattern-detection-yolov8 --local-dir .
```

#### Option 2: Using Git Clone

```bash
# Clone the model repository
cd models
git clone https://huggingface.co/foduucom/stockmarket-pattern-detection-yolov8 yolov8_stock_patterns
```

#### Option 3: Skip Large Files (Faster, download on first use)

```bash
# Clone without large model files
cd models
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/foduucom/stockmarket-pattern-detection-yolov8 yolov8_stock_patterns
```

### Model Files

After download, you should have:
- `best.pt` - Main YOLOv8 model weights (93.2% mAP@0.5)
- `README.md` - Model documentation
- Other supporting files

### Usage

The application automatically looks for the model in this location:
1. First checks: `models/yolov8_stock_patterns/best.pt`
2. If not found, downloads from Hugging Face: `foduucom/stockmarket-pattern-detection-yolov8`
3. If that fails, uses fallback: `yolov8n.pt`

### Performance on DGX Spark GB10

- **Inference Time**: 50-150ms per image
- **GPU Utilization**: ~30-40% on Blackwell GPU
- **Memory Usage**: ~2-3 GB
- **Accuracy**: 93.2% mAP@0.5 on stock chart patterns

### Detected Patterns

1. **Head and Shoulders** - Bearish reversal pattern
2. **M_Head (Double Top)** - Bearish reversal pattern
3. **W_Bottom (Double Bottom)** - Bullish reversal pattern
4. **Triangle** - Continuation/breakout pattern
5. **StockLine** - Trend lines and support/resistance

### Model Details

- **Architecture**: YOLOv8 (You Only Look Once v8)
- **Input Size**: Adaptive (typically 640x640 for detection)
- **Output**: Bounding boxes + pattern class + confidence score
- **Optimization**: FP16 mixed precision on Blackwell GPU

### Troubleshooting

**Model not loading?**
```bash
# Check if model file exists
ls -lh models/yolov8_stock_patterns/best.pt

# Verify file size (should be ~6-50 MB)
du -sh models/yolov8_stock_patterns/

# Re-download if corrupted
rm -rf models/yolov8_stock_patterns
hf download foduucom/stockmarket-pattern-detection-yolov8 --local-dir models/yolov8_stock_patterns
```

**Permission issues?**
```bash
chmod -R 755 models/
```
