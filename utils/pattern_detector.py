"""
DGX Spark GB10 Pattern Detector
Optimized for Grace Blackwell Superchip Architecture
Uses local YOLOv8 with CUDA acceleration and mixed precision

DGX Spark Software Stack Optimizations:
- CUDA 13.0 with cuDNN and TensorRT-LLM
- Blackwell GPU (compute capability 10.x)
- 128GB unified memory for large model loading
- Mixed precision (FP16/BF16) inference
- TensorFloat-32 matmul acceleration
"""

import cv2
import numpy as np
import os
import time
import platform
from datetime import datetime
from pathlib import Path
from PIL import Image
import io
from typing import Optional, Dict, Any

# Architecture detection
ARCH = platform.machine().lower()
IS_ARM64 = ARCH in ('aarch64', 'arm64')
# Note: IS_DGX_SPARK is set dynamically in dgx_optimizer.py based on ARM64 + Blackwell GPU detection

try:
    from ultralytics import YOLO
    import torch
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("⚠ YOLOv8 not available - install ultralytics package")


class PatternDetector:
    """
    Pattern detector optimized for NVIDIA DGX Spark GB10
    Features:
    - Grace Blackwell GPU acceleration (local)
    - Mixed precision inference (FP16)
    - CUDA memory optimization
    - Zero-latency local processing
    """
    
    def __init__(self, model_path=None, output_dir="annotated_charts"):
        """
        Initialize DGX Spark pattern detector
        
        Args:
            model_path: Path to YOLOv8 model weights (if None, downloads default)
            output_dir: Directory to save annotated images
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.model = None
        self.device = 'cpu'
        self.model_loaded = False
        self.gpu_available = False
        
        if YOLO_AVAILABLE:
            self._initialize_model(model_path)
    
    def _initialize_model(self, model_path=None):
        """Initialize YOLOv8 model with DGX Spark optimizations"""
        try:
            # Check CUDA availability
            if torch.cuda.is_available():
                self.device = 'cuda'
                self.gpu_available = True
                gpu_name = torch.cuda.get_device_name(0)
                gpu_props = torch.cuda.get_device_properties(0)
                compute_cap = gpu_props.major, gpu_props.minor
                
                # Detect GPU generation for optimizations
                is_blackwell = compute_cap[0] >= 10  # Blackwell: CC 10.x
                is_hopper = compute_cap[0] == 9      # Hopper: CC 9.x
                is_ampere = compute_cap[0] == 8      # Ampere: CC 8.x
                
                if is_blackwell:
                    print(f"✓ Blackwell GPU detected: {gpu_name}")
                elif is_hopper:
                    print(f"✓ Hopper GPU detected: {gpu_name}")
                elif is_ampere:
                    print(f"✓ Ampere GPU detected: {gpu_name}")
                else:
                    print(f"✓ CUDA GPU detected: {gpu_name}")
                    
                print(f"  GPU Memory: {gpu_props.total_memory / 1e9:.2f} GB")
                print(f"  Compute Capability: {compute_cap[0]}.{compute_cap[1]}")
                
                # DGX Spark unified memory info (only show if ARM64 + Blackwell)
                if IS_ARM64 and is_blackwell:
                    print("  DGX Spark: 128GB unified memory available")
                
                # Only enable cuDNN benchmark for compatible GPUs
                if hasattr(torch.backends, 'cudnn') and torch.backends.cudnn.is_available():
                    torch.backends.cudnn.benchmark = True
                    print("✓ cuDNN benchmark mode enabled")
                
                # Enable TensorFloat-32 on Ampere+ GPUs (8.x, 9.x, 10.x)
                # Blackwell has enhanced TF32 performance
                if compute_cap[0] >= 8:
                    torch.set_float32_matmul_precision('high')
                    if is_blackwell:
                        print("✓ TensorFloat-32 matmul enabled (Blackwell enhanced)")
                    else:
                        print("✓ TensorFloat-32 matmul enabled")
                
                # Blackwell-specific: Enable BFloat16 for better precision
                if is_blackwell and hasattr(torch, 'bfloat16'):
                    print("✓ BFloat16 support available (Blackwell)")
                
                if hasattr(torch.cuda, 'empty_cache'):
                    torch.cuda.empty_cache()
                    print("✓ CUDA cache cleared")
            else:
                print("ℹ CUDA not available, using CPU (pattern detection will be slower)")
                if IS_ARM64:
                    print("  Note: ARM CPU will be used for processing")
            
            # Load model with priority:
            # 1. User-provided custom path
            # 2. Local model in models/yolov8_stock_patterns/best.pt
            # 3. Download from Hugging Face
            # 4. Fallback to yolov8n.pt
            
            if model_path and os.path.exists(model_path):
                self.model = YOLO(model_path)
                print(f"✓ Loaded custom YOLOv8 model: {model_path}")
            else:
                # Check for local stock pattern model (main directory first, then subdirectories)
                possible_paths = [
                    # Main directory (simplest)
                    'model.pt',
                    'best.pt',
                    # Subdirectories
                    'models/yolov8_stock_patterns/model.pt',
                    'models/yolov8_stock_patterns/best.pt',
                    'stockmarket-pattern-detection-yolov8/model.pt',
                    'stockmarket-pattern-detection-yolov8/best.pt',
                ]
                
                local_model_path = None
                for path in possible_paths:
                    if os.path.exists(path):
                        try:
                            self.model = YOLO(path)
                            print(f"✓ Loaded local YOLOv8 stock pattern model: {path}")
                            print("  Model: foduucom/stockmarket-pattern-detection-yolov8 (93.2% mAP@0.5)")
                            local_model_path = path
                            break
                        except Exception as e:
                            print(f"⚠ Failed to load model at {path}: {e}")
                            continue
                
                if not local_model_path:
                    print("⚠ Stock pattern model not found in main directory or subdirectories")
                
                # If no local model, use YOLOv8n fallback from main directory
                if not local_model_path or not hasattr(self, 'model'):
                    fallback_path = 'yolov8n.pt'
                    if os.path.exists(fallback_path):
                        print(f"  Using YOLOv8n from main directory: {fallback_path}")
                        self.model = YOLO(fallback_path)
                    else:
                        print("  Downloading YOLOv8n (generic object detection)...")
                        self.model = YOLO('yolov8n.pt')
            
            # Move model to GPU if available
            if self.gpu_available:
                self.model.to(self.device)
                print(f"✓ Model loaded on {self.device.upper()}")
                
                # Enable mixed precision for faster inference on Blackwell GPU
                if hasattr(torch.cuda, 'amp'):
                    print("✓ Mixed precision (FP16) enabled for optimal Blackwell GPU performance")
            
            self.model_loaded = True
            
        except Exception as e:
            print(f"❌ Failed to initialize YOLOv8 model: {e}")
            self.model_loaded = False
    
    def check_status(self):
        """Check pattern detector status"""
        if not YOLO_AVAILABLE:
            return {
                'success': False,
                'error': 'YOLOv8 not installed. Run: pip install ultralytics',
                'mode': 'local',
                'gpu_available': False
            }
        
        if not self.model_loaded:
            return {
                'success': False,
                'error': 'Model not loaded',
                'mode': 'local',
                'gpu_available': self.gpu_available
            }
        
        return {
            'success': True,
            'mode': 'local',
            'model_loaded': True,
            'device': self.device,
            'gpu_available': self.gpu_available,
            'gpu_name': torch.cuda.get_device_name(0) if self.gpu_available else 'N/A'
        }
    
    def detect_patterns(self, image_data, filename: str = None):
        """
        Detect patterns using local YOLOv8
        
        Args:
            image_data: bytes or numpy array of image
            filename: Optional filename for saving
            
        Returns:
            dict with success, detections, annotated_image, count, inference_time
        """
        if not self.model_loaded:
            return {
                'success': False,
                'error': 'Pattern detection model not loaded'
            }
        
        try:
            # Convert image data to numpy array
            if isinstance(image_data, bytes):
                nparr = np.frombuffer(image_data, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            elif isinstance(image_data, np.ndarray):
                image = image_data
            else:
                return {'success': False, 'error': 'Unsupported image format'}
            
            if image is None:
                return {'success': False, 'error': 'Failed to decode image'}
            
            # Run inference with timing
            start_time = time.time()
            
            # Use mixed precision if available (FP16 for Blackwell GPU)
            with torch.cuda.amp.autocast() if self.gpu_available else torch.no_grad():
                results = self.model(image, conf=0.25, iou=0.45, device=self.device)
            
            inference_time = time.time() - start_time
            
            # Process detections
            detections = []
            annotated_image = image.copy()
            
            for result in results:
                boxes = result.boxes
                
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    # Get pattern name
                    if hasattr(result, 'names'):
                        pattern_name = result.names[class_id]
                    else:
                        pattern_name = f"Pattern_{class_id}"
                    
                    detections.append({
                        "pattern": pattern_name,
                        "confidence": round(confidence, 3),
                        "bbox": [int(x1), int(y1), int(x2), int(y2)]
                    })
                    
                    # Draw bounding box with color based on pattern type
                    color = self._get_pattern_color(pattern_name)
                    
                    cv2.rectangle(
                        annotated_image,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        color,
                        3
                    )
                    
                    # Add label with background
                    label = f"{pattern_name} {confidence:.2f}"
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.6
                    thickness = 2
                    
                    (text_width, text_height), baseline = cv2.getTextSize(
                        label, font, font_scale, thickness
                    )
                    
                    # Background rectangle for text
                    cv2.rectangle(
                        annotated_image,
                        (int(x1), int(y1) - text_height - 10),
                        (int(x1) + text_width, int(y1)),
                        color,
                        -1
                    )
                    
                    # Text
                    cv2.putText(
                        annotated_image,
                        label,
                        (int(x1), int(y1) - 5),
                        font,
                        font_scale,
                        (255, 255, 255),
                        thickness
                    )
            
            # Save annotated image if filename provided
            if filename or len(detections) > 0:
                self._save_annotated_image(annotated_image, filename)
            
            return {
                'success': True,
                'detections': detections,
                'annotated_image': annotated_image,
                'count': len(detections),
                'inference_time_ms': round(inference_time * 1000, 2),
                'device': self.device
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Pattern detection failed: {str(e)}'
            }
    
    def _get_pattern_color(self, pattern_name: str):
        """Get color for pattern type"""
        pattern_lower = pattern_name.lower()
        
        # Bearish patterns: Red
        if any(word in pattern_lower for word in ['top', 'm_head', 'double top', 'descending']):
            return (0, 0, 255)
        
        # Bullish patterns: Green
        elif any(word in pattern_lower for word in ['bottom', 'w_bottom', 'double bottom', 'ascending']):
            return (0, 255, 0)
        
        # Neutral/continuation: Orange
        elif 'triangle' in pattern_lower:
            return (0, 165, 255)
        
        # Default: Green
        return (0, 255, 0)
    
    def _save_annotated_image(self, image, filename=None):
        """Save annotated image to disk"""
        if filename:
            base_name = Path(filename).stem
        else:
            base_name = "chart"
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_filename = f"{base_name}_{timestamp}.png"
        output_path = os.path.join(self.output_dir, output_filename)
        
        cv2.imwrite(output_path, image)
        return output_path
    
    def plotly_to_image(self, fig, width=800, height=600):
        """
        Convert Plotly figure to image bytes for pattern detection
        BROWSER-FREE SOLUTION using matplotlib when Plotly conversion fails
        """
        # Method 1: Try Kaleido first (fastest, but requires working Chromium)
        try:
            img_bytes = fig.to_image(format='png', width=width, height=height, engine='kaleido')
            print("✓ Chart converted using Kaleido")
            return img_bytes
        except Exception as e_kaleido:
            print(f"⚠ Kaleido not available: {str(e_kaleido)[:80]}")
        
        # Method 2: BROWSER-FREE matplotlib fallback (recommended for DGX Spark)
        try:
            print("  Using matplotlib fallback (browser-free)...")
            return self._plotly_to_matplotlib_image(fig, width, height)
        except Exception as e_mpl:
            print(f"⚠ Matplotlib conversion failed: {str(e_mpl)[:100]}")
        
        # Method 3: Last resort message
        print("❌ Chart conversion failed - please use manual image upload")
        print("   Go to 'Upload Chart Image' section to upload a screenshot")
        return None
    
    def _plotly_to_matplotlib_image(self, fig, width=800, height=600):
        """
        Convert Plotly figure data to matplotlib image (BROWSER-FREE)
        Extracts data from Plotly and renders with matplotlib
        """
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend (no display needed)
        import matplotlib.pyplot as plt
        from io import BytesIO
        
        # Create matplotlib figure
        dpi = 100
        figsize = (width/dpi, height/dpi)
        mpl_fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        
        # Extract data from Plotly figure
        plotly_data = fig.data
        
        # Plot each trace
        for trace in plotly_data:
            if hasattr(trace, 'x') and hasattr(trace, 'y'):
                x = trace.x
                y = trace.y
                
                # Determine plot type and color
                plot_type = trace.type if hasattr(trace, 'type') else 'scatter'
                
                if plot_type == 'candlestick':
                    # Simplified candlestick rendering
                    ax.plot(x, trace.close, color='blue', linewidth=1, label='Close')
                    if hasattr(trace, 'high') and hasattr(trace, 'low'):
                        ax.fill_between(x, trace.low, trace.high, alpha=0.2, color='gray')
                elif plot_type == 'scatter':
                    color = trace.line.color if hasattr(trace, 'line') and hasattr(trace.line, 'color') else 'blue'
                    ax.plot(x, y, color=color, linewidth=1.5, label=trace.name if hasattr(trace, 'name') else '')
                else:
                    # Default line plot
                    ax.plot(x, y, linewidth=1.5, label=trace.name if hasattr(trace, 'name') else '')
        
        # Set labels and title from Plotly layout
        if hasattr(fig, 'layout'):
            if hasattr(fig.layout, 'title') and hasattr(fig.layout.title, 'text'):
                ax.set_title(fig.layout.title.text, fontsize=12, fontweight='bold')
            if hasattr(fig.layout, 'xaxis') and hasattr(fig.layout.xaxis, 'title'):
                ax.set_xlabel(fig.layout.xaxis.title.text if hasattr(fig.layout.xaxis.title, 'text') else '')
            if hasattr(fig.layout, 'yaxis') and hasattr(fig.layout.yaxis, 'title'):
                ax.set_ylabel(fig.layout.yaxis.title.text if hasattr(fig.layout.yaxis.title, 'text') else 'Price')
        
        # Style
        ax.grid(True, alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Legend if multiple traces
        if len(plotly_data) > 1:
            ax.legend(loc='best', fontsize=8)
        
        plt.tight_layout()
        
        # Convert to PNG bytes
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
        buf.seek(0)
        img_bytes = buf.read()
        plt.close(mpl_fig)
        
        print(f"✓ Chart converted using matplotlib (browser-free, {len(img_bytes)//1024}KB)")
        return img_bytes
    
    def get_gpu_stats(self):
        """Get current GPU utilization stats for DGX Spark"""
        if not self.gpu_available:
            return {
                'available': False,
                'message': 'CUDA GPU not available'
            }
        
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
            
            pynvml.nvmlShutdown()
            
            return {
                'available': True,
                'gpu_name': torch.cuda.get_device_name(0),
                'memory_used_gb': info.used / 1e9,
                'memory_total_gb': info.total / 1e9,
                'memory_percent': (info.used / info.total) * 100,
                'gpu_utilization_percent': utilization.gpu
            }
        except:
            # Fallback to basic torch stats
            return {
                'available': True,
                'gpu_name': torch.cuda.get_device_name(0),
                'memory_allocated_gb': torch.cuda.memory_allocated(0) / 1e9,
                'memory_reserved_gb': torch.cuda.memory_reserved(0) / 1e9
            }
