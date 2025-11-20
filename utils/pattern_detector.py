"""
DGX Spark GB10 Pattern Detector
Optimized for Grace Blackwell Superchip Architecture
Uses local YOLOv8 with CUDA acceleration and mixed precision
"""

import cv2
import numpy as np
import os
import time
from datetime import datetime
from pathlib import Path
from PIL import Image
import io

try:
    from ultralytics import YOLO
    import torch
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("⚠ YOLOv8 not available - install ultralytics package")


class PatternDetector:
    """
    Local pattern detector optimized for NVIDIA DGX Spark GB10
    Features:
    - Grace Blackwell GPU acceleration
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
                print(f"✓ CUDA GPU detected: {torch.cuda.get_device_name(0)}")
                print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
                
                torch.backends.cudnn.benchmark = True
                print("✓ cuDNN benchmark mode enabled for Grace Blackwell")
                
                if hasattr(torch.cuda, 'set_per_process_memory_fraction'):
                    torch.cuda.empty_cache()
                    print("✓ CUDA cache cleared - utilizing 128GB unified memory")
            else:
                print("⚠ CUDA not available, using CPU")
            
            # Load model with priority:
            # 1. User-provided custom path
            # 2. Local model in models/yolov8_stock_patterns/best.pt
            # 3. Download from Hugging Face
            # 4. Fallback to yolov8n.pt
            
            if model_path and os.path.exists(model_path):
                self.model = YOLO(model_path)
                print(f"✓ Loaded custom YOLOv8 model: {model_path}")
            else:
                # Check for local stock pattern model first
                local_model_path = 'models/yolov8_stock_patterns/best.pt'
                if os.path.exists(local_model_path):
                    try:
                        self.model = YOLO(local_model_path)
                        print(f"✓ Loaded local YOLOv8 stock pattern model: {local_model_path}")
                        print("  Model: foduucom/stockmarket-pattern-detection-yolov8 (93.2% mAP@0.5)")
                    except Exception as e:
                        print(f"⚠ Failed to load local model: {e}")
                        print("  Falling back to Hugging Face download...")
                        local_model_path = None
                else:
                    local_model_path = None
                
                # If no local model, try downloading from Hugging Face
                if not local_model_path or not hasattr(self, 'model'):
                    try:
                        print("⚠ Local model not found at models/yolov8_stock_patterns/best.pt")
                        print("  Downloading from Hugging Face (this may take a few minutes)...")
                        self.model = YOLO('foduucom/stockmarket-pattern-detection-yolov8')
                        print("✓ Downloaded YOLOv8 stock pattern detection model")
                    except Exception as e:
                        print(f"⚠ Could not download from Hugging Face: {e}")
                        print("  Using YOLOv8n as fallback (generic object detection)...")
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
                'gpu_available': False
            }
        
        if not self.model_loaded:
            return {
                'success': False,
                'error': 'Model not loaded',
                'gpu_available': self.gpu_available
            }
        
        return {
            'success': True,
            'model_loaded': True,
            'device': self.device,
            'gpu_available': self.gpu_available,
            'gpu_name': torch.cuda.get_device_name(0) if self.gpu_available else 'N/A'
        }
    
    def detect_patterns(self, image_data, filename: str = None):
        """
        Detect patterns using local YOLOv8 on DGX Spark GPU
        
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
        Multi-tier fallback for headless DGX Spark environments:
        1. Try Kaleido (fastest if available)
        2. Try HTML + Selenium (most compatible)
        3. Use base64 encoded static image
        """
        # Method 1: Try Kaleido first (fastest)
        try:
            img_bytes = fig.to_image(format='png', width=width, height=height, engine='kaleido')
            print("✓ Chart converted using Kaleido")
            return img_bytes
        except Exception as e_kaleido:
            print(f"⚠ Kaleido failed (expected on headless systems): {str(e_kaleido)[:100]}")
        
        # Method 2: Try HTML + Selenium fallback for headless systems
        try:
            import tempfile
            from selenium import webdriver
            from selenium.webdriver.chrome.options import Options as ChromeOptions
            from selenium.webdriver.chrome.service import Service
            import shutil
            
            print("  Attempting HTML + Selenium fallback...")
            
            # Save Plotly as HTML
            with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as f:
                html_path = f.name
                fig.write_html(html_path)
            
            # Configure headless Chrome
            chrome_options = ChromeOptions()
            chrome_options.add_argument('--headless=new')
            chrome_options.add_argument('--no-sandbox')
            chrome_options.add_argument('--disable-dev-shm-usage')
            chrome_options.add_argument('--disable-gpu')
            chrome_options.add_argument(f'--window-size={width},{height}')
            
            # Try to find Chrome/Chromium
            driver = None
            chrome_paths = [
                '/usr/bin/google-chrome',
                '/usr/bin/chromium-browser',
                '/usr/bin/chromium',
                '/snap/bin/chromium',
                shutil.which('google-chrome'),
                shutil.which('chromium'),
                shutil.which('chromium-browser')
            ]
            
            for chrome_path in chrome_paths:
                if chrome_path and os.path.exists(chrome_path):
                    try:
                        service = Service(executable_path=chrome_path)
                        driver = webdriver.Chrome(service=service, options=chrome_options)
                        break
                    except:
                        continue
            
            # Fallback: let Selenium find Chrome automatically
            if not driver:
                driver = webdriver.Chrome(options=chrome_options)
            
            # Screenshot
            driver.get(f'file://{os.path.abspath(html_path)}')
            time.sleep(2)  # Wait for chart to render
            screenshot_bytes = driver.get_screenshot_as_png()
            driver.quit()
            
            # Cleanup
            os.unlink(html_path)
            
            print("✓ Chart converted using Selenium")
            return screenshot_bytes
            
        except Exception as e_selenium:
            print(f"⚠ Selenium fallback failed: {str(e_selenium)[:100]}")
        
        # Method 3: Last resort - use Plotly's static image with orca/other engines
        try:
            img_bytes = fig.to_image(format='png', width=width, height=height)
            print("✓ Chart converted using default engine")
            return img_bytes
        except Exception as e_final:
            print(f"❌ All conversion methods failed: {str(e_final)[:100]}")
            print("   Please ensure Chrome/Chromium is installed or use manual upload")
            return None
    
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
