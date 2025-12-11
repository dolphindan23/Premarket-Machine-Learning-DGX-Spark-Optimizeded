"""
Chart Pattern Detector for Jetson Thor
Uses YOLOv8 for detecting technical analysis patterns in stock charts
"""

import cv2
import numpy as np
from ultralytics import YOLO
import os
from datetime import datetime
from pathlib import Path


class JetsonPatternDetector:
    """
    Detect chart patterns using YOLOv8 on Jetson GPU
    Patterns: Head & Shoulders, Double Top/Bottom, Triangles, Trendlines, etc.
    """
    
    def __init__(self, model_path=None, output_dir="static/annotated"):
        """
        Initialize the pattern detector
        
        Args:
            model_path: Path to YOLOv8 model weights (if None, downloads default)
            output_dir: Directory to save annotated images
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        if model_path and os.path.exists(model_path):
            self.model = YOLO(model_path)
            print(f"✓ Loaded custom YOLOv8 model: {model_path}")
        else:
            try:
                self.model = YOLO('foduucom/stockmarket-pattern-detection-yolov8')
                print("✓ Loaded pretrained YOLOv8 stock pattern detection model")
            except Exception as e:
                print(f"⚠ Could not load pretrained model: {e}")
                print("  Downloading YOLOv8n as fallback...")
                self.model = YOLO('yolov8n.pt')
        
        print(f"  Model device: {self.model.device}")
    
    def detect(self, image_bytes: bytes, filename: str = None) -> dict:
        """
        Detect patterns in a chart image
        
        Args:
            image_bytes: Image data as bytes
            filename: Original filename (for saving annotated version)
        
        Returns:
            dict: {
                "annotated_image_url": str (path to annotated image),
                "detections": list[dict] (detected patterns)
            }
        """
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError("Could not decode image")
        
        print(f"Processing image: {image.shape}")
        
        results = self.model(image, conf=0.25, iou=0.45)
        
        detections = []
        annotated_image = image.copy()
        
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                
                if hasattr(result, 'names'):
                    pattern_name = result.names[class_id]
                else:
                    pattern_name = f"Pattern_{class_id}"
                
                detections.append({
                    "pattern": pattern_name,
                    "confidence": round(confidence, 3),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)]
                })
                
                cv2.rectangle(
                    annotated_image,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    (0, 255, 0),
                    2
                )
                
                label = f"{pattern_name} {confidence:.2f}"
                cv2.putText(
                    annotated_image,
                    label,
                    (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )
        
        if filename:
            base_name = Path(filename).stem
        else:
            base_name = "chart"
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_filename = f"{base_name}_{timestamp}.png"
        output_path = os.path.join(self.output_dir, output_filename)
        
        cv2.imwrite(output_path, annotated_image)
        
        annotated_url = f"/static/annotated/{output_filename}"
        
        print(f"✓ Detected {len(detections)} patterns")
        for det in detections:
            print(f"  - {det['pattern']}: {det['confidence']:.2%}")
        
        return {
            'annotated_image_url': annotated_url,
            'detections': detections
        }
    
    def get_pattern_insights(self, detections: list) -> dict:
        """
        Generate trading insights based on detected patterns
        
        Args:
            detections: List of pattern detections
        
        Returns:
            dict: Trading signals and insights
        """
        bullish_patterns = [
            'double_bottom', 'ascending_triangle', 'cup_and_handle',
            'inverse_head_and_shoulders', 'bullish_flag'
        ]
        
        bearish_patterns = [
            'double_top', 'descending_triangle', 'head_and_shoulders',
            'bearish_flag', 'rising_wedge'
        ]
        
        signals = {'bullish': 0, 'bearish': 0, 'neutral': 0}
        
        for det in detections:
            pattern = det['pattern'].lower()
            confidence = det['confidence']
            
            if any(p in pattern for p in bullish_patterns):
                signals['bullish'] += confidence
            elif any(p in pattern for p in bearish_patterns):
                signals['bearish'] += confidence
            else:
                signals['neutral'] += confidence
        
        total = sum(signals.values())
        if total > 0:
            signals = {k: v/total for k, v in signals.items()}
        
        if signals['bullish'] > signals['bearish']:
            sentiment = 'bullish'
        elif signals['bearish'] > signals['bullish']:
            sentiment = 'bearish'
        else:
            sentiment = 'neutral'
        
        return {
            'sentiment': sentiment,
            'signals': signals,
            'pattern_count': len(detections)
        }
