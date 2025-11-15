import numpy as np
import cv2
from PIL import Image
import io

class PatternDetector:
    def __init__(self):
        self.model_available = False
        self.model = None
        self.model_type = None
        
        try:
            from ultralytics import YOLO
            self.YOLO = YOLO
            self.model_available = True
        except ImportError:
            self.model_available = False
    
    def load_pattern_detection_model(self):
        if not self.model_available:
            return {
                'success': False,
                'error': 'Ultralytics not installed. Please install it manually: pip install ultralytics==8.0.43'
            }
        
        try:
            self.model = self.YOLO('foduucom/stockmarket-pattern-detection-yolov8')
            self.model_type = 'pattern_detection'
            
            self.model.overrides['conf'] = 0.25
            self.model.overrides['iou'] = 0.45
            self.model.overrides['agnostic_nms'] = False
            self.model.overrides['max_det'] = 1000
            
            return {
                'success': True,
                'model_type': 'Pattern Detection (6 patterns)',
                'patterns': [
                    'Head and shoulders bottom',
                    'Head and shoulders top',
                    'M_Head (Double Top)',
                    'W_Bottom (Double Bottom)',
                    'Triangle',
                    'StockLine'
                ]
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Failed to load model: {str(e)}'
            }
    
    def load_future_prediction_model(self):
        if not self.model_available:
            return {
                'success': False,
                'error': 'Ultralytics not installed. Please install it manually: pip install ultralytics==8.0.43'
            }
        
        try:
            self.model = self.YOLO('foduucom/stockmarket-future-prediction')
            self.model_type = 'future_prediction'
            
            self.model.overrides['conf'] = 0.25
            self.model.overrides['iou'] = 0.45
            self.model.overrides['agnostic_nms'] = False
            self.model.overrides['max_det'] = 1000
            
            return {
                'success': True,
                'model_type': 'Future Prediction',
                'patterns': ['Up', 'Down']
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Failed to load model: {str(e)}'
            }
    
    def detect_patterns(self, image_data):
        if not self.model_available or self.model is None:
            return {
                'success': False,
                'error': 'Model not loaded'
            }
        
        try:
            if isinstance(image_data, bytes):
                nparr = np.frombuffer(image_data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            elif isinstance(image_data, str):
                img = cv2.imread(image_data)
            else:
                img = image_data
            
            results = self.model.predict(img, conf=0.25)
            
            detections = []
            for result in results:
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    bbox = box.xyxy[0].tolist()
                    
                    if self.model_type == 'pattern_detection':
                        pattern_names = [
                            'Head and shoulders bottom',
                            'Head and shoulders top',
                            'M_Head (Double Top)',
                            'W_Bottom (Double Bottom)',
                            'Triangle',
                            'StockLine'
                        ]
                    else:
                        pattern_names = ['Up', 'Down']
                    
                    detections.append({
                        'pattern': pattern_names[cls_id],
                        'confidence': conf,
                        'bbox': bbox
                    })
            
            annotated_img = results[0].plot()
            
            return {
                'success': True,
                'detections': detections,
                'annotated_image': annotated_img,
                'count': len(detections)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Detection failed: {str(e)}'
            }
    
    def plotly_to_image(self, fig, width=800, height=600):
        try:
            img_bytes = fig.to_image(format='png', width=width, height=height)
            
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            return img
        except Exception as e:
            print(f"Error converting plotly to image: {str(e)}")
            return None
