import numpy as np
import cv2
from PIL import Image
import io
import os
import requests
import base64

class PatternDetector:
    """
    Cloud-based pattern detector using HuggingFace Inference API.
    No local ultralytics installation required!
    """
    
    def __init__(self):
        self.api_token = os.getenv('HUGGINGFACE_API_TOKEN', '')
        self.model_available = bool(self.api_token)
        self.api_url = "https://router.huggingface.co/hf-inference/models/foduucom/stockmarket-pattern-detection-yolov8"
        self.pattern_names = [
            'Head and shoulders bottom',
            'Head and shoulders top',
            'M_Head (Double Top)',
            'W_Bottom (Double Bottom)',
            'Triangle',
            'StockLine'
        ]
    
    def check_api_status(self):
        """Check if HuggingFace API is accessible"""
        if not self.api_token:
            return {
                'success': False,
                'error': 'HuggingFace API token not configured. Add HUGGINGFACE_API_TOKEN to secrets.'
            }
        
        headers = {"Authorization": f"Bearer {self.api_token}"}
        try:
            response = requests.get(self.api_url, headers=headers, timeout=5)
            return {
                'success': response.status_code in [200, 503],
                'message': 'API accessible' if response.status_code == 200 else 'Model loading (try again in 20s)'
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Cannot reach HuggingFace API: {str(e)}'
            }
    
    def load_pattern_detection_model(self):
        """Verify API access for pattern detection"""
        if not self.model_available:
            return {
                'success': False,
                'error': 'HuggingFace API token required. See setup instructions in System Status.'
            }
        
        return {
            'success': True,
            'model_type': 'Pattern Detection (6 patterns)',
            'patterns': self.pattern_names,
            'info': 'Using cloud-based HuggingFace Inference API (GPU-accelerated)'
        }
    
    def detect_patterns(self, image_data):
        """
        Detect patterns using HuggingFace Inference API
        
        Args:
            image_data: bytes or numpy array of image
            
        Returns:
            dict with success, detections, annotated_image, count
        """
        if not self.model_available:
            return {
                'success': False,
                'error': 'API token not configured'
            }
        
        try:
            if isinstance(image_data, bytes):
                if len(image_data) == 0:
                    return {'success': False, 'error': 'Empty image data received'}
                
                image_bytes = image_data
                nparr = np.frombuffer(image_data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if img is None:
                    return {'success': False, 'error': 'Failed to decode image. Please ensure the image is a valid PNG, JPG, or JPEG file.'}
                    
            elif isinstance(image_data, np.ndarray):
                img = image_data
                is_success, buffer = cv2.imencode('.png', img)
                if not is_success:
                    return {'success': False, 'error': 'Failed to encode image'}
                image_bytes = buffer.tobytes()
            else:
                return {'success': False, 'error': 'Unsupported image format'}
            
            headers = {"Authorization": f"Bearer {self.api_token}"}
            
            response = requests.post(
                self.api_url,
                headers=headers,
                data=image_bytes,
                timeout=30
            )
            
            if response.status_code == 503:
                return {
                    'success': False,
                    'error': 'Model is loading on HuggingFace servers. Please wait 20 seconds and try again.'
                }
            
            if response.status_code != 200:
                return {
                    'success': False,
                    'error': f'API error {response.status_code}: {response.text}'
                }
            
            results = response.json()
            
            detections = []
            annotated_img = img.copy()
            
            for detection in results:
                label = detection.get('label', 'Unknown')
                score = detection.get('score', 0.0)
                box = detection.get('box', {})
                
                xmin = int(box.get('xmin', 0))
                ymin = int(box.get('ymin', 0))
                xmax = int(box.get('xmax', 0))
                ymax = int(box.get('ymax', 0))
                
                detections.append({
                    'pattern': label,
                    'confidence': score,
                    'bbox': [xmin, ymin, xmax, ymax]
                })
                
                color = (0, 255, 0)
                if 'top' in label.lower() or 'M_Head' in label:
                    color = (0, 0, 255)
                elif 'bottom' in label.lower() or 'W_Bottom' in label:
                    color = (0, 255, 0)
                elif 'Triangle' in label:
                    color = (255, 165, 0)
                
                cv2.rectangle(annotated_img, (xmin, ymin), (xmax, ymax), color, 3)
                
                label_text = f"{label}: {score:.2f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 2
                
                (text_width, text_height), baseline = cv2.getTextSize(
                    label_text, font, font_scale, thickness
                )
                
                cv2.rectangle(
                    annotated_img,
                    (xmin, ymin - text_height - 10),
                    (xmin + text_width, ymin),
                    color,
                    -1
                )
                
                cv2.putText(
                    annotated_img,
                    label_text,
                    (xmin, ymin - 5),
                    font,
                    font_scale,
                    (255, 255, 255),
                    thickness
                )
            
            return {
                'success': True,
                'detections': detections,
                'annotated_image': annotated_img,
                'count': len(detections)
            }
            
        except requests.exceptions.Timeout:
            return {
                'success': False,
                'error': 'Request timed out. HuggingFace API may be busy. Try again in a moment.'
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Detection failed: {str(e)}'
            }
    
    def plotly_to_image(self, fig, width=800, height=600):
        """Convert Plotly figure to image for pattern detection"""
        try:
            img_bytes = fig.to_image(format='png', width=width, height=height)
            
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            return img
        except Exception as e:
            print(f"Error converting plotly to image: {str(e)}")
            return None
