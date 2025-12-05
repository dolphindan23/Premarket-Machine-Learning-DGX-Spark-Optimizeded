"""
Remote YOLO Client for Jetson Thor GPU Service
Sends chart images to remote YOLO API for pattern detection
"""

import requests
import base64
import io
import os
from typing import Optional, Dict, List, Any
from dataclasses import dataclass
from PIL import Image
import numpy as np


@dataclass
class PatternResult:
    """Result from pattern detection"""
    pattern_name: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]
    timeframe: str = ""


class RemoteYOLOClient:
    """
    Client for remote YOLO inference on Jetson Thor
    
    Sends chart images to the remote API and receives pattern detection results.
    Supports both base64 and file upload methods.
    """
    
    def __init__(self, 
                 endpoint_url: str = None,
                 api_key: str = None,
                 timeout: int = 30):
        """
        Initialize remote YOLO client
        
        Args:
            endpoint_url: URL of the YOLO API endpoint (e.g., http://yolo.croptech.ai:8000)
            api_key: Optional API key for authentication
            timeout: Request timeout in seconds
        """
        self.endpoint_url = endpoint_url or os.environ.get('REMOTE_YOLO_URL', '')
        self.api_key = api_key or os.environ.get('REMOTE_YOLO_API_KEY', '')
        self.timeout = timeout
        self._connected = False
    
    @property
    def is_configured(self) -> bool:
        """Check if the client is properly configured"""
        return bool(self.endpoint_url)
    
    def test_connection(self) -> Dict[str, Any]:
        """
        Test connection to the remote YOLO server
        
        Returns:
            Dict with 'success', 'message', and optionally 'server_info'
        """
        if not self.endpoint_url:
            return {
                'success': False,
                'message': 'No endpoint URL configured'
            }
        
        try:
            headers = self._get_headers()
            health_url = f"{self.endpoint_url.rstrip('/')}/health"
            
            response = requests.get(health_url, headers=headers, timeout=10)
            
            if response.status_code == 200:
                data = response.json() if response.headers.get('content-type', '').startswith('application/json') else {}
                self._connected = True
                return {
                    'success': True,
                    'message': 'Connected to remote YOLO server',
                    'server_info': data
                }
            else:
                return {
                    'success': False,
                    'message': f'Server returned status {response.status_code}'
                }
                
        except requests.exceptions.Timeout:
            return {
                'success': False,
                'message': 'Connection timed out'
            }
        except requests.exceptions.ConnectionError:
            return {
                'success': False,
                'message': 'Could not connect to server'
            }
        except Exception as e:
            return {
                'success': False,
                'message': f'Connection error: {str(e)}'
            }
    
    def _get_headers(self) -> Dict[str, str]:
        """Get request headers including API key if configured"""
        headers = {
            'Accept': 'application/json'
        }
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        return headers
    
    def _image_to_base64(self, image: Image.Image) -> str:
        """Convert PIL Image to base64 string"""
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode('utf-8')
    
    def _numpy_to_base64(self, image_array: np.ndarray) -> str:
        """Convert numpy array to base64 string"""
        if len(image_array.shape) == 2:
            # Grayscale
            image = Image.fromarray(image_array, mode='L')
        elif image_array.shape[2] == 3:
            # RGB
            image = Image.fromarray(image_array, mode='RGB')
        elif image_array.shape[2] == 4:
            # RGBA
            image = Image.fromarray(image_array, mode='RGBA')
        else:
            raise ValueError(f"Unsupported image shape: {image_array.shape}")
        
        return self._image_to_base64(image)
    
    def detect_patterns(self, 
                        image: Any,
                        confidence_threshold: float = 0.5,
                        timeframe: str = "") -> Dict[str, Any]:
        """
        Send image to remote YOLO server for pattern detection
        
        Args:
            image: PIL Image, numpy array, or file path
            confidence_threshold: Minimum confidence for detections
            timeframe: Optional timeframe label (e.g., "1D", "1W")
            
        Returns:
            Dict with 'success', 'patterns', 'error' (if any)
        """
        if not self.endpoint_url:
            return {
                'success': False,
                'error': 'Remote YOLO endpoint not configured',
                'patterns': []
            }
        
        try:
            # Convert image to base64
            if isinstance(image, str):
                # File path
                with Image.open(image) as img:
                    image_b64 = self._image_to_base64(img)
            elif isinstance(image, Image.Image):
                image_b64 = self._image_to_base64(image)
            elif isinstance(image, np.ndarray):
                image_b64 = self._numpy_to_base64(image)
            else:
                return {
                    'success': False,
                    'error': f'Unsupported image type: {type(image)}',
                    'patterns': []
                }
            
            # Prepare request
            headers = self._get_headers()
            headers['Content-Type'] = 'application/json'
            
            payload = {
                'image': image_b64,
                'confidence_threshold': confidence_threshold,
                'timeframe': timeframe
            }
            
            detect_url = f"{self.endpoint_url.rstrip('/')}/detect"
            
            response = requests.post(
                detect_url,
                json=payload,
                headers=headers,
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                data = response.json()
                
                # Parse patterns from response
                patterns = []
                for det in data.get('detections', []):
                    patterns.append(PatternResult(
                        pattern_name=det.get('class', det.get('pattern', 'Unknown')),
                        confidence=det.get('confidence', 0.0),
                        bbox=det.get('bbox', det.get('box', [0, 0, 0, 0])),
                        timeframe=timeframe
                    ))
                
                return {
                    'success': True,
                    'patterns': patterns,
                    'inference_time': data.get('inference_time', 0),
                    'model_version': data.get('model_version', 'unknown')
                }
            
            elif response.status_code == 402:
                # Payment required - out of credits
                return {
                    'success': False,
                    'error': 'Insufficient GPU credits',
                    'patterns': [],
                    'credits_required': True
                }
            
            elif response.status_code == 401:
                return {
                    'success': False,
                    'error': 'Invalid API key',
                    'patterns': []
                }
            
            else:
                return {
                    'success': False,
                    'error': f'Server error: {response.status_code}',
                    'patterns': []
                }
                
        except requests.exceptions.Timeout:
            return {
                'success': False,
                'error': 'Request timed out',
                'patterns': []
            }
        except requests.exceptions.ConnectionError:
            return {
                'success': False,
                'error': 'Could not connect to YOLO server',
                'patterns': []
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'patterns': []
            }
    
    def detect_from_chart_bytes(self, 
                                 chart_bytes: bytes,
                                 confidence_threshold: float = 0.5,
                                 timeframe: str = "") -> Dict[str, Any]:
        """
        Detect patterns from chart image bytes (e.g., from Plotly export)
        
        Args:
            chart_bytes: PNG/JPEG bytes of the chart
            confidence_threshold: Minimum confidence for detections
            timeframe: Optional timeframe label
            
        Returns:
            Detection results dict
        """
        try:
            image = Image.open(io.BytesIO(chart_bytes))
            return self.detect_patterns(image, confidence_threshold, timeframe)
        except Exception as e:
            return {
                'success': False,
                'error': f'Failed to parse image: {str(e)}',
                'patterns': []
            }


def get_remote_yolo_client(endpoint_url: str = None, api_key: str = None) -> RemoteYOLOClient:
    """
    Get a configured RemoteYOLOClient instance
    
    Args:
        endpoint_url: Optional explicit endpoint URL (overrides env var)
        api_key: Optional explicit API key (overrides env var)
    """
    return RemoteYOLOClient(endpoint_url=endpoint_url, api_key=api_key)


def check_remote_yolo_available() -> tuple:
    """
    Check if remote YOLO service is available
    
    Returns:
        Tuple of (is_available: bool, message: str)
    """
    client = get_remote_yolo_client()
    
    if not client.is_configured:
        return False, "Remote YOLO endpoint not configured"
    
    result = client.test_connection()
    return result['success'], result['message']
