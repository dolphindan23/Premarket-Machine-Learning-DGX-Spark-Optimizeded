import requests
import os
import json
from typing import Optional, Dict, Any
import io

class VisionClient:
    """
    Client for interacting with Jetson Thor vision detection API.
    Handles YOLOv8 chart pattern detection via Cloudflare tunnel.
    """
    
    def __init__(self, base_url: Optional[str] = None, timeout: int = 30):
        """
        Initialize the Vision API client.
        
        Args:
            base_url: Base URL for the vision API (defaults to VISION_API_URL env var)
            timeout: Request timeout in seconds (default: 30)
        """
        if base_url:
            self.base_url = base_url
        else:
            env_url = os.environ.get('VISION_API_URL', '')
            if env_url:
                self.base_url = env_url
            else:
                self.base_url = 'https://api.croptech.ai'
        
        self.timeout = timeout
        self.session = requests.Session()
        
        self.session.headers.update({
            'User-Agent': 'StockMarketAI-Streamlit/1.0'
        })
    
    def get_status(self) -> Dict[str, Any]:
        """
        Get vision backend status.
        
        Returns:
            dict: Status information with keys:
                - vision_available: bool
                - success: bool
                - error: str (if failed)
        """
        try:
            response = self.session.get(
                f"{self.base_url}/",
                timeout=15
            )
            
            if response.status_code == 200:
                data = response.json()
                return {
                    'success': True,
                    'vision_available': data.get('vision_available', False),
                    'app': data.get('app', 'Vision Backend')
                }
            else:
                return {
                    'success': False,
                    'error': f'HTTP {response.status_code}',
                    'vision_available': False
                }
                
        except requests.exceptions.Timeout:
            return {
                'success': False,
                'error': 'Connection timeout',
                'vision_available': False
            }
        except requests.exceptions.ConnectionError:
            return {
                'success': False,
                'error': 'Cannot connect to vision backend',
                'vision_available': False
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Error: {str(e)}',
                'vision_available': False
            }
    
    def detect_patterns(self, image_data: bytes, filename: str = "chart.png") -> Dict[str, Any]:
        """
        Detect stock chart patterns using YOLOv8 on Jetson backend.
        
        Args:
            image_data: Image bytes (PNG/JPG)
            filename: Original filename (for reference)
            
        Returns:
            dict: Detection results with keys:
                - success: bool
                - detections: list of detected patterns
                - annotated_image_url: str (URL to annotated image)
                - count: int (number of detections)
                - error: str (if failed)
        """
        try:
            files = {'file': (filename, io.BytesIO(image_data), 'image/png')}
            
            response = self.session.post(
                f"{self.base_url}/vision/detect",
                files=files,
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                result = response.json()
                return {
                    'success': True,
                    'detections': result.get('detections', []),
                    'count': result.get('count', 0),
                    'annotated_image_url': result.get('annotated_image_url'),
                    'message': result.get('message', 'Pattern detection completed')
                }
            elif response.status_code == 503:
                return {
                    'success': False,
                    'error': 'Vision service temporarily unavailable'
                }
            else:
                return {
                    'success': False,
                    'error': f'Detection failed: HTTP {response.status_code}'
                }
                
        except requests.exceptions.Timeout:
            return {
                'success': False,
                'error': 'Pattern detection timeout'
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Detection error: {str(e)}'
            }
