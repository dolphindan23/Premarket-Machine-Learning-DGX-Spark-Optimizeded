import requests
import os
import json
from typing import Optional, Dict, Any
import io

class PreMarketMLClient:
    """
    Client for interacting with the PreMarketML FastAPI backend on Jetson Thor.
    Handles vision detection, ML training, and predictions via Cloudflare tunnel.
    """
    
    def __init__(self, base_url: Optional[str] = None, timeout: int = 15):
        """
        Initialize the PreMarketML API client.
        
        Args:
            base_url: Base URL for the API (defaults to PREMARKETML_API_URL env var)
            timeout: Request timeout in seconds (default: 15)
        """
        if base_url:
            self.base_url = base_url
        else:
            env_url = os.environ.get('PREMARKETML_API_URL', '')
            if 'premarketml.com' in env_url:
                self.base_url = 'https://api.croptech.ai'
            elif env_url:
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
        Get backend status including ml_available and vision_available flags.
        
        Returns:
            dict: Status information with keys:
                - app: str (app name)
                - ml_available: bool
                - vision_available: bool
                - success: bool
                - error: str (if failed)
        """
        try:
            response = self.session.get(
                f"{self.base_url}/",
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                data = response.json()
                return {
                    'success': True,
                    **data
                }
            else:
                return {
                    'success': False,
                    'error': f'HTTP {response.status_code}: {response.text}',
                    'ml_available': False,
                    'vision_available': False
                }
                
        except requests.exceptions.Timeout:
            return {
                'success': False,
                'error': 'Connection timeout - backend may be offline',
                'ml_available': False,
                'vision_available': False
            }
        except requests.exceptions.ConnectionError:
            return {
                'success': False,
                'error': 'Cannot connect to backend - check if Jetson is running',
                'ml_available': False,
                'vision_available': False
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Unexpected error: {str(e)}',
                'ml_available': False,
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
                - annotated_image: bytes (image with bounding boxes)
                - count: int (number of detections)
                - error: str (if failed)
        """
        try:
            files = {'file': (filename, io.BytesIO(image_data), 'image/png')}
            
            response = self.session.post(
                f"{self.base_url}/vision/detect",
                files=files,
                timeout=30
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
                    'error': 'Vision service temporarily unavailable. Please try again in a moment.'
                }
            else:
                return {
                    'success': False,
                    'error': f'Detection failed: HTTP {response.status_code}'
                }
                
        except requests.exceptions.Timeout:
            return {
                'success': False,
                'error': 'Pattern detection timeout - image processing may take longer than expected'
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Detection error: {str(e)}'
            }
    
    def train_model(self, csv_file, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train LSTM/GRU model on Jetson backend.
        
        Args:
            csv_file: File-like object or bytes containing CSV data
            config: Training configuration dict with keys:
                - model_type: str (lstm, gru, bidirectional_lstm)
                - epochs: int
                - batch_size: int
                - lookback: int
                - lstm_units_1: int
                - lstm_units_2: int
                - dropout_rate: float
                
        Returns:
            dict: Training results with keys:
                - success: bool
                - model_id: str (model identifier)
                - metrics: dict (training metrics)
                - history: dict (training history)
                - error: str (if failed)
        """
        try:
            files = {'file': ('data.csv', csv_file, 'text/csv')}
            data = {'config': json.dumps(config)}
            
            response = self.session.post(
                f"{self.base_url}/ml/train",
                files=files,
                data=data,
                timeout=300
            )
            
            if response.status_code == 200:
                result = response.json()
                return {
                    'success': True,
                    'model_id': result.get('model_id'),
                    'metrics': result.get('metrics', {}),
                    'history': result.get('history', {}),
                    'message': result.get('message', 'Training completed successfully')
                }
            elif response.status_code == 202:
                return {
                    'success': True,
                    'async': True,
                    'job_id': response.json().get('job_id'),
                    'message': 'Training started - check status with job_id'
                }
            else:
                return {
                    'success': False,
                    'error': f'Training failed: HTTP {response.status_code}'
                }
                
        except requests.exceptions.Timeout:
            return {
                'success': False,
                'error': 'Training timeout - large datasets may require more time'
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Training error: {str(e)}'
            }
    
    def predict(self, model_id: str, csv_file, days_ahead: int = 1, mc_samples: int = 30) -> Dict[str, Any]:
        """
        Generate predictions using trained model on Jetson backend.
        
        Args:
            model_id: Model identifier from training
            csv_file: File-like object or bytes containing CSV data
            days_ahead: Number of days to forecast (1-30)
            mc_samples: Monte Carlo dropout samples for uncertainty
            
        Returns:
            dict: Prediction results with keys:
                - success: bool
                - predictions: list of prediction dicts
                - forecast: dict (future forecast data)
                - metrics: dict (accuracy metrics)
                - error: str (if failed)
        """
        try:
            files = {'file': ('data.csv', csv_file, 'text/csv')}
            data = {
                'model_id': model_id,
                'days_ahead': days_ahead,
                'mc_samples': mc_samples
            }
            
            response = self.session.post(
                f"{self.base_url}/ml/predict",
                files=files,
                data=data,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                return {
                    'success': True,
                    'predictions': result.get('predictions', []),
                    'forecast': result.get('forecast', {}),
                    'metrics': result.get('metrics', {}),
                    'message': result.get('message', 'Predictions generated successfully')
                }
            else:
                return {
                    'success': False,
                    'error': f'Prediction failed: HTTP {response.status_code}'
                }
                
        except requests.exceptions.Timeout:
            return {
                'success': False,
                'error': 'Prediction timeout - try reducing days_ahead or mc_samples'
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Prediction error: {str(e)}'
            }
    
    def check_health(self) -> bool:
        """
        Quick health check for the backend.
        
        Returns:
            bool: True if backend is reachable and healthy
        """
        try:
            response = self.session.get(
                f"{self.base_url}/",
                timeout=5
            )
            return response.status_code == 200
        except:
            return False
    
    def get_pytorch_status(self) -> Dict[str, Any]:
        """
        Check PyTorch installation and GPU readiness on Jetson backend.
        
        Returns:
            dict: PyTorch status information with keys:
                - success: bool
                - pytorch_installed: bool
                - cuda_available: bool
                - gpu_name: str
                - pytorch_version: str
                - cuda_version: str
                - vision_dependencies: dict
                - ml_dependencies: dict
                - ml_ready: bool
                - vision_ready: bool
                - error: str (if failed)
        """
        try:
            response = self.session.get(
                f"{self.base_url}/pytorch/status",
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                return {
                    'success': True,
                    **data
                }
            else:
                return {
                    'success': False,
                    'error': f'HTTP {response.status_code}: {response.text}'
                }
                
        except requests.exceptions.Timeout:
            return {
                'success': False,
                'error': 'Connection timeout'
            }
        except requests.exceptions.ConnectionError:
            return {
                'success': False,
                'error': 'Cannot connect to backend'
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Unexpected error: {str(e)}'
            }
