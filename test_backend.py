75#!/usr/bin/env python3
"""
Backend Connectivity and Logging Test
Tests the Jetson Thor GPU backend connection and logs detailed information.
"""

import sys
import logging
from datetime import datetime
import json
from utils.premarketml_client import PreMarketMLClient

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(f'backend_test_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    ]
)

logger = logging.getLogger(__name__)

def print_separator(char='=', length=80):
    """Print a separator line."""
    print(char * length)

def test_backend_connectivity():
    """Test backend connectivity with detailed logging."""
    print_separator()
    logger.info("Starting Backend Connectivity Test")
    print_separator()
    
    logger.info("Initializing PreMarketML Client...")
    client = PreMarketMLClient()
    
    logger.info(f"Backend URL: {client.base_url}")
    logger.info(f"Request Timeout: {client.timeout}s")
    print_separator()
    
    logger.info("Testing backend status endpoint...")
    status = client.get_status()
    
    print_separator()
    logger.info("BACKEND STATUS RESULTS:")
    print_separator()
    
    print(json.dumps(status, indent=2))
    logger.info(f"Raw status response: {json.dumps(status)}")
    
    print_separator()
    
    if status.get('success', False):
        logger.info("✅ BACKEND CONNECTION: SUCCESS")
        logger.info(f"App Name: {status.get('app', 'N/A')}")
        
        ml_status = "✅ ONLINE" if status.get('ml_available', False) else "❌ OFFLINE"
        vision_status = "✅ ONLINE" if status.get('vision_available', False) else "❌ OFFLINE"
        
        logger.info(f"ML Service: {ml_status}")
        logger.info(f"Vision Service: {vision_status}")
        
        if status.get('ml_available', False):
            logger.info("🎉 GPU ML Training Available!")
        else:
            logger.warning("⚠️  GPU ML Training Unavailable - will use local CPU")
            
        if status.get('vision_available', False):
            logger.info("🎉 Vision Pattern Detection Available!")
        else:
            logger.warning("⚠️  Vision Pattern Detection Unavailable")
            
    else:
        logger.error("❌ BACKEND CONNECTION: FAILED")
        logger.error(f"Error: {status.get('error', 'Unknown error')}")
        logger.info("The app will fall back to local CPU processing")
    
    print_separator()
    
    logger.info("Testing health check endpoint...")
    health = client.check_health()
    
    if health:
        logger.info("✅ Health Check: PASSED")
    else:
        logger.error("❌ Health Check: FAILED")
    
    print_separator()
    logger.info("Test Complete")
    print_separator()
    
    return status, health

def main():
    """Main test function."""
    try:
        status, health = test_backend_connectivity()
        
        if status.get('success', False) and health:
            sys.exit(0)
        else:
            sys.exit(1)
            
    except Exception as e:
        logger.exception(f"Test failed with exception: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
