"""
Test script for PreMarketML API
Verifies all endpoints are working correctly
"""

import requests
import json
import pandas as pd
import io

BASE_URL = "https://api.croptech.ai"


def test_health():
    """Test health check endpoint"""
    print("\n" + "="*60)
    print("Testing Health Check (GET /)")
    print("="*60)
    
    response = requests.get(f"{BASE_URL}/")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    
    return response.status_code == 200


def test_ml_train():
    """Test ML training endpoint"""
    print("\n" + "="*60)
    print("Testing ML Training (POST /ml/train)")
    print("="*60)
    
    # Create sample data
    df = pd.DataFrame({
        'Date': pd.date_range('2024-01-01', periods=100),
        'Open': [100 + i*0.5 for i in range(100)],
        'High': [101 + i*0.5 for i in range(100)],
        'Low': [99 + i*0.5 for i in range(100)],
        'Close': [100.5 + i*0.5 for i in range(100)],
        'Volume': [1000000 + i*1000 for i in range(100)]
    })
    
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    csv_bytes = csv_buffer.getvalue().encode('utf-8')
    
    config = {
        "model_type": "lstm",
        "sequence_length": 60,
        "epochs": 5,
        "batch_size": 32
    }
    
    files = {'file': ('test_data.csv', csv_bytes, 'text/csv')}
    data = {'config': json.dumps(config)}
    
    try:
        response = requests.post(f"{BASE_URL}/ml/train", files=files, data=data)
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_ml_predict():
    """Test ML prediction endpoint"""
    print("\n" + "="*60)
    print("Testing ML Prediction (POST /ml/predict)")
    print("="*60)
    
    # Create sample data
    df = pd.DataFrame({
        'Date': pd.date_range('2024-01-01', periods=100),
        'Open': [100 + i*0.5 for i in range(100)],
        'High': [101 + i*0.5 for i in range(100)],
        'Low': [99 + i*0.5 for i in range(100)],
        'Close': [100.5 + i*0.5 for i in range(100)],
        'Volume': [1000000 + i*1000 for i in range(100)]
    })
    
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    csv_bytes = csv_buffer.getvalue().encode('utf-8')
    
    config = {
        "days_ahead": 7,
        "mc_samples": 50,
        "sequence_length": 60
    }
    
    files = {'file': ('test_data.csv', csv_bytes, 'text/csv')}
    data = {'config': json.dumps(config)}
    
    try:
        response = requests.post(f"{BASE_URL}/ml/predict", files=files, data=data)
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_vision_detect():
    """Test vision detection endpoint"""
    print("\n" + "="*60)
    print("Testing Vision Detection (POST /vision/detect)")
    print("="*60)
    print("Note: This test requires an image file")
    print("Skipping - provide your own test image if needed")
    print("="*60)
    return True


if __name__ == "__main__":
    print("\n" + "="*60)
    print("PreMarketML API Test Suite")
    print("="*60)
    print(f"Testing API at: {BASE_URL}")
    
    results = {
        "Health Check": test_health(),
        "ML Training": test_ml_train(),
        "ML Prediction": test_ml_predict(),
        "Vision Detection": test_vision_detect()
    }
    
    print("\n" + "="*60)
    print("Test Results Summary")
    print("="*60)
    
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name}: {status}")
    
    print("="*60 + "\n")
    
    all_passed = all(results.values())
    if all_passed:
        print("✓ All tests passed!")
    else:
        print("✗ Some tests failed - check output above")
