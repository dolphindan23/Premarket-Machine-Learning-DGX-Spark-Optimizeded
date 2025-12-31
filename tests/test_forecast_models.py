"""
Minimal regression test for _forecast_future() across all model types.
Tests: lstm, xgboost, random_forest, ensemble
Validates: output length, finite values, uncertainty > 0
"""
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.preprocessing import MinMaxScaler


def create_mock_deep_model(lookback):
    """Create a mock Keras-like model for testing."""
    class MockDeepModel:
        def __call__(self, X, training=False):
            val = float(np.mean(X.flatten()) + np.random.normal(0, 0.01))
            class Result:
                def __init__(self, v):
                    self._val = v
                def numpy(self):
                    return np.array([[self._val]])
            return Result(val)
        
        def predict(self, X, verbose=0):
            val = float(np.mean(X.flatten()) + np.random.normal(0, 0.01))
            return np.array([[val]])
    
    return MockDeepModel()


def create_mock_tree_model(lookback):
    """Create a mock XGBoost/RandomForest-like model for testing."""
    class MockTreeModel:
        def predict(self, X):
            # Tree models return 1D array, X is (1, lookback)
            val = float(np.mean(X.flatten()) + np.random.normal(0, 0.01))
            return np.array([val])
    
    return MockTreeModel()


def create_mock_ensemble(lookback):
    """Create a mock ensemble model for testing."""
    return {
        'model_type': 'ensemble',
        'weights': {'lstm': 0.4, 'xgboost': 0.3, 'random_forest': 0.3},
        'sub_models': {
            'lstm': create_mock_deep_model(lookback),
            'xgboost': create_mock_tree_model(lookback),
            'random_forest': create_mock_tree_model(lookback)
        }
    }


def test_forecast_model(model_type, model, lookback=60, days_ahead=10, mc_samples=10):
    """Test a single model type and return results."""
    from utils.predictor import StockPredictor
    
    np.random.seed(42)
    data = np.sin(np.linspace(0, 4*np.pi, 200)) * 50 + 150
    data = data.reshape(-1, 1)
    
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)
    
    predictor = StockPredictor()
    
    result = predictor._forecast_future(
        model=model,
        scaled_data=scaled_data,
        scaler=scaler,
        lookback=lookback,
        days_ahead=days_ahead,
        mc_samples=mc_samples,
        progress_callback=None
    )
    
    predictions = result['predictions']
    uncertainties = result['uncertainties']
    
    errors = []
    
    if len(predictions) != days_ahead:
        errors.append(f"Output length mismatch: expected {days_ahead}, got {len(predictions)}")
    
    if not all(np.isfinite(p) for p in predictions):
        errors.append("Non-finite values in predictions")
    
    if not all(np.isfinite(u) for u in uncertainties):
        errors.append("Non-finite values in uncertainties")
    
    if not all(u > 0 for u in uncertainties):
        errors.append(f"Uncertainty not > 0 for all steps: {uncertainties}")
    
    if 'baseline' not in result:
        errors.append("Missing baseline comparison in result")
    
    if 'beats_baseline' not in result:
        errors.append("Missing beats_baseline flag in result")
    
    return {
        'model_type': model_type,
        'success': len(errors) == 0,
        'errors': errors,
        'predictions_sample': predictions[:3] if predictions else [],
        'uncertainties_sample': uncertainties[:3] if uncertainties else [],
        'beats_baseline': result.get('beats_baseline'),
        'baseline_warning': result.get('baseline_warning')
    }


def run_all_tests():
    """Run regression tests for all model types."""
    lookback = 60
    
    test_cases = [
        ('lstm', create_mock_deep_model(lookback)),
        ('xgboost', create_mock_tree_model(lookback)),
        ('random_forest', create_mock_tree_model(lookback)),
        ('ensemble', create_mock_ensemble(lookback))
    ]
    
    results = []
    all_passed = True
    
    print("=" * 60)
    print("Forecast Model Regression Tests")
    print("=" * 60)
    
    for model_type, model in test_cases:
        print(f"\nTesting {model_type}...")
        result = test_forecast_model(model_type, model, lookback=lookback)
        results.append(result)
        
        if result['success']:
            print(f"  PASS: {model_type}")
            print(f"    Predictions (first 3): {[f'{p:.2f}' for p in result['predictions_sample']]}")
            print(f"    Uncertainties (first 3): {[f'{u:.4f}' for u in result['uncertainties_sample']]}")
            print(f"    Beats baseline: {result['beats_baseline']}")
        else:
            print(f"  FAIL: {model_type}")
            for err in result['errors']:
                print(f"    - {err}")
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
    print("=" * 60)
    
    return all_passed, results


if __name__ == '__main__':
    success, _ = run_all_tests()
    sys.exit(0 if success else 1)
