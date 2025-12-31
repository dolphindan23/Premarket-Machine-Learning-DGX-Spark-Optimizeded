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


def test_multirun_ensemble_prediction(k_seeds=3, seed_base=42):
    """
    Regression test for multi-run prediction with ensemble models.
    Validates that all K seeds produce predictions and aggregation works correctly.
    This tests the fix for 'dict' object has no attribute 'predict' bug.
    """
    from utils.seed import set_global_seed, aggregate_runs
    from utils.predictor import StockPredictor
    import pandas as pd
    
    lookback = 60
    days_ahead = 5
    mc_samples = 5
    
    np.random.seed(seed_base)
    data = np.sin(np.linspace(0, 4*np.pi, 200)) * 50 + 150
    data = data.reshape(-1, 1)
    
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)
    
    predictor = StockPredictor()
    
    errors = []
    run_outputs = []
    
    for run_i in range(k_seeds):
        seed = seed_base + run_i
        set_global_seed(seed)
        
        ensemble_model = create_mock_ensemble(lookback)
        
        try:
            result = predictor._forecast_future(
                model=ensemble_model,
                scaled_data=scaled_data,
                scaler=scaler,
                lookback=lookback,
                days_ahead=days_ahead,
                mc_samples=mc_samples,
                progress_callback=None
            )
            
            if 'predictions' not in result or len(result['predictions']) != days_ahead:
                errors.append(f"Seed {seed}: Missing or wrong-length predictions")
            else:
                df = pd.DataFrame({
                    'predicted_price': result['predictions'],
                    'uncertainty': result['uncertainties']
                })
                run_outputs.append({'df': df, 'seed': seed})
        except Exception as e:
            errors.append(f"Seed {seed} FAILED: {e}")
    
    if len(run_outputs) != k_seeds:
        errors.append(f"Only {len(run_outputs)}/{k_seeds} seeds produced predictions")
    
    if len(run_outputs) > 1:
        try:
            aggregated = aggregate_runs(run_outputs)
            
            if aggregated is None:
                errors.append("aggregate_runs returned None")
            elif 'predictions_df' not in aggregated:
                errors.append("aggregate_runs missing predictions_df")
            elif 'between_run_std' not in aggregated:
                errors.append("aggregate_runs missing between_run_std")
            elif 'seeds_used' not in aggregated:
                errors.append("aggregate_runs missing seeds_used")
            elif len(aggregated['seeds_used']) != k_seeds:
                errors.append(f"seeds_used has wrong length: {len(aggregated['seeds_used'])} vs {k_seeds}")
            else:
                pred_df = aggregated['predictions_df']
                if len(pred_df) != days_ahead:
                    errors.append(f"Aggregated predictions wrong length: {len(pred_df)} vs {days_ahead}")
                if 'between_run_std' not in pred_df.columns:
                    errors.append("Missing between_run_std column in aggregated df")
                
        except Exception as e:
            errors.append(f"aggregate_runs FAILED: {e}")
    
    return {
        'test_name': 'multirun_ensemble_prediction',
        'k_seeds': k_seeds,
        'success': len(errors) == 0,
        'errors': errors,
        'runs_completed': len(run_outputs)
    }


def run_multirun_test():
    """Run the multi-run ensemble regression test."""
    print("\n" + "=" * 60)
    print("Multi-Run Ensemble Regression Test")
    print("=" * 60)
    
    result = test_multirun_ensemble_prediction(k_seeds=3, seed_base=42)
    
    if result['success']:
        print(f"  PASS: {result['test_name']}")
        print(f"    K seeds: {result['k_seeds']}")
        print(f"    Runs completed: {result['runs_completed']}/{result['k_seeds']}")
    else:
        print(f"  FAIL: {result['test_name']}")
        for err in result['errors']:
            print(f"    - {err}")
    
    print("=" * 60)
    return result['success'], result


if __name__ == '__main__':
    success1, _ = run_all_tests()
    success2, _ = run_multirun_test()
    sys.exit(0 if (success1 and success2) else 1)
