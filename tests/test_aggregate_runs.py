"""
Unit tests for aggregate_runs() in utils/seed.py.
Validates the uncertainty math with synthetic known-variance data.
"""
import numpy as np
import pandas as pd
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.seed import aggregate_runs


def test_k1_returns_original_uncertainty():
    """
    k=1: between_run_std should be 0, total_std should equal within_run_std.
    """
    df = pd.DataFrame({
        'predicted_price': [100.0, 101.0, 102.0],
        'uncertainty': [5.0, 6.0, 7.0]
    })
    run_outputs = [{'df': df, 'seed': 42}]
    
    result = aggregate_runs(run_outputs)
    
    errors = []
    
    if result['between_run_std'] != 0.0:
        errors.append(f"k=1: between_run_std should be 0, got {result['between_run_std']}")
    
    expected_within = df['uncertainty'].mean()
    if abs(result['within_run_std'] - expected_within) > 1e-9:
        errors.append(f"k=1: within_run_std should be {expected_within}, got {result['within_run_std']}")
    
    if abs(result['total_std'] - expected_within) > 1e-9:
        errors.append(f"k=1: total_std should equal within_run_std ({expected_within}), got {result['total_std']}")
    
    pred_df = result['predictions_df']
    if not np.allclose(pred_df['predicted_price'].values, df['predicted_price'].values):
        errors.append("k=1: predictions should be unchanged")
    if not np.allclose(pred_df['uncertainty'].values, df['uncertainty'].values):
        errors.append("k=1: uncertainty column should be unchanged")
    
    return {'test': 'k1_returns_original_uncertainty', 'success': len(errors) == 0, 'errors': errors}


def test_k3_computes_between_run_std():
    """
    k>1: between_run_std should be np.std(predictions, ddof=1),
    total_std should be sqrt(within^2 + between^2).
    """
    predictions_run0 = [100.0, 101.0, 102.0]
    predictions_run1 = [102.0, 103.0, 104.0]
    predictions_run2 = [104.0, 105.0, 106.0]
    
    uncertainty_run0 = [5.0, 5.0, 5.0]
    uncertainty_run1 = [5.0, 5.0, 5.0]
    uncertainty_run2 = [5.0, 5.0, 5.0]
    
    run_outputs = [
        {'df': pd.DataFrame({'predicted_price': predictions_run0, 'uncertainty': uncertainty_run0}), 'seed': 42},
        {'df': pd.DataFrame({'predicted_price': predictions_run1, 'uncertainty': uncertainty_run1}), 'seed': 43},
        {'df': pd.DataFrame({'predicted_price': predictions_run2, 'uncertainty': uncertainty_run2}), 'seed': 44}
    ]
    
    result = aggregate_runs(run_outputs)
    
    all_preds = np.array([predictions_run0, predictions_run1, predictions_run2])
    expected_mean = np.mean(all_preds, axis=0)
    expected_between_std = np.std(all_preds, axis=0, ddof=1)
    
    all_uncert = np.array([uncertainty_run0, uncertainty_run1, uncertainty_run2])
    expected_within_std = np.mean(all_uncert, axis=0)
    expected_total_std = np.sqrt(expected_within_std**2 + expected_between_std**2)
    
    errors = []
    
    pred_df = result['predictions_df']
    if not np.allclose(pred_df['predicted_price'].values, expected_mean):
        errors.append(f"k>1: mean predictions mismatch. Expected {expected_mean}, got {pred_df['predicted_price'].values}")
    
    if not np.allclose(pred_df['between_run_std'].values, expected_between_std):
        errors.append(f"k>1: between_run_std column mismatch. Expected {expected_between_std}, got {pred_df['between_run_std'].values}")
    
    if not np.allclose(pred_df['within_run_std'].values, expected_within_std):
        errors.append(f"k>1: within_run_std column mismatch. Expected {expected_within_std}, got {pred_df['within_run_std'].values}")
    
    if not np.allclose(pred_df['uncertainty'].values, expected_total_std):
        errors.append(f"k>1: uncertainty (total_std) column mismatch. Expected {expected_total_std}, got {pred_df['uncertainty'].values}")
    
    expected_between_scalar = float(np.mean(expected_between_std))
    if abs(result['between_run_std'] - expected_between_scalar) > 1e-9:
        errors.append(f"k>1: scalar between_run_std mismatch. Expected {expected_between_scalar}, got {result['between_run_std']}")
    
    expected_total_scalar = float(np.mean(expected_total_std))
    if abs(result['total_std'] - expected_total_scalar) > 1e-9:
        errors.append(f"k>1: scalar total_std mismatch. Expected {expected_total_scalar}, got {result['total_std']}")
    
    if result['seeds_used'] != [42, 43, 44]:
        errors.append(f"k>1: seeds_used mismatch. Expected [42, 43, 44], got {result['seeds_used']}")
    
    return {'test': 'k3_computes_between_run_std', 'success': len(errors) == 0, 'errors': errors}


def test_k3_identical_predictions():
    """
    k>1 with identical predictions (valid for tree/deterministic models):
    between_run_std should be 0, total_std should equal within_run_std.
    """
    predictions = [100.0, 101.0, 102.0]
    uncertainty = [5.0, 6.0, 7.0]
    
    run_outputs = [
        {'df': pd.DataFrame({'predicted_price': predictions, 'uncertainty': uncertainty}), 'seed': 42},
        {'df': pd.DataFrame({'predicted_price': predictions, 'uncertainty': uncertainty}), 'seed': 43},
        {'df': pd.DataFrame({'predicted_price': predictions, 'uncertainty': uncertainty}), 'seed': 44}
    ]
    
    result = aggregate_runs(run_outputs)
    
    errors = []
    
    pred_df = result['predictions_df']
    if not np.allclose(pred_df['between_run_std'].values, 0.0):
        errors.append(f"Identical k>1: between_run_std should be 0, got {pred_df['between_run_std'].values}")
    
    expected_within = np.array(uncertainty)
    if not np.allclose(pred_df['uncertainty'].values, expected_within):
        errors.append(f"Identical k>1: total_std should equal within_run_std. Expected {expected_within}, got {pred_df['uncertainty'].values}")
    
    return {'test': 'k3_identical_predictions', 'success': len(errors) == 0, 'errors': errors}


def test_predictions_df_key_support():
    """
    Verify aggregate_runs handles 'predictions_df' key (not just 'df').
    """
    df = pd.DataFrame({
        'predicted_price': [100.0, 101.0],
        'uncertainty': [5.0, 6.0]
    })
    run_outputs = [{'predictions_df': df, 'seed': 42}]
    
    result = aggregate_runs(run_outputs)
    
    errors = []
    if result is None:
        errors.append("aggregate_runs returned None for predictions_df key")
    elif 'predictions_df' not in result:
        errors.append("Result missing predictions_df")
    
    return {'test': 'predictions_df_key_support', 'success': len(errors) == 0, 'errors': errors}


def run_all_aggregate_tests():
    """Run all aggregate_runs unit tests."""
    tests = [
        test_k1_returns_original_uncertainty,
        test_k3_computes_between_run_std,
        test_k3_identical_predictions,
        test_predictions_df_key_support
    ]
    
    print("=" * 60)
    print("aggregate_runs() Unit Tests")
    print("=" * 60)
    
    all_passed = True
    for test_fn in tests:
        result = test_fn()
        if result['success']:
            print(f"  PASS: {result['test']}")
        else:
            print(f"  FAIL: {result['test']}")
            for err in result['errors']:
                print(f"    - {err}")
            all_passed = False
    
    print("=" * 60)
    if all_passed:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
    print("=" * 60)
    
    return all_passed


if __name__ == '__main__':
    success = run_all_aggregate_tests()
    sys.exit(0 if success else 1)
