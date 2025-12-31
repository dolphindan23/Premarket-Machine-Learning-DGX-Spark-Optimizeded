"""
Seed control utility for reproducible training runs.
"""
import random
import numpy as np

def set_global_seed(seed: int):
    """
    Set global seeds for reproducibility across random, numpy, and tensorflow.
    Call before each training run to ensure deterministic initialization.
    """
    random.seed(seed)
    np.random.seed(seed)
    
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def aggregate_runs(run_outputs: list) -> dict:
    """
    Aggregate K run outputs into final result with combined uncertainty.
    
    Args:
        run_outputs: List of prediction DataFrames, each containing
                     'predicted_price' and 'uncertainty' columns.
    
    Returns:
        dict with:
            - predictions_df: Aggregated DataFrame with mean predictions
            - within_run_std: Mean of per-run uncertainties (MC dropout/ensemble)
            - between_run_std: Std of predictions across runs (seed instability)
            - total_std: Combined uncertainty sqrt(within^2 + between^2)
            - seeds_used: List of seeds used
    """
    import pandas as pd
    
    if not run_outputs:
        return None
    
    if len(run_outputs) == 1:
        df = run_outputs[0]['df']
        return {
            'predictions_df': df,
            'within_run_std': df['uncertainty'].mean() if 'uncertainty' in df.columns else 0.0,
            'between_run_std': 0.0,
            'total_std': df['uncertainty'].mean() if 'uncertainty' in df.columns else 0.0,
            'seeds_used': [run_outputs[0].get('seed', 42)]
        }
    
    all_predictions = []
    all_uncertainties = []
    seeds_used = []
    
    for run in run_outputs:
        df = run['df']
        all_predictions.append(df['predicted_price'].values)
        if 'uncertainty' in df.columns:
            all_uncertainties.append(df['uncertainty'].values)
        seeds_used.append(run.get('seed', 42))
    
    predictions_array = np.array(all_predictions)
    mean_predictions = np.mean(predictions_array, axis=0)
    between_run_std = np.std(predictions_array, axis=0)
    
    if all_uncertainties:
        uncertainties_array = np.array(all_uncertainties)
        within_run_std = np.mean(uncertainties_array, axis=0)
        total_std = np.sqrt(within_run_std**2 + between_run_std**2)
    else:
        within_run_std = np.zeros_like(mean_predictions)
        total_std = between_run_std
    
    base_df = run_outputs[0]['df'].copy()
    base_df['predicted_price'] = mean_predictions
    base_df['uncertainty'] = total_std
    base_df['within_run_std'] = within_run_std
    base_df['between_run_std'] = between_run_std
    
    return {
        'predictions_df': base_df,
        'within_run_std': float(np.mean(within_run_std)),
        'between_run_std': float(np.mean(between_run_std)),
        'total_std': float(np.mean(total_std)),
        'seeds_used': seeds_used
    }
