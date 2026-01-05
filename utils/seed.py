"""
Seed control utility for reproducible training runs.
"""
import os
import random
import logging
import numpy as np

logger = logging.getLogger(__name__)

def set_global_seed(seed: int):
    """
    Set global seeds for reproducibility across random, numpy, tensorflow, and torch.
    Call before each training run to ensure deterministic initialization.
    
    Note: PYTHONHASHSEED is set best-effort; for full effect it should be set
    before interpreter starts, but setting here still helps some operations.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    random.seed(seed)
    np.random.seed(seed)
    
    try:
        from utils.tf_cpu_guard import force_tf_cpu
        tf = force_tf_cpu()
        tf.random.set_seed(seed)
    except ImportError:
        pass
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _extract_df(run: dict):
    """Extract DataFrame from run output, handling both 'df' and 'predictions_df' keys."""
    if "predictions_df" in run and run["predictions_df"] is not None:
        return run["predictions_df"]
    return run.get("df")


def _get_alignment_keys(df) -> list:
    """Get alignment keys from DataFrame (date column or index)."""
    if "date" in df.columns:
        return df["date"].astype(str).tolist()
    return df.index.astype(str).tolist()


def aggregate_runs(run_outputs: list) -> dict:
    """
    Aggregate K run outputs into final result with combined uncertainty.
    
    Args:
        run_outputs: List of dicts containing 'df' or 'predictions_df' DataFrames,
                     each with 'predicted_price' and 'uncertainty' columns.
    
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
        df = _extract_df(run_outputs[0])
        return {
            'predictions_df': df,
            'within_run_std': df['uncertainty'].mean() if 'uncertainty' in df.columns else 0.0,
            'between_run_std': 0.0,
            'total_std': df['uncertainty'].mean() if 'uncertainty' in df.columns else 0.0,
            'seeds_used': [run_outputs[0].get('seed', 42)]
        }
    
    dfs = [_extract_df(run) for run in run_outputs]
    
    base_keys = _get_alignment_keys(dfs[0])
    base_len = len(dfs[0])
    for i, df in enumerate(dfs[1:], start=1):
        if len(df) != base_len:
            raise ValueError(f"Multi-run outputs differ in length: run 0 has {base_len}, run {i} has {len(df)}")
        run_keys = _get_alignment_keys(df)
        if run_keys != base_keys:
            raise ValueError(f"Multi-run outputs misaligned (date/index differs between run 0 and run {i}).")
    
    all_predictions = []
    all_uncertainties = []
    seeds_used = []
    
    for run, df in zip(run_outputs, dfs):
        all_predictions.append(df['predicted_price'].values)
        if 'uncertainty' in df.columns:
            all_uncertainties.append(df['uncertainty'].values)
        seeds_used.append(run.get('seed', 42))
    
    predictions_array = np.array(all_predictions)
    mean_predictions = np.mean(predictions_array, axis=0)
    between_run_std = np.std(predictions_array, axis=0, ddof=1)
    
    if all_uncertainties:
        uncertainties_array = np.array(all_uncertainties)
        within_run_std = np.mean(uncertainties_array, axis=0)
        total_std = np.sqrt(within_run_std**2 + between_run_std**2)
    else:
        within_run_std = np.zeros_like(mean_predictions)
        total_std = between_run_std
    
    mean_between_std = float(np.mean(between_run_std))
    if mean_between_std < 1e-6:
        logger.info(
            "Multi-run (k=%d) produced near-zero between_run_std (%.2e). "
            "This is normal for deterministic models (tree/boosting). "
            "For deep models, check if seeds are affecting training.",
            len(run_outputs), mean_between_std
        )
    
    base_df = dfs[0].copy()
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
