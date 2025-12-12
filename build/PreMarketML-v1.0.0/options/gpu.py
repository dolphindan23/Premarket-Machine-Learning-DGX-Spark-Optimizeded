"""
GPU-Accelerated Options Pricing (CuPy)
DGX Spark GB10 optimized with unified memory support
"""

import numpy as np
from scipy.special import erf as scipy_erf
from typing import Optional

try:
    import cupy as cp
    CUPY_AVAILABLE = True
    print("✓ CuPy detected - GPU acceleration enabled for options pricing")
except ImportError:
    CUPY_AVAILABLE = False
    cp = None


def get_array_module(use_gpu: bool = False):
    """Select NumPy or CuPy based on GPU availability"""
    if use_gpu and CUPY_AVAILABLE:
        return cp
    return np


def vectorized_erf(x, use_gpu: bool = False):
    """
    Error function (erf) with CPU/GPU support
    - CPU: uses scipy.special.erf (vectorized)
    - GPU: uses CuPy's native erf
    """
    if use_gpu and CUPY_AVAILABLE:
        return cp.erf(x)
    else:
        # SciPy's erf is already vectorized over NumPy arrays
        return scipy_erf(np.asarray(x))


def batch_price_surface(spots, vols, base_params, option_type='call', use_gpu=False):
    """
    Generate price surface over spot × volatility grid
    Optimized for DGX Spark unified memory architecture
    """
    xp = get_array_module(use_gpu)
    
    spots = xp.asarray(spots, dtype=xp.float64)
    vols = xp.asarray(vols, dtype=xp.float64)
    
    S_grid, V_grid = xp.meshgrid(spots, vols, indexing='ij')
    
    K = base_params['strike']
    r = base_params['rate']
    T = base_params['maturity']
    q = base_params.get('div_yield', 0.0)
    
    epsilon = 1e-8
    V_grid = xp.maximum(V_grid, epsilon)
    T = max(T, epsilon)
    
    sqrt_T = xp.sqrt(T)
    d1 = (xp.log(S_grid / K) + (r - q + 0.5 * V_grid**2) * T) / (V_grid * sqrt_T)
    d2 = d1 - V_grid * sqrt_T
    
    # CDF approximation using vectorized erf
    sqrt_2 = xp.sqrt(2.0)
    Nd1 = 0.5 * (1.0 + vectorized_erf(d1 / sqrt_2, use_gpu))
    Nd2 = 0.5 * (1.0 + vectorized_erf(d2 / sqrt_2, use_gpu))
    
    disc_r = xp.exp(-r * T)
    disc_q = xp.exp(-q * T)
    
    if option_type == 'call':
        price = S_grid * disc_q * Nd1 - K * disc_r * Nd2
    else:
        Nmd1 = 0.5 * (1.0 + vectorized_erf(-d1 / sqrt_2, use_gpu))
        Nmd2 = 0.5 * (1.0 + vectorized_erf(-d2 / sqrt_2, use_gpu))
        price = K * disc_r * Nmd2 - S_grid * disc_q * Nmd1
    
    # Convert back to NumPy for Streamlit compatibility
    if use_gpu and CUPY_AVAILABLE:
        return cp.asnumpy(price)
    return price


def batch_time_decay(days, base_params, option_type='call', use_gpu=False):
    """
    Calculate time decay curve across multiple days
    Leverages DGX Spark vectorization
    """
    xp = get_array_module(use_gpu)
    
    days_arr = xp.asarray(days, dtype=xp.float64)
    T_arr = days_arr / 365.0
    
    S = base_params['spot']
    K = base_params['strike']
    r = base_params['rate']
    sigma = base_params['volatility']
    q = base_params.get('div_yield', 0.0)
    
    prices = []
    thetas = []
    
    for T in T_arr:
        T = max(float(T), 1e-8)
        sqrt_T = xp.sqrt(T)
        
        d1 = (xp.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
        d2 = d1 - sigma * sqrt_T
        
        sqrt_2 = xp.sqrt(2.0)
        Nd1 = 0.5 * (1.0 + vectorized_erf(d1 / sqrt_2, use_gpu))
        Nd2 = 0.5 * (1.0 + vectorized_erf(d2 / sqrt_2, use_gpu))
        pdf_d1 = (1.0 / xp.sqrt(2.0 * xp.pi)) * xp.exp(-0.5 * d1**2)
        
        disc_r = xp.exp(-r * T)
        disc_q = xp.exp(-q * T)
        
        if option_type == 'call':
            price = S * disc_q * Nd1 - K * disc_r * Nd2
            theta = -(S * disc_q * pdf_d1 * sigma) / (2 * sqrt_T) + q * S * disc_q * Nd1 - r * K * disc_r * Nd2
        else:
            Nmd1 = 0.5 * (1.0 + vectorized_erf(-d1 / sqrt_2, use_gpu))
            Nmd2 = 0.5 * (1.0 + vectorized_erf(-d2 / sqrt_2, use_gpu))
            price = K * disc_r * Nmd2 - S * disc_q * Nmd1
            theta = -(S * disc_q * pdf_d1 * sigma) / (2 * sqrt_T) - q * S * disc_q * Nmd1 + r * K * disc_r * Nmd2
        
        theta = theta / 365.0  # Daily decay
        
        prices.append(float(price))
        thetas.append(float(theta))
    
    if use_gpu and CUPY_AVAILABLE:
        return cp.asnumpy(xp.array(prices)), cp.asnumpy(xp.array(thetas))
    return np.array(prices), np.array(thetas)
