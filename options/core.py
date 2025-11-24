"""
Core Black-Scholes Options Pricing (CPU Vectorized)
Portable NumPy implementation with scipy fallback
"""

import numpy as np
from typing import Dict, Literal, Optional
from dataclasses import dataclass

try:
    from scipy.stats import norm
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


@dataclass
class OptionSpec:
    """European option specification"""
    spot: float
    strike: float
    rate: float
    volatility: float
    maturity: float  # years
    div_yield: float = 0.0
    option_type: Literal["call", "put"] = "call"


def _norm_pdf(x):
    """Standard normal PDF"""
    return (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * x ** 2)


def _norm_cdf(x):
    """Standard normal CDF"""
    if SCIPY_AVAILABLE:
        return norm.cdf(x)
    else:
        return 0.5 * (1.0 + np.erf(x / np.sqrt(2.0)))


def calculate_d1_d2(S, K, T, r, sigma, q=0.0):
    """Calculate d1 and d2 parameters for Black-Scholes"""
    epsilon = 1e-8
    sigma = np.maximum(sigma, epsilon)
    T = np.maximum(T, epsilon)
    
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def black_scholes_price(spec: OptionSpec) -> float:
    """Calculate Black-Scholes option price"""
    S, K, r, sigma, T, q = spec.spot, spec.strike, spec.rate, spec.volatility, spec.maturity, spec.div_yield
    
    d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)
    
    if spec.option_type == 'call':
        price = S * np.exp(-q * T) * _norm_cdf(d1) - K * np.exp(-r * T) * _norm_cdf(d2)
    else:
        price = K * np.exp(-r * T) * _norm_cdf(-d2) - S * np.exp(-q * T) * _norm_cdf(-d1)
    
    return float(price)


def calculate_greeks(spec: OptionSpec) -> Dict[str, float]:
    """Calculate option Greeks"""
    S, K, r, sigma, T, q = spec.spot, spec.strike, spec.rate, spec.volatility, spec.maturity, spec.div_yield
    
    d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)
    pdf_d1 = _norm_pdf(d1)
    sqrt_T = np.sqrt(T)
    exp_rT = np.exp(-r * T)
    exp_qT = np.exp(-q * T)
    
    # Delta
    if spec.option_type == 'call':
        delta = exp_qT * _norm_cdf(d1)
    else:
        delta = exp_qT * (_norm_cdf(d1) - 1)
    
    # Gamma (same for calls and puts)
    gamma = exp_qT * pdf_d1 / (S * sigma * sqrt_T)
    
    # Vega (per 1% vol change)
    vega = S * exp_qT * pdf_d1 * sqrt_T / 100.0
    
    # Theta (daily decay)
    theta_common = -(S * exp_qT * pdf_d1 * sigma) / (2 * sqrt_T)
    if spec.option_type == 'call':
        theta = theta_common + q * S * exp_qT * _norm_cdf(d1) - r * K * exp_rT * _norm_cdf(d2)
    else:
        theta = theta_common - q * S * exp_qT * _norm_cdf(-d1) + r * K * exp_rT * _norm_cdf(-d2)
    theta = theta / 365.0
    
    # Rho
    if spec.option_type == 'call':
        rho = K * T * exp_rT * _norm_cdf(d2) / 100.0
    else:
        rho = -K * T * exp_rT * _norm_cdf(-d2) / 100.0
    
    # Vanna
    vanna = -exp_qT * pdf_d1 * d2 / sigma
    
    price = black_scholes_price(spec)
    
    return {
        "price": price,
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "theta": float(theta),
        "rho": float(rho),
        "vanna": float(vanna),
    }


def implied_volatility(target_price: float, spec: OptionSpec, max_iter: int = 100, tol: float = 1e-5) -> float:
    """Calculate implied volatility using Newton-Raphson"""
    sigma = 0.5  # Initial guess
    
    for _ in range(max_iter):
        test_spec = OptionSpec(
            spot=spec.spot,
            strike=spec.strike,
            rate=spec.rate,
            volatility=sigma,
            maturity=spec.maturity,
            div_yield=spec.div_yield,
            option_type=spec.option_type
        )
        
        price = black_scholes_price(test_spec)
        greeks = calculate_greeks(test_spec)
        vega = greeks["vega"] * 100.0  # Undo normalization
        
        diff = target_price - price
        
        if abs(diff) < tol:
            break
        
        if abs(vega) < 1e-8:
            break
        
        sigma = sigma + diff / vega
        sigma = max(0.01, min(sigma, 5.0))  # Clamp to reasonable range
    
    return sigma


def strategy_payoff(spot_prices: np.ndarray, positions: list) -> Dict:
    """Calculate strategy payoff at expiry"""
    total_pnl = np.zeros_like(spot_prices)
    leg_pnls = []
    leg_labels = []
    
    for pos in positions:
        K = pos['strike']
        qty = pos['quantity']
        premium = pos.get('premium', 0)
        option_type = pos['option_type']
        
        if option_type == 'call':
            intrinsic = np.maximum(spot_prices - K, 0.0)
        else:
            intrinsic = np.maximum(K - spot_prices, 0.0)
        
        pnl = qty * (intrinsic - premium)
        leg_pnls.append(pnl)
        total_pnl += pnl
        leg_labels.append(f"{qty:+.0f}x {option_type.upper()} K={K}")
    
    return {
        "spot": spot_prices,
        "leg_pnls": leg_pnls,
        "leg_labels": leg_labels,
        "total_pnl": total_pnl,
    }
