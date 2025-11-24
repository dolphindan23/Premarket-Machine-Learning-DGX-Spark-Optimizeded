"""
Robust Options Calculator & Feature Generator
Optimized for: NVIDIA DGX Spark (GB10 Grace Blackwell)
Portable to: Replit / Standard x86 / ARM64

Integrates logic from:
- Black-Scholes-Merton (Standard & Vectorized)
- Greeks (Delta, Gamma, Vega, Theta, Rho, Vanna, Charm)
- Implied Volatility (Newton-Raphson Solver)
"""

import math
import time

# -----------------------------------------------------------------------------
# HARDWARE OPTIMIZATION LAYER
# -----------------------------------------------------------------------------
# The DGX Spark uses the GB10 Superchip. We prefer CuPy for GPU acceleration.
# On Replit (CPU), we fall back to NumPy.
try:
    import cupy as xp
    import cupyx.scipy.special as xp_special
    PLATFORM = "DGX_SPARK_GPU"
    print(f"[{PLATFORM}] NVIDIA CUDA Acceleration Enabled (CuPy detected).")
except ImportError:
    import numpy as xp
    import scipy.special as xp_special
    PLATFORM = "CPU_STANDARD"
    print(f"[{PLATFORM}] Running on Standard CPU (NumPy).")

# Precision settings: 'float32' for ML speed, 'float64' for Pricing accuracy
DTYPE = xp.float32 

class OptionsCalculator:
    def __init__(self):
        """
        Initialize the calculator.
        No specific state required as formulas are functional/stateless
        to allow easy parallelization in ML pipelines.
        """
        pass

    def _n_pdf(self, x):
        """Standard Normal Probability Density Function."""
        return (1.0 / xp.sqrt(2.0 * xp.pi)) * xp.exp(-0.5 * x ** 2)

    def _n_cdf(self, x):
        """Standard Normal Cumulative Distribution Function."""
        # Check if using cupy or numpy for the erf implementation
        if PLATFORM == "DGX_SPARK_GPU":
            return 0.5 * (1 + xp_special.erf(x / xp.sqrt(2.0)))
        else:
            from scipy.stats import norm
            return norm.cdf(x)

    def calculate_d1_d2(self, S, K, T, r, sigma):
        """
        Calculates d1 and d2 parameters.
        S: Spot Price
        K: Strike Price
        T: Time to Expiration (in years)
        r: Risk-free interest rate
        sigma: Volatility (sigma)
        """
        # Avoid division by zero for T or sigma close to 0
        epsilon = 1e-8
        sigma = xp.maximum(sigma, epsilon)
        T = xp.maximum(T, epsilon)
        
        d1 = (xp.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * xp.sqrt(T))
        d2 = d1 - sigma * xp.sqrt(T)
        return d1, d2

    def price(self, S, K, T, r, sigma, option_type='call'):
        """
        Vectorized Black-Scholes Pricing.
        Can handle single values or huge arrays for ML batches.
        """
        S = xp.asarray(S, dtype=DTYPE)
        K = xp.asarray(K, dtype=DTYPE)
        T = xp.asarray(T, dtype=DTYPE)
        r = xp.asarray(r, dtype=DTYPE)
        sigma = xp.asarray(sigma, dtype=DTYPE)

        d1, d2 = self.calculate_d1_d2(S, K, T, r, sigma)
        
        if option_type == 'call':
            price = S * self._n_cdf(d1) - K * xp.exp(-r * T) * self._n_cdf(d2)
        else:
            price = K * xp.exp(-r * T) * self._n_cdf(-d2) - S * self._n_cdf(-d1)
            
        return price

    def get_greeks(self, S, K, T, r, sigma, option_type='call'):
        """
        Returns a dictionary of Greeks. 
        Critical features for ML Models to understand curvature and decay.
        """
        S = xp.asarray(S, dtype=DTYPE)
        K = xp.asarray(K, dtype=DTYPE)
        T = xp.asarray(T, dtype=DTYPE)
        r = xp.asarray(r, dtype=DTYPE)
        sigma = xp.asarray(sigma, dtype=DTYPE)

        d1, d2 = self.calculate_d1_d2(S, K, T, r, sigma)
        pdf_d1 = self._n_pdf(d1)
        sqrt_T = xp.sqrt(T)
        exp_rT = xp.exp(-r * T)

        # 1. Delta
        if option_type == 'call':
            delta = self._n_cdf(d1)
        else:
            delta = self._n_cdf(d1) - 1

        # 2. Gamma (Same for Call and Put)
        gamma = pdf_d1 / (S * sigma * sqrt_T)

        # 3. Vega (Same for Call and Put)
        vega = S * pdf_d1 * sqrt_T / 100.0 # Normalized

        # 4. Theta
        theta_common = -(S * pdf_d1 * sigma) / (2 * sqrt_T)
        if option_type == 'call':
            theta = theta_common - r * K * exp_rT * self._n_cdf(d2)
        else:
            theta = theta_common + r * K * exp_rT * self._n_cdf(-d2)
        theta = theta / 365.0 # Daily decay

        # 5. Rho
        if option_type == 'call':
            rho = K * T * exp_rT * self._n_cdf(d2)
        else:
            rho = -K * T * exp_rT * self._n_cdf(-d2)
        rho = rho / 100.0

        # 6. Vanna (dDelta/dVol) - Useful for Skew prediction
        vanna = -pdf_d1 * d2 / sigma

        return {
            "Delta": delta,
            "Gamma": gamma,
            "Vega": vega,
            "Theta": theta,
            "Rho": rho,
            "Vanna": vanna
        }

    def implied_volatility(self, market_price, S, K, T, r, option_type='call', max_iter=100, tol=1e-5):
        """
        Vectorized Newton-Raphson Solver for IV.
        Essential for training ML models on 'Real Vol' vs 'Implied Vol'.
        """
        market_price = xp.asarray(market_price, dtype=DTYPE)
        S = xp.asarray(S, dtype=DTYPE)
        K = xp.asarray(K, dtype=DTYPE)
        T = xp.asarray(T, dtype=DTYPE)
        r = xp.asarray(r, dtype=DTYPE)

        # Initial Guess (0.5 is a safe generic start)
        sigma = xp.full_like(market_price, 0.5, dtype=DTYPE)

        for i in range(max_iter):
            price = self.price(S, K, T, r, sigma, option_type)
            vega = self.get_greeks(S, K, T, r, sigma, option_type)["Vega"] * 100.0 # Undo normalization for solver
            
            diff = market_price - price
            
            # Avoid division by zero in gradient
            vega = xp.where(vega == 0, 1e-8, vega)
            
            # Update step
            step = diff / vega
            sigma = sigma + step
            
            # Check convergence (if all differences are small)
            if xp.max(xp.abs(diff)) < tol:
                break
        
        return sigma

# -----------------------------------------------------------------------------
# PORTABILITY / TESTING BLOCK
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # This block validates the logic before you port it to your ML Pipeline
    
    calc = OptionsCalculator()

    # Test Inputs (Single Option)
    S = 100.0   # Spot Price
    K = 105.0   # Strike Price
    T = 0.5     # Time (Years)
    r = 0.05    # Risk Free Rate (5%)
    vol = 0.2   # Volatility (20%)

    print("-" * 50)
    print(f"HARDWARE CONTEXT: {PLATFORM}")
    print("-" * 50)

    # 1. Pricing Test
    call_price = calc.price(S, K, T, r, vol, 'call')
    put_price = calc.price(S, K, T, r, vol, 'put')
    print(f"Call Price: {call_price:.4f}")
    print(f"Put Price:  {put_price:.4f}")

    # 2. Greeks Test
    greeks = calc.get_greeks(S, K, T, r, vol, 'call')
    print("\nGreeks (Call):")
    for key, val in greeks.items():
        print(f"  {key}: {val:.5f}")

    # 3. Batch Processing / AI Benchmark
    # Simulating a massive batch of options (e.g., full market sweep)
    # On DGX Spark, this array size can be increased to millions.
    print(f"\nRunning High-Performance Batch Test (Simulated 1,000,000 options)...")
    
    num_options = 1_000_000
    
    # Random data generation (Vectorized)
    # Using xp (numpy or cupy) ensures data is created on the correct device
    S_batch = xp.random.uniform(50, 150, num_options).astype(DTYPE)
    K_batch = xp.random.uniform(50, 150, num_options).astype(DTYPE)
    T_batch = xp.random.uniform(0.1, 2.0, num_options).astype(DTYPE)
    r_batch = xp.full(num_options, 0.05, dtype=DTYPE)
    vol_batch = xp.random.uniform(0.1, 0.5, num_options).astype(DTYPE)

    start_time = time.time()
    
    # Massive Parallel Calculation
    prices = calc.price(S_batch, K_batch, T_batch, r_batch, vol_batch, 'call')
    # Force synchronization if on GPU to get accurate timing
    if PLATFORM == "DGX_SPARK_GPU":
        xp.cuda.Stream.null.synchronize()
        
    end_time = time.time()
    
    print(f"Batch Processing Completed in: {end_time - start_time:.4f} seconds")
    print(f"Throughput: {num_options / (end_time - start_time):.0f} options/sec")
