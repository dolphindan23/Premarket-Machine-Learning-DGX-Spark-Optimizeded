"""
Unified Options Service
Facade for CPU/GPU pricing with automatic backend selection
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Literal
from .core import OptionSpec, black_scholes_price, calculate_greeks, implied_volatility, strategy_payoff
from .gpu import batch_price_surface, batch_time_decay, CUPY_AVAILABLE


class OptionsService:
    """
    Unified options pricing service with automatic GPU acceleration
    Optimized for DGX Spark GB10 unified memory architecture
    """
    
    def __init__(self, use_gpu: bool = False):
        """
        Initialize options service
        
        Args:
            use_gpu: Enable GPU acceleration (requires CuPy)
        """
        self.use_gpu = use_gpu and CUPY_AVAILABLE
        if self.use_gpu:
            print("✓ Options Service: GPU acceleration enabled (CuPy)")
        else:
            print("✓ Options Service: CPU mode (NumPy)")
    
    def price_option(self, spec: OptionSpec) -> Dict[str, float]:
        """Calculate option price and Greeks"""
        return calculate_greeks(spec)
    
    def calculate_iv(self, market_price: float, spec: OptionSpec) -> float:
        """Calculate implied volatility"""
        return implied_volatility(market_price, spec)
    
    def generate_price_surface(
        self,
        spot_range: tuple,
        vol_range: tuple,
        base_spec: OptionSpec,
        num_points: int = 20
    ) -> pd.DataFrame:
        """
        Generate price surface over spot × volatility grid
        
        Returns:
            DataFrame with columns: spot, volatility, price
        """
        spots = np.linspace(spot_range[0], spot_range[1], num_points)
        vols = np.linspace(vol_range[0], vol_range[1], num_points)
        
        base_params = {
            'strike': base_spec.strike,
            'rate': base_spec.rate,
            'maturity': base_spec.maturity,
            'div_yield': base_spec.div_yield,
        }
        
        surface = batch_price_surface(
            spots, vols, base_params, 
            option_type=base_spec.option_type,
            use_gpu=self.use_gpu
        )
        
        # Convert to DataFrame for Plotly
        S_grid, V_grid = np.meshgrid(spots, vols, indexing='ij')
        
        return pd.DataFrame({
            'spot': S_grid.flatten(),
            'volatility': V_grid.flatten(),
            'price': surface.flatten(),
        })
    
    def generate_time_decay(
        self,
        days: List[int],
        base_spec: OptionSpec
    ) -> pd.DataFrame:
        """
        Generate time decay curve
        
        Returns:
            DataFrame with columns: days, price, theta
        """
        base_params = {
            'spot': base_spec.spot,
            'strike': base_spec.strike,
            'rate': base_spec.rate,
            'volatility': base_spec.volatility,
            'div_yield': base_spec.div_yield,
        }
        
        prices, thetas = batch_time_decay(
            days, base_params,
            option_type=base_spec.option_type,
            use_gpu=self.use_gpu
        )
        
        return pd.DataFrame({
            'days': days,
            'price': prices,
            'theta': thetas,
        })
    
    def evaluate_strategy(
        self,
        positions: List[Dict],
        spot_range: tuple,
        num_points: int = 100
    ) -> Dict:
        """
        Evaluate multi-leg options strategy payoff at expiry
        
        Args:
            positions: List of dicts with keys: strike, quantity, premium, option_type
            spot_range: (min_spot, max_spot) for payoff diagram
            
        Returns:
            Dict with spot prices, leg P&Ls, and total P&L
        """
        spot_prices = np.linspace(spot_range[0], spot_range[1], num_points)
        return strategy_payoff(spot_prices, positions)
