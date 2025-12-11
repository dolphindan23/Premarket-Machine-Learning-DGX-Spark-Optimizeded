"""
options_engine.py

Robust, vectorized Black–Scholes options engine with:
- European call/put pricing (with dividends)
- Greeks (Delta, Gamma, Vega, Theta, Rho)
- Implied volatility (bisection, no SciPy)
- Scenario grids (spot, vol, time decay)
- Simple strategy payoff profiles (single legs & multi-leg)
- Optional CuPy GPU backend (for DGX Spark / CUDA); falls back to NumPy

Safe to run on:
- Your DGX Spark GB10 (with or without CuPy)
- Replit (no GPU; just NumPy)
- Any generic Linux / cloud VM
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Union, Sequence, Dict, Any, Tuple

import numpy as np

try:
    import cupy as cp  # Optional GPU backend
except Exception:
    cp = None

ArrayLike = Union[float, np.ndarray]


# -----------------------------------------------------------------------------
# Backend (NumPy vs CuPy)
# -----------------------------------------------------------------------------

@dataclass
class Backend:
    xp: Any      # numpy or cupy module
    on_gpu: bool


def get_backend(use_gpu: bool = False) -> Backend:
    """
    Choose NumPy (CPU) or CuPy (GPU) as the array backend.
    On Replit or non-GPU environments, this will silently fall back to NumPy.
    """
    if use_gpu and cp is not None:
        return Backend(xp=cp, on_gpu=True)
    return Backend(xp=np, on_gpu=False)


# -----------------------------------------------------------------------------
# Normal PDF / CDF (no SciPy dependency)
# -----------------------------------------------------------------------------

def _norm_pdf(x, xp):
    return 1.0 / xp.sqrt(2.0 * xp.pi) * xp.exp(-0.5 * x * x)


def _norm_cdf(x, xp):
    return 0.5 * (1.0 + xp.erf(x / xp.sqrt(2.0)))


# -----------------------------------------------------------------------------
# Option / Position dataclasses
# -----------------------------------------------------------------------------

@dataclass
class OptionSpec:
    """
    European option under Black–Scholes–Merton.

    All fields can be scalars or NumPy arrays of the same shape.
    """
    spot: ArrayLike          # S: underlying price
    strike: ArrayLike        # K
    rate: ArrayLike          # r: risk-free rate (cont. annual)
    volatility: ArrayLike    # sigma: annualized vol
    maturity: ArrayLike      # T: years to expiry
    div_yield: ArrayLike = 0.0  # q: dividend yield (cont.)
    option_type: Literal["call", "put"] = "call"


@dataclass
class OptionPosition:
    """
    A tradable option position:
    - spec: the OptionSpec (strike, maturity, etc.)
    - quantity: +1 for long, -1 for short, or any size (like 3 contracts)
    - premium: price paid/received per unit (if None, we’ll assume theoretical price)
    """
    spec: OptionSpec
    quantity: float = 1.0
    premium: Optional[float] = None


# -----------------------------------------------------------------------------
# Core Black–Scholes pricing & Greeks
# -----------------------------------------------------------------------------

def _bs_d1_d2(
    S, K, r, q, sigma, T, xp
) -> Tuple[Any, Any]:
    eps = 1e-12
    S = xp.asarray(S, dtype=xp.float64)
    K = xp.asarray(K, dtype=xp.float64)
    r = xp.asarray(r, dtype=xp.float64)
    q = xp.asarray(q, dtype=xp.float64)
    sigma = xp.asarray(sigma, dtype=xp.float64)
    T = xp.asarray(T, dtype=xp.float64)

    sigma = xp.maximum(sigma, eps)
    T = xp.maximum(T, eps)

    sqrtT = xp.sqrt(T)
    d1 = (xp.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    return d1, d2


def black_scholes_price(
    spec: OptionSpec,
    use_gpu: bool = False,
) -> np.ndarray:
    """
    European Black–Scholes–Merton price.
    Returns NumPy array (even if GPU is used internally).
    """
    backend = get_backend(use_gpu)
    xp = backend.xp

    d1, d2 = _bs_d1_d2(
        spec.spot,
        spec.strike,
        spec.rate,
        spec.div_yield,
        spec.volatility,
        spec.maturity,
        xp,
    )

    S = xp.asarray(spec.spot, dtype=xp.float64)
    K = xp.asarray(spec.strike, dtype=xp.float64)
    r = xp.asarray(spec.rate, dtype=xp.float64)
    q = xp.asarray(spec.div_yield, dtype=xp.float64)
    T = xp.asarray(spec.maturity, dtype=xp.float64)

    Nd1 = _norm_cdf(d1, xp)
    Nd2 = _norm_cdf(d2, xp)
    Nmd1 = _norm_cdf(-d1, xp)
    Nmd2 = _norm_cdf(-d2, xp)

    disc_r = xp.exp(-r * T)
    disc_q = xp.exp(-q * T)

    if spec.option_type == "call":
        price = S * disc_q * Nd1 - K * disc_r * Nd2
    elif spec.option_type == "put":
        price = K * disc_r * Nmd2 - S * disc_q * Nmd1
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    return xp.asnumpy(price) if backend.on_gpu else price


def black_scholes_greeks(
    spec: OptionSpec,
    use_gpu: bool = False,
    theta_per_day: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Price + Greeks: delta, gamma, vega, theta, rho, d1, d2.
    Theta defaults to per-day decay.
    """
    backend = get_backend(use_gpu)
    xp = backend.xp

    d1, d2 = _bs_d1_d2(
        spec.spot,
        spec.strike,
        spec.rate,
        spec.div_yield,
        spec.volatility,
        spec.maturity,
        xp,
    )

    S = xp.asarray(spec.spot, dtype=xp.float64)
    K = xp.asarray(spec.strike, dtype=xp.float64)
    r = xp.asarray(spec.rate, dtype=xp.float64)
    q = xp.asarray(spec.div_yield, dtype=xp.float64)
    sigma = xp.asarray(spec.volatility, dtype=xp.float64)
    T = xp.asarray(spec.maturity, dtype=xp.float64)

    disc_r = xp.exp(-r * T)
    disc_q = xp.exp(-q * T)

    Nd1 = _norm_cdf(d1, xp)
    Nd2 = _norm_cdf(d2, xp)
    Nmd1 = _norm_cdf(-d1, xp)
    Nmd2 = _norm_cdf(-d2, xp)
    pdf_d1 = _norm_pdf(d1, xp)

    # Delta & Rho
    if spec.option_type == "call":
        delta = disc_q * Nd1
        rho = T * K * disc_r * Nd2
    else:
        delta = disc_q * (Nd1 - 1.0)
        rho = -T * K * disc_r * Nmd2

    # Gamma (same for calls and puts)
    gamma = disc_q * pdf_d1 / (S * sigma * xp.sqrt(T))

    # Vega (per 1% vol)
    vega = S * disc_q * pdf_d1 * xp.sqrt(T) / 100.0

    # Theta
    term1 = -S * disc_q * pdf_d1 * sigma / (2.0 * xp.sqrt(T))
    if spec.option_type == "call":
        term2 = q * S * disc_q * Nd1
        term3 = -r * K * disc_r * Nd2
        theta = term1 + term2 + term3
    else:
        term2 = -q * S * disc_q * Nmd1
        term3 = r * K * disc_r * Nmd2
        theta = term1 + term2 + term3

    if theta_per_day:
        theta = theta / 365.0

    price = black_scholes_price(spec, use_gpu=use_gpu)

    def to_np(x):
        return xp.asnumpy(x) if backend.on_gpu else x

    return {
        "price": price,
        "delta": to_np(delta),
        "gamma": to_np(gamma),
        "vega": to_np(vega),
        "theta": to_np(theta),
        "rho": to_np(rho),
        "d1": to_np(d1),
        "d2": to_np(d2),
    }


# -----------------------------------------------------------------------------
# Implied Volatility (bisection)
# -----------------------------------------------------------------------------

def implied_volatility(
    target_price: ArrayLike,
    spec: OptionSpec,
    tol: float = 1e-6,
    max_iter: int = 100,
    vol_lower: float = 1e-4,
    vol_upper: float = 5.0,
) -> np.ndarray:
    """
    Black–Scholes implied volatility via bisection.

    Works on scalars or NumPy arrays.
    """
    xp = np
    target = xp.asarray(target_price, dtype=float)

    def _bcast(x):
        return xp.broadcast_to(x, target.shape)

    S = _bcast(spec.spot)
    K = _bcast(spec.strike)
    r = _bcast(spec.rate)
    q = _bcast(spec.div_yield)
    T = _bcast(spec.maturity)

    lower = xp.full_like(target, vol_lower, dtype=float)
    upper = xp.full_like(target, vol_upper, dtype=float)
    iv = xp.full_like(target, (vol_lower + vol_upper) / 2.0, dtype=float)

    def price_with_sigma(sigma_val):
        s_spec = OptionSpec(
            spot=S,
            strike=K,
            rate=r,
            div_yield=q,
            maturity=T,
            volatility=sigma_val,
            option_type=spec.option_type,
        )
        return black_scholes_price(s_spec, use_gpu=False)

    for _ in range(max_iter):
        iv = 0.5 * (lower + upper)
        price = price_with_sigma(iv)
        diff = price - target

        too_high = diff > 0.0
        too_low = ~too_high

        upper = xp.where(too_high, iv, upper)
        lower = xp.where(too_low, iv, lower)

        if xp.max(xp.abs(diff)) < tol:
            break

    return iv


# -----------------------------------------------------------------------------
# Scenario grids (spot / vol / time)
# -----------------------------------------------------------------------------

def price_surface_spot_vol(
    spots: ArrayLike,
    vols: ArrayLike,
    base_spec: OptionSpec,
    use_gpu: bool = False,
) -> np.ndarray:
    """
    Price surface over grids of spot and volatility (maturity fixed).

    Returns an array shape (len(spots), len(vols)).
    """
    backend = get_backend(use_gpu)
    xp = backend.xp

    spots = xp.asarray(spots, dtype=float)
    vols = xp.asarray(vols, dtype=float)

    S_grid, V_grid = xp.meshgrid(spots, vols, indexing="ij")

    spec = OptionSpec(
        spot=S_grid,
        strike=base_spec.strike,
        rate=base_spec.rate,
        div_yield=base_spec.div_yield,
        maturity=base_spec.maturity,
        volatility=V_grid,
        option_type=base_spec.option_type,
    )

    surface = black_scholes_price(spec, use_gpu=use_gpu)
    return surface  # NumPy already


def time_decay_curve(
    days: Sequence[int],
    base_spec: OptionSpec,
    use_gpu: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Track price and theta as we move through time (time decay).
    days: list of days until expiry, e.g. [30, 25, 20, ..., 0]
    """
    backend = get_backend(use_gpu)
    xp = backend.xp

    days_arr = xp.asarray(days, dtype=float)
    T_arr = days_arr / 365.0

    prices = []
    thetas = []

    for T in T_arr:
        spec = OptionSpec(
            spot=base_spec.spot,
            strike=base_spec.strike,
            rate=base_spec.rate,
            div_yield=base_spec.div_yield,
            volatility=base_spec.volatility,
            maturity=T,
            option_type=base_spec.option_type,
        )
        g = black_scholes_greeks(spec, use_gpu=use_gpu)
        prices.append(g["price"])
        thetas.append(g["theta"])

    prices = xp.stack(prices, axis=0)
    thetas = xp.stack(thetas, axis=0)

    return {
        "days": np.asarray(days_arr),
        "prices": np.asarray(prices),
        "theta": np.asarray(thetas),
    }


# -----------------------------------------------------------------------------
# Strategy payoff profiles
# -----------------------------------------------------------------------------

def payoff_at_expiry(
    spot_prices: ArrayLike,
    position: OptionPosition,
) -> np.ndarray:
    """
    Payoff profile (P&L) of a single option position at expiry,
    across a range of underlying prices.
    """
    xp = np
    S_T = xp.asarray(spot_prices, dtype=float)
    K = float(position.spec.strike)
    qty = float(position.quantity)

    if position.spec.option_type == "call":
        intrinsic = xp.maximum(S_T - K, 0.0)
    else:
        intrinsic = xp.maximum(K - S_T, 0.0)

    if position.premium is None:
        # Use theoretical price at current spec to estimate premium
        fair_price = float(black_scholes_price(position.spec))
        premium = fair_price
    else:
        premium = float(position.premium)

    # P&L per unit = intrinsic - premium (for LONG)
    # For short, quantity will be negative.
    pnl = qty * (intrinsic - premium)
    return pnl


def strategy_payoff(
    spot_prices: ArrayLike,
    positions: Sequence[OptionPosition],
) -> Dict[str, Any]:
    """
    Aggregate payoff for a multi-leg option strategy.
    Returns per-leg P&L and total P&L at expiry.

    Examples:
    - Vertical spread: long call K1, short call K2
    - Straddle: long call + long put
    - Covered call: long stock + short call (stock modeled as quantity*spot)
    """
    xp = np
    S_T = xp.asarray(spot_prices, dtype=float)

    leg_pnls = []
    leg_labels = []

    for i, pos in enumerate(positions):
        pnl = payoff_at_expiry(S_T, pos)
        leg_pnls.append(pnl)
        label = f"{pos.quantity:+g}x {pos.spec.option_type.upper()} K={pos.spec.strike}"
        leg_labels.append(label)

    if leg_pnls:
        total_pnl = xp.sum(leg_pnls, axis=0)
    else:
        total_pnl = xp.zeros_like(S_T)

    return {
        "spot": S_T,
        "leg_pnls": leg_pnls,
        "leg_labels": leg_labels,
        "total_pnl": total_pnl,
    }


# -----------------------------------------------------------------------------
# Simple lognormal Monte Carlo (for stress tests / ML features)
# -----------------------------------------------------------------------------

def simulate_terminal_prices(
    n_paths: int,
    spec: OptionSpec,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Simulate lognormal terminal prices S_T under risk-neutral dynamics:
        dS/S = (r - q) dt + sigma dW

    This can be used as features for your ML pipeline or quick stress tests.
    """
    rng = np.random.default_rng(seed)
    S0 = float(spec.spot)
    r = float(spec.rate)
    q = float(spec.div_yield)
    sigma = float(spec.volatility)
    T = float(spec.maturity)

    mu = (r - q - 0.5 * sigma**2) * T
    var = sigma**2 * T
    z = rng.standard_normal(size=n_paths)
    S_T = S0 * np.exp(mu + np.sqrt(var) * z)
    return S_T


# -----------------------------------------------------------------------------
# Sanity check when run directly
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    S = 100.0
    K = 100.0
    r = 0.05
    q = 0.0
    sigma = 0.2
    T = 30.0 / 365.0

    call_spec = OptionSpec(
        spot=S,
        strike=K,
        rate=r,
        div_yield=q,
        volatility=sigma,
        maturity=T,
        option_type="call",
    )

    greeks = black_scholes_greeks(call_spec)
    iv = implied_volatility(greeks["price"], call_spec)
    print("Price:", float(greeks["price"]))
    print("Delta:", float(greeks["delta"]))
    print("Gamma:", float(greeks["gamma"]))
    print("Vega:", float(greeks["vega"]))
    print("Theta (per day):", float(greeks["theta"]))
    print("Rho:", float(greeks["rho"]))
    print("IV (backed out):", float(iv))

    # Example: simple vertical spread payoff
    spots = np.linspace(50, 150, 101)
    long_call = OptionPosition(call_spec, quantity=1.0, premium=None)
    short_call_spec = OptionSpec(
        spot=S,
        strike=110.0,
        rate=r,
        div_yield=q,
        volatility=sigma,
        maturity=T,
        option_type="call",
    )
    short_call = OptionPosition(short_call_spec, quantity=-1.0, premium=None)

    strat = strategy_payoff(spots, [long_call, short_call])
    print("Total PnL at S=100:", float(strat["total_pnl"][spots.tolist().index(100.0)]))
