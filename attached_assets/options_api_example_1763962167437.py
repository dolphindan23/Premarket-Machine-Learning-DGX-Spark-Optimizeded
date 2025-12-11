"""
options_api_example.py

Example FastAPI layer around options_engine.

You can:
- Paste this into your Replit backend (or DGX backend)
- Merge endpoints into your existing FastAPI / Flask app
- Or just treat it as reference for how to wire the library
"""

from typing import Literal, List, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from options_engine import (
    OptionSpec,
    OptionPosition,
    black_scholes_greeks,
    implied_volatility,
    price_surface_spot_vol,
    time_decay_curve,
    strategy_payoff,
)

app = FastAPI(title="Options Engine API")


# ---------------------- Pydantic models ---------------------- #

class OptionRequest(BaseModel):
    spot: float
    strike: float
    rate: float
    volatility: float
    maturity: float   # years
    div_yield: float = 0.0
    option_type: Literal["call", "put"] = "call"
    use_gpu: bool = False


class IVRequest(BaseModel):
    target_price: float
    spot: float
    strike: float
    rate: float
    maturity: float
    div_yield: float = 0.0
    option_type: Literal["call", "put"] = "call"


class SurfaceRequest(BaseModel):
    spots: List[float]
    vols: List[float]
    spot: float
    strike: float
    rate: float
    maturity: float
    div_yield: float = 0.0
    option_type: Literal["call", "put"] = "call"
    use_gpu: bool = False


class TimeDecayRequest(BaseModel):
    days: List[int]
    spot: float
    strike: float
    rate: float
    volatility: float
    div_yield: float = 0.0
    option_type: Literal["call", "put"] = "call"
    use_gpu: bool = False


class PositionModel(BaseModel):
    spot: float
    strike: float
    rate: float
    volatility: float
    maturity: float
    div_yield: float = 0.0
    option_type: Literal["call", "put"] = "call"
    quantity: float = 1.0
    premium: Optional[float] = None


class StrategyRequest(BaseModel):
    spot_grid: List[float]
    positions: List[PositionModel]


# ---------------------- Endpoints ---------------------- #

@app.post("/price_and_greeks")
def price_and_greeks(req: OptionRequest):
    spec = OptionSpec(
        spot=req.spot,
        strike=req.strike,
        rate=req.rate,
        volatility=req.volatility,
        maturity=req.maturity,
        div_yield=req.div_yield,
        option_type=req.option_type,
    )
    g = black_scholes_greeks(spec, use_gpu=req.use_gpu)
    # Convert NumPy to plain Python types
    result = {k: float(v) for k, v in g.items() if k not in ("d1", "d2")}
    result["d1"] = float(g["d1"])
    result["d2"] = float(g["d2"])
    return result


@app.post("/implied_vol")
def iv_endpoint(req: IVRequest):
    spec = OptionSpec(
        spot=req.spot,
        strike=req.strike,
        rate=req.rate,
        volatility=0.2,  # initial guess (ignored by solver)
        maturity=req.maturity,
        div_yield=req.div_yield,
        option_type=req.option_type,
    )
    iv = implied_volatility(req.target_price, spec)
    return {"implied_vol": float(iv)}


@app.post("/surface/spot_vol")
def surface_endpoint(req: SurfaceRequest):
    base_spec = OptionSpec(
        spot=req.spot,
        strike=req.strike,
        rate=req.rate,
        volatility=0.2,  # placeholder; overwritten in surface
        maturity=req.maturity,
        div_yield=req.div_yield,
        option_type=req.option_type,
    )
    surf = price_surface_spot_vol(req.spots, req.vols, base_spec, use_gpu=req.use_gpu)
    return {
        "spots": req.spots,
        "vols": req.vols,
        "surface": surf.tolist(),
    }


@app.post("/time_decay")
def time_decay_endpoint(req: TimeDecayRequest):
    base_spec = OptionSpec(
        spot=req.spot,
        strike=req.strike,
        rate=req.rate,
        volatility=req.volatility,
        maturity=req.days[0] / 365.0 if req.days else 0.0,
        div_yield=req.div_yield,
        option_type=req.option_type,
    )
    curve = time_decay_curve(req.days, base_spec, use_gpu=req.use_gpu)
    return {
        "days": curve["days"].tolist(),
        "prices": curve["prices"].tolist(),
        "theta": curve["theta"].tolist(),
    }


@app.post("/strategy/payoff")
def strategy_payoff_endpoint(req: StrategyRequest):
    positions = []
    for p in req.positions:
        spec = OptionSpec(
            spot=p.spot,
            strike=p.strike,
            rate=p.rate,
            volatility=p.volatility,
            maturity=p.maturity,
            div_yield=p.div_yield,
            option_type=p.option_type,
        )
        pos = OptionPosition(
            spec=spec,
            quantity=p.quantity,
            premium=p.premium,
        )
        positions.append(pos)

    result = strategy_payoff(req.spot_grid, positions)
    return {
        "spot": result["spot"].tolist(),
        "leg_labels": result["leg_labels"],
        "leg_pnls": [leg.tolist() for leg in result["leg_pnls"]],
        "total_pnl": result["total_pnl"].tolist(),
    }


# If you want to run it directly (for local testing):
# uvicorn options_api_example:app --reload --port 8008
