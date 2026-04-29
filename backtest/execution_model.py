"""
backtest/execution_model.py — Deterministic fill simulation for backtest realism.

FOR BACKTEST USE ONLY. Claude will not execute or simulate live trading.
deploy_plan.txt is documentation only.

Formulas:
  spread   = base_spread + k / sqrt(ADV)
  slippage = impact_coeff * (order_size / ADV)^0.6 * volatility
  fill_price (buy)  = mid_price * (1 + spread/2 + slippage)
  fill_price (sell) = mid_price * (1 - spread/2 - slippage)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Default parameters
_BASE_SPREAD = 0.0001   # 1 basis point half-spread
_K = 0.1                # spread liquidity coefficient
_IMPACT_COEFF = 0.5     # market impact coefficient


@dataclass
class FillResult:
    """Result of a simulated fill."""
    order_size: float
    adv: float
    mid_price: float
    spread_cost_pct: float    # half-spread as fraction of price
    slippage_pct: float       # market impact as fraction of price
    total_cost_pct: float     # spread + slippage (one-way)
    fill_price: float         # simulated execution price
    side: str                 # "buy" or "sell"


def simulate_fill(
    order_size: float,
    adv: float,
    mid_price: float = 100.0,
    volatility: float = 0.25,
    side: str = "buy",
    base_spread: float = _BASE_SPREAD,
    k: float = _K,
    impact_coeff: float = _IMPACT_COEFF,
) -> FillResult:
    """
    Simulate a deterministic fill including spread and market impact.

    Spread model (Kyle-inspired):
        spread = base_spread + k / sqrt(max(ADV, 1))

    Impact model (square-root law approximation):
        slippage = impact_coeff * (order_size / max(ADV, 1))^0.6 * volatility

    Fill price:
        buy  = mid * (1 + spread/2 + slippage)
        sell = mid * (1 - spread/2 - slippage)

    Args:
        order_size: Size of the order (shares or notional). Used for impact calc.
        adv:        Average daily volume (same units as order_size).
        mid_price:  Mid-market price at time of execution.
        volatility: Annualized volatility as fraction (e.g., 0.25 = 25%).
        side:       "buy" or "sell".
        base_spread: Fixed spread floor (fraction of price).
        k:          Liquidity parameter for spread model.
        impact_coeff: Market impact coefficient.

    Returns:
        FillResult with cost breakdown.
    """
    safe_adv = max(adv, 1.0)

    spread = base_spread + k / math.sqrt(safe_adv)
    half_spread = spread / 2.0

    participation = order_size / safe_adv
    slippage = impact_coeff * (participation ** 0.6) * volatility

    total_cost = half_spread + slippage

    if side == "buy":
        fill_price = mid_price * (1.0 + total_cost)
    else:
        fill_price = mid_price * (1.0 - total_cost)

    return FillResult(
        order_size=order_size,
        adv=adv,
        mid_price=mid_price,
        spread_cost_pct=round(half_spread, 8),
        slippage_pct=round(slippage, 8),
        total_cost_pct=round(total_cost, 8),
        fill_price=round(fill_price, 6),
        side=side,
    )
def simulate_fill_dict(order_size: float, adv: float, volatility: float) -> dict:
    if adv <= 0:
        return {"slippage_bps": 0.0, "realized_cost": 0.0, "fill_pct": 0.0}
    participation_rate = abs(order_size) / adv
    impact_coeff = 0.5
    slippage = impact_coeff * (participation_rate ** 0.6) * volatility
    slippage_bps = slippage * 10000
    realized_cost = abs(order_size) * slippage
    max_participation = 0.2
    if participation_rate > max_participation:
        fill_pct = max_participation / participation_rate
    else:
        fill_pct = 1.0
    return {
        "slippage_bps": round(slippage_bps, 4),
        "realized_cost": round(realized_cost, 4),
        "fill_pct": round(fill_pct, 4)
    }
