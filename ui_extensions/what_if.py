"""
ui_extensions/what_if.py — Local factor-weight slider for deterministic what-if analysis.

Recomputes conviction using the same formulas as ScoringEngine but with
user-specified weights.  No model state is persisted; each call is
stateless and deterministic.

Usage:
    from ui_extensions.what_if import recompute_conviction
    result = recompute_conviction(
        ticker="AAPL",
        base_context={"technical_score": 65.0, "fundamental_score": 70.0, ...},
        technical_weight=0.7,
        fundamental_weight=0.3,
    )
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

# Smoothing alpha defaults (same as scoring_engine.py)
_A0_DEFAULT = -1.2
_A1_DEFAULT =  8.0
_A2_DEFAULT =  0.06
_A3_DEFAULT = -0.8
_ALPHA_MIN  =  0.05
_ALPHA_MAX  =  0.95


def _sigmoid(x: float) -> float:
    clamped = max(-500.0, min(500.0, x))
    return 1.0 / (1.0 + math.exp(-clamped))


def _compute_alpha(
    raw_ret1d:       float,
    risk_penalty:    float,
    regime_score:    float = 0.0,
    a0: float = _A0_DEFAULT,
    a1: float = _A1_DEFAULT,
    a2: float = _A2_DEFAULT,
    a3: float = _A3_DEFAULT,
) -> float:
    """Deterministic smoothing alpha (identical to scoring_engine.compute_alpha)."""
    s = a0 + a1 * abs(raw_ret1d) + a2 * risk_penalty + a3 * abs(regime_score)
    return float(max(_ALPHA_MIN, min(_ALPHA_MAX, _sigmoid(s))))


def recompute_conviction(
    ticker:              str,
    base_context:        Dict[str, Any],
    technical_weight:    float,
    fundamental_weight:  float,
    risk_penalty_cap:    float = 25.0,
) -> Dict[str, Any]:
    """
    Recompute conviction deterministically with user-specified factor weights.

    Applies the same ScoringEngine formula without storing any model state.
    The prior smoothed conviction from `base_context` is used for the EMA step.

    Args:
        ticker:             Ticker symbol.
        base_context:       Pre-computed context dict with engine outputs.
                            Required keys: technical_score, fundamental_score,
                            risk_penalty, smoothed_conviction (prior), alpha_used.
                            Optional: value_opportunity_score, regime_score, ret1d.
        technical_weight:   New technical weight (will be normalised).
        fundamental_weight: New fundamental weight (will be normalised).
        risk_penalty_cap:   Maximum risk penalty subtracted (default 25).

    Returns:
        {"ticker": str, "technical_weight": float, "fundamental_weight": float,
         "new_raw_conviction": float, "new_smoothed_conviction": float,
         "base_raw_conviction": float, "base_smoothed_conviction": float,
         "delta_raw": float, "delta_smoothed": float, "alpha_used": float}

    Raises:
        ValueError: If both weights are <= 0.
    """
    if technical_weight < 0.0 or fundamental_weight < 0.0:
        raise ValueError("Factor weights must be non-negative.")
    total_weight = technical_weight + fundamental_weight
    if total_weight <= 0.0:
        raise ValueError("At least one weight must be positive.")

    # Normalise weights
    wt = technical_weight  / total_weight
    wf = fundamental_weight / total_weight

    tech_s = float(base_context.get("technical_score",   50.0))
    fund_s = float(base_context.get("fundamental_score", 50.0))
    risk_p = float(min(base_context.get("risk_penalty",  0.0), risk_penalty_cap))
    vo_s   = float(base_context.get("value_opportunity_score", 0.0))
    disc   = float(base_context.get("discount_adj", 0.0))

    base_raw       = float(base_context.get("raw_conviction",      0.0))
    base_smoothed  = float(base_context.get("smoothed_conviction", 0.0))

    # Recompute raw conviction with new weights
    new_raw = max(0.0, min(100.0, wt * tech_s + wf * fund_s - risk_p + vo_s + disc))

    # Recompute alpha from base context inputs (or use stored alpha)
    ret1d        = float(base_context.get("ret1d",        0.0))
    regime_score = float(base_context.get("regime_score", 0.0))
    alpha = _compute_alpha(ret1d, risk_p, regime_score)

    # EMA step using the prior smoothed conviction
    new_smoothed = max(0.0, min(100.0,
                                base_smoothed * (1.0 - alpha) + new_raw * alpha))

    return {
        "ticker":                   ticker,
        "technical_weight":         round(wt, 4),
        "fundamental_weight":       round(wf, 4),
        "new_raw_conviction":       round(new_raw, 2),
        "new_smoothed_conviction":  round(new_smoothed, 2),
        "base_raw_conviction":      round(base_raw, 2),
        "base_smoothed_conviction": round(base_smoothed, 2),
        "delta_raw":                round(new_raw    - base_raw,     2),
        "delta_smoothed":           round(new_smoothed - base_smoothed, 2),
        "alpha_used":               round(alpha, 4),
    }


def weight_sweep(
    ticker:       str,
    base_context: Dict[str, Any],
    steps:        int = 5,
) -> list[Dict[str, Any]]:
    """
    Sweep technical_weight from 0 to 1 in `steps` increments.

    Returns a list of recompute_conviction results, one per step.
    Useful for building a conviction-vs-weight chart in the dashboard.

    Args:
        ticker:       Ticker symbol.
        base_context: Base context dict.
        steps:        Number of weight steps (including 0 and 1).

    Returns:
        List of result dicts sorted by technical_weight ascending.
    """
    results = []
    for i in range(steps + 1):
        wt = i / steps
        wf = 1.0 - wt
        try:
            r = recompute_conviction(ticker, base_context, wt, wf)
        except ValueError:
            continue
        results.append(r)
    return results
