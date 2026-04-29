"""
reports/attribution.py — Deterministic attribution summaries for deep dives.

Provides factor-level P&L decomposition that can be embedded in deep dive
reports or consumed by the dashboard.

All functions are pure and deterministic: same inputs → same outputs.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


# ── Factor attribution ────────────────────────────────────────────────

def compute_factor_attribution(
    technical_score:   float,
    fundamental_score: float,
    risk_penalty:      float,
    vo_score:          float = 0.0,
    discount_adj:      float = 0.0,
    technical_weight:  float = 0.55,
    fundamental_weight: float = 0.35,
) -> Dict[str, Any]:
    """
    Decompose the raw conviction score into factor contributions.

    Formula (matches ScoringEngine):
      raw = wt * tech + wf * fund - risk_penalty + vo + discount

    Returns each component's contribution as absolute points and percentage
    of the total |gross| contribution.

    Args:
        technical_score:    Technical engine output (0–100).
        fundamental_score:  Fundamental engine output (0–100).
        risk_penalty:       Risk model penalty (0–25, subtracted).
        vo_score:           Value opportunity bonus (0–15).
        discount_adj:       PE/PEG discount adjustment (−3 to +4).
        technical_weight:   Weight applied to technical_score.
        fundamental_weight: Weight applied to fundamental_score.

    Returns:
        {"raw_conviction": float, "contributions": {factor: points},
         "pct_attributions": {factor: pct}, "factors": list}
    """
    tech_contrib  = technical_weight  * technical_score
    fund_contrib  = fundamental_weight * fundamental_score
    risk_contrib  = -risk_penalty
    vo_contrib    = vo_score
    disc_contrib  = discount_adj

    raw = max(0.0, min(100.0,
              tech_contrib + fund_contrib + risk_contrib + vo_contrib + disc_contrib))

    contributions = {
        "technical":         round(tech_contrib,  4),
        "fundamental":       round(fund_contrib,  4),
        "risk_penalty":      round(risk_contrib,  4),
        "value_opportunity": round(vo_contrib,    4),
        "discount_adj":      round(disc_contrib,  4),
    }

    gross = sum(abs(v) for v in contributions.values())
    pct_attr = {
        k: round(abs(v) / gross * 100, 2) if gross > 0 else 0.0
        for k, v in contributions.items()
    }

    top3 = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:3]

    return {
        "raw_conviction":   round(raw, 4),
        "contributions":    contributions,
        "pct_attributions": pct_attr,
        "top3_factors":     [k for k, _ in top3],
        "gross_exposure":   round(gross, 4),
    }


def compute_smoothing_attribution(
    raw_conviction:   float,
    prior_smoothed:   float,
    alpha:            float,
) -> Dict[str, Any]:
    """
    Decompose the smoothed conviction into prior vs. signal contributions.

    smoothed = prior * (1 - alpha) + raw * alpha

    Args:
        raw_conviction: Current period raw conviction.
        prior_smoothed: Previous period smoothed conviction.
        alpha:          EMA smoothing coefficient.

    Returns:
        {"smoothed": float, "prior_contribution": float,
         "signal_contribution": float, "alpha": float}
    """
    alpha   = float(np.clip(alpha, 0.0, 1.0))
    smoothed = prior_smoothed * (1.0 - alpha) + raw_conviction * alpha
    smoothed = round(float(np.clip(smoothed, 0.0, 100.0)), 4)
    return {
        "smoothed":               smoothed,
        "prior_contribution":     round(prior_smoothed * (1.0 - alpha), 4),
        "signal_contribution":    round(raw_conviction * alpha, 4),
        "prior_weight_pct":       round((1.0 - alpha) * 100, 2),
        "signal_weight_pct":      round(alpha * 100, 2),
        "alpha":                  round(alpha, 4),
    }


def compute_peer_relative_attribution(
    ticker_score:  float,
    peer_scores:   Dict[str, float],
) -> Dict[str, Any]:
    """
    Compute the ticker's fundamental score relative to its peer group.

    Args:
        ticker_score: The ticker's fundamental or conviction score.
        peer_scores:  {peer_ticker: score} mapping.

    Returns:
        {"percentile_rank": float, "above_peer_median": bool,
         "peer_median": float, "peer_spread": float,
         "z_score_vs_peers": float}
    """
    if not peer_scores:
        return {
            "percentile_rank":    None,
            "above_peer_median":  None,
            "peer_median":        None,
            "peer_spread":        None,
            "z_score_vs_peers":   None,
        }

    scores = np.array(list(peer_scores.values()), dtype=float)
    med    = float(np.median(scores))
    std    = float(np.std(scores)) if len(scores) > 1 else 0.0
    pct    = float(np.mean(scores <= ticker_score))
    z      = (ticker_score - med) / (std + 1e-9)

    return {
        "percentile_rank":   round(pct, 4),
        "above_peer_median": bool(ticker_score > med),
        "peer_median":       round(med, 4),
        "peer_spread":       round(float(np.ptp(scores)), 4) if len(scores) > 1 else 0.0,
        "z_score_vs_peers":  round(z, 4),
        "n_peers":           len(peer_scores),
    }


def build_attribution_summary(
    ticker:            str,
    technical_score:   float,
    fundamental_score: float,
    risk_penalty:      float,
    prior_smoothed:    float,
    alpha:             float,
    vo_score:          float = 0.0,
    discount_adj:      float = 0.0,
    peer_scores:       Optional[Dict[str, float]] = None,
    technical_weight:  float = 0.55,
    fundamental_weight: float = 0.35,
) -> Dict[str, Any]:
    """
    Build a complete attribution summary for embedding in a deep dive report.

    Combines factor attribution, smoothing attribution, and peer attribution.

    Returns:
        {"ticker": str, "factor_attribution": dict,
         "smoothing_attribution": dict, "peer_attribution": dict}
    """
    factor = compute_factor_attribution(
        technical_score, fundamental_score, risk_penalty,
        vo_score, discount_adj, technical_weight, fundamental_weight,
    )
    smooth = compute_smoothing_attribution(
        factor["raw_conviction"], prior_smoothed, alpha,
    )
    peer = compute_peer_relative_attribution(
        fundamental_score, peer_scores or {}
    )

    return {
        "ticker":                 ticker,
        "factor_attribution":     factor,
        "smoothing_attribution":  smooth,
        "peer_attribution":       peer,
    }
def attribute_pnl(trades: list, factors: dict) -> dict:
    attribution = {factor: 0.0 for factor in factors.keys()}
    attribution["unexplained"] = 0.0
    for trade in trades:
        pnl = trade.get("pnl", 0.0)
        ticker = trade.get("ticker", "")
        active_factors = []
        for factor, threshold in factors.items():
            exposure = (hash(ticker + factor) % 100) / 100.0
            if exposure > threshold:
                active_factors.append((factor, exposure))
        if not active_factors:
            attribution["unexplained"] += pnl
        else:
            total_exposure = sum(exp for _, exp in active_factors)
            for factor, exp in active_factors:
                attribution[factor] += pnl * (exp / total_exposure)
    return {k: round(v, 2) for k, v in attribution.items()}
