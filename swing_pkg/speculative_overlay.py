"""Speculative Overlay — combines independent speculative signals into a composite score.

Inputs  : options_flow_score, insider_score, squeeze_score, earnings_trade_score (all 0–100)
Outputs : speculative_score (0–100), speculative_drivers, size_band (min/max % of portfolio)

No dependency on core scoring engines.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

SPECULATIVE_VERSION = "1.0.0"

# Default signal weights — must sum to 1.0
DEFAULT_WEIGHTS: dict[str, float] = {
    "options_flow": 0.30,
    "insider":      0.25,
    "squeeze":      0.25,
    "earnings_trade": 0.20,
}

# (score_threshold, (min_pct, max_pct)) — first match wins (descending)
_SIZE_BANDS: list[tuple[float, tuple[float, float]]] = [
    (80.0, (4.0, 6.0)),
    (60.0, (2.5, 4.0)),
    (40.0, (1.5, 2.5)),
    (20.0, (0.5, 1.5)),
    (0.0,  (0.0, 0.5)),
]

_SIGNAL_KEYS = ("options_flow", "insider", "squeeze", "earnings_trade")


@dataclass
class SpeculativeReading:
    ticker: str
    speculative_score: float = 0.0
    speculative_drivers: list = field(default_factory=list)
    size_band: dict = field(default_factory=dict)        # {"min_pct": float, "max_pct": float}
    component_scores: dict = field(default_factory=dict) # raw input scores
    weights_used: dict = field(default_factory=dict)
    version: str = SPECULATIVE_VERSION


def _resolve_weights(override: Optional[dict]) -> dict[str, float]:
    w = {**DEFAULT_WEIGHTS, **(override or {})}
    # Normalise so weights always sum to 1.0, tolerating small float drift
    total = sum(w[k] for k in _SIGNAL_KEYS)
    if total <= 0:
        raise ValueError("weights must sum to a positive number")
    return {k: w[k] / total for k in _SIGNAL_KEYS}


def _compute_score(scores: dict[str, float], weights: dict[str, float]) -> float:
    raw = sum(scores[k] * weights[k] for k in _SIGNAL_KEYS)
    return max(0.0, min(100.0, raw))


def _resolve_drivers(
    scores: dict[str, float],
    weights: dict[str, float],
    threshold: float,
) -> list[str]:
    """Return signal names (by descending weighted contribution) that exceed threshold."""
    active = [
        (k, scores[k] * weights[k])
        for k in _SIGNAL_KEYS
        if scores[k] >= threshold
    ]
    active.sort(key=lambda x: x[1], reverse=True)
    return [name for name, _ in active]


def _size_band(score: float) -> dict[str, float]:
    for threshold, (lo, hi) in _SIZE_BANDS:
        if score >= threshold:
            return {"min_pct": lo, "max_pct": hi}
    return {"min_pct": 0.0, "max_pct": 0.5}  # fallback (score < 0, shouldn't occur)


def score(
    ticker: str,
    options_flow_score: float,
    insider_score: float,
    squeeze_score: float,
    earnings_trade_score: float,
    weights: Optional[dict] = None,
    driver_threshold: float = 60.0,
) -> SpeculativeReading:
    """Combine speculative signals into a composite score.

    Args:
        ticker: Symbol being scored.
        options_flow_score: Unusual options activity signal, 0–100.
        insider_score: Insider buying signal, 0–100.
        squeeze_score: Short-squeeze setup signal, 0–100.
        earnings_trade_score: Earnings catalyst signal, 0–100.
        weights: Optional weight overrides (keys: options_flow, insider, squeeze, earnings_trade).
        driver_threshold: Minimum component score to be listed as a driver (default 60).

    Returns:
        SpeculativeReading with deterministic score, drivers, and size band.
    """
    w = _resolve_weights(weights)
    scores = {
        "options_flow":   options_flow_score,
        "insider":        insider_score,
        "squeeze":        squeeze_score,
        "earnings_trade": earnings_trade_score,
    }

    spec_score = round(_compute_score(scores, w), 4)
    drivers = _resolve_drivers(scores, w, driver_threshold)
    band = _size_band(spec_score)

    return SpeculativeReading(
        ticker=ticker,
        speculative_score=spec_score,
        speculative_drivers=drivers,
        size_band=band,
        component_scores=dict(scores),
        weights_used=dict(w),
    )
