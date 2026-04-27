"""Conviction scoring engine — v3.0.0: compute_alpha, dynamic smoothing, regime-aware."""
from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger(__name__)

SCORING_VERSION = "3.1.0"

# ── Smoothing alpha defaults ──────────────────────────────────────────
_A0_DEFAULT = -1.2
_A1_DEFAULT = 8.0
_A2_DEFAULT = 0.06
_A3_DEFAULT = -0.8
_ALPHA_MIN = 0.05
_ALPHA_MAX = 0.95

# ── Pullback classification ───────────────────────────────────────────
_PQ_UP       = "up_or_flat"
_PQ_HEALTHY  = "healthy_pullback"
_PQ_ELEVATED = "elevated_volume_pullback"
_PQ_MODERATE = "moderate_pullback"
_PQ_PANIC    = "panic_drop"

# ── Regime multipliers for value opportunity (legacy discrete path) ───
_REGIME_MULT = {
    "BULLISH": 1.20,
    "CAUTION": 1.00,
    "BEARISH": 0.50,
    "UNKNOWN": 0.80,
}


# ---------------------------------------------------------------------------
# compute_alpha
# ---------------------------------------------------------------------------

def compute_alpha(
    raw_ret1d: float,
    risk_penalty: float,
    regime_score_val: float = 0.0,
    a0: float = _A0_DEFAULT,
    a1: float = _A1_DEFAULT,
    a2: float = _A2_DEFAULT,
    a3: float = _A3_DEFAULT,
) -> float:
    """
    Dynamic EMA smoothing coefficient based on daily return magnitude, risk, and regime.

    alpha = clip(sigmoid(a0 + a1*|ret1d| + a2*risk_penalty + a3*|regime_score|), 0.05, 0.95)

    Default coefficients:
      a0 = -1.2   (base intercept → default alpha ≈ 0.23 at zero inputs)
      a1 =  8.0   (large return → increase alpha)
      a2 =  0.06  (high risk penalty → mildly increase alpha)
      a3 = -0.8   (strong regime signal → decrease alpha, trust the regime)

    Bounds: [0.05, 0.95]

    Args:
        raw_ret1d:        1-day raw return (e.g., 0.05 = +5%).
        risk_penalty:     Current risk penalty score (0–25 range).
        regime_score_val: Continuous regime score in [-1, 1].
        a0..a3:           Logistic coefficients (override for tuning).

    Returns:
        alpha in [0.05, 0.95]
    """
    s = a0 + a1 * abs(raw_ret1d) + a2 * risk_penalty + a3 * abs(regime_score_val)
    alpha = 1.0 / (1.0 + math.exp(-max(-500, min(500, s))))
    return float(max(_ALPHA_MIN, min(_ALPHA_MAX, alpha)))


# ---------------------------------------------------------------------------
# ConvictionScore
# ---------------------------------------------------------------------------

@dataclass
class ConvictionScore:
    ticker: str
    technical: float
    fundamental: float
    risk_penalty: float
    final: float                        # = smoothed_conviction (primary display)
    top_contributors: list = field(default_factory=list)
    scoring_version: str = SCORING_VERSION
    # V2/V3 additions
    raw_conviction: float = 0.0
    smoothed_conviction: float = 0.0
    value_opportunity_score: float = 0.0
    value_opportunity_reason: str = ""
    pullback_quality: str = ""
    discount_adjustment: float = 0.0
    alpha_used: float = 0.0            # smoothing alpha actually applied


# ---------------------------------------------------------------------------
# Pullback / VO helpers (preserved)
# ---------------------------------------------------------------------------

def _classify_pullback(return_1d: float, volume_ratio: float) -> str:
    if return_1d >= 0.0:
        return _PQ_UP
    if abs(return_1d) > 0.05 or volume_ratio > 2.5:
        return _PQ_PANIC
    if volume_ratio > 1.6:
        return _PQ_ELEVATED
    if abs(return_1d) < 0.03:
        return _PQ_HEALTHY
    return _PQ_MODERATE


def _value_opportunity_legacy(
    fund_s: float,
    return_1d: float,
    pullback_quality: str,
    risk_p: float,
    regime: str,
) -> tuple[float, str]:
    """Legacy VO (discrete regime multipliers). Used when value_opportunity module not imported."""
    if fund_s < 65 or risk_p >= 15 or return_1d >= 0:
        return 0.0, ""

    if pullback_quality == _PQ_HEALTHY:
        depth = min(1.0, abs(return_1d) / 0.04)
        base = 10.0 * depth
        if fund_s >= 75:
            base += 3.0
        reason = "healthy_pullback"
    elif pullback_quality == _PQ_MODERATE:
        depth = min(1.0, abs(return_1d) / 0.06)
        base = 7.0 * depth
        reason = "moderate_pullback"
    elif pullback_quality == _PQ_ELEVATED:
        depth = min(1.0, abs(return_1d) / 0.05)
        base = 4.0 * depth
        reason = "elevated_vol_pullback"
    else:
        return 0.0, ""

    mult = _REGIME_MULT.get(regime.upper(), 0.80)
    score = min(base * mult, 15.0)
    return round(score, 2), reason


# Backward-compatible alias used by existing tests and external callers
_value_opportunity = _value_opportunity_legacy


def _discount_factor(pe: Optional[float], peg: Optional[float]) -> float:
    if pe is None:
        return 0.0
    adj = 0.0
    if pe < 12:
        adj += 3.0
    elif pe < 18:
        adj += 1.5
    elif pe > 40:
        adj -= 2.0
    elif pe > 30:
        adj -= 1.0

    if peg is not None:
        if peg < 0.8:
            adj += 1.5
        elif peg < 1.2:
            adj += 0.5
        elif peg > 2.5:
            adj -= 1.0

    return round(max(-3.0, min(4.0, adj)), 2)


# ---------------------------------------------------------------------------
# ScoringEngine
# ---------------------------------------------------------------------------

class ScoringEngine:
    """
    V3 scoring:
        raw = wt*tech + wf*fund - risk_penalty + value_opportunity + discount
        alpha = compute_alpha(ret1d, risk_penalty, regime_score)
        smoothed = smoothed_prev*(1-alpha) + raw*alpha
        final = smoothed (or raw if no prior)
    """

    def __init__(self, cfg: dict, version: str = SCORING_VERSION):
        self.wt = float(cfg["technical"])
        self.wf = float(cfg["fundamental"])
        self.penalty_cap = float(cfg.get("risk_penalty_cap", 25))
        self.version = version

    def score(
        self,
        ticker: str,
        tech,
        fund,
        risk,
        regime: str = "UNKNOWN",
        market_data: Optional[dict] = None,
        prior_smoothed: Optional[float] = None,
        regime_score_val: float = 0.0,
    ) -> ConvictionScore:
        md = market_data or {}
        return_1d    = float(md.get("return_1d", 0.0))
        volume_ratio = float(md.get("volume_ratio", 1.0))

        tech_s = tech.score if getattr(tech, "ok", True) else 50.0
        fund_s = fund.score if getattr(fund, "ok", True) else 50.0
        risk_p = min(getattr(risk, "penalty", 0.0), self.penalty_cap)

        # ── base blend ──────────────────────────────────────────
        base = self.wt * tech_s + self.wf * fund_s - risk_p

        # ── pullback quality ─────────────────────────────────────
        pq = _classify_pullback(return_1d, volume_ratio)

        # ── value opportunity ────────────────────────────────────
        vo, vo_reason = _value_opportunity_legacy(fund_s, return_1d, pq, risk_p, regime)

        # ── discount factor ──────────────────────────────────────
        fm = getattr(fund, "features", {}) or {}
        pe  = fm.get("pe") or fm.get("trailingPE")
        peg = fm.get("peg") or fm.get("pegRatio")
        try:    pe  = float(pe)  if pe  is not None else None
        except: pe  = None
        try:    peg = float(peg) if peg is not None else None
        except: peg = None
        disc = _discount_factor(pe, peg)

        # ── raw conviction ────────────────────────────────────────
        raw = max(0.0, min(100.0, base + vo + disc))

        # ── dynamic alpha (v3) ────────────────────────────────────
        alpha = compute_alpha(return_1d, risk_p, regime_score_val)

        # ── exponential smoothing ─────────────────────────────────
        if prior_smoothed is not None:
            smoothed = prior_smoothed * (1.0 - alpha) + raw * alpha
        else:
            smoothed = raw
        smoothed = round(max(0.0, min(100.0, smoothed)), 2)

        # ── contributors ─────────────────────────────────────────
        contribs: list[str] = []
        if getattr(tech, "contributors", None):
            contribs += [f"tech:{c}" for c in tech.contributors[:2]]
        if getattr(fund, "contributors", None):
            contribs += [f"fund:{c}" for c in fund.contributors[:2]]
        if getattr(risk, "flags", None):
            contribs.append(f"risk:{risk.flags[0]}")
        if vo_reason:
            contribs.append(f"vo:{vo_reason}")

        return ConvictionScore(
            ticker=ticker,
            technical=round(tech_s, 2),
            fundamental=round(fund_s, 2),
            risk_penalty=round(risk_p, 2),
            raw_conviction=round(raw, 2),
            smoothed_conviction=smoothed,
            final=smoothed,
            top_contributors=contribs[:4],
            scoring_version=self.version,
            value_opportunity_score=round(vo, 2),
            value_opportunity_reason=vo_reason,
            pullback_quality=pq,
            discount_adjustment=round(disc, 2),
            alpha_used=round(alpha, 4),
        )
