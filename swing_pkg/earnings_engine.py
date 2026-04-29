# filename: swing_pkg/earnings_engine.py
"""
Earnings expected-move and IV-crush model — deterministic, no LLM.

Public API:
  compute_expected_move(spot, iv, dte)              -> dict
  estimate_iv_crush(pre_iv, hist_vol, dte)          -> dict
  analyze(ticker, spot, iv, dte, historical_returns, hist_vol) -> EarningsReading
  simulate_post_earnings(historical_returns, n_sims, seed)     -> dict
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

# IV crush sigmoid: iv/hv ratio at which crush_risk = 0.5
_CRUSH_SCALE = 2.0
_CRUSH_SHIFT = 1.5

# Trade score clamps
_MAG_ADJ_CAP = 15.0


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, x))))


# ---------------------------------------------------------------------------
# Core formulas
# ---------------------------------------------------------------------------

def compute_expected_move(spot: float, iv: float, dte: int) -> dict:
    """1-sigma expected move from IV over trading days to expiry.

    Args:
        spot: Current price.
        iv:   Annualized implied volatility (fraction, e.g. 0.40 = 40%).
        dte:  Trading days to earnings / expiry.

    Returns dict: move_pct, upper, lower, one_sigma.
    """
    if spot <= 0 or iv <= 0 or dte <= 0:
        return {"move_pct": 0.0, "upper": spot, "lower": spot, "one_sigma": 0.0}
    t = dte / 252.0
    move_pct = iv * math.sqrt(t)
    return {
        "move_pct":  round(move_pct, 4),
        "upper":     round(spot * (1.0 + move_pct), 2),
        "lower":     round(spot * (1.0 - move_pct), 2),
        "one_sigma": round(spot * move_pct, 2),
    }


def estimate_iv_crush(pre_iv: float, hist_vol: float, dte: int) -> dict:
    """Estimate post-earnings IV crush magnitude and risk.

    The IV premium above realized vol typically collapses immediately after
    the earnings event. crush_risk is a 0-1 sigmoid scaled on the iv/hv ratio.

    Args:
        pre_iv:   Pre-earnings implied vol (annualized fraction).
        hist_vol: Historical/realized vol (annualized fraction).
        dte:      Trading days to earnings (used for context only).

    Returns dict: crush_pct (expected IV drop fraction), crush_risk (0-1),
                  iv_hv_ratio.
    """
    if hist_vol <= 0 or pre_iv <= 0:
        return {"crush_pct": 0.0, "crush_risk": 0.5, "iv_hv_ratio": None}

    iv_hv = pre_iv / hist_vol
    crush_pct = max(0.0, (pre_iv - hist_vol) / pre_iv)
    crush_risk = round(_sigmoid(_CRUSH_SCALE * (iv_hv - _CRUSH_SHIFT)), 4)

    return {
        "crush_pct":   round(crush_pct, 4),
        "crush_risk":  crush_risk,
        "iv_hv_ratio": round(iv_hv, 3),
    }


# ---------------------------------------------------------------------------
# Historical statistics
# ---------------------------------------------------------------------------

def _analyze_history(historical_returns: list[float], expected_move_pct: float) -> dict:
    """Compute summary statistics from historical post-earnings 1-day returns."""
    n = len(historical_returns)
    if n < 2:
        return {
            "n": n,
            "median_abs":      None,
            "mean_abs":        None,
            "std":             None,
            "up_rate":         None,
            "beat_rate":       None,
            "magnitude_ratio": None,
        }

    arr = np.array(historical_returns, dtype=float)
    abs_arr = np.abs(arr)

    median_abs = float(np.median(abs_arr))
    mean_abs   = float(np.mean(abs_arr))
    std        = float(np.std(arr, ddof=1))
    up_rate    = float(np.mean(arr > 0))
    beat_rate  = float(np.mean(abs_arr > expected_move_pct)) if expected_move_pct > 0 else None
    mag_ratio  = (median_abs / expected_move_pct) if expected_move_pct > 0 else None

    return {
        "n":               n,
        "median_abs":      round(median_abs, 4),
        "mean_abs":        round(mean_abs, 4),
        "std":             round(std, 4),
        "up_rate":         round(up_rate, 3),
        "beat_rate":       round(beat_rate, 3) if beat_rate is not None else None,
        "magnitude_ratio": round(mag_ratio, 3) if mag_ratio is not None else None,
    }


# ---------------------------------------------------------------------------
# Trade score + signal
# ---------------------------------------------------------------------------

def _compute_trade_score(
    iv_crush_risk: float,
    beat_rate: Optional[float],
    magnitude_ratio: Optional[float],
    up_rate: Optional[float],
) -> tuple[float, str]:
    """Derive a 0-100 score for long-premium earnings plays and a trade signal.

    Higher score → buying the straddle is more attractive.
    Lower score  → selling premium is more attractive.
    """
    score = 50.0

    # High IV crush hurts long-premium trades
    score += (0.5 - iv_crush_risk) * 30.0

    if beat_rate is not None:
        score += (beat_rate - 0.5) * 30.0

    if magnitude_ratio is not None:
        mag_adj = max(-_MAG_ADJ_CAP, min(_MAG_ADJ_CAP, (magnitude_ratio - 1.0) * 20.0))
        score += mag_adj

    score = round(max(0.0, min(100.0, score)), 1)

    if score >= 65 and iv_crush_risk < 0.5:
        signal = "BUY_STRADDLE"
    elif score <= 35 or iv_crush_risk > 0.7:
        signal = "SELL_PREMIUM"
    elif up_rate is not None and up_rate >= 0.75:
        signal = "DIRECTIONAL_LONG"
    elif up_rate is not None and up_rate <= 0.25:
        signal = "DIRECTIONAL_SHORT"
    else:
        signal = "NEUTRAL"

    return score, signal


# ---------------------------------------------------------------------------
# EarningsReading dataclass
# ---------------------------------------------------------------------------

@dataclass
class EarningsReading:
    ticker: str
    expected_move_pct: float
    expected_move_upper: float
    expected_move_lower: float
    iv_crush_risk: float
    iv_crush_pct: float
    historical_move_median: Optional[float]
    historical_beat_rate: Optional[float]
    magnitude_ratio: Optional[float]
    earnings_trade_score: float
    trade_signal: str
    n_history: int
    features: dict = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


# ---------------------------------------------------------------------------
# Main analysis entry point
# ---------------------------------------------------------------------------

def analyze(
    ticker: str,
    spot: float,
    iv: float,
    dte: int,
    historical_returns: list[float],
    hist_vol: Optional[float] = None,
) -> EarningsReading:
    """Full earnings play analysis.

    Args:
        ticker:             Equity symbol.
        spot:               Current price.
        iv:                 Pre-earnings annualized IV (fraction).
        dte:                Trading days to earnings.
        historical_returns: Past post-earnings 1-day returns (fractions).
        hist_vol:           Realized/historical vol (annualized fraction).
                            Auto-estimated from historical_returns if omitted.

    Returns EarningsReading with expected_move, iv_crush_risk, trade score.
    """
    try:
        em = compute_expected_move(spot, iv, dte)
        expected_move_pct = em["move_pct"]

        if hist_vol is None or hist_vol <= 0:
            if len(historical_returns) >= 5:
                # Annualize earnings-day returns as a crude HV estimate
                hist_vol = float(np.std(historical_returns, ddof=1)) * math.sqrt(252)
            else:
                hist_vol = iv * 0.70

        crush = estimate_iv_crush(iv, hist_vol, dte)
        hist  = _analyze_history(historical_returns, expected_move_pct)

        score, signal = _compute_trade_score(
            iv_crush_risk  = crush["crush_risk"],
            beat_rate      = hist.get("beat_rate"),
            magnitude_ratio= hist.get("magnitude_ratio"),
            up_rate        = hist.get("up_rate"),
        )

        features = {
            **crush,
            **{f"hist_{k}": v for k, v in hist.items()},
            "dte":      dte,
            "iv":       iv,
            "hist_vol": round(hist_vol, 4),
        }

        return EarningsReading(
            ticker               = ticker,
            expected_move_pct    = expected_move_pct,
            expected_move_upper  = em["upper"],
            expected_move_lower  = em["lower"],
            iv_crush_risk        = crush["crush_risk"],
            iv_crush_pct         = crush["crush_pct"],
            historical_move_median = hist.get("median_abs"),
            historical_beat_rate   = hist.get("beat_rate"),
            magnitude_ratio        = hist.get("magnitude_ratio"),
            earnings_trade_score   = score,
            trade_signal           = signal,
            n_history              = hist["n"],
            features               = features,
        )
    except Exception as e:
        log.exception("earnings engine error %s", ticker)
        return EarningsReading(
            ticker               = ticker,
            expected_move_pct    = 0.0,
            expected_move_upper  = spot,
            expected_move_lower  = spot,
            iv_crush_risk        = 0.5,
            iv_crush_pct         = 0.0,
            historical_move_median = None,
            historical_beat_rate   = None,
            magnitude_ratio        = None,
            earnings_trade_score   = 50.0,
            trade_signal           = "NEUTRAL",
            n_history              = 0,
            error                  = str(e),
        )


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate_post_earnings(
    historical_returns: list[float],
    n_sims: int = 1000,
    seed: int = 42,
) -> dict:
    """Bootstrap post-earnings outcome distribution from cached historical data.

    Uses numpy's seeded RNG for full determinism. Each simulation draws one
    return by sampling with replacement from the historical pool.

    Args:
        historical_returns: Historical post-earnings 1-day returns (fractions).
        n_sims:             Number of bootstrap samples.
        seed:               RNG seed.

    Returns dict with percentile outcomes, probability estimates, and metadata.
    """
    if not historical_returns or len(historical_returns) < 2:
        return {
            "error":     "insufficient historical data",
            "n_history": len(historical_returns) if historical_returns else 0,
        }

    rng     = np.random.default_rng(seed)
    arr     = np.array(historical_returns, dtype=float)
    samples = rng.choice(arr, size=n_sims, replace=True)

    pcts = {f"p{p}": round(float(np.percentile(samples, p)), 4)
            for p in (5, 10, 25, 50, 75, 90, 95)}

    return {
        "n_sims":              n_sims,
        "n_history":           len(arr),
        "seed":                seed,
        "mean":                round(float(samples.mean()), 4),
        "std":                 round(float(samples.std(ddof=1)), 4),
        "prob_up":             round(float(np.mean(samples > 0)), 3),
        "prob_gap_up_5pct":    round(float(np.mean(samples > 0.05)), 3),
        "prob_gap_down_5pct":  round(float(np.mean(samples < -0.05)), 3),
        **pcts,
    }
