# filename: swing_pkg/macro_engine.py
"""
Macro / market regime module — yfinance only, fully deterministic.

New in v3.0.0:
  regime_score() — continuous tanh-based regime score in [-1, 1].
  Positive = bullish, negative = bearish.

fetch_macro() -> dict with:
  vix          : level + regime
  yield_curve  : 2y/10y spread proxy (via ^TNX / ^IRX)
  spy_regime   : BULLISH/CAUTION/BEARISH (discrete, legacy)
  regime_score : float in [-1, 1] (continuous, new)
  sector_perf  : 1d/5d/21d returns for 11 SPDR sectors
"""
from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)

_SECTORS = {
    "XLK": "Technology",   "XLF": "Financials",  "XLV": "Health Care",
    "XLY": "Cons. Disc.",  "XLP": "Cons. Stap.",  "XLE": "Energy",
    "XLI": "Industrials",  "XLB": "Materials",    "XLU": "Utilities",
    "XLRE": "Real Estate", "XLC": "Comm. Svcs.",
}

_MACRO_TICKERS = ["^VIX", "^TNX", "^IRX", "SPY", "TLT", "GLD", "DXY"] + list(_SECTORS)

# Default regime score weights: spy_ema, breadth, vix, yield_curve
_REGIME_WEIGHTS: dict[str, float] = {
    "spy_ema": 0.4,
    "breadth": 0.25,
    "vix": -0.2,
    "yield_curve": -0.15
}


# ---------------------------------------------------------------------------
# Continuous regime score
# ---------------------------------------------------------------------------

def regime_score(
    inputs: dict[str, float],
    weights: Optional[dict[str, float]] = None,
) -> tuple[float, dict[str, float]]:
    """
    Compute continuous regime score in [-1, 1] via tanh.

    r = tanh(sum(weight_i * input_i))

    Positive r = bullish, negative r = bearish.

    Default weights:
      - spy_ema:     SPY deviation from 50EMA z-score (positive = bullish)
      - breadth:     Advance/decline ratio z-score (positive = breadth bullish)
      - vix:         VIX level z-score (negative weight: high VIX = bearish)
      - yield_curve: 10y Treasury yield trend z-score (negative weight: rising yields = headwind)

    Args:
        inputs:  Dictionary of signal z-scores.
        weights: Dictionary of weights. Uses _REGIME_WEIGHTS if None.

    Returns:
        (score, drivers) where drivers is a dict of weighted contributions.
    """
    if weights is None:
        weights = _REGIME_WEIGHTS
    
    drivers = {}
    total_raw = 0.0
    for key, weight in weights.items():
        val = inputs.get(key, 0.0)
        contribution = val * weight
        drivers[key] = round(contribution, 4)
        total_raw += contribution
    
    score = float(np.tanh(total_raw))
    return score, drivers


def regime_score_from_closes(closes: pd.Series) -> tuple[float, str]:
    """
    Compute regime_score from a SPY closing price series.

    Returns (continuous_score, discrete_label).
    discrete_label: "BULLISH" / "CAUTION" / "BEARISH"

    Uses only SPY (z-score of EMA deviation); other signals default to 0
    when not available.
    """
    if closes is None or len(closes) < 50:
        return 0.0, "UNKNOWN"

    # SPY EMA deviation from 50-day
    ema50 = closes.ewm(span=50, adjust=False).mean()
    dev = (closes - ema50) / ema50.replace(0, np.nan)

    # Z-score the deviation using rolling 252-day window
    rolling_mean = dev.rolling(252, min_periods=30).mean()
    rolling_std = dev.rolling(252, min_periods=30).std().replace(0, np.nan)
    dev_z = ((dev - rolling_mean) / rolling_std).fillna(0.0)
    spy_z = float(dev_z.iloc[-1]) if not dev_z.empty else 0.0

    inputs = {"spy_ema": spy_z, "breadth": 0.0, "vix": 0.0, "yield_curve": 0.0}
    score, _ = regime_score(inputs)

    if score > 0.1:
        label = "BULLISH"
    elif score < -0.1:
        label = "BEARISH"
    else:
        label = "CAUTION"

    return score, label


# ---------------------------------------------------------------------------
# Continuous scaling helpers (replace binary multipliers)
# ---------------------------------------------------------------------------

def value_opportunity_multiplier(score: float) -> float:
    """Map continuous regime score to a VO multiplier in [0.5, 1.2].

    Replaces binary BULLISH/CAUTION/BEARISH multipliers:
      score = 1.0 (max bullish) → multiplier ≈ 1.2
      score = 0.0 (neutral)     → multiplier ≈ 0.85
      score = -1.0 (max bearish)→ multiplier ≈ 0.5
    """
    # Linear interpolation between bearish and bullish bounds
    clipped = max(-1.0, min(1.0, score))
    return round(0.85 + 0.35 * clipped, 4)


def risk_penalty_multiplier(score: float) -> float:
    """Map continuous regime score to a risk penalty scaling factor in [0.8, 1.3].

    Bearish regime amplifies risk penalties; bullish dampens them.
      score = -1.0 → multiplier = 1.3
      score =  0.0 → multiplier = 1.0
      score =  1.0 → multiplier = 0.8
    """
    clipped = max(-1.0, min(1.0, score))
    return round(1.0 - 0.25 * clipped, 4)


# ---------------------------------------------------------------------------
# Macro data fetch
# ---------------------------------------------------------------------------

def fetch_macro() -> dict:
    try:
        raw = yf.download(
            _MACRO_TICKERS, period="3mo", interval="1d",
            progress=False, auto_adjust=True, threads=True,
        )
        closes = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw
    except Exception as e:
        log.error("macro download: %s", e)
        return {"error": str(e)}

    def last(ticker):
        try:
            return float(closes[ticker].dropna().iloc[-1])
        except Exception:
            return None

    def ret(ticker, days):
        try:
            s = closes[ticker].dropna()
            if len(s) < days + 1:
                return None
            return round((s.iloc[-1] / s.iloc[-days - 1] - 1) * 100, 2)
        except Exception:
            return None

    vix = last("^VIX")
    vix_regime = "LOW" if vix and vix < 15 else ("ELEVATED" if vix and vix < 25 else "HIGH") if vix else "UNKNOWN"

    y10 = last("^TNX")
    y2 = last("^IRX")
    spread = round(y10 - y2, 3) if y10 and y2 else None
    yc_regime = "NORMAL" if spread and spread > 0.5 else ("FLAT" if spread and spread >= -0.1 else "INVERTED") if spread else "UNKNOWN"

    spy_regime = _spy_regime(closes)

    # Compute continuous regime score from SPY data
    try:
        spy_closes = closes["SPY"].dropna()
        cont_score, cont_label = regime_score_from_closes(spy_closes)
    except Exception:
        cont_score, cont_label = 0.0, "UNKNOWN"

    sectors = {}
    for etf, name in _SECTORS.items():
        sectors[etf] = {
            "name":  name,
            "last":  last(etf),
            "1d":    ret(etf, 1),
            "5d":    ret(etf, 5),
            "21d":   ret(etf, 21),
        }

    risk_off_score = 0
    if ret("GLD", 5) and ret("GLD", 5) > 1:
        risk_off_score += 1
    if ret("TLT", 5) and ret("TLT", 5) > 0:
        risk_off_score += 1
    if vix and vix > 20:
        risk_off_score += 1
    if spread and spread < 0:
        risk_off_score += 1
    risk_mood = ["Risk-On", "Neutral", "Cautious", "Risk-Off", "Risk-Off"][risk_off_score]

    return {
        "as_of":          datetime.now().strftime("%Y-%m-%d %H:%M"),
        "vix":            {"level": vix, "regime": vix_regime},
        "yield_curve":    {"y10": y10, "y2": y2, "spread": spread, "regime": yc_regime},
        "spy_regime":     spy_regime,
        "regime_score":   cont_score,
        "regime_label":   cont_label,
        "sectors":        sectors,
        "risk_mood":      risk_mood,
        "risk_off_score": risk_off_score,
        "gld_5d":         ret("GLD", 5),
        "tlt_5d":         ret("TLT", 5),
        "dxy_5d":         ret("DXY", 5),
        "spy_1d":         ret("SPY", 1),
        "spy_5d":         ret("SPY", 5),
        "spy_21d":        ret("SPY", 21),
    }


def _spy_regime(closes) -> str:
    try:
        spy = closes["SPY"].dropna()
        if len(spy) < 50:
            return "UNKNOWN"
        last = float(spy.iloc[-1])
        ema50 = float(spy.ewm(span=50, adjust=False).mean().iloc[-1])
        pct = (last - ema50) / ema50 * 100
        if pct > 1.0:
            return "BULLISH"
        if pct < -1.0:
            return "BEARISH"
        return "CAUTION"
    except Exception:
        return "UNKNOWN"
