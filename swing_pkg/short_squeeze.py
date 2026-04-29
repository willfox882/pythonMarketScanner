"""Short squeeze probability engine — deterministic, no LLMs, no paid APIs.

Public API:
  compute_squeeze(float_pct, days_to_cover, borrow_rate_spike, options_flow_score)
      -> SqueezeReading

Scoring weights:
  float_pct          30%  — normalized [0,50%] -> [0,100]
  days_to_cover      30%  — normalized [0,20d] -> [0,100]
  borrow_rate_spike  25%  — normalized [0,100%] -> [0,100] (annualized %)
  options_flow_score 15%  — passed through as-is, expected [0,100]

squeeze_flag is True when squeeze_score >= 65.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


_FLOAT_PCT_CAP = 50.0        # float short % that maps to 100 score
_DTC_CAP = 20.0              # days-to-cover that maps to 100 score
_BORROW_SPIKE_CAP = 100.0    # annualized borrow rate % that maps to 100 score

_W_FLOAT = 0.30
_W_DTC = 0.30
_W_BORROW = 0.25
_W_OPTIONS = 0.15

_FLAG_THRESHOLD = 65.0


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _normalize(val: float, cap: float) -> float:
    """Linear normalization of val in [0, cap] to [0, 100]."""
    return _clamp(val, 0.0, cap) / cap * 100.0


@dataclass
class SqueezeReading:
    squeeze_score: float
    squeeze_flag: bool
    float_pct: float
    days_to_cover: float
    borrow_rate_spike: float
    options_flow_score: float
    component_scores: dict = field(default_factory=dict)


def compute_squeeze(
    float_pct: float,
    days_to_cover: float,
    borrow_rate_spike: float,
    options_flow_score: float,
) -> SqueezeReading:
    """Compute short squeeze probability score.

    Args:
        float_pct: Short interest as % of float (e.g., 25.0 = 25%).
        days_to_cover: Short interest / average daily volume.
        borrow_rate_spike: Current annualized borrow rate in % (e.g., 80.0 = 80% p.a.).
            Use rate after spike, not the delta — normalizer treats absolute level as proxy
            for squeeze pressure since very high rates already signal a squeeze cycle.
        options_flow_score: Bullish options flow intensity, caller-computed, range [0, 100].

    Returns:
        SqueezeReading with squeeze_score in [0, 100] and squeeze_flag.
    """
    s_float = _normalize(float_pct, _FLOAT_PCT_CAP)
    s_dtc = _normalize(days_to_cover, _DTC_CAP)
    s_borrow = _normalize(borrow_rate_spike, _BORROW_SPIKE_CAP)
    s_options = _clamp(options_flow_score, 0.0, 100.0)

    score = (
        _W_FLOAT * s_float
        + _W_DTC * s_dtc
        + _W_BORROW * s_borrow
        + _W_OPTIONS * s_options
    )

    return SqueezeReading(
        squeeze_score=round(score, 2),
        squeeze_flag=score >= _FLAG_THRESHOLD,
        float_pct=float_pct,
        days_to_cover=days_to_cover,
        borrow_rate_spike=borrow_rate_spike,
        options_flow_score=options_flow_score,
        component_scores={
            "float_component": round(s_float, 2),
            "dtc_component": round(s_dtc, 2),
            "borrow_component": round(s_borrow, 2),
            "options_component": round(s_options, 2),
        },
    )


def borrow_rate_spike_from_csv(
    ticker: str,
    csv_path: str,
    date: Optional[str] = None,
) -> float:
    """Load borrow_rate for a ticker from the fixtures CSV.

    Returns the most recent borrow_rate for the ticker (or for the given date).
    Returns 0.0 if ticker is not found.
    """
    import csv

    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["ticker"] == ticker:
                if date is None or row["date"] == date:
                    rows.append(row)

    if not rows:
        return 0.0

    # Use the last matching row (most recent if sorted by date).
    row = rows[-1]
    return float(row["borrow_rate"])
