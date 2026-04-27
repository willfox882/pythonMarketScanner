"""
swing_pkg/monitoring_acceptance.py — Daily acceptance checks and alert generator.

Extends swing_pkg.monitoring with stricter production acceptance gates.

Acceptance thresholds (all configurable via cfg dict):
  data_quality.overall >= 0.8 for >= 95 % of tickers
  rolling 30-day IC median > 0.02
  rolling 90-day IC median > 0.01
  daily median absolute change in smoothed conviction < 6 pts
  smoothing sanity:
    if |1d_return| > 5 %  → alpha >= 0.5
    if |1d_return| < 0.5 % → alpha <= 0.2
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ── Acceptance thresholds ─────────────────────────────────────────────
_DATA_QUALITY_MIN        = 0.80
_DATA_QUALITY_PASS_RATE  = 0.95   # fraction of tickers that must pass
_IC_30D_MIN              = 0.02
_IC_90D_MIN              = 0.01
_CONVICTION_DRIFT_MAX    = 6.0    # daily median abs change (pts)
_ALPHA_HIGH_RET_THRESH   = 0.05   # |ret1d| > 5% → alpha must be >= 0.5
_ALPHA_LOW_RET_THRESH    = 0.005  # |ret1d| < 0.5% → alpha must be <= 0.2
_ALPHA_HIGH_MIN          = 0.50
_ALPHA_LOW_MAX           = 0.20


# ── Individual checks ─────────────────────────────────────────────────

def check_data_quality(
    fetch_results: List[Dict[str, Any]],
    cfg: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Check: data_quality.overall >= threshold for >= pass_rate of tickers.

    Args:
        fetch_results: List of dicts with 'ticker' and 'data_quality' keys.
        cfg:           Optional threshold overrides.

    Returns:
        {"pass": bool, "pass_rate": float, "n_tickers": int,
         "failing_tickers": list, "alert_msg": str}
    """
    cfg         = cfg or {}
    min_q       = cfg.get("data_quality_min",       _DATA_QUALITY_MIN)
    pass_rate_t = cfg.get("data_quality_pass_rate",  _DATA_QUALITY_PASS_RATE)

    if not fetch_results:
        return {
            "pass": False, "pass_rate": 0.0, "n_tickers": 0,
            "failing_tickers": [], "alert_msg": "No fetch results provided.",
        }

    per_ticker = {r.get("ticker", "UNKNOWN"): float(r.get("data_quality", 1.0))
                  for r in fetch_results}
    n = len(per_ticker)
    failing = [t for t, q in per_ticker.items() if q < min_q]
    pass_rate = (n - len(failing)) / n if n > 0 else 0.0
    passed    = pass_rate >= pass_rate_t

    msg = (
        f"Data quality OK: {pass_rate:.1%} of tickers >= {min_q}."
        if passed else
        f"ALERT: only {pass_rate:.1%} of tickers pass quality threshold {min_q} "
        f"(need {pass_rate_t:.0%}). Failing: {failing[:5]}"
    )
    return {
        "pass":             passed,
        "pass_rate":        round(pass_rate, 4),
        "n_tickers":        n,
        "failing_tickers":  failing,
        "alert_msg":        msg,
    }


def check_factor_ic(
    ic_30d_median: float,
    ic_90d_median: float,
    cfg: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Check: rolling IC medians above minimum thresholds.

    Args:
        ic_30d_median: Median IC over last 30 trading days.
        ic_90d_median: Median IC over last 90 trading days.
        cfg:           Optional threshold overrides.

    Returns:
        {"pass": bool, "ic_30d": float, "ic_90d": float, "alert_msg": str}
    """
    cfg    = cfg or {}
    t30    = cfg.get("ic_30d_min", _IC_30D_MIN)
    t90    = cfg.get("ic_90d_min", _IC_90D_MIN)
    p30    = ic_30d_median >= t30
    p90    = ic_90d_median >= t90
    passed = p30 and p90

    msgs = []
    if not p30:
        msgs.append(f"30d IC {ic_30d_median:.4f} < {t30}")
    if not p90:
        msgs.append(f"90d IC {ic_90d_median:.4f} < {t90}")
    msg = ("Factor IC OK." if passed else f"ALERT: {'; '.join(msgs)}")

    return {
        "pass":      passed,
        "ic_30d":    round(ic_30d_median, 4),
        "ic_90d":    round(ic_90d_median, 4),
        "pass_30d":  p30,
        "pass_90d":  p90,
        "alert_msg": msg,
    }


def check_conviction_drift(
    history_df: pd.DataFrame,
    cfg: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Check: daily median absolute change in smoothed conviction < threshold.

    Args:
        history_df: DataFrame with 'snap_date', 'smoothed_conviction' (or 'conviction'),
                    and optionally 'ticker'.
        cfg:        Optional threshold overrides.

    Returns:
        {"pass": bool, "recent_median_change": float, "alert_msg": str}
    """
    cfg       = cfg or {}
    threshold = cfg.get("conviction_drift_max", _CONVICTION_DRIFT_MAX)

    if history_df is None or history_df.empty:
        return {"pass": True, "recent_median_change": 0.0,
                "alert_msg": "No history data; drift check skipped."}

    col = "smoothed_conviction" if "smoothed_conviction" in history_df.columns else "conviction"
    if col not in history_df.columns:
        return {"pass": True, "recent_median_change": 0.0,
                "alert_msg": "Column not found; drift check skipped."}

    df = history_df.copy()
    if "snap_date" in df.columns:
        df = df.sort_values("snap_date").set_index("snap_date")

    if "ticker" in df.columns:
        daily_med = df.groupby(df.index)[col].median()
    else:
        daily_med = df[col]

    changes = daily_med.diff().abs().dropna()
    recent  = float(changes.tail(30).median()) if not changes.empty else 0.0
    passed  = recent < threshold

    msg = (
        f"Conviction drift OK: {recent:.3f} pts < {threshold}."
        if passed else
        f"ALERT: conviction drift {recent:.3f} pts >= {threshold} pts."
    )
    return {
        "pass":                 passed,
        "recent_median_change": round(recent, 3),
        "threshold":            threshold,
        "alert_msg":            msg,
    }


def check_smoothing_sanity(
    alpha_records: List[Dict[str, Any]],
    cfg: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Check smoothing alpha sanity rules:
      if |1d_return| > 5%  → alpha >= 0.5
      if |1d_return| < 0.5% → alpha <= 0.2

    Args:
        alpha_records: List of {"ticker": str, "ret1d": float, "alpha": float}.
        cfg:           Optional threshold overrides.

    Returns:
        {"pass": bool, "violations": list, "n_checked": int, "alert_msg": str}
    """
    cfg         = cfg or {}
    high_ret    = cfg.get("alpha_high_ret_thresh",  _ALPHA_HIGH_RET_THRESH)
    low_ret     = cfg.get("alpha_low_ret_thresh",   _ALPHA_LOW_RET_THRESH)
    alpha_hi    = cfg.get("alpha_high_min",          _ALPHA_HIGH_MIN)
    alpha_lo    = cfg.get("alpha_low_max",            _ALPHA_LOW_MAX)

    violations = []
    for rec in alpha_records:
        ticker = rec.get("ticker", "UNKNOWN")
        ret1d  = abs(float(rec.get("ret1d", 0.0)))
        alpha  = float(rec.get("alpha",  0.35))

        if ret1d > high_ret and alpha < alpha_hi:
            violations.append({
                "ticker": ticker, "rule": "high_ret_low_alpha",
                "ret1d": round(ret1d, 4), "alpha": round(alpha, 4),
            })
        if ret1d < low_ret and alpha > alpha_lo:
            violations.append({
                "ticker": ticker, "rule": "low_ret_high_alpha",
                "ret1d": round(ret1d, 4), "alpha": round(alpha, 4),
            })

    passed = len(violations) == 0
    msg = (
        "Smoothing sanity OK."
        if passed else
        f"ALERT: {len(violations)} smoothing sanity violation(s)."
    )
    return {
        "pass":       passed,
        "violations": violations,
        "n_checked":  len(alpha_records),
        "alert_msg":  msg,
    }


# ── Aggregate check runner ────────────────────────────────────────────

def run_acceptance_checks(
    fetch_results:   Optional[List[Dict[str, Any]]] = None,
    ic_30d_median:   float = 0.0,
    ic_90d_median:   float = 0.0,
    history_df:      Optional[pd.DataFrame] = None,
    alpha_records:   Optional[List[Dict[str, Any]]] = None,
    cfg:             Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Run all acceptance checks and return an aggregate result.

    Args:
        fetch_results:  Data quality inputs.
        ic_30d_median:  Pre-computed 30-day IC median.
        ic_90d_median:  Pre-computed 90-day IC median.
        history_df:     Conviction history DataFrame.
        alpha_records:  Smoothing alpha records.
        cfg:            Optional threshold overrides.

    Returns:
        Aggregate dict with "all_pass" bool and per-check results.
    """
    cfg = cfg or {}

    results: Dict[str, Any] = {}

    if fetch_results is not None:
        results["data_quality"]  = check_data_quality(fetch_results, cfg)

    results["factor_ic"] = check_factor_ic(ic_30d_median, ic_90d_median, cfg)

    if history_df is not None:
        results["conviction_drift"] = check_conviction_drift(history_df, cfg)

    if alpha_records is not None:
        results["smoothing_sanity"] = check_smoothing_sanity(alpha_records, cfg)

    all_pass = all(v.get("pass", True) for v in results.values())
    alerts   = [v["alert_msg"] for v in results.values() if not v.get("pass", True)]

    return {
        "all_pass":    all_pass,
        "checks":      results,
        "alerts":      alerts,
        "n_alerts":    len(alerts),
    }
