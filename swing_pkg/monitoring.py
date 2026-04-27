"""
swing_pkg/monitoring.py — Production monitoring and metrics for the scoring engine.

Provides:
  - Data quality metrics (per-field missing counts, overall quality)
  - Factor IC rolling calculation stub (30d / 90d)
  - Conviction drift alerts (daily median absolute change)
  - monitoring_report(date) → writes monitoring_{date}.json
"""
from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Acceptance thresholds (from spec)
_DATA_QUALITY_MIN = 0.8
_DATA_QUALITY_PASS_RATE = 0.95
_IC_30D_MIN = 0.02
_IC_90D_MIN = 0.01
_CONVICTION_DRIFT_MAX = 6.0


# ---------------------------------------------------------------------------
# Data quality metrics
# ---------------------------------------------------------------------------

def data_quality_metrics(
    fetch_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compute per-field and overall data quality metrics from a list of fetch results.

    Each element in fetch_results should have a 'data_quality' float key (0–1)
    and optionally 'missing_fields' list and 'ticker' str.

    Returns dict with:
      - overall_mean: mean data_quality across tickers
      - overall_min: min data_quality
      - pass_rate: fraction of tickers with data_quality >= 0.8
      - per_ticker: {ticker: quality}
      - failing_tickers: tickers below threshold
      - alert: bool (True if pass_rate < 0.95)
    """
    if not fetch_results:
        return {"overall_mean": 0.0, "pass_rate": 0.0, "alert": True, "per_ticker": {}}

    per_ticker: Dict[str, float] = {}
    for r in fetch_results:
        ticker = r.get("ticker", "UNKNOWN")
        q = float(r.get("data_quality", 1.0))
        per_ticker[ticker] = q

    qualities = list(per_ticker.values())
    n = len(qualities)
    above = sum(1 for q in qualities if q >= _DATA_QUALITY_MIN)
    pass_rate = above / n if n > 0 else 0.0

    return {
        "overall_mean": round(float(np.mean(qualities)), 4) if qualities else 0.0,
        "overall_min": round(float(np.min(qualities)), 4) if qualities else 0.0,
        "pass_rate": round(pass_rate, 4),
        "n_tickers": n,
        "failing_tickers": [t for t, q in per_ticker.items() if q < _DATA_QUALITY_MIN],
        "per_ticker": per_ticker,
        "alert": pass_rate < _DATA_QUALITY_PASS_RATE,
        "threshold": _DATA_QUALITY_MIN,
    }


# ---------------------------------------------------------------------------
# Factor IC rolling (stub)
# ---------------------------------------------------------------------------

def factor_ic_rolling(
    conviction_series: pd.Series,
    forward_return_series: pd.Series,
    window_30d: int = 30,
    window_90d: int = 90,
) -> Dict[str, Any]:
    """
    Compute rolling Information Coefficient (IC) between conviction and forward returns.

    IC = Spearman rank correlation between conviction(t) and return(t → t+N).

    Args:
        conviction_series:    DatetimeIndex Series of conviction scores.
        forward_return_series: DatetimeIndex Series of 1d forward returns (aligned).
        window_30d:           Rolling window for 30-day IC.
        window_90d:           Rolling window for 90-day IC.

    Returns:
        dict with ic_30d_median, ic_90d_median, ic_series_30d, ic_series_90d, alerts.
    """
    if conviction_series.empty or forward_return_series.empty:
        return {
            "ic_30d_median": 0.0,
            "ic_90d_median": 0.0,
            "ic_series_30d": pd.Series(dtype=float),
            "ic_series_90d": pd.Series(dtype=float),
            "alert_30d": True,
            "alert_90d": True,
        }

    # Align on common index
    common = conviction_series.index.intersection(forward_return_series.index)
    if len(common) < 10:
        return {
            "ic_30d_median": 0.0, "ic_90d_median": 0.0,
            "ic_series_30d": pd.Series(dtype=float),
            "ic_series_90d": pd.Series(dtype=float),
            "alert_30d": True, "alert_90d": True,
        }

    conv = conviction_series.loc[common]
    fwd = forward_return_series.loc[common]

    def _rolling_ic(w: int) -> pd.Series:
        ics = []
        idx = []
        for i in range(w, len(conv) + 1):
            c_w = conv.iloc[i - w:i]
            f_w = fwd.iloc[i - w:i]
            valid = c_w.notna() & f_w.notna()
            if valid.sum() < 5:
                ics.append(float("nan"))
            else:
                from scipy.stats import spearmanr
                corr, _ = spearmanr(c_w[valid], f_w[valid])
                ics.append(float(corr))
            idx.append(conv.index[i - 1])
        return pd.Series(ics, index=idx)

    try:
        from scipy.stats import spearmanr
        ic_30 = _rolling_ic(min(window_30d, len(conv)))
        ic_90 = _rolling_ic(min(window_90d, len(conv)))
    except ImportError:
        # Fallback stub when scipy not available
        log.warning("scipy not available; returning zero IC")
        ic_30 = pd.Series([0.0], index=[conv.index[-1]])
        ic_90 = pd.Series([0.0], index=[conv.index[-1]])

    m30 = float(ic_30.dropna().median()) if not ic_30.dropna().empty else 0.0
    m90 = float(ic_90.dropna().median()) if not ic_90.dropna().empty else 0.0

    return {
        "ic_30d_median": round(m30, 4),
        "ic_90d_median": round(m90, 4),
        "ic_series_30d": ic_30,
        "ic_series_90d": ic_90,
        "alert_30d": m30 < _IC_30D_MIN,
        "alert_90d": m90 < _IC_90D_MIN,
    }


# ---------------------------------------------------------------------------
# Conviction drift alerts
# ---------------------------------------------------------------------------

def conviction_drift_alert(
    history_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Compute daily median absolute change in smoothed conviction.

    Alert if change > 6 points (per spec threshold).

    Args:
        history_df: DataFrame with columns ['snap_date', 'smoothed_conviction'] or
                    ['snap_date', 'conviction'].

    Returns:
        dict with daily_changes Series, recent_median_change, alert bool.
    """
    if history_df.empty:
        return {"recent_median_change": 0.0, "alert": False, "daily_changes": pd.Series(dtype=float)}

    col = "smoothed_conviction" if "smoothed_conviction" in history_df.columns else "conviction"
    if "snap_date" in history_df.columns:
        df = history_df.sort_values("snap_date").set_index("snap_date")
    else:
        df = history_df.sort_index()

    # Per-date median conviction across tickers
    if "ticker" in df.columns:
        daily_median = df.groupby(df.index)[col].median()
    else:
        daily_median = df[col]

    daily_changes = daily_median.diff().abs().dropna()
    recent = daily_changes.tail(30)
    median_change = float(recent.median()) if not recent.empty else 0.0

    return {
        "recent_median_change": round(median_change, 3),
        "alert": median_change > _CONVICTION_DRIFT_MAX,
        "daily_changes": daily_changes,
        "threshold": _CONVICTION_DRIFT_MAX,
    }


# ---------------------------------------------------------------------------
# Monitoring report
# ---------------------------------------------------------------------------

class MonitoringEngine:
    """Aggregates all monitoring metrics into a single JSON report."""

    def __init__(self, reports_dir: str = "reports") -> None:
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def monitoring_report(
        self,
        report_date: Optional[str] = None,
        fetch_results: Optional[List[Dict[str, Any]]] = None,
        history_df: Optional[pd.DataFrame] = None,
        conviction_series: Optional[pd.Series] = None,
        forward_return_series: Optional[pd.Series] = None,
    ) -> Dict[str, Any]:
        """
        Build and write monitoring_{date}.json.

        Returns the report dict.
        """
        report_date = report_date or date.today().isoformat()

        report: Dict[str, Any] = {
            "report_date": report_date,
            "thresholds": {
                "data_quality_min": _DATA_QUALITY_MIN,
                "data_quality_pass_rate": _DATA_QUALITY_PASS_RATE,
                "ic_30d_min": _IC_30D_MIN,
                "ic_90d_min": _IC_90D_MIN,
                "conviction_drift_max": _CONVICTION_DRIFT_MAX,
            },
        }

        # Data quality
        if fetch_results is not None:
            dq = data_quality_metrics(fetch_results)
            # Remove non-serializable per_ticker dict (already in failing_tickers)
            dq_json = {k: v for k, v in dq.items() if k != "per_ticker"}
            report["data_quality"] = dq_json

        # Factor IC (stub — real implementation needs aligned return data)
        if conviction_series is not None and forward_return_series is not None:
            ic = factor_ic_rolling(conviction_series, forward_return_series)
            report["factor_ic"] = {
                "ic_30d_median": ic["ic_30d_median"],
                "ic_90d_median": ic["ic_90d_median"],
                "alert_30d": ic["alert_30d"],
                "alert_90d": ic["alert_90d"],
            }

        # Conviction drift
        if history_df is not None:
            drift = conviction_drift_alert(history_df)
            report["conviction_drift"] = {
                "recent_median_change": drift["recent_median_change"],
                "alert": drift["alert"],
                "threshold": drift["threshold"],
            }

        # Aggregate alert
        alerts = [
            report.get("data_quality", {}).get("alert", False),
            report.get("factor_ic", {}).get("alert_30d", False),
            report.get("conviction_drift", {}).get("alert", False),
        ]
        report["any_alert"] = any(alerts)

        # Write to disk
        out_path = self.reports_dir / f"monitoring_{report_date}.json"
        try:
            out_path.write_text(json.dumps(report, indent=2, default=str))
            log.info("monitoring_report written to %s", out_path)
        except Exception as e:
            log.error("monitoring_report write failed: %s", e)

        return report
