# filename: swing_pkg/options_flow.py
"""
Options flow scanner — detects unusual volume, sweep events, and computes
an options_flow_score per ticker.

Public API:
  compute_options_flow(ticker, options_df) -> Dict
"""
from __future__ import annotations

import logging
from typing import Dict

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Config defaults (overridden via load_options_flow_config)
_CFG = {
    "min_volume": 10,
    "sweep_vol_oi_ratio": 5.0,
    "sweep_min_volume": 100,
    "abnormal_iv_zscore": 2.0,
    "volume_zscore_high": 2.0,
    "news_proxy_sweep_count": 3,
    "news_proxy_zscore": 2.5,
    "score_weights": {
        "volume_zscore": 0.35,
        "sweep_count": 0.35,
        "abnormal_iv": 0.20,
        "vol_to_oi": 0.10,
    },
}


def load_options_flow_config(cfg: dict) -> None:
    """Merge options_flow section from config.yaml into module defaults."""
    section = cfg.get("options_flow", {})
    _CFG.update(section)
    weights = section.get("score_weights", {})
    if weights:
        _CFG["score_weights"].update(weights)


def compute_options_flow(ticker: str, options_df: pd.DataFrame) -> Dict:
    """
    Compute options flow metrics for a single ticker.

    Parameters
    ----------
    ticker : str
        Ticker symbol (used for logging only; computation is purely on the DataFrame).
    options_df : pd.DataFrame
        Must contain columns: volume, openInterest, impliedVolatility.
        Optional: strike, expiry, flag ('c'/'p').

    Returns
    -------
    dict with keys:
        ticker, vol_to_oi, sweep_count, abnormal_iv_change,
        volume_zscore, options_flow_score (0–100), news_proxy (bool),
        call_put_volume_ratio, dominant_flag, error (only on failure)
    """
    try:
        df = _prepare(options_df)
        if df is None or df.empty:
            return _empty(ticker, "insufficient data")

        vol_to_oi      = _vol_to_oi(df)
        sweep_count    = _sweep_count(df)
        abnormal_iv    = _abnormal_iv(df)
        volume_zscore  = _volume_zscore(df)
        cp_ratio       = _call_put_ratio(df)
        dominant_flag  = _dominant_flag(df)

        score = _compute_score(vol_to_oi, sweep_count, abnormal_iv, volume_zscore)
        news_proxy = _is_news_proxy(sweep_count, volume_zscore)

        return {
            "ticker":              ticker,
            "vol_to_oi":          round(vol_to_oi, 4),
            "sweep_count":        sweep_count,
            "abnormal_iv_change": round(abnormal_iv, 4),
            "volume_zscore":      round(volume_zscore, 4),
            "options_flow_score": score,
            "news_proxy":         news_proxy,
            "call_put_volume_ratio": round(cp_ratio, 4) if cp_ratio is not None else None,
            "dominant_flag":      dominant_flag,
        }
    except Exception as exc:
        log.error("compute_options_flow %s: %s", ticker, exc)
        return _empty(ticker, str(exc))


# ── Internal helpers ──────────────────────────────────────────


def _prepare(df: pd.DataFrame) -> pd.DataFrame | None:
    required = {"volume", "openInterest", "impliedVolatility"}
    if df is None or not required.issubset(df.columns):
        return None
    df = df.copy()
    df["volume"]           = pd.to_numeric(df["volume"],           errors="coerce").fillna(0)
    df["openInterest"]     = pd.to_numeric(df["openInterest"],     errors="coerce").fillna(0)
    df["impliedVolatility"] = pd.to_numeric(df["impliedVolatility"], errors="coerce")
    # drop rows with no meaningful activity
    df = df[df["volume"] >= _CFG["min_volume"]]
    return df if not df.empty else None


def _vol_to_oi(df: pd.DataFrame) -> float:
    total_vol = df["volume"].sum()
    total_oi  = df["openInterest"].sum()
    if total_oi == 0:
        return float(total_vol) if total_vol > 0 else 0.0
    return float(total_vol / total_oi)


def _sweep_count(df: pd.DataFrame) -> int:
    """
    A sweep: single contract line where volume / openInterest >= threshold
    AND volume >= min volume, indicating aggressive directional buying/selling.
    """
    threshold  = _CFG["sweep_vol_oi_ratio"]
    min_vol    = _CFG["sweep_min_volume"]
    oi_mask    = df["openInterest"] > 0
    vol_mask   = df["volume"] >= min_vol
    ratio_mask = (df["volume"] / df["openInterest"].replace(0, np.nan)) >= threshold
    return int((oi_mask & vol_mask & ratio_mask).sum())


def _abnormal_iv(df: pd.DataFrame) -> float:
    """
    Z-score of the highest single-contract IV vs the distribution.
    Returns 0 when IV data is insufficient.
    """
    iv = df["impliedVolatility"].dropna()
    if len(iv) < 3:
        return 0.0
    mu, sigma = float(iv.mean()), float(iv.std())
    if sigma < 1e-8:
        return 0.0
    max_iv = float(iv.max())
    return (max_iv - mu) / sigma


def _volume_zscore(df: pd.DataFrame) -> float:
    """Z-score of total volume vs the per-contract volume distribution."""
    vols = df["volume"].replace(0, np.nan).dropna()
    if len(vols) < 3:
        return 0.0
    mu, sigma = float(vols.mean()), float(vols.std())
    if sigma < 1e-8:
        return 0.0
    max_vol = float(vols.max())
    return (max_vol - mu) / sigma


def _call_put_ratio(df: pd.DataFrame) -> float | None:
    if "flag" not in df.columns:
        return None
    calls = df[df["flag"] == "c"]["volume"].sum()
    puts  = df[df["flag"] == "p"]["volume"].sum()
    if puts == 0:
        return float(calls) if calls > 0 else None
    return float(calls / puts)


def _dominant_flag(df: pd.DataFrame) -> str | None:
    if "flag" not in df.columns:
        return None
    calls = df[df["flag"] == "c"]["volume"].sum()
    puts  = df[df["flag"] == "p"]["volume"].sum()
    if calls == puts == 0:
        return None
    return "call" if calls >= puts else "put"


def _compute_score(vol_to_oi: float, sweep_count: int,
                   abnormal_iv: float, volume_zscore: float) -> int:
    """
    Deterministic 0–100 score.  Each component is clamped to [0, 1] then
    multiplied by its weight.  Sweep count is capped at 10 sweeps → 1.0.
    """
    w = _CFG["score_weights"]

    def _clamp(v: float) -> float:
        return max(0.0, min(1.0, v))

    # vol_to_oi: 0 → 0 score, >= 5 → full score
    s_voi = _clamp(vol_to_oi / 5.0)
    # sweep: 0 → 0, 10+ → full score
    s_sweep = _clamp(sweep_count / 10.0)
    # abnormal_iv: z-score 0 → 0, >= 3 → full score
    s_iv = _clamp(abnormal_iv / 3.0)
    # volume_zscore: 0 → 0, >= 3 → full score
    s_vol = _clamp(volume_zscore / 3.0)

    raw = (s_voi   * w["vol_to_oi"]
           + s_sweep * w["sweep_count"]
           + s_iv    * w["abnormal_iv"]
           + s_vol   * w["volume_zscore"])

    return int(round(raw * 100))


def _is_news_proxy(sweep_count: int, volume_zscore: float) -> bool:
    return (sweep_count >= _CFG["news_proxy_sweep_count"]
            or volume_zscore >= _CFG["news_proxy_zscore"])


def _empty(ticker: str, reason: str) -> Dict:
    return {
        "ticker":              ticker,
        "vol_to_oi":          0.0,
        "sweep_count":        0,
        "abnormal_iv_change": 0.0,
        "volume_zscore":      0.0,
        "options_flow_score": 0,
        "news_proxy":         False,
        "call_put_volume_ratio": None,
        "dominant_flag":      None,
        "error":              reason,
    }
