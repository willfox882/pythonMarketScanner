"""Robust cross-sectional normalization transforms.

Pipeline order: winsorize → rank_percentile → zscore_with_nan.

All functions are deterministic, handle NaN gracefully, and have no side effects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def winsorize(
    series: pd.Series,
    lower: float = 0.005,
    upper: float = 0.995,
) -> pd.Series:
    """Clip values to [lower, upper] quantile bounds, ignoring NaN.

    Args:
        series: Input series (may contain NaN).
        lower: Lower quantile bound (default 0.005 = 0.5th percentile).
        upper: Upper quantile bound (default 0.995 = 99.5th percentile).

    Returns:
        Series with outliers clipped. NaN values preserved.
    """
    if series.empty or series.dropna().empty:
        return series.copy()
    lo = series.quantile(lower)
    hi = series.quantile(upper)
    return series.clip(lower=lo, upper=hi)


def rank_percentile(series: pd.Series) -> pd.Series:
    """Map series to [0, 1] via average-rank percentile, NaN-safe.

    Ties receive the average of their ranks (fractional rank).
    Result is rescaled to [0, 1] using (rank - 1) / (n_valid - 1).
    For a single non-NaN value the result is 0.5.

    Args:
        series: Input numeric series (may contain NaN).

    Returns:
        Series of floats in [0, 1]. NaN preserved.
    """
    if series.empty:
        return series.copy()
    ranked = series.rank(method="average", na_option="keep")
    n_valid = series.notna().sum()
    if n_valid <= 1:
        # Single value → assign 0.5 (no information)
        return ranked.where(ranked.isna(), 0.5)
    # Rescale ranks to [0, 1]
    return (ranked - 1) / (n_valid - 1)


def zscore_with_nan(series: pd.Series) -> pd.Series:
    """Robust z-score using median and MAD (NaN-safe).

    Formula:
        z = (x - median) / (1.4826 * MAD)

    Fallback if MAD == 0:
        z = (x - median) / max(std, 1e-8)

    The constant 1.4826 makes MAD consistent with std for Gaussian data.

    Args:
        series: Input numeric series (may contain NaN).

    Returns:
        Z-scored series. NaN preserved.
    """
    if series.empty or series.dropna().empty:
        return series.copy()
    vals = series.dropna()
    med = float(vals.median())
    mad = float((vals - med).abs().median())
    if mad > 0:
        scale = 1.4826 * mad
    else:
        scale = max(float(vals.std()), 1e-8)
    return (series - med) / scale


def normalize_cross_section(series: pd.Series) -> pd.Series:
    """Apply full normalization pipeline: winsorize → rank_percentile → zscore_with_nan.

    Convenience wrapper for the canonical three-step normalization used in
    technical and fundamental scoring.

    Args:
        series: Raw cross-sectional values.

    Returns:
        Normalized series.
    """
    s = winsorize(series)
    s = rank_percentile(s)
    s = zscore_with_nan(s)
    return s
