"""
optimizer.py — Portfolio margin & risk optimizer.

Input : conviction scores (0-100), annualized covariance matrix, ADV dollars.
Output: recommended weights (% of portfolio), marginal risk per position,
        and a drawdown projection for the resulting portfolio.

Kelly weights are derived from continuous-time mean-variance optimization
(w* ∝ Σ⁻¹·μ), which naturally incorporates correlation.  All weights are
capped and a deterministic score-proportional fallback is provided when the
covariance matrix is singular or Kelly yields all-zero weights.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Config defaults
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "base_annual_return":  0.20,   # assumed max return at conviction=100
    "min_score":           30.0,   # tickers below this receive zero weight
    "kelly_fraction":      0.25,   # fractional Kelly multiplier (quarter-Kelly)
    "max_position_pct":    0.10,   # 10 % single-name cap (as fraction, not %)
    "adv_participation":   0.05,   # max 5 % of ADV per day
    "adv_days":            5,      # trade-out window in days (for ADV cap)
    "time_horizon_days":   252,    # drawdown projection horizon (trading days)
    "drawdown_z":          1.65,   # one-sided 95th-percentile z-score
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class PositionRecommendation:
    ticker: str
    weight_pct: float         # final recommended weight as % of portfolio (0-100)
    kelly_weight_pct: float   # uncapped, unscaled Kelly weight (diagnostic)
    marginal_risk: float      # % contribution to portfolio vol (0-100 scale)
    capped_by: str            # 'kelly_cap' | 'position_max' | 'adv_limit' | 'none'


@dataclass
class OptimizerResult:
    positions: list[PositionRecommendation]
    portfolio_vol: float        # annualized portfolio volatility (%)
    drawdown_projection: float  # estimated 95th-pct max drawdown over horizon (%)
    fallback_used: bool         # True when deterministic fallback was activated


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _score_to_mu(scores: np.ndarray, base_annual_return: float, min_score: float) -> np.ndarray:
    """Convert conviction scores → expected annual return vector."""
    mu = np.clip(scores, 0.0, 100.0) / 100.0 * base_annual_return
    mu[scores < min_score] = 0.0
    return mu


def _kelly_weights_mv(mu: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    Mean-variance Kelly: w* ∝ Σ⁻¹·μ (long-only).
    Returns (raw_weights, fallback_used).
    raw_weights are NOT yet normalized or capped.
    """
    try:
        cov_inv = np.linalg.pinv(cov, rcond=1e-8)
        w = cov_inv @ mu
        w = np.maximum(w, 0.0)
    except (np.linalg.LinAlgError, ValueError):
        w = np.zeros(len(mu))

    if w.sum() == 0.0:
        # Fallback: score-proportional equal-risk weights (diagonal cov only)
        diag_var = np.maximum(np.diag(cov), 1e-8)
        w = mu / diag_var
        w = np.maximum(w, 0.0)
        return w, True

    return w, False


def _apply_kelly_fraction(w: np.ndarray, kelly_fraction: float) -> np.ndarray:
    """Scale raw Kelly weights by the fractional Kelly multiplier."""
    return w * kelly_fraction


def _apply_position_cap(w: np.ndarray, max_position: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Iteratively cap each weight at max_position and redistribute excess
    proportionally among uncapped positions.
    Returns (capped_weights, was_capped mask).
    """
    w = w.copy()
    was_capped = np.zeros(len(w), dtype=bool)
    for _ in range(len(w)):
        over = w > max_position
        if not over.any():
            break
        excess = (w[over] - max_position).sum()
        w[over] = max_position
        was_capped[over] = True
        free = ~over & (w > 0)
        if not free.any():
            break
        w[free] += excess * (w[free] / w[free].sum())
    return w, was_capped


def _apply_adv_cap(
    w: np.ndarray,
    adv_dollars: np.ndarray,
    portfolio_value: float,
    adv_participation: float,
    adv_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Cap weight so the resulting dollar size can be traded in adv_days
    without exceeding adv_participation of daily ADV.
    Returns (capped_weights, was_adv_capped mask).
    """
    max_dollar = adv_dollars * adv_participation * adv_days
    max_w = np.where(portfolio_value > 0, max_dollar / portfolio_value, np.inf)
    was_capped = w > max_w
    w = np.minimum(w, max_w)
    return w, was_capped


def _marginal_risk_contributions(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """
    Compute each position's percentage contribution to portfolio volatility.

    marginal_i = w_i * (Σw)_i / σ_p   (as a fraction of portfolio vol)

    Returns array of values in [0, 1] summing to 1 (or zeros if σ_p ≈ 0).
    """
    sigma_cov = cov @ w
    variance = float(w @ sigma_cov)
    if variance <= 0.0:
        return np.zeros(len(w))
    portfolio_vol = math.sqrt(variance)
    contributions = w * sigma_cov / portfolio_vol
    return contributions / portfolio_vol   # normalize to fractions summing to 1


def _portfolio_vol(w: np.ndarray, cov: np.ndarray) -> float:
    """Annualized portfolio volatility as a fraction."""
    variance = float(w @ cov @ w)
    return math.sqrt(max(variance, 0.0))


def _drawdown_projection(portfolio_vol_frac: float, time_horizon_days: int, z: float) -> float:
    """
    Estimate 95th-pct maximum drawdown over the horizon using the
    analytical approximation for a GBM process (drift-free):

        E[MDD] ≈ σ_annual * sqrt(T/252) * z

    Returns drawdown as a percentage (0-100).
    """
    T_years = time_horizon_days / 252.0
    mdd = portfolio_vol_frac * math.sqrt(T_years) * z
    return round(min(mdd * 100.0, 100.0), 2)


def _fallback_weights(scores: np.ndarray, min_score: float) -> np.ndarray:
    """
    Deterministic fallback: score-proportional weights, zero below min_score.
    Normalized to sum to 1.
    """
    w = np.maximum(scores - min_score, 0.0)
    total = w.sum()
    if total > 0:
        w = w / total
    return w


# ---------------------------------------------------------------------------
# Public optimizer
# ---------------------------------------------------------------------------

class PortfolioOptimizer:

    def __init__(self, config: Optional[dict] = None):
        self.cfg = {**DEFAULT_CONFIG, **(config or {})}

    def optimize(
        self,
        tickers: list[str],
        scores: list[float],
        cov_matrix: np.ndarray,
        adv_dollars: list[float],
        portfolio_value: float = 100_000.0,
    ) -> OptimizerResult:
        """
        Main entry point.

        Parameters
        ----------
        tickers        : ticker symbols
        scores         : conviction scores 0-100 aligned with tickers
        cov_matrix     : annualized covariance matrix (n×n)
        adv_dollars    : average daily dollar volume per ticker
        portfolio_value: total portfolio in dollars

        Returns
        -------
        OptimizerResult with per-position recommendations and portfolio metrics.
        """
        cfg = self.cfg
        n = len(tickers)
        scores_arr  = np.array(scores, dtype=float)
        adv_arr     = np.array(adv_dollars, dtype=float)
        cov         = np.asarray(cov_matrix, dtype=float)

        if cov.shape != (n, n):
            raise ValueError(f"cov_matrix must be ({n},{n}), got {cov.shape}")

        # 1. Expected return vector
        mu = _score_to_mu(scores_arr, cfg["base_annual_return"], cfg["min_score"])

        # 2. Kelly weights via mean-variance optimization
        raw_kelly, fallback_used = _kelly_weights_mv(mu, cov)

        if fallback_used or raw_kelly.sum() == 0.0:
            raw_kelly = _fallback_weights(scores_arr, cfg["min_score"])
            fallback_used = True

        # Normalize raw Kelly to sum to 1 so fractions are interpretable
        raw_kelly_sum = raw_kelly.sum()
        if raw_kelly_sum > 0:
            raw_kelly_norm = raw_kelly / raw_kelly_sum
        else:
            raw_kelly_norm = raw_kelly.copy()

        kelly_weight_pcts = raw_kelly_norm * 100.0   # diagnostic, before caps

        # 3. Apply fractional Kelly
        w = _apply_kelly_fraction(raw_kelly_norm, cfg["kelly_fraction"])

        # 4. Position cap (iterative redistribution)
        w, pos_capped = _apply_position_cap(w, cfg["max_position_pct"])

        # 5. ADV liquidity cap
        w, adv_capped = _apply_adv_cap(
            w, adv_arr, portfolio_value,
            cfg["adv_participation"], cfg["adv_days"],
        )

        # 6. Portfolio metrics
        pvol = _portfolio_vol(w, cov)
        mrc  = _marginal_risk_contributions(w, cov)
        dd   = _drawdown_projection(pvol, cfg["time_horizon_days"], cfg["drawdown_z"])

        # 7. Determine cap reason per position
        positions: list[PositionRecommendation] = []
        for i, ticker in enumerate(tickers):
            if adv_capped[i]:
                capped_by = "adv_limit"
            elif pos_capped[i]:
                capped_by = "position_max"
            elif raw_kelly_norm[i] > 0 and w[i] < raw_kelly_norm[i] * cfg["kelly_fraction"] - 1e-9:
                capped_by = "kelly_cap"
            else:
                capped_by = "none"

            positions.append(PositionRecommendation(
                ticker=ticker,
                weight_pct=round(float(w[i]) * 100.0, 2),
                kelly_weight_pct=round(float(kelly_weight_pcts[i]), 2),
                marginal_risk=round(float(mrc[i]) * 100.0, 2),
                capped_by=capped_by,
            ))

        return OptimizerResult(
            positions=positions,
            portfolio_vol=round(pvol * 100.0, 2),
            drawdown_projection=dd,
            fallback_used=fallback_used,
        )
def recommend_sizes(scores: dict, cov_matrix: dict, adv_dict: dict) -> dict:
    import numpy as np
    tickers = list(scores.keys())
    score_list = [scores[t] for t in tickers]
    adv_list = [adv_dict.get(t, 1e6) for t in tickers]
    
    n = len(tickers)
    cov = np.zeros((n, n))
    for i, t1 in enumerate(tickers):
        for j, t2 in enumerate(tickers):
            if t1 in cov_matrix and t2 in cov_matrix[t1]:
                cov[i, j] = cov_matrix[t1][t2]
            elif i == j:
                cov[i, i] = 0.04
    
    opt = PortfolioOptimizer()
    res = opt.optimize(tickers, score_list, cov, adv_list)
    return {p.ticker: p.weight_pct for p in res.positions}
