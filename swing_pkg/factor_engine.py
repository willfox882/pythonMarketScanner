"""
factor_engine.py — Deterministic factor exposure engine with Ridge regression.

Replaces plain OLS with Ridge(alpha=λ). When condition number > 1000,
falls back to deterministic PCA (seed=42) retaining 95% variance, then OLS on PCs.
ETF proxies: SPY (market), IWM (size), IVE/IVW (value/growth), MTUM (momentum), QUAL (quality).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FACTOR_ETFS = {
    "market":   "SPY",
    "size":     "IWM",
    "value":    "IVE",
    "growth":   "IVW",
    "momentum": "MTUM",
    "quality":  "QUAL",
}

CACHE_DAYS = 90
_RIDGE_ALPHA_DEFAULT = 1.0
_COND_THRESHOLD = 1000.0
_PCA_VARIANCE_TARGET = 0.95
_PCA_SEED = 42


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class FactorExposure:
    ticker: str
    market_beta: float
    size_beta: float
    value_beta: float
    growth_beta: float
    momentum_beta: float
    quality_beta: float
    r_squared: float
    residual_vol: float
    notes: list[str] = field(default_factory=list)
    factor_quality: float = 1.0   # 0.0 if insufficient ETF data, 1.0 = full model
    condition_number: float = 0.0


@dataclass
class PortfolioFactorExposure:
    market_beta: float
    size_beta: float
    value_beta: float
    growth_beta: float
    momentum_beta: float
    quality_beta: float
    weighted_r_squared: float
    per_ticker: dict[str, FactorExposure] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Numpy helpers
# ---------------------------------------------------------------------------

def _pct_returns(closes: list[float]) -> list[float]:
    if len(closes) < 2:
        return []
    return [
        (closes[i] - closes[i - 1]) / closes[i - 1]
        for i in range(1, len(closes))
        if closes[i - 1] != 0
    ]


def _r_squared_np(y: np.ndarray, X: np.ndarray, betas: np.ndarray) -> float:
    if len(y) < 2:
        return 0.0
    fitted = X @ betas
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0:
        return 0.0
    ss_res = float(np.sum((y - fitted) ** 2))
    return max(0.0, min(1.0, 1.0 - ss_res / ss_tot))


def _residual_vol_np(y: np.ndarray, X: np.ndarray, betas: np.ndarray) -> float:
    n = len(y)
    if n < 2:
        return 0.0
    resids = y - X @ betas
    var = float(np.sum(resids ** 2) / (n - 1))
    return round(math.sqrt(var) * math.sqrt(252) * 100, 2)


# ---------------------------------------------------------------------------
# Ridge regression with PCA fallback
# ---------------------------------------------------------------------------

def _ridge_fit(
    y: np.ndarray,
    X_raw: np.ndarray,
    ridge_alpha: float = _RIDGE_ALPHA_DEFAULT,
) -> tuple[np.ndarray, float, str]:
    """
    Fit Ridge regression. If condition number > _COND_THRESHOLD, fall back to
    deterministic PCA retaining 95% variance, then OLS on PC scores.

    Returns:
        (betas, condition_number, method_used)
    """
    try:
        from sklearn.linear_model import Ridge
        from sklearn.decomposition import PCA
    except ImportError:
        # Graceful degradation: plain numpy least-squares
        betas, _, _, _ = np.linalg.lstsq(X_raw, y, rcond=None)
        return betas, 0.0, "lstsq_fallback"

    # Demean X (Ridge does not include intercept in penalty by default)
    X_mean = X_raw.mean(axis=0)
    X = X_raw - X_mean
    y_mean = float(y.mean())
    y_c = y - y_mean

    cond = float(np.linalg.cond(X))

    if cond > _COND_THRESHOLD:
        # PCA fallback: retain 95% variance, fixed seed for determinism
        n_components = min(X.shape[0] - 1, X.shape[1])
        pca = PCA(n_components=n_components, random_state=_PCA_SEED, svd_solver="full")
        T = pca.fit_transform(X)
        # Retain components explaining >= 95% cumulative variance
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        k = int(np.searchsorted(cumvar, _PCA_VARIANCE_TARGET) + 1)
        T_k = T[:, :k]
        # OLS on PC scores (no regularisation needed; PCs are orthogonal)
        betas_pc, _, _, _ = np.linalg.lstsq(T_k, y_c, rcond=None)
        # Back-transform to original feature space
        betas_orig = pca.components_[:k, :].T @ betas_pc
        return betas_orig, cond, f"pca_k{k}"
    else:
        reg = Ridge(alpha=ridge_alpha, fit_intercept=False)
        reg.fit(X, y_c)
        return reg.coef_, cond, "ridge"


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class FactorEngine:

    def __init__(
        self,
        cache_days: int = CACHE_DAYS,
        ridge_alpha: float = _RIDGE_ALPHA_DEFAULT,
    ):
        self.cache_days = cache_days
        self.ridge_alpha = ridge_alpha
        self._factor_cache: dict[str, list[float]] = {}

    def _load_returns(self, ticker: str, history_df) -> list[float]:
        try:
            closes = history_df["Close"].dropna().tolist()
            return _pct_returns(closes[-self.cache_days:])
        except Exception:
            return []

    def prime_factor_cache(self, factor_histories: dict[str, object]) -> None:
        """Pre-load factor ETF return series. Call once per session."""
        for etf in sorted(factor_histories.keys()):
            df = factor_histories[etf]
            self._factor_cache[etf] = self._load_returns(etf, df)

    def compute(
        self,
        ticker: str,
        history_df,
        factor_histories: Optional[dict[str, object]] = None,
    ) -> FactorExposure:
        """Compute factor exposures for a single ticker via Ridge regression."""
        if factor_histories:
            self.prime_factor_cache(factor_histories)

        y_raw = self._load_returns(ticker, history_df)
        notes: list[str] = []

        if len(y_raw) < 20:
            notes.append("Insufficient history for regression")
            return FactorExposure(
                ticker=ticker,
                market_beta=0.0, size_beta=0.0, value_beta=0.0,
                growth_beta=0.0, momentum_beta=0.0, quality_beta=0.0,
                r_squared=0.0, residual_vol=0.0, notes=notes,
                factor_quality=0.0,
            )

        factor_order = ["market", "size", "value", "growth", "momentum", "quality"]
        etfs = [FACTOR_ETFS[f] for f in factor_order]
        xs: list[list[float]] = []
        missing_count = 0

        for etf in etfs:
            fr = self._factor_cache.get(etf, [])
            min_len = min(len(y_raw), len(fr))
            if min_len < 20:
                xs.append([0.0] * len(y_raw))
                notes.append(f"Missing factor data: {etf}")
                missing_count += 1
            else:
                xs.append(fr[-min_len:])

        # If remaining non-zero factors < 3, zero out all exposures
        active_factors = len(factor_order) - missing_count
        if active_factors < 3:
            notes.append("Insufficient factor data: exposures set to zero")
            return FactorExposure(
                ticker=ticker,
                market_beta=0.0, size_beta=0.0, value_beta=0.0,
                growth_beta=0.0, momentum_beta=0.0, quality_beta=0.0,
                r_squared=0.0, residual_vol=0.0, notes=notes,
                factor_quality=0.0,
            )

        # Align all series to shortest
        min_len = min(len(y_raw), *[len(x) for x in xs])
        y_aligned = np.array(y_raw[-min_len:], dtype=float)
        X_raw = np.column_stack([np.array(x[-min_len:], dtype=float) for x in xs])

        betas, cond, method = _ridge_fit(y_aligned, X_raw, self.ridge_alpha)
        if method != "ridge" and method != "lstsq_fallback":
            notes.append(f"Regression method: {method} (cond={cond:.0f})")

        # For r_squared, use X demeaned to match fit
        X_dm = X_raw - X_raw.mean(axis=0)
        y_dm = y_aligned - float(y_aligned.mean())
        r2 = _r_squared_np(y_dm, X_dm, betas)
        resv = _residual_vol_np(y_dm, X_dm, betas)
        factor_quality = float(active_factors) / len(factor_order)

        return FactorExposure(
            ticker=ticker,
            market_beta=round(float(betas[0]), 3),
            size_beta=round(float(betas[1]), 3),
            value_beta=round(float(betas[2]), 3),
            growth_beta=round(float(betas[3]), 3),
            momentum_beta=round(float(betas[4]), 3),
            quality_beta=round(float(betas[5]), 3),
            r_squared=round(r2, 3),
            residual_vol=resv,
            notes=notes,
            factor_quality=round(factor_quality, 3),
            condition_number=round(cond, 1),
        )

    def compute_portfolio(
        self,
        holdings: list[dict],
        factor_histories: Optional[dict[str, object]] = None,
    ) -> PortfolioFactorExposure:
        if factor_histories:
            self.prime_factor_cache(factor_histories)

        total_w = sum(h.get("weight", 0) for h in holdings) or 1.0
        per_ticker: dict[str, FactorExposure] = {}
        agg = dict(market=0.0, size=0.0, value=0.0,
                   growth=0.0, momentum=0.0, quality=0.0, r2=0.0)

        for h in holdings:
            t = h["ticker"]
            w = h.get("weight", 0) / total_w
            fe = self.compute(t, h["history_df"])
            per_ticker[t] = fe
            agg["market"]   += w * fe.market_beta
            agg["size"]     += w * fe.size_beta
            agg["value"]    += w * fe.value_beta
            agg["growth"]   += w * fe.growth_beta
            agg["momentum"] += w * fe.momentum_beta
            agg["quality"]  += w * fe.quality_beta
            agg["r2"]       += w * fe.r_squared

        return PortfolioFactorExposure(
            market_beta=round(agg["market"], 3),
            size_beta=round(agg["size"], 3),
            value_beta=round(agg["value"], 3),
            growth_beta=round(agg["growth"], 3),
            momentum_beta=round(agg["momentum"], 3),
            quality_beta=round(agg["quality"], 3),
            weighted_r_squared=round(agg["r2"], 3),
            per_ticker=per_ticker,
        )

    def exposure_for_dashboard(self, ticker: str, history_df, factor_histories=None) -> dict:
        fe = self.compute(ticker, history_df, factor_histories)
        return {
            "ticker":          fe.ticker,
            "market_beta":     fe.market_beta,
            "size_beta":       fe.size_beta,
            "value_beta":      fe.value_beta,
            "growth_beta":     fe.growth_beta,
            "momentum_beta":   fe.momentum_beta,
            "quality_beta":    fe.quality_beta,
            "r_squared":       fe.r_squared,
            "residual_vol":    fe.residual_vol,
            "notes":           fe.notes,
            "factor_quality":  fe.factor_quality,
            "condition_number": fe.condition_number,
        }

    def portfolio_exposure_for_dashboard(self, holdings, factor_histories=None) -> dict:
        pfe = self.compute_portfolio(holdings, factor_histories)
        return {
            "market_beta":        pfe.market_beta,
            "size_beta":          pfe.size_beta,
            "value_beta":         pfe.value_beta,
            "growth_beta":        pfe.growth_beta,
            "momentum_beta":      pfe.momentum_beta,
            "quality_beta":       pfe.quality_beta,
            "weighted_r_squared": pfe.weighted_r_squared,
            "per_ticker": {
                t: {
                    "market_beta":   fe.market_beta,
                    "size_beta":     fe.size_beta,
                    "value_beta":    fe.value_beta,
                    "growth_beta":   fe.growth_beta,
                    "momentum_beta": fe.momentum_beta,
                    "quality_beta":  fe.quality_beta,
                    "r_squared":     fe.r_squared,
                    "residual_vol":  fe.residual_vol,
                }
                for t, fe in pfe.per_ticker.items()
            },
        }
