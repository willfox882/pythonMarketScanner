"""Tests for factor_engine: Ridge regression, condition number, PCA fallback, missing ETFs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing_pkg.factor_engine import FactorEngine, _ridge_fit, FACTOR_ETFS


def _make_history_df(returns: list[float], start_price: float = 100.0) -> pd.DataFrame:
    prices = [start_price]
    for r in returns:
        prices.append(prices[-1] * (1 + r))
    idx = pd.date_range(end="2026-01-01", periods=len(prices), freq="B")
    return pd.DataFrame({"Close": prices}, index=idx)


def _make_random_returns(n: int = 120, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.01, n).tolist()


class TestRidgeFit:
    def test_basic_fit_returns_correct_shape(self):
        rng = np.random.default_rng(42)
        n, k = 100, 6
        X = rng.normal(0, 1, (n, k))
        true_betas = np.array([1.0, 0.5, -0.3, 0.2, -0.1, 0.4])
        y = X @ true_betas + rng.normal(0, 0.1, n)
        betas, cond, method = _ridge_fit(y, X, ridge_alpha=1.0)
        assert len(betas) == k
        assert method == "ridge"

    def test_collinear_triggers_pca(self):
        rng = np.random.default_rng(0)
        n = 100
        x1 = rng.normal(0, 1, n)
        # Near-perfect collinearity: x2 = x1 + tiny noise
        x2 = x1 + rng.normal(0, 1e-10, n)
        x3 = rng.normal(0, 1, n)
        x4 = rng.normal(0, 1, n)
        x5 = rng.normal(0, 1, n)
        x6 = rng.normal(0, 1, n)
        X = np.column_stack([x1, x2, x3, x4, x5, x6])
        y = x1 + x3 + rng.normal(0, 0.05, n)
        betas, cond, method = _ridge_fit(y, X, ridge_alpha=1.0)
        assert cond > 1000, f"expected high cond, got {cond}"
        assert "pca" in method or "lstsq" in method, f"unexpected method: {method}"

    def test_deterministic_pca(self):
        rng = np.random.default_rng(5)
        n = 80
        x1 = rng.normal(0, 1, n)
        x2 = x1 + rng.normal(0, 1e-9, n)
        X = np.column_stack([x1, x2, rng.normal(0,1,n), rng.normal(0,1,n),
                              rng.normal(0,1,n), rng.normal(0,1,n)])
        y = x1 + rng.normal(0, 0.1, n)
        b1, c1, m1 = _ridge_fit(y, X)
        b2, c2, m2 = _ridge_fit(y, X)
        np.testing.assert_array_equal(b1, b2)

    def test_ridge_betas_finite(self):
        rng = np.random.default_rng(7)
        X = rng.normal(0, 1, (60, 6))
        y = rng.normal(0, 0.01, 60)
        betas, _, _ = _ridge_fit(y, X)
        assert all(np.isfinite(betas))


class TestFactorEngine:
    def _make_engine_with_cache(self, n_etf=90, seed=0):
        engine = FactorEngine(cache_days=90, ridge_alpha=1.0)
        rng = np.random.default_rng(seed)
        factor_histories = {}
        for etf in FACTOR_ETFS.values():
            rets = rng.normal(0, 0.01, n_etf).tolist()
            factor_histories[etf] = _make_history_df(rets)
        engine.prime_factor_cache(factor_histories)
        return engine

    def test_compute_returns_factor_exposure(self):
        engine = self._make_engine_with_cache()
        ticker_df = _make_history_df(_make_random_returns(120))
        fe = engine.compute("AAPL", ticker_df)
        assert fe.ticker == "AAPL"
        assert np.isfinite(fe.market_beta)
        assert 0.0 <= fe.r_squared <= 1.0
        assert 0.0 <= fe.factor_quality <= 1.0

    def test_insufficient_history_zeroes_betas(self):
        engine = self._make_engine_with_cache()
        short_df = _make_history_df(_make_random_returns(10))
        fe = engine.compute("SHORT", short_df)
        assert fe.market_beta == 0.0
        assert fe.factor_quality == 0.0
        assert len(fe.notes) > 0

    def test_missing_etf_data_handled(self):
        engine = FactorEngine(cache_days=90)
        # Prime with only 2 ETFs — active < 3 → zero out
        rng = np.random.default_rng(1)
        for etf in list(FACTOR_ETFS.values())[:2]:
            engine._factor_cache[etf] = rng.normal(0, 0.01, 90).tolist()
        ticker_df = _make_history_df(_make_random_returns(120))
        fe = engine.compute("T", ticker_df)
        assert fe.market_beta == 0.0
        assert fe.factor_quality == 0.0
        assert any("Insufficient factor" in n for n in fe.notes)

    def test_deterministic_output(self):
        engine = self._make_engine_with_cache()
        ticker_df = _make_history_df(_make_random_returns(120))
        fe1 = engine.compute("T", ticker_df)
        fe2 = engine.compute("T", ticker_df)
        assert fe1.market_beta == fe2.market_beta
        assert fe1.size_beta == fe2.size_beta

    def test_collinear_proxies_no_crash(self):
        """High collinearity should trigger PCA path without exception."""
        engine = FactorEngine(cache_days=90, ridge_alpha=1.0)
        rng = np.random.default_rng(3)
        base = rng.normal(0, 0.01, 90)
        factor_histories = {}
        for etf in FACTOR_ETFS.values():
            # All ETFs near-identical (extreme collinearity)
            noisy = base + rng.normal(0, 1e-9, 90)
            factor_histories[etf] = _make_history_df(noisy.tolist())
        engine.prime_factor_cache(factor_histories)
        ticker_df = _make_history_df((base + rng.normal(0, 0.005, 90)).tolist())
        fe = engine.compute("COLL", ticker_df)
        assert np.isfinite(fe.market_beta)

    def test_condition_number_recorded(self):
        engine = self._make_engine_with_cache()
        ticker_df = _make_history_df(_make_random_returns(120))
        fe = engine.compute("CNO", ticker_df)
        assert fe.condition_number >= 0.0
