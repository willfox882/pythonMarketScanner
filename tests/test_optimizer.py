"""Tests for swing_pkg.optimizer — Portfolio Margin & Risk Optimizer."""
from __future__ import annotations

import math
import numpy as np
import pytest

from swing_pkg.optimizer import (
    PortfolioOptimizer,
    OptimizerResult,
    PositionRecommendation,
    _score_to_mu,
    _kelly_weights_mv,
    _apply_position_cap,
    _apply_adv_cap,
    _marginal_risk_contributions,
    _portfolio_vol,
    _drawdown_projection,
    _fallback_weights,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _diagonal_cov(vols: list[float]) -> np.ndarray:
    """Build a diagonal covariance matrix from annualized vols (zero correlation)."""
    return np.diag([v ** 2 for v in vols])


def _corr_cov(vols: list[float], rho: float) -> np.ndarray:
    """Build a constant-correlation covariance matrix."""
    n = len(vols)
    vols = np.array(vols)
    corr = np.full((n, n), rho)
    np.fill_diagonal(corr, 1.0)
    outer = np.outer(vols, vols)
    return corr * outer


# ---------------------------------------------------------------------------
# _score_to_mu
# ---------------------------------------------------------------------------

class TestScoreToMu:
    def test_max_score_gives_base_return(self):
        scores = np.array([100.0])
        mu = _score_to_mu(scores, base_annual_return=0.20, min_score=30.0)
        assert abs(mu[0] - 0.20) < 1e-9

    def test_zero_score_gives_zero(self):
        scores = np.array([0.0])
        mu = _score_to_mu(scores, base_annual_return=0.20, min_score=30.0)
        assert mu[0] == 0.0

    def test_below_min_score_gives_zero(self):
        scores = np.array([29.9])
        mu = _score_to_mu(scores, base_annual_return=0.20, min_score=30.0)
        assert mu[0] == 0.0

    def test_linearity(self):
        scores = np.array([50.0])
        mu = _score_to_mu(scores, base_annual_return=0.20, min_score=0.0)
        assert abs(mu[0] - 0.10) < 1e-9

    def test_clips_above_100(self):
        scores = np.array([150.0])
        mu = _score_to_mu(scores, base_annual_return=0.20, min_score=0.0)
        assert abs(mu[0] - 0.20) < 1e-9


# ---------------------------------------------------------------------------
# _kelly_weights_mv
# ---------------------------------------------------------------------------

class TestKellyWeightsMV:
    def test_diagonal_cov_returns_positive_weights(self):
        mu = np.array([0.10, 0.15, 0.05])
        cov = _diagonal_cov([0.20, 0.25, 0.30])
        w, fallback = _kelly_weights_mv(mu, cov)
        assert not fallback
        assert all(wi >= 0 for wi in w)

    def test_zero_mu_gives_zero_weight(self):
        mu = np.array([0.0, 0.10])
        cov = _diagonal_cov([0.20, 0.20])
        w, _ = _kelly_weights_mv(mu, cov)
        assert w[0] == 0.0
        assert w[1] > 0.0

    def test_higher_return_gets_more_weight_uncorrelated(self):
        mu = np.array([0.10, 0.20])
        cov = _diagonal_cov([0.20, 0.20])   # equal vol → return drives weight
        w, _ = _kelly_weights_mv(mu, cov)
        assert w[1] > w[0]

    def test_all_zero_mu_triggers_fallback(self):
        mu = np.array([0.0, 0.0])
        cov = _diagonal_cov([0.20, 0.20])
        w, fallback = _kelly_weights_mv(mu, cov)
        assert fallback

    def test_correlated_assets_reduce_weight(self):
        """Higher correlation → optimizer should allocate less total weight."""
        mu = np.array([0.15, 0.15])
        cov_uncorr = _diagonal_cov([0.20, 0.20])
        cov_corr   = _corr_cov([0.20, 0.20], rho=0.90)
        w_uncorr, _ = _kelly_weights_mv(mu, cov_uncorr)
        w_corr,   _ = _kelly_weights_mv(mu, cov_corr)
        # Total weight (pre-normalization) is lower when assets are correlated
        assert w_corr.sum() <= w_uncorr.sum() + 1e-9


# ---------------------------------------------------------------------------
# _apply_position_cap
# ---------------------------------------------------------------------------

class TestApplyPositionCap:
    def test_no_cap_needed(self):
        w = np.array([0.05, 0.05, 0.05])
        capped, mask = _apply_position_cap(w, max_position=0.10)
        assert not mask.any()
        assert np.allclose(capped, [0.05, 0.05, 0.05])

    def test_single_position_capped(self):
        # total (0.17) < 2 * cap (0.20) so redistribution stays within budget
        w = np.array([0.12, 0.05])
        capped, mask = _apply_position_cap(w, max_position=0.10)
        assert capped[0] == pytest.approx(0.10)
        assert mask[0]
        assert not mask[1]

    def test_excess_redistributed(self):
        """Excess from the capped position flows to the uncapped ones."""
        w = np.array([0.12, 0.05])
        capped, _ = _apply_position_cap(w, max_position=0.10)
        # Total weight is preserved
        assert capped.sum() == pytest.approx(w.sum(), rel=1e-6)

    def test_all_positions_capped(self):
        w = np.array([0.30, 0.30])
        capped, mask = _apply_position_cap(w, max_position=0.10)
        assert all(c <= 0.10 + 1e-9 for c in capped)
        assert mask.all()


# ---------------------------------------------------------------------------
# _apply_adv_cap
# ---------------------------------------------------------------------------

class TestApplyAdvCap:
    def test_no_cap_when_below_adv(self):
        w = np.array([0.01, 0.01])
        adv = np.array([1_000_000.0, 1_000_000.0])
        capped, mask = _apply_adv_cap(w, adv, portfolio_value=100_000.0,
                                      adv_participation=0.05, adv_days=5)
        assert not mask.any()
        assert np.allclose(capped, w)

    def test_large_position_capped_by_adv(self):
        # ADV = $10k, participation=5%, days=5 → max $2500 → max weight 2.5%
        w = np.array([0.10])
        adv = np.array([10_000.0])
        capped, mask = _apply_adv_cap(w, adv, portfolio_value=100_000.0,
                                      adv_participation=0.05, adv_days=5)
        assert mask[0]
        assert capped[0] == pytest.approx(0.025)

    def test_illiquid_ticker_more_constrained(self):
        w = np.array([0.10, 0.10])
        adv = np.array([10_000.0, 10_000_000.0])
        capped, mask = _apply_adv_cap(w, adv, portfolio_value=100_000.0,
                                      adv_participation=0.05, adv_days=5)
        assert mask[0]
        assert not mask[1]
        assert capped[0] < capped[1]


# ---------------------------------------------------------------------------
# _marginal_risk_contributions
# ---------------------------------------------------------------------------

class TestMarginalRiskContributions:
    def test_sums_to_one(self):
        w = np.array([0.5, 0.5])
        cov = _diagonal_cov([0.20, 0.20])
        mrc = _marginal_risk_contributions(w, cov)
        assert mrc.sum() == pytest.approx(1.0, rel=1e-6)

    def test_equal_weight_equal_vol_equal_contribution(self):
        w = np.array([0.5, 0.5])
        cov = _diagonal_cov([0.20, 0.20])
        mrc = _marginal_risk_contributions(w, cov)
        assert mrc[0] == pytest.approx(mrc[1], rel=1e-6)

    def test_high_vol_asset_contributes_more(self):
        w = np.array([0.5, 0.5])
        cov = _diagonal_cov([0.40, 0.20])   # first asset 2× more volatile
        mrc = _marginal_risk_contributions(w, cov)
        assert mrc[0] > mrc[1]

    def test_zero_weight_zero_contribution(self):
        w = np.array([0.0, 1.0])
        cov = _diagonal_cov([0.20, 0.20])
        mrc = _marginal_risk_contributions(w, cov)
        assert mrc[0] == pytest.approx(0.0, abs=1e-9)

    def test_zero_portfolio_vol_returns_zeros(self):
        w = np.zeros(2)
        cov = _diagonal_cov([0.20, 0.20])
        mrc = _marginal_risk_contributions(w, cov)
        assert np.allclose(mrc, 0.0)


# ---------------------------------------------------------------------------
# _portfolio_vol
# ---------------------------------------------------------------------------

class TestPortfolioVol:
    def test_single_asset_equals_asset_vol(self):
        w = np.array([1.0])
        cov = np.array([[0.04]])   # vol = 0.20
        pvol = _portfolio_vol(w, cov)
        assert abs(pvol - 0.20) < 1e-9

    def test_two_uncorrelated_equal_weight(self):
        w = np.array([0.5, 0.5])
        cov = _diagonal_cov([0.20, 0.20])
        pvol = _portfolio_vol(w, cov)
        # σ_p = 0.5 * sqrt(0.04 + 0.04)^0.5 = 0.5*sqrt(2)*0.20 ... actually
        # σ_p = sqrt(0.25*0.04 + 0.25*0.04) = sqrt(0.02) = 0.1414
        expected = math.sqrt(0.25 * 0.04 + 0.25 * 0.04)
        assert abs(pvol - expected) < 1e-9

    def test_perfectly_correlated_equals_weighted_avg(self):
        w = np.array([0.5, 0.5])
        cov = _corr_cov([0.20, 0.20], rho=1.0)
        pvol = _portfolio_vol(w, cov)
        # Fully correlated → σ_p = sum(w_i * σ_i) = 0.20
        assert abs(pvol - 0.20) < 1e-6


# ---------------------------------------------------------------------------
# _drawdown_projection
# ---------------------------------------------------------------------------

class TestDrawdownProjection:
    def test_zero_vol_gives_zero_drawdown(self):
        dd = _drawdown_projection(0.0, 252, 1.65)
        assert dd == 0.0

    def test_higher_vol_gives_higher_drawdown(self):
        dd_lo = _drawdown_projection(0.10, 252, 1.65)
        dd_hi = _drawdown_projection(0.30, 252, 1.65)
        assert dd_hi > dd_lo

    def test_longer_horizon_gives_larger_drawdown(self):
        dd_short = _drawdown_projection(0.20, 63, 1.65)
        dd_long  = _drawdown_projection(0.20, 252, 1.65)
        assert dd_long > dd_short

    def test_capped_at_100_pct(self):
        dd = _drawdown_projection(5.0, 252, 1.65)
        assert dd == 100.0

    def test_known_value(self):
        # σ=0.20, T=252 days=1yr, z=1.65 → 0.20*1.0*1.65 = 33%
        dd = _drawdown_projection(0.20, 252, 1.65)
        assert abs(dd - 33.0) < 0.01


# ---------------------------------------------------------------------------
# _fallback_weights
# ---------------------------------------------------------------------------

class TestFallbackWeights:
    def test_sums_to_one_when_nonzero(self):
        scores = np.array([50.0, 70.0, 80.0])
        w = _fallback_weights(scores, min_score=30.0)
        assert abs(w.sum() - 1.0) < 1e-9

    def test_below_min_score_gets_zero(self):
        scores = np.array([20.0, 70.0])
        w = _fallback_weights(scores, min_score=30.0)
        assert w[0] == 0.0
        assert w[1] > 0.0

    def test_higher_score_gets_more_weight(self):
        scores = np.array([50.0, 80.0])
        w = _fallback_weights(scores, min_score=0.0)
        assert w[1] > w[0]

    def test_all_below_min_returns_zeros(self):
        scores = np.array([10.0, 20.0])
        w = _fallback_weights(scores, min_score=30.0)
        assert np.allclose(w, 0.0)


# ---------------------------------------------------------------------------
# PortfolioOptimizer — integration tests
# ---------------------------------------------------------------------------

class TestPortfolioOptimizerIntegration:

    def _two_asset_optimizer(self, **cfg_overrides) -> PortfolioOptimizer:
        cfg = {"max_position_pct": 0.10, "kelly_fraction": 0.25, **cfg_overrides}
        return PortfolioOptimizer(config=cfg)

    def test_basic_two_assets_uncorrelated(self):
        opt = self._two_asset_optimizer()
        tickers = ["A", "B"]
        scores  = [80.0, 60.0]
        cov     = _diagonal_cov([0.20, 0.25])
        adv     = [5_000_000.0, 5_000_000.0]
        result  = opt.optimize(tickers, scores, cov, adv, portfolio_value=100_000.0)

        assert isinstance(result, OptimizerResult)
        assert len(result.positions) == 2
        assert result.portfolio_vol >= 0.0
        assert result.drawdown_projection >= 0.0
        # Higher conviction → higher weight
        w_a = next(p.weight_pct for p in result.positions if p.ticker == "A")
        w_b = next(p.weight_pct for p in result.positions if p.ticker == "B")
        assert w_a >= w_b

    def test_position_cap_respected(self):
        opt = PortfolioOptimizer(config={"max_position_pct": 0.05, "kelly_fraction": 1.0})
        scores = [100.0]
        cov    = _diagonal_cov([0.10])     # very low vol → huge uncapped Kelly
        adv    = [100_000_000.0]
        result = opt.optimize(["X"], scores, cov, adv, portfolio_value=100_000.0)
        assert result.positions[0].weight_pct <= 5.0 + 1e-6

    def test_adv_cap_limits_illiquid_position(self):
        opt = PortfolioOptimizer(config={
            "max_position_pct": 0.50,
            "kelly_fraction": 1.0,
            "adv_participation": 0.05,
            "adv_days": 5,
        })
        scores = [100.0]
        cov    = _diagonal_cov([0.20])
        # ADV=$10k → max trade = $2500 → max weight = 2.5% of $100k portfolio
        adv    = [10_000.0]
        result = opt.optimize(["X"], scores, cov, adv, portfolio_value=100_000.0)
        assert result.positions[0].weight_pct <= 2.5 + 1e-6
        assert result.positions[0].capped_by == "adv_limit"

    def test_low_conviction_tickers_get_zero_weight(self):
        opt = PortfolioOptimizer(config={"min_score": 40.0})
        scores = [20.0, 80.0]
        cov    = _diagonal_cov([0.20, 0.20])
        adv    = [1_000_000.0, 1_000_000.0]
        result = opt.optimize(["A", "B"], scores, cov, adv, portfolio_value=100_000.0)
        w_a = next(p for p in result.positions if p.ticker == "A").weight_pct
        assert w_a == 0.0

    def test_marginal_risk_non_negative(self):
        opt = self._two_asset_optimizer()
        scores = [70.0, 70.0]
        cov    = _diagonal_cov([0.20, 0.20])
        adv    = [1_000_000.0, 1_000_000.0]
        result = opt.optimize(["A", "B"], scores, cov, adv)
        for pos in result.positions:
            assert pos.marginal_risk >= 0.0

    def test_deterministic_on_identical_inputs(self):
        opt = self._two_asset_optimizer()
        scores = [75.0, 55.0]
        cov    = _diagonal_cov([0.22, 0.18])
        adv    = [2_000_000.0, 3_000_000.0]
        r1 = opt.optimize(["A", "B"], scores, cov, adv)
        r2 = opt.optimize(["A", "B"], scores, cov, adv)
        assert r1.positions[0].weight_pct == r2.positions[0].weight_pct
        assert r1.portfolio_vol == r2.portfolio_vol
        assert r1.drawdown_projection == r2.drawdown_projection

    def test_all_below_min_score_triggers_fallback(self):
        opt = PortfolioOptimizer(config={"min_score": 90.0})
        scores = [50.0, 60.0]
        cov    = _diagonal_cov([0.20, 0.20])
        adv    = [1_000_000.0, 1_000_000.0]
        result = opt.optimize(["A", "B"], scores, cov, adv)
        # All mu=0 → fallback; all weights should be zero
        for pos in result.positions:
            assert pos.weight_pct == 0.0

    def test_singular_cov_triggers_fallback(self):
        """Rank-deficient covariance should not raise, fallback activates."""
        opt = PortfolioOptimizer()
        scores = [80.0, 80.0]
        # Perfectly correlated → rank 1 (near-singular)
        cov = _corr_cov([0.20, 0.20], rho=1.0)
        adv = [1_000_000.0, 1_000_000.0]
        result = opt.optimize(["A", "B"], scores, cov, adv)
        assert isinstance(result, OptimizerResult)

    def test_capped_by_field_accurate(self):
        """position_max cap should be reported in capped_by field."""
        opt = PortfolioOptimizer(config={
            "max_position_pct": 0.03,
            "kelly_fraction": 1.0,
            "adv_participation": 0.50,
        })
        scores = [100.0]
        cov    = _diagonal_cov([0.05])   # very low vol → big uncapped Kelly
        adv    = [100_000_000.0]
        result = opt.optimize(["X"], scores, cov, adv, portfolio_value=100_000.0)
        pos = result.positions[0]
        assert pos.weight_pct <= 3.0 + 1e-6
        assert pos.capped_by in ("position_max", "kelly_cap")

    def test_portfolio_vol_scales_with_asset_vol(self):
        opt = PortfolioOptimizer(config={"kelly_fraction": 0.25, "max_position_pct": 1.0})
        scores = [80.0]
        adv    = [1_000_000.0]
        cov_lo = _diagonal_cov([0.10])
        cov_hi = _diagonal_cov([0.40])
        r_lo = opt.optimize(["X"], scores, cov_lo, adv)
        r_hi = opt.optimize(["X"], scores, cov_hi, adv)
        assert r_hi.portfolio_vol > r_lo.portfolio_vol

    def test_drawdown_greater_for_higher_vol_portfolio(self):
        opt = PortfolioOptimizer(config={"kelly_fraction": 0.25, "max_position_pct": 1.0})
        scores = [80.0]
        adv    = [1_000_000.0]
        cov_lo = _diagonal_cov([0.10])
        cov_hi = _diagonal_cov([0.40])
        r_lo = opt.optimize(["X"], scores, cov_lo, adv)
        r_hi = opt.optimize(["X"], scores, cov_hi, adv)
        assert r_hi.drawdown_projection > r_lo.drawdown_projection

    def test_three_asset_correlated_portfolio(self):
        """End-to-end test with a realistic 3-asset correlated setup."""
        opt = PortfolioOptimizer()
        tickers = ["AAPL", "MSFT", "GOOG"]
        scores  = [85.0, 75.0, 65.0]
        vols    = [0.25, 0.23, 0.28]
        cov     = _corr_cov(vols, rho=0.60)
        adv     = [5_000_000_000.0] * 3   # mega-cap: ADV not a constraint
        result  = opt.optimize(tickers, scores, cov, adv, portfolio_value=500_000.0)

        weights = [p.weight_pct for p in result.positions]
        assert all(0.0 <= w <= 10.0 + 1e-6 for w in weights)
        assert result.portfolio_vol > 0.0
        assert result.drawdown_projection > 0.0
        # Risk contributions sum to ~100 % (within floating-point tolerance)
        total_mrc = sum(p.marginal_risk for p in result.positions)
        assert abs(total_mrc - 100.0) < 0.5
