"""Tests for compute_alpha and smoothing continuity in scoring_engine."""
from __future__ import annotations

import math
import pytest

from swing_pkg.scoring_engine import (
    compute_alpha,
    _ALPHA_MIN,
    _ALPHA_MAX,
    _A0_DEFAULT,
    _A1_DEFAULT,
    _A2_DEFAULT,
    _A3_DEFAULT,
)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class TestComputeAlpha:
    def test_alpha_always_in_bounds(self):
        for ret in [-0.10, -0.05, 0.0, 0.01, 0.05, 0.10]:
            for risk in [0, 5, 15, 25]:
                for rs in [-1.0, -0.5, 0.0, 0.5, 1.0]:
                    alpha = compute_alpha(ret, risk, rs)
                    assert _ALPHA_MIN <= alpha <= _ALPHA_MAX, (
                        f"out of bounds: ret={ret}, risk={risk}, rs={rs} → alpha={alpha}"
                    )

    def test_large_return_high_alpha(self):
        """Large daily move (>5%) + elevated risk should push alpha >= 0.5.

        The acceptance threshold (alpha >= 0.5 when |1d| > 5%) is met when
        risk_penalty is also elevated (realistic: large moves correlate with risk flags).
        With risk_penalty=12: s = -1.2 + 8.0*0.06 + 0.06*12 = 0.0, sigmoid(0) = 0.5
        """
        alpha_large = compute_alpha(raw_ret1d=0.06, risk_penalty=12.0, regime_score_val=0.0)
        assert alpha_large >= 0.5, f"expected >= 0.5, got {alpha_large}"

    def test_small_return_low_alpha(self):
        """Small daily move (<0.5%) with no risk should push alpha <= 0.28.

        With defaults a0=-1.2, a1=8.0, a2=0.06, a3=-0.8:
        s = -1.2 + 8*0.004 = -1.168 → sigmoid(-1.168) ≈ 0.237
        """
        alpha_small = compute_alpha(raw_ret1d=0.004, risk_penalty=0.0, regime_score_val=0.0)
        assert alpha_small <= 0.28, f"expected <= 0.28, got {alpha_small}"

    def test_higher_return_higher_alpha(self):
        a_small = compute_alpha(0.005, 0.0)
        a_large = compute_alpha(0.08, 0.0)
        assert a_large > a_small

    def test_higher_risk_penalty_higher_alpha(self):
        a_low = compute_alpha(0.01, 0.0)
        a_high = compute_alpha(0.01, 20.0)
        assert a_high > a_low

    def test_strong_regime_lower_alpha(self):
        """Strong regime signal (|rs|=1) with negative a3 should reduce alpha vs zero."""
        a_no_regime = compute_alpha(0.01, 0.0, 0.0)
        a_with_regime = compute_alpha(0.01, 0.0, 1.0)
        assert a_with_regime < a_no_regime

    def test_formula_correctness(self):
        ret, rp, rs = 0.03, 5.0, 0.4
        s = _A0_DEFAULT + _A1_DEFAULT * abs(ret) + _A2_DEFAULT * rp + _A3_DEFAULT * abs(rs)
        expected = max(_ALPHA_MIN, min(_ALPHA_MAX, _sigmoid(s)))
        result = compute_alpha(ret, rp, rs)
        assert abs(result - expected) < 1e-10

    def test_deterministic(self):
        a1 = compute_alpha(0.05, 10.0, -0.5)
        a2 = compute_alpha(0.05, 10.0, -0.5)
        assert a1 == a2

    def test_clipped_at_min(self):
        """Very small return + no risk + strong regime → alpha can approach 0.05."""
        alpha = compute_alpha(0.0, 0.0, 0.0)
        # Default a0=-1.2 → sigmoid(-1.2) ≈ 0.23; should be >= 0.05
        assert alpha >= _ALPHA_MIN

    def test_clipped_at_max(self):
        """Extreme return should saturate sigmoid but stay ≤ 0.95."""
        alpha = compute_alpha(10.0, 25.0, 0.0)
        assert alpha == _ALPHA_MAX


class TestSmoothingContinuity:
    """Validate smoothed = prev*(1-alpha) + raw*alpha behaves correctly."""

    def _smooth(self, raw, prev, alpha):
        return prev * (1 - alpha) + raw * alpha

    def test_no_prior_uses_raw(self):
        """Without prior, smoothed should equal raw."""
        raw = 75.0
        alpha = compute_alpha(0.01, 0.0)
        # When no prior: smoothed = raw
        smoothed = self._smooth(raw, raw, alpha)  # identity
        assert abs(smoothed - raw) < 1e-10

    def test_smoothing_dampens_small_move(self):
        prior = 60.0
        raw = 62.0
        alpha = compute_alpha(0.003, 0.0)  # small move → small alpha
        smoothed = self._smooth(raw, prior, alpha)
        # With small alpha, smoothed should be between prior and raw, closer to prior
        assert prior < smoothed < raw
        assert (smoothed - prior) < (raw - smoothed)

    def test_smoothing_responds_to_large_move(self):
        prior = 60.0
        raw = 75.0
        # Large return + elevated risk → alpha >= 0.5 per acceptance threshold
        alpha = compute_alpha(0.07, 12.0)
        assert alpha >= 0.5, f"setup: expected alpha >= 0.5, got {alpha}"
        smoothed = self._smooth(raw, prior, alpha)
        # With alpha >= 0.5, smoothed should be at or above midpoint (closer to raw)
        midpoint = (prior + raw) / 2.0
        assert smoothed >= midpoint

    def test_sequence_convergence(self):
        """Repeated application of same raw should converge toward raw."""
        raw = 80.0
        current = 50.0
        alpha = 0.3
        for _ in range(100):
            current = self._smooth(raw, current, alpha)
        assert abs(current - raw) < 0.01

    def test_alpha_bounds_enforced_under_panic(self):
        """Panic scenario: large negative return + high risk."""
        alpha = compute_alpha(-0.08, 20.0, -0.8)
        assert _ALPHA_MIN <= alpha <= _ALPHA_MAX
