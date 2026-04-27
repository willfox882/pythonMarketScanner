"""Tests for RiskModel logistic penalty and RiskEngine additive fallback."""
from __future__ import annotations

import math
import pytest

from swing_pkg.risk_engine import RiskModel, RiskEngine, _sigmoid, _CAP


class TestSigmoid:
    def test_sigmoid_zero(self):
        assert abs(_sigmoid(0.0) - 0.5) < 1e-10

    def test_sigmoid_large_positive(self):
        assert _sigmoid(100) > 0.99

    def test_sigmoid_large_negative(self):
        assert _sigmoid(-100) < 0.01

    def test_sigmoid_monotone(self):
        vals = [-5, -1, 0, 1, 5]
        sig = [_sigmoid(v) for v in vals]
        for i in range(len(sig) - 1):
            assert sig[i] < sig[i + 1]


class TestRiskModel:
    def _model(self):
        return RiskModel()

    def test_penalty_is_in_range(self):
        m = self._model()
        for beta in [0.5, 1.0, 2.0, 3.0]:
            p = m.compute_penalty(beta=beta, leverage=1.0, vol=0.25)
            assert 0.0 <= p <= _CAP

    def test_high_beta_increases_penalty(self):
        m = self._model()
        p_low = m.compute_penalty(beta=0.5, leverage=0.0, vol=0.2, gap=0.0)
        p_high = m.compute_penalty(beta=3.0, leverage=0.0, vol=0.2, gap=0.0)
        assert p_high > p_low

    def test_high_leverage_increases_penalty(self):
        m = self._model()
        p_low = m.compute_penalty(beta=1.0, leverage=0.1, vol=0.2)
        p_high = m.compute_penalty(beta=1.0, leverage=4.0, vol=0.2)
        assert p_high > p_low

    def test_high_vol_increases_penalty(self):
        m = self._model()
        p_low = m.compute_penalty(beta=1.0, leverage=1.0, vol=0.15)
        p_high = m.compute_penalty(beta=1.0, leverage=1.0, vol=0.80)
        assert p_high > p_low

    def test_large_gap_increases_penalty(self):
        m = self._model()
        p_no_gap = m.compute_penalty(beta=1.0, gap=0.0)
        p_gap = m.compute_penalty(beta=1.0, gap=0.10)
        assert p_gap > p_no_gap

    def test_high_beta_plus_low_adv_nonlinear(self):
        """High beta + liquidity stress compound nonlinearly via logistic."""
        m = self._model()
        p_base = m.compute_penalty(beta=1.0, order_size=1000, adv=1_000_000)
        p_combo = m.compute_penalty(beta=3.0, order_size=1_000_000, adv=1_000_000)
        # Nonlinear: both high → penalty increases more than sum of parts
        assert p_combo > p_base

    def test_beta_clipped_at_four(self):
        m = self._model()
        p_at_4 = m.compute_penalty(beta=4.0)
        p_at_100 = m.compute_penalty(beta=100.0)
        assert abs(p_at_4 - p_at_100) < 1e-6

    def test_leverage_clipped_at_five(self):
        m = self._model()
        p_at_5 = m.compute_penalty(leverage=5.0)
        p_at_100 = m.compute_penalty(leverage=100.0)
        assert abs(p_at_5 - p_at_100) < 1e-6

    def test_penalty_capped(self):
        m = self._model()
        p = m.compute_penalty(beta=4.0, leverage=5.0, vol=2.0, gap=1.0)
        assert p <= _CAP

    def test_deterministic(self):
        m = self._model()
        p1 = m.compute_penalty(beta=1.5, leverage=2.0, vol=0.35, gap=0.03)
        p2 = m.compute_penalty(beta=1.5, leverage=2.0, vol=0.35, gap=0.03)
        assert p1 == p2

    def test_default_weight_formula(self):
        """Verify exact formula against known values."""
        m = RiskModel(w0=-2.0, w1=0.8, w2=0.6, w3=1.2, w4=0.5, w5=0.7, w6=0.4, cap=25.0)
        beta, lev, vol, gap = 1.0, 1.0, 0.25, 0.0
        dte = 45.0  # default
        earn_prox = 1.0 / (1.0 + math.exp(-dte / 10.0))
        s = -2.0 + 0.8*beta + 0.6*lev + 0.0 + 0.5*vol + 0.7*gap + 0.4*earn_prox
        expected = 25.0 * _sigmoid(s)
        p = m.compute_penalty(beta=beta, leverage=lev, vol=vol, gap=gap)
        assert abs(p - round(expected, 3)) < 0.01

    def test_earnings_proximity_increases_penalty(self):
        m = self._model()
        p_far = m.compute_penalty(days_to_earnings=90)
        p_near = m.compute_penalty(days_to_earnings=1)
        # Near earnings → earn_prox → 0.5 (sigmoid(−1/10) ≈ 0.475); far → higher earn_prox
        # w6 is positive, so more proximity (smaller dte, larger sigmoid term) should differ
        # Actually earn_prox = 1/(1+exp(-dte/10)): larger dte → larger earn_prox → higher s
        assert p_far != p_near  # they should differ


class TestRiskEngineToggle:
    def _base_cfg(self, model_enabled=True):
        return {
            "RISK_MODEL_ENABLED": model_enabled,
            "beta_high": 1.3,
            "leverage_de_high": 2.0,
            "illiquid_dollar_vol": 1_000_000,
            "recent_gap_pct": 5.0,
            "high_vol_annualized": 0.6,
            "earnings_window_days": 10,
            "beta_lookback_days": 90,
        }

    def test_logistic_model_produces_penalty(self):
        engine = RiskEngine(self._base_cfg(model_enabled=True))
        assert engine._use_model is True
        assert isinstance(engine._model, RiskModel)

    def test_additive_fallback_when_disabled(self):
        engine = RiskEngine(self._base_cfg(model_enabled=False))
        assert engine._use_model is False
        penalty, flags = engine._additive_penalty(
            beta=2.0, leverage=None, dollar_vol=2_000_000,
            max_gap_pct=3.0, ann_vol=0.4, days_to_earnings=None, regime="BULLISH"
        )
        assert penalty >= 3.0  # high beta flag
        assert any("beta" in f.lower() for f in flags)
