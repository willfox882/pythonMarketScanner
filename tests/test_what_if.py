"""
tests/test_what_if.py — Tests for ui_extensions.what_if.
"""
from __future__ import annotations

import pytest

from ui_extensions.what_if import recompute_conviction, weight_sweep


def _ctx(**overrides) -> dict:
    base = {
        "technical_score":         65.0,
        "fundamental_score":       70.0,
        "risk_penalty":            5.0,
        "value_opportunity_score": 2.0,
        "discount_adj":            1.0,
        "raw_conviction":          60.0,
        "smoothed_conviction":     62.0,
        "alpha_used":              0.35,
        "ret1d":                   0.01,
        "regime_score":            0.2,
    }
    base.update(overrides)
    return base


class TestRecomputeConviction:
    def test_returns_dict(self):
        assert isinstance(recompute_conviction("AAPL", _ctx(), 0.6, 0.4), dict)

    def test_required_keys(self):
        r = recompute_conviction("AAPL", _ctx(), 0.6, 0.4)
        for k in ("ticker", "technical_weight", "fundamental_weight",
                  "new_raw_conviction", "new_smoothed_conviction",
                  "base_raw_conviction", "base_smoothed_conviction",
                  "delta_raw", "delta_smoothed", "alpha_used"):
            assert k in r

    def test_ticker_preserved(self):
        r = recompute_conviction("NVDA", _ctx(), 0.7, 0.3)
        assert r["ticker"] == "NVDA"

    def test_weights_normalised_to_sum_one(self):
        r = recompute_conviction("AAPL", _ctx(), 3.0, 7.0)
        assert abs(r["technical_weight"] + r["fundamental_weight"] - 1.0) < 1e-6

    def test_equal_weights(self):
        r = recompute_conviction("AAPL", _ctx(), 1.0, 1.0)
        assert abs(r["technical_weight"] - 0.5) < 1e-6
        assert abs(r["fundamental_weight"] - 0.5) < 1e-6

    def test_all_technical(self):
        ctx = _ctx(technical_score=80.0, fundamental_score=40.0)
        r_tech = recompute_conviction("AAPL", ctx, 1.0, 0.0)
        r_fund = recompute_conviction("AAPL", ctx, 0.0, 1.0)
        # All-technical weights → higher raw if tech_score > fund_score
        assert r_tech["new_raw_conviction"] >= r_fund["new_raw_conviction"]

    def test_raw_conviction_in_range(self):
        r = recompute_conviction("AAPL", _ctx(), 0.5, 0.5)
        assert 0.0 <= r["new_raw_conviction"] <= 100.0

    def test_smoothed_conviction_in_range(self):
        r = recompute_conviction("AAPL", _ctx(), 0.5, 0.5)
        assert 0.0 <= r["new_smoothed_conviction"] <= 100.0

    def test_deterministic(self):
        ctx = _ctx()
        r1  = recompute_conviction("AAPL", ctx, 0.6, 0.4)
        r2  = recompute_conviction("AAPL", ctx, 0.6, 0.4)
        assert r1 == r2

    def test_delta_raw_correct(self):
        r = recompute_conviction("AAPL", _ctx(), 0.6, 0.4)
        assert abs(r["delta_raw"] - (r["new_raw_conviction"] - r["base_raw_conviction"])) < 0.01

    def test_delta_smoothed_correct(self):
        r = recompute_conviction("AAPL", _ctx(), 0.6, 0.4)
        assert abs(
            r["delta_smoothed"] - (r["new_smoothed_conviction"] - r["base_smoothed_conviction"])
        ) < 0.01

    def test_raises_on_negative_weights(self):
        with pytest.raises(ValueError):
            recompute_conviction("AAPL", _ctx(), -0.5, 0.5)

    def test_raises_on_zero_both_weights(self):
        with pytest.raises(ValueError):
            recompute_conviction("AAPL", _ctx(), 0.0, 0.0)

    def test_high_risk_reduces_conviction(self):
        ctx_low  = _ctx(risk_penalty=0.0)
        ctx_high = _ctx(risk_penalty=20.0)
        r_low  = recompute_conviction("AAPL", ctx_low,  0.5, 0.5)
        r_high = recompute_conviction("AAPL", ctx_high, 0.5, 0.5)
        assert r_low["new_raw_conviction"] > r_high["new_raw_conviction"]

    def test_alpha_in_valid_range(self):
        r = recompute_conviction("AAPL", _ctx(), 0.5, 0.5)
        assert 0.05 <= r["alpha_used"] <= 0.95


class TestWeightSweep:
    def test_returns_list(self):
        assert isinstance(weight_sweep("AAPL", _ctx()), list)

    def test_correct_length(self):
        results = weight_sweep("AAPL", _ctx(), steps=4)
        assert len(results) == 5   # 0, 0.25, 0.5, 0.75, 1.0

    def test_first_is_all_fundamental(self):
        results = weight_sweep("AAPL", _ctx(), steps=4)
        assert results[0]["technical_weight"] == pytest.approx(0.0, abs=0.01)

    def test_last_is_all_technical(self):
        results = weight_sweep("AAPL", _ctx(), steps=4)
        assert results[-1]["technical_weight"] == pytest.approx(1.0, abs=0.01)

    def test_monotone_when_tech_dominates(self):
        ctx     = _ctx(technical_score=90.0, fundamental_score=30.0)
        results = weight_sweep("AAPL", ctx, steps=4)
        raws    = [r["new_raw_conviction"] for r in results]
        # Increasing technical weight → increasing raw conviction when tech >> fund
        assert raws[-1] >= raws[0]

    def test_deterministic(self):
        r1 = weight_sweep("AAPL", _ctx(), steps=3)
        r2 = weight_sweep("AAPL", _ctx(), steps=3)
        assert r1 == r2
