"""
tests/test_attribution.py — Tests for reports.attribution.

All tests are deterministic with no external dependencies.
"""
from __future__ import annotations

import pytest

from reports.attribution import (
    build_attribution_summary,
    compute_factor_attribution,
    compute_peer_relative_attribution,
    compute_smoothing_attribution,
)


class TestFactorAttribution:
    def _base(self, **kw):
        defaults = dict(
            technical_score=65.0, fundamental_score=70.0,
            risk_penalty=5.0, vo_score=3.0, discount_adj=1.5,
        )
        defaults.update(kw)
        return compute_factor_attribution(**defaults)

    def test_returns_dict(self):
        assert isinstance(self._base(), dict)

    def test_required_keys(self):
        r = self._base()
        for k in ("raw_conviction", "contributions", "pct_attributions", "top3_factors"):
            assert k in r

    def test_raw_conviction_in_range(self):
        r = self._base()
        assert 0.0 <= r["raw_conviction"] <= 100.0

    def test_pct_attributions_sum_100(self):
        r = self._base()
        total = sum(r["pct_attributions"].values())
        assert abs(total - 100.0) < 0.5

    def test_risk_penalty_is_negative_contribution(self):
        r = self._base(risk_penalty=10.0)
        assert r["contributions"]["risk_penalty"] < 0

    def test_deterministic(self):
        r1 = self._base()
        r2 = self._base()
        assert r1 == r2

    def test_zero_inputs(self):
        r = compute_factor_attribution(0.0, 0.0, 0.0, 0.0, 0.0)
        assert r["raw_conviction"] == 0.0

    def test_top3_has_three_factors(self):
        r = self._base()
        assert len(r["top3_factors"]) == 3

    def test_high_risk_reduces_conviction(self):
        r_low  = self._base(risk_penalty=0.0)
        r_high = self._base(risk_penalty=20.0)
        assert r_low["raw_conviction"] > r_high["raw_conviction"]

    def test_vo_score_adds_contribution(self):
        r_no_vo = self._base(vo_score=0.0)
        r_vo    = self._base(vo_score=10.0)
        assert r_vo["raw_conviction"] >= r_no_vo["raw_conviction"]


class TestSmoothingAttribution:
    def test_output_keys(self):
        r = compute_smoothing_attribution(70.0, 65.0, 0.35)
        for k in ("smoothed", "prior_contribution", "signal_contribution",
                  "prior_weight_pct", "signal_weight_pct", "alpha"):
            assert k in r

    def test_weights_sum_to_100(self):
        r = compute_smoothing_attribution(70.0, 65.0, 0.35)
        assert abs(r["prior_weight_pct"] + r["signal_weight_pct"] - 100.0) < 0.01

    def test_alpha_0_is_all_prior(self):
        r = compute_smoothing_attribution(70.0, 65.0, 0.0)
        assert r["smoothed"] == pytest.approx(65.0, abs=0.01)

    def test_alpha_1_is_all_signal(self):
        r = compute_smoothing_attribution(70.0, 65.0, 1.0)
        assert r["smoothed"] == pytest.approx(70.0, abs=0.01)

    def test_smoothed_in_range(self):
        r = compute_smoothing_attribution(80.0, 60.0, 0.5)
        assert 0.0 <= r["smoothed"] <= 100.0

    def test_deterministic(self):
        r1 = compute_smoothing_attribution(72.0, 68.0, 0.35)
        r2 = compute_smoothing_attribution(72.0, 68.0, 0.35)
        assert r1 == r2

    def test_contributions_sum_to_smoothed(self):
        r = compute_smoothing_attribution(72.0, 68.0, 0.35)
        total = r["prior_contribution"] + r["signal_contribution"]
        assert abs(total - r["smoothed"]) < 0.01


class TestPeerRelativeAttribution:
    def _peers(self):
        return {"MSFT": 65.0, "GOOG": 70.0, "META": 60.0}

    def test_above_median(self):
        r = compute_peer_relative_attribution(75.0, self._peers())
        assert r["above_peer_median"] is True

    def test_below_median(self):
        r = compute_peer_relative_attribution(55.0, self._peers())
        assert r["above_peer_median"] is False

    def test_percentile_in_range(self):
        r = compute_peer_relative_attribution(70.0, self._peers())
        assert 0.0 <= r["percentile_rank"] <= 1.0

    def test_empty_peers_returns_none(self):
        r = compute_peer_relative_attribution(70.0, {})
        assert r["percentile_rank"] is None

    def test_z_score_positive_when_above_median(self):
        r = compute_peer_relative_attribution(80.0, self._peers())
        assert r["z_score_vs_peers"] > 0

    def test_deterministic(self):
        r1 = compute_peer_relative_attribution(70.0, self._peers())
        r2 = compute_peer_relative_attribution(70.0, self._peers())
        assert r1 == r2

    def test_n_peers_correct(self):
        r = compute_peer_relative_attribution(65.0, self._peers())
        assert r["n_peers"] == 3


class TestBuildAttributionSummary:
    def _summary(self, **kw):
        defaults = dict(
            ticker="AAPL",
            technical_score=65.0, fundamental_score=70.0,
            risk_penalty=5.0, prior_smoothed=68.0, alpha=0.35,
            vo_score=2.0, discount_adj=1.0,
            peer_scores={"MSFT": 65.0, "GOOG": 60.0},
        )
        defaults.update(kw)
        return build_attribution_summary(**defaults)

    def test_required_keys(self):
        s = self._summary()
        for k in ("ticker", "factor_attribution", "smoothing_attribution", "peer_attribution"):
            assert k in s

    def test_deterministic(self):
        assert self._summary() == self._summary()

    def test_ticker_preserved(self):
        assert self._summary(ticker="NVDA")["ticker"] == "NVDA"

    def test_smoothed_in_range(self):
        s = self._summary()
        sm = s["smoothing_attribution"]["smoothed"]
        assert 0.0 <= sm <= 100.0
