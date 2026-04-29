"""Tests for swing_pkg.short_squeeze — deterministic scoring, cached fixture data."""
from __future__ import annotations

import os
import pytest

from swing_pkg.short_squeeze import (
    SqueezeReading,
    compute_squeeze,
    borrow_rate_spike_from_csv,
)

_FIXTURES_CSV = os.path.join(
    os.path.dirname(__file__), "..", "fixtures", "borrow_rates.csv"
)


# ---------------------------------------------------------------------------
# Core scoring — high squeeze scenario
# ---------------------------------------------------------------------------

class TestHighSqueezeScenario:
    """Stocks with heavy short interest, high days-to-cover, spiked borrow, and hot options."""

    def test_squeeze_flag_is_true(self):
        r = compute_squeeze(
            float_pct=40.0,
            days_to_cover=15.0,
            borrow_rate_spike=90.0,
            options_flow_score=80.0,
        )
        assert r.squeeze_flag is True

    def test_squeeze_score_above_threshold(self):
        r = compute_squeeze(
            float_pct=40.0,
            days_to_cover=15.0,
            borrow_rate_spike=90.0,
            options_flow_score=80.0,
        )
        assert r.squeeze_score >= 65.0

    def test_max_inputs_produce_perfect_score(self):
        r = compute_squeeze(
            float_pct=50.0,
            days_to_cover=20.0,
            borrow_rate_spike=100.0,
            options_flow_score=100.0,
        )
        assert r.squeeze_score == pytest.approx(100.0, abs=0.01)
        assert r.squeeze_flag is True

    def test_component_scores_all_high(self):
        r = compute_squeeze(
            float_pct=50.0,
            days_to_cover=20.0,
            borrow_rate_spike=100.0,
            options_flow_score=100.0,
        )
        for k, v in r.component_scores.items():
            assert v == pytest.approx(100.0, abs=0.01), f"{k} should be 100"


# ---------------------------------------------------------------------------
# Core scoring — low squeeze scenario
# ---------------------------------------------------------------------------

class TestLowSqueezeScenario:
    """Blue-chip with minimal short interest and no borrow stress."""

    def test_squeeze_flag_is_false(self):
        r = compute_squeeze(
            float_pct=1.0,
            days_to_cover=0.5,
            borrow_rate_spike=0.3,
            options_flow_score=5.0,
        )
        assert r.squeeze_flag is False

    def test_squeeze_score_below_threshold(self):
        r = compute_squeeze(
            float_pct=1.0,
            days_to_cover=0.5,
            borrow_rate_spike=0.3,
            options_flow_score=5.0,
        )
        assert r.squeeze_score < 65.0

    def test_zero_inputs_produce_zero_score(self):
        r = compute_squeeze(
            float_pct=0.0,
            days_to_cover=0.0,
            borrow_rate_spike=0.0,
            options_flow_score=0.0,
        )
        assert r.squeeze_score == pytest.approx(0.0, abs=0.01)
        assert r.squeeze_flag is False


# ---------------------------------------------------------------------------
# Boundary / edge cases
# ---------------------------------------------------------------------------

class TestBoundaryConditions:
    def test_score_at_exact_threshold(self):
        # float_pct=0, dtc=0, borrow=0 → options must carry the full weight
        # options_flow_score=100 contributes 0.15*100 = 15.0 → below threshold
        r = compute_squeeze(
            float_pct=0.0,
            days_to_cover=0.0,
            borrow_rate_spike=0.0,
            options_flow_score=100.0,
        )
        assert r.squeeze_score == pytest.approx(15.0, abs=0.01)
        assert r.squeeze_flag is False

    def test_inputs_above_cap_are_clipped(self):
        r_capped = compute_squeeze(
            float_pct=999.0,
            days_to_cover=999.0,
            borrow_rate_spike=999.0,
            options_flow_score=999.0,
        )
        r_max = compute_squeeze(
            float_pct=50.0,
            days_to_cover=20.0,
            borrow_rate_spike=100.0,
            options_flow_score=100.0,
        )
        assert r_capped.squeeze_score == pytest.approx(r_max.squeeze_score, abs=0.01)

    def test_negative_inputs_are_clipped_to_zero(self):
        r = compute_squeeze(
            float_pct=-5.0,
            days_to_cover=-1.0,
            borrow_rate_spike=-10.0,
            options_flow_score=-20.0,
        )
        assert r.squeeze_score == pytest.approx(0.0, abs=0.01)

    def test_reading_fields_preserved(self):
        r = compute_squeeze(
            float_pct=25.0,
            days_to_cover=8.0,
            borrow_rate_spike=60.0,
            options_flow_score=50.0,
        )
        assert r.float_pct == 25.0
        assert r.days_to_cover == 8.0
        assert r.borrow_rate_spike == 60.0
        assert r.options_flow_score == 50.0

    def test_component_scores_present(self):
        r = compute_squeeze(
            float_pct=25.0,
            days_to_cover=8.0,
            borrow_rate_spike=60.0,
            options_flow_score=50.0,
        )
        assert set(r.component_scores.keys()) == {
            "float_component",
            "dtc_component",
            "borrow_component",
            "options_component",
        }


# ---------------------------------------------------------------------------
# Weighted score arithmetic
# ---------------------------------------------------------------------------

class TestScoringArithmetic:
    def test_float_pct_weight(self):
        # Only float_pct contributes: 50% of float → s_float=100 → 0.30*100 = 30
        r = compute_squeeze(
            float_pct=50.0,
            days_to_cover=0.0,
            borrow_rate_spike=0.0,
            options_flow_score=0.0,
        )
        assert r.squeeze_score == pytest.approx(30.0, abs=0.01)

    def test_days_to_cover_weight(self):
        # Only dtc contributes: 20d → s_dtc=100 → 0.30*100 = 30
        r = compute_squeeze(
            float_pct=0.0,
            days_to_cover=20.0,
            borrow_rate_spike=0.0,
            options_flow_score=0.0,
        )
        assert r.squeeze_score == pytest.approx(30.0, abs=0.01)

    def test_borrow_rate_weight(self):
        # Only borrow contributes: 100% → s_borrow=100 → 0.25*100 = 25
        r = compute_squeeze(
            float_pct=0.0,
            days_to_cover=0.0,
            borrow_rate_spike=100.0,
            options_flow_score=0.0,
        )
        assert r.squeeze_score == pytest.approx(25.0, abs=0.01)

    def test_options_flow_weight(self):
        # Only options contributes: score=100 → 0.15*100 = 15
        r = compute_squeeze(
            float_pct=0.0,
            days_to_cover=0.0,
            borrow_rate_spike=0.0,
            options_flow_score=100.0,
        )
        assert r.squeeze_score == pytest.approx(15.0, abs=0.01)

    def test_partial_normalization(self):
        # float_pct=25 (half cap) → s_float=50 → contributes 15
        r = compute_squeeze(
            float_pct=25.0,
            days_to_cover=0.0,
            borrow_rate_spike=0.0,
            options_flow_score=0.0,
        )
        assert r.squeeze_score == pytest.approx(15.0, abs=0.01)


# ---------------------------------------------------------------------------
# Cached fixture data tests
# ---------------------------------------------------------------------------

class TestBorrowRateFixture:
    def test_csv_loads_high_borrow_ticker(self):
        rate = borrow_rate_spike_from_csv("GME", _FIXTURES_CSV)
        assert rate > 100.0  # GME borrow rate in fixture is very high

    def test_csv_loads_low_borrow_ticker(self):
        rate = borrow_rate_spike_from_csv("AAPL", _FIXTURES_CSV)
        assert rate < 1.0

    def test_csv_unknown_ticker_returns_zero(self):
        rate = borrow_rate_spike_from_csv("ZZZZ", _FIXTURES_CSV)
        assert rate == 0.0

    def test_csv_specific_date(self):
        rate = borrow_rate_spike_from_csv("GME", _FIXTURES_CSV, date="2024-01-15")
        assert rate == pytest.approx(120.5, abs=0.01)

    def test_high_squeeze_from_fixture_gme(self):
        borrow = borrow_rate_spike_from_csv("GME", _FIXTURES_CSV)
        r = compute_squeeze(
            float_pct=35.0,
            days_to_cover=12.0,
            borrow_rate_spike=borrow,
            options_flow_score=75.0,
        )
        assert r.squeeze_flag is True

    def test_low_squeeze_from_fixture_spy(self):
        borrow = borrow_rate_spike_from_csv("SPY", _FIXTURES_CSV)
        r = compute_squeeze(
            float_pct=2.0,
            days_to_cover=1.0,
            borrow_rate_spike=borrow,
            options_flow_score=10.0,
        )
        assert r.squeeze_flag is False
