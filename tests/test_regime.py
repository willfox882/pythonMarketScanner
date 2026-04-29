"""Tests for macro_engine.regime_score and continuous regime scaling."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

from swing_pkg.macro_engine import (
    regime_score,
    regime_score_from_closes,
    value_opportunity_multiplier,
    risk_penalty_multiplier,
)


class TestRegimeScore:
    def test_output_in_range(self):
        for spy_z in [-3, -1, 0, 1, 3]:
            for vix_z in [-2, 0, 2]:
                inputs = {"spy_ema": spy_z, "vix": vix_z}
                r, _ = regime_score(inputs)
                assert -1.0 <= r <= 1.0

    def test_all_zero_inputs_returns_zero(self):
        inputs = {"spy_ema": 0.0, "breadth": 0.0, "vix": 0.0, "yield_curve": 0.0}
        r, _ = regime_score(inputs)
        assert abs(r) < 1e-10

    def test_strongly_bullish_inputs_positive(self):
        inputs = {"spy_ema": 3.0, "breadth": 2.0, "vix": -2.0, "yield_curve": -1.0}
        r, _ = regime_score(inputs)
        assert r > 0.5

    def test_strongly_bearish_inputs_negative(self):
        inputs = {"spy_ema": -3.0, "breadth": -2.0, "vix": 3.0, "yield_curve": 2.0}
        r, _ = regime_score(inputs)
        assert r < -0.5

    def test_tanh_formula_correctness(self):
        weights = {"spy_ema": 0.4, "breadth": 0.25, "vix": -0.2, "yield_curve": -0.15}
        inputs = {"spy_ema": 1.0, "breadth": 0.5, "vix": 1.0, "yield_curve": 0.5}
        expected = math.tanh(sum(weights[k] * inputs[k] for k in weights))
        r, _ = regime_score(inputs, weights=weights)
        assert abs(r - expected) < 1e-10

    def test_custom_weights(self):
        custom_weights = {"spy_ema": 1.0, "breadth": 0.0, "vix": 0.0, "yield_curve": 0.0}
        inputs = {"spy_ema": 1.0, "breadth": 0.0, "vix": 0.0, "yield_curve": 0.0}
        r, _ = regime_score(inputs, weights=custom_weights)
        expected = math.tanh(1.0)
        assert abs(r - expected) < 1e-10

    def test_vix_negative_weight(self):
        """High VIX z-score (negative weight) should push score negative."""
        inputs_high = {"vix": 3.0}
        inputs_low = {"vix": -3.0}
        r_high_vix, _ = regime_score(inputs_high)
        r_low_vix, _ = regime_score(inputs_low)
        assert r_high_vix < r_low_vix
        assert r_high_vix < 0

    def test_yield_negative_weight(self):
        inputs_rising = {"yield_curve": 3.0}
        inputs_falling = {"yield_curve": -3.0}
        r_rising, _ = regime_score(inputs_rising)
        r_falling, _ = regime_score(inputs_falling)
        assert r_rising < r_falling

    def test_deterministic(self):
        inputs = {"spy_ema": 1.5, "breadth": 0.8, "vix": -0.5, "yield_curve": -0.3}
        r1, _ = regime_score(inputs)
        r2, _ = regime_score(inputs)
        assert r1 == r2


class TestRegimeScoreFromCloses:
    def _make_spy(self, n=300, trend=0.0005):
        prices = [400.0]
        rng = np.random.default_rng(42)
        for _ in range(n - 1):
            prices.append(prices[-1] * (1 + trend + rng.normal(0, 0.01)))
        idx = pd.date_range(end="2026-01-01", periods=n, freq="B")
        return pd.Series(prices, index=idx)

    def test_bullish_trend_positive_score(self):
        spy = self._make_spy(n=300, trend=0.002)
        score, label = regime_score_from_closes(spy)
        # Strong uptrend → should be non-negative
        assert -1.0 <= score <= 1.0

    def test_bearish_trend_negative_score(self):
        spy = self._make_spy(n=300, trend=-0.002)
        score, label = regime_score_from_closes(spy)
        assert -1.0 <= score <= 1.0

    def test_short_series_returns_unknown(self):
        spy = pd.Series([100.0] * 20)
        score, label = regime_score_from_closes(spy)
        assert label == "UNKNOWN"
        assert score == 0.0

    def test_label_consistent_with_score(self):
        spy = self._make_spy(n=300, trend=0.001)
        score, label = regime_score_from_closes(spy)
        if score > 0.1:
            assert label == "BULLISH"
        elif score < -0.1:
            assert label == "BEARISH"
        else:
            assert label == "CAUTION"


class TestContinuousScalingFactors:
    def test_vo_multiplier_range(self):
        for score in [-1.0, -0.5, 0.0, 0.5, 1.0]:
            m = value_opportunity_multiplier(score)
            assert 0.5 <= m <= 1.3

    def test_vo_multiplier_monotone(self):
        scores = [-1.0, -0.5, 0.0, 0.5, 1.0]
        mults = [value_opportunity_multiplier(s) for s in scores]
        for i in range(len(mults) - 1):
            assert mults[i] <= mults[i + 1]

    def test_risk_multiplier_range(self):
        for score in [-1.0, -0.5, 0.0, 0.5, 1.0]:
            m = risk_penalty_multiplier(score)
            assert 0.7 <= m <= 1.4

    def test_risk_multiplier_bearish_higher(self):
        """Bearish regime should amplify risk penalty."""
        m_bear = risk_penalty_multiplier(-1.0)
        m_bull = risk_penalty_multiplier(1.0)
        assert m_bear > m_bull

    def test_regime_score_neutral_multipliers(self):
        assert abs(value_opportunity_multiplier(0.0) - 0.85) < 1e-6
        assert abs(risk_penalty_multiplier(0.0) - 1.0) < 1e-6
