"""Tests for value_opportunity module: gating, news_proxy, regime scaling."""
from __future__ import annotations

import pytest

from swing_pkg.value_opportunity import (
    value_opportunity,
    compute_news_proxy,
    _VOLUME_ZSCORE_GATE,
    _VO_MAX_BONUS,
)


class TestComputeNewsProxy:
    def test_normal_conditions_false(self):
        assert compute_news_proxy(option_volume=100, median_option_volume=100, sector_move_pct=0.01) is False

    def test_abnormal_option_volume(self):
        assert compute_news_proxy(option_volume=400, median_option_volume=100, sector_move_pct=0.0) is True

    def test_exactly_3x_still_false(self):
        # > 3x needed, not >=3x
        assert compute_news_proxy(option_volume=300, median_option_volume=100, sector_move_pct=0.0) is False

    def test_above_3x_true(self):
        assert compute_news_proxy(option_volume=301, median_option_volume=100, sector_move_pct=0.0) is True

    def test_sector_move_above_threshold_true(self):
        assert compute_news_proxy(sector_move_pct=0.04) is True

    def test_sector_move_negative_above_threshold_true(self):
        assert compute_news_proxy(sector_move_pct=-0.05) is True

    def test_sector_move_exactly_threshold_false(self):
        assert compute_news_proxy(sector_move_pct=0.03) is False

    def test_no_inputs_false(self):
        assert compute_news_proxy() is False

    def test_zero_median_option_volume(self):
        # Avoid division by zero; no proxy triggered
        assert compute_news_proxy(option_volume=1000, median_option_volume=0.0) is False

    def test_none_option_volume(self):
        assert compute_news_proxy(option_volume=None, median_option_volume=100) is False


class TestValueOpportunity:
    def _call(self, **kwargs):
        defaults = dict(
            fund_score=70.0,
            return_1d=-0.03,
            pullback_quality="healthy_pullback",
            risk_penalty=5.0,
            regime_score=0.0,
            volume_zscore=-2.0,
            news_proxy=False,
        )
        defaults.update(kwargs)
        return value_opportunity(**defaults)

    # ── Volume gate ──────────────────────────────────────────────────

    def test_volume_gate_blocks_vo(self):
        bonus, reason = self._call(volume_zscore=0.0)  # >= -1.0 → gated
        assert bonus == 0.0
        assert reason == "gated_volume"

    def test_volume_gate_exactly_at_threshold_blocked(self):
        bonus, _ = self._call(volume_zscore=_VOLUME_ZSCORE_GATE)  # -1.0 >= -1.0
        assert bonus == 0.0

    def test_volume_just_below_threshold_passes(self):
        bonus, reason = self._call(volume_zscore=-1.01)
        assert bonus > 0
        assert reason != "gated_volume"

    # ── News proxy gate ──────────────────────────────────────────────

    def test_news_proxy_blocks_vo(self):
        bonus, reason = self._call(news_proxy=True, volume_zscore=-2.0)
        assert bonus == 0.0
        assert reason == "gated_news"

    # ── Fundamental gate ─────────────────────────────────────────────

    def test_low_fund_score_no_vo(self):
        bonus, _ = self._call(fund_score=60.0)
        assert bonus == 0.0

    def test_high_risk_penalty_no_vo(self):
        bonus, _ = self._call(risk_penalty=15.0)
        assert bonus == 0.0

    def test_positive_return_no_vo(self):
        bonus, _ = self._call(return_1d=0.01)
        assert bonus == 0.0

    # ── Pullback quality ─────────────────────────────────────────────

    def test_healthy_pullback_highest_bonus(self):
        b_healthy, _ = self._call(pullback_quality="healthy_pullback", return_1d=-0.04)
        b_moderate, _ = self._call(pullback_quality="moderate_pullback", return_1d=-0.04)
        assert b_healthy >= b_moderate

    def test_panic_drop_no_vo(self):
        bonus, _ = self._call(pullback_quality="panic_drop")
        assert bonus == 0.0

    def test_up_or_flat_no_vo(self):
        bonus, _ = self._call(pullback_quality="up_or_flat", return_1d=0.0)
        assert bonus == 0.0

    # ── Regime multiplier ────────────────────────────────────────────

    def test_bullish_regime_higher_bonus(self):
        b_bull, _ = self._call(regime_score=1.0)
        b_bear, _ = self._call(regime_score=-1.0)
        assert b_bull > b_bear

    def test_bonus_capped_at_max(self):
        bonus, _ = self._call(
            fund_score=100.0, return_1d=-0.10,
            pullback_quality="healthy_pullback", regime_score=1.0
        )
        assert bonus <= _VO_MAX_BONUS

    # ── Fund score ≥ 75 boost ────────────────────────────────────────

    def test_high_fund_score_boost(self):
        b_75, _ = self._call(fund_score=80.0, pullback_quality="healthy_pullback")
        b_65, _ = self._call(fund_score=66.0, pullback_quality="healthy_pullback")
        assert b_75 > b_65

    # ── Determinism ──────────────────────────────────────────────────

    def test_deterministic(self):
        b1, r1 = self._call()
        b2, r2 = self._call()
        assert b1 == b2
        assert r1 == r2

    # ── Continuous regime scaling ────────────────────────────────────

    def test_regime_monotone(self):
        scores = [-1.0, -0.5, 0.0, 0.5, 1.0]
        bonuses = [self._call(regime_score=r)[0] for r in scores]
        for i in range(len(bonuses) - 1):
            assert bonuses[i] <= bonuses[i + 1]
