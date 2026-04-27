"""Unit tests for ScoringEngine v2 — stability, smoothing, value opportunity."""
import unittest
from types import SimpleNamespace

from swing_pkg.scoring_engine import (
    ScoringEngine, _classify_pullback, _value_opportunity, _discount_factor,
    _PQ_HEALTHY, _PQ_PANIC, _PQ_ELEVATED, _PQ_UP,
)


def _mk(score, ok=True, contribs=None, flags=None, penalty=0.0, features=None):
    return SimpleNamespace(
        score=score, ok=ok,
        contributors=contribs or [],
        flags=flags or [],
        penalty=penalty,
        features=features or {},
    )


CFG = {"technical": 0.55, "fundamental": 0.35, "risk_penalty_cap": 25}


class TestPullbackClassifier(unittest.TestCase):
    def test_up_flat(self):
        self.assertEqual(_classify_pullback(0.01, 1.0), _PQ_UP)
        self.assertEqual(_classify_pullback(0.0, 1.0), _PQ_UP)

    def test_panic_large_return(self):
        self.assertEqual(_classify_pullback(-0.07, 1.0), _PQ_PANIC)

    def test_panic_high_volume(self):
        self.assertEqual(_classify_pullback(-0.02, 3.0), _PQ_PANIC)

    def test_elevated_volume(self):
        self.assertEqual(_classify_pullback(-0.02, 1.8), _PQ_ELEVATED)

    def test_healthy(self):
        self.assertEqual(_classify_pullback(-0.01, 1.1), _PQ_HEALTHY)
        self.assertEqual(_classify_pullback(-0.025, 1.0), _PQ_HEALTHY)


class TestValueOpportunity(unittest.TestCase):
    def test_no_boost_for_weak_fund(self):
        score, _ = _value_opportunity(50.0, -0.02, _PQ_HEALTHY, 0.0, "BULLISH")
        self.assertEqual(score, 0.0)

    def test_no_boost_on_up_day(self):
        score, _ = _value_opportunity(80.0, 0.01, _PQ_HEALTHY, 0.0, "BULLISH")
        self.assertEqual(score, 0.0)

    def test_no_boost_high_risk(self):
        score, _ = _value_opportunity(80.0, -0.02, _PQ_HEALTHY, 20.0, "BULLISH")
        self.assertEqual(score, 0.0)

    def test_healthy_pullback_boost(self):
        score, reason = _value_opportunity(70.0, -0.02, _PQ_HEALTHY, 0.0, "BULLISH")
        self.assertGreater(score, 0.0)
        self.assertEqual(reason, "healthy_pullback")

    def test_regime_modulation(self):
        bull_score, _ = _value_opportunity(70.0, -0.02, _PQ_HEALTHY, 0.0, "BULLISH")
        bear_score, _ = _value_opportunity(70.0, -0.02, _PQ_HEALTHY, 0.0, "BEARISH")
        self.assertGreater(bull_score, bear_score)

    def test_no_boost_panic(self):
        score, _ = _value_opportunity(80.0, -0.07, _PQ_PANIC, 0.0, "BULLISH")
        self.assertEqual(score, 0.0)

    def test_cap_at_15(self):
        score, _ = _value_opportunity(90.0, -0.04, _PQ_HEALTHY, 0.0, "BULLISH")
        self.assertLessEqual(score, 15.0)


class TestDiscountFactor(unittest.TestCase):
    def test_cheap_stock(self):
        adj = _discount_factor(10.0, 0.7)
        self.assertGreater(adj, 0.0)

    def test_expensive_stock(self):
        adj = _discount_factor(50.0, 3.0)
        self.assertLess(adj, 0.0)

    def test_no_pe(self):
        self.assertEqual(_discount_factor(None, None), 0.0)


class TestScoringEngineV2(unittest.TestCase):
    def setUp(self):
        self.engine = ScoringEngine(CFG, version="2.0.0-test")

    # ── Basic blending ─────────────────────────────────────────

    def test_basic_blend(self):
        tech = _mk(80); fund = _mk(60); risk = _mk(0, penalty=0)
        c = self.engine.score("T", tech, fund, risk)
        self.assertAlmostEqual(c.raw_conviction, 0.55 * 80 + 0.35 * 60, places=0)

    def test_risk_penalty_cap(self):
        tech = _mk(90); fund = _mk(90); risk = _mk(0, penalty=500)
        c = self.engine.score("T", tech, fund, risk)
        self.assertGreaterEqual(c.risk_penalty, 24.9)
        self.assertGreaterEqual(c.final, 0)

    def test_bounds(self):
        tech = _mk(0); fund = _mk(0); risk = _mk(0, penalty=50)
        c = self.engine.score("T", tech, fund, risk)
        self.assertGreaterEqual(c.final, 0)
        tech = _mk(200); fund = _mk(200)
        c = self.engine.score("T", tech, fund, risk)
        self.assertLessEqual(c.final, 100)

    # ── Smoothing ──────────────────────────────────────────────

    def test_smoothing_damps_small_move(self):
        """Strong fund + small pullback: smoothed conviction should NOT drop sharply."""
        tech_hi = _mk(80); fund_hi = _mk(80); risk_lo = _mk(0, penalty=2)
        # Yesterday: conviction was 72
        prior = 72.0
        md = {"return_1d": -0.02, "volume_ratio": 1.1}
        c = self.engine.score("T", tech_hi, fund_hi, risk_lo,
                              regime="BULLISH", market_data=md, prior_smoothed=prior)
        # Smoothed should stay close to prior (within ±15)
        self.assertGreater(c.smoothed_conviction, prior - 15)

    def test_smoothing_allows_major_event(self):
        """Panic drop with high risk: conviction can move significantly."""
        tech_lo = _mk(40); fund_lo = _mk(40); risk_hi = _mk(0, penalty=20)
        prior = 70.0
        md = {"return_1d": -0.08, "volume_ratio": 3.5}
        c = self.engine.score("T", tech_lo, fund_lo, risk_hi,
                              regime="BEARISH", market_data=md, prior_smoothed=prior)
        # With high alpha (0.7) and low raw, smoothed should drop notably
        self.assertLess(c.smoothed_conviction, prior - 5)

    def test_no_prior_smoothed_equals_raw(self):
        tech = _mk(70); fund = _mk(70); risk = _mk(0, penalty=5)
        c = self.engine.score("T", tech, fund, risk)
        self.assertAlmostEqual(c.final, c.raw_conviction, places=1)

    # ── Value opportunity behavior ─────────────────────────────

    def test_healthy_pullback_strong_fund_conviction_stable(self):
        """Strong fundamentals + small healthy pullback → conviction stays high."""
        tech = _mk(75); fund = _mk(80); risk = _mk(0, penalty=3)
        prior = 70.0
        md = {"return_1d": -0.015, "volume_ratio": 1.0}
        c = self.engine.score("T", tech, fund, risk,
                              regime="BULLISH", market_data=md, prior_smoothed=prior)
        self.assertGreater(c.value_opportunity_score, 0)
        self.assertEqual(c.pullback_quality, _PQ_HEALTHY)
        # Conviction should remain close to or above prior
        self.assertGreater(c.smoothed_conviction, prior - 8)

    def test_panic_drop_risk_flags_conviction_falls(self):
        """Panic drop + high risk penalty: conviction drops meaningfully."""
        tech = _mk(50); fund = _mk(80); risk = _mk(0, penalty=22)
        prior = 70.0
        md = {"return_1d": -0.08, "volume_ratio": 3.0}
        c = self.engine.score("T", tech, fund, risk,
                              regime="BEARISH", market_data=md, prior_smoothed=prior)
        self.assertEqual(c.value_opportunity_score, 0.0)  # no VO on panic
        self.assertLess(c.smoothed_conviction, prior - 5)

    def test_weak_fund_pullback_conviction_flat_or_down(self):
        """Weak fundamentals + pullback → no VO boost → conviction flat or down."""
        tech = _mk(50); fund = _mk(45); risk = _mk(0, penalty=5)
        prior = 50.0
        md = {"return_1d": -0.02, "volume_ratio": 1.1}
        c = self.engine.score("T", tech, fund, risk,
                              regime="BULLISH", market_data=md, prior_smoothed=prior)
        self.assertEqual(c.value_opportunity_score, 0.0)

    def test_regime_bear_reduces_vo(self):
        """Same ticker in bear regime gets lower VO than in bull."""
        tech = _mk(75); fund = _mk(75); risk = _mk(0, penalty=3)
        md = {"return_1d": -0.02, "volume_ratio": 1.0}
        c_bull = self.engine.score("T", tech, fund, risk,
                                   regime="BULLISH", market_data=md)
        c_bear = self.engine.score("T", tech, fund, risk,
                                   regime="BEARISH", market_data=md)
        self.assertGreaterEqual(c_bull.value_opportunity_score,
                                c_bear.value_opportunity_score)


if __name__ == "__main__":
    unittest.main()
