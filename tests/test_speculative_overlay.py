"""Unit tests for speculative_overlay — determinism, weighting, drivers, size bands."""
import unittest

from swing_pkg.speculative_overlay import (
    score,
    SpeculativeReading,
    DEFAULT_WEIGHTS,
    SPECULATIVE_VERSION,
    _resolve_weights,
    _size_band,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _score(**kwargs):
    """Call score() with required positional defaults filled in."""
    defaults = dict(
        ticker="TEST",
        options_flow_score=50.0,
        insider_score=50.0,
        squeeze_score=50.0,
        earnings_trade_score=50.0,
    )
    defaults.update(kwargs)
    return score(**defaults)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

class TestDeterminism(unittest.TestCase):
    def test_same_inputs_same_output(self):
        a = _score(
            options_flow_score=80.0,
            insider_score=70.0,
            squeeze_score=60.0,
            earnings_trade_score=55.0,
        )
        b = _score(
            options_flow_score=80.0,
            insider_score=70.0,
            squeeze_score=60.0,
            earnings_trade_score=55.0,
        )
        self.assertEqual(a.speculative_score, b.speculative_score)
        self.assertEqual(a.speculative_drivers, b.speculative_drivers)
        self.assertEqual(a.size_band, b.size_band)

    def test_output_type(self):
        r = _score()
        self.assertIsInstance(r, SpeculativeReading)


# ---------------------------------------------------------------------------
# Score computation & bounds
# ---------------------------------------------------------------------------

class TestScoreComputation(unittest.TestCase):
    def test_all_zero_inputs(self):
        r = _score(
            options_flow_score=0.0,
            insider_score=0.0,
            squeeze_score=0.0,
            earnings_trade_score=0.0,
        )
        self.assertEqual(r.speculative_score, 0.0)

    def test_all_max_inputs(self):
        r = _score(
            options_flow_score=100.0,
            insider_score=100.0,
            squeeze_score=100.0,
            earnings_trade_score=100.0,
        )
        self.assertEqual(r.speculative_score, 100.0)

    def test_weighted_blend_default_weights(self):
        # With default weights: 0.30, 0.25, 0.25, 0.20
        r = _score(
            options_flow_score=100.0,
            insider_score=0.0,
            squeeze_score=0.0,
            earnings_trade_score=0.0,
        )
        self.assertAlmostEqual(r.speculative_score, 30.0, places=2)

    def test_weighted_blend_all_different(self):
        r = _score(
            options_flow_score=80.0,
            insider_score=60.0,
            squeeze_score=40.0,
            earnings_trade_score=20.0,
        )
        expected = 80 * 0.30 + 60 * 0.25 + 40 * 0.25 + 20 * 0.20
        self.assertAlmostEqual(r.speculative_score, expected, places=2)

    def test_score_clipped_above_100(self):
        # Even with inflated inputs the output must not exceed 100
        r = _score(
            options_flow_score=200.0,
            insider_score=200.0,
            squeeze_score=200.0,
            earnings_trade_score=200.0,
        )
        self.assertLessEqual(r.speculative_score, 100.0)

    def test_score_clipped_below_0(self):
        r = _score(
            options_flow_score=-50.0,
            insider_score=-50.0,
            squeeze_score=-50.0,
            earnings_trade_score=-50.0,
        )
        self.assertGreaterEqual(r.speculative_score, 0.0)


# ---------------------------------------------------------------------------
# Custom weights
# ---------------------------------------------------------------------------

class TestCustomWeights(unittest.TestCase):
    def test_custom_weights_applied(self):
        # Give all weight to options_flow
        custom = {"options_flow": 1.0, "insider": 0.0, "squeeze": 0.0, "earnings_trade": 0.0}
        r = _score(
            options_flow_score=70.0,
            insider_score=0.0,
            squeeze_score=0.0,
            earnings_trade_score=0.0,
            weights=custom,
        )
        self.assertAlmostEqual(r.speculative_score, 70.0, places=2)

    def test_custom_weights_normalised(self):
        # Weights don't need to pre-sum to 1.0; they are normalised internally
        custom = {"options_flow": 3.0, "insider": 0.0, "squeeze": 0.0, "earnings_trade": 0.0}
        r = _score(
            options_flow_score=60.0,
            insider_score=0.0,
            squeeze_score=0.0,
            earnings_trade_score=0.0,
            weights=custom,
        )
        self.assertAlmostEqual(r.speculative_score, 60.0, places=2)

    def test_weights_stored_in_result(self):
        custom = {"options_flow": 0.50, "insider": 0.20, "squeeze": 0.20, "earnings_trade": 0.10}
        r = _score(weights=custom)
        self.assertIn("options_flow", r.weights_used)

    def test_invalid_zero_weights_raises(self):
        bad = {"options_flow": 0.0, "insider": 0.0, "squeeze": 0.0, "earnings_trade": 0.0}
        with self.assertRaises(ValueError):
            _score(weights=bad)


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------

class TestDrivers(unittest.TestCase):
    def test_all_below_threshold_no_drivers(self):
        r = _score(
            options_flow_score=30.0,
            insider_score=20.0,
            squeeze_score=10.0,
            earnings_trade_score=5.0,
            driver_threshold=60.0,
        )
        self.assertEqual(r.speculative_drivers, [])

    def test_driver_above_threshold_included(self):
        r = _score(
            options_flow_score=90.0,
            insider_score=10.0,
            squeeze_score=10.0,
            earnings_trade_score=10.0,
            driver_threshold=60.0,
        )
        self.assertIn("options_flow", r.speculative_drivers)

    def test_drivers_ordered_by_weighted_contribution(self):
        # Both insider (25% weight, 100 score) and options_flow (30% weight, 100 score)
        # options_flow contributes more; it should come first
        r = _score(
            options_flow_score=100.0,
            insider_score=100.0,
            squeeze_score=10.0,
            earnings_trade_score=10.0,
            driver_threshold=60.0,
        )
        self.assertEqual(r.speculative_drivers[0], "options_flow")
        self.assertIn("insider", r.speculative_drivers)

    def test_custom_driver_threshold(self):
        r = _score(
            options_flow_score=55.0,
            insider_score=10.0,
            squeeze_score=10.0,
            earnings_trade_score=10.0,
            driver_threshold=50.0,
        )
        self.assertIn("options_flow", r.speculative_drivers)

    def test_multiple_drivers(self):
        r = _score(
            options_flow_score=80.0,
            insider_score=75.0,
            squeeze_score=70.0,
            earnings_trade_score=65.0,
            driver_threshold=60.0,
        )
        self.assertEqual(len(r.speculative_drivers), 4)


# ---------------------------------------------------------------------------
# Size bands
# ---------------------------------------------------------------------------

class TestSizeBands(unittest.TestCase):
    def _band(self, score_val):
        return _size_band(score_val)

    def test_score_above_80_large_band(self):
        b = self._band(85.0)
        self.assertEqual(b["min_pct"], 4.0)
        self.assertEqual(b["max_pct"], 6.0)

    def test_score_exactly_80_large_band(self):
        b = self._band(80.0)
        self.assertEqual(b["min_pct"], 4.0)

    def test_score_60_to_79_medium_band(self):
        b = self._band(70.0)
        self.assertEqual(b["min_pct"], 2.5)
        self.assertEqual(b["max_pct"], 4.0)

    def test_score_40_to_59_low_medium_band(self):
        b = self._band(50.0)
        self.assertEqual(b["min_pct"], 1.5)
        self.assertEqual(b["max_pct"], 2.5)

    def test_score_20_to_39_low_band(self):
        b = self._band(30.0)
        self.assertEqual(b["min_pct"], 0.5)
        self.assertEqual(b["max_pct"], 1.5)

    def test_score_below_20_minimal_band(self):
        b = self._band(10.0)
        self.assertEqual(b["min_pct"], 0.0)
        self.assertEqual(b["max_pct"], 0.5)

    def test_full_pipeline_size_band_present(self):
        r = _score(
            options_flow_score=90.0,
            insider_score=85.0,
            squeeze_score=88.0,
            earnings_trade_score=80.0,
        )
        self.assertIn("min_pct", r.size_band)
        self.assertIn("max_pct", r.size_band)
        self.assertGreaterEqual(r.size_band["min_pct"], 4.0)


# ---------------------------------------------------------------------------
# Component scores stored in result
# ---------------------------------------------------------------------------

class TestResultMetadata(unittest.TestCase):
    def test_component_scores_preserved(self):
        r = _score(
            options_flow_score=77.0,
            insider_score=33.0,
            squeeze_score=55.0,
            earnings_trade_score=22.0,
        )
        self.assertAlmostEqual(r.component_scores["options_flow"], 77.0)
        self.assertAlmostEqual(r.component_scores["insider"], 33.0)
        self.assertAlmostEqual(r.component_scores["squeeze"], 55.0)
        self.assertAlmostEqual(r.component_scores["earnings_trade"], 22.0)

    def test_ticker_preserved(self):
        r = score("AAPL", 50.0, 50.0, 50.0, 50.0)
        self.assertEqual(r.ticker, "AAPL")

    def test_version_set(self):
        r = _score()
        self.assertEqual(r.version, SPECULATIVE_VERSION)

    def test_default_weights_unchanged(self):
        # Calling score() must not mutate the module-level DEFAULT_WEIGHTS
        before = dict(DEFAULT_WEIGHTS)
        _score(weights={"options_flow": 0.5, "insider": 0.2, "squeeze": 0.2, "earnings_trade": 0.1})
        self.assertEqual(DEFAULT_WEIGHTS, before)


if __name__ == "__main__":
    unittest.main()
