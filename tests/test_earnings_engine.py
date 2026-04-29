# filename: tests/test_earnings_engine.py
"""Unit tests for earnings_engine — expected_move, iv_crush, simulate_post_earnings."""
import math
import unittest

from swing_pkg.earnings_engine import (
    EarningsReading,
    analyze,
    compute_expected_move,
    estimate_iv_crush,
    simulate_post_earnings,
)

# ---------------------------------------------------------------------------
# Synthetic historical data fixtures
# ---------------------------------------------------------------------------

# 10 large post-earnings moves (all > 5%)
_BIG_MOVES = [0.08, -0.09, 0.10, -0.07, 0.12, -0.08, 0.09, -0.11, 0.07, 0.10]

# 8 small post-earnings moves (all < 2%)
_SMALL_MOVES = [0.015, -0.012, 0.018, -0.016, 0.010, -0.014, 0.013, -0.011]


# ---------------------------------------------------------------------------
# compute_expected_move
# ---------------------------------------------------------------------------

class TestComputeExpectedMove(unittest.TestCase):

    def test_formula(self):
        """move_pct = iv * sqrt(dte / 252)."""
        result = compute_expected_move(spot=100.0, iv=0.40, dte=5)
        expected_pct = 0.40 * math.sqrt(5 / 252)
        self.assertAlmostEqual(result["move_pct"], round(expected_pct, 4), places=4)

    def test_upper_lower_symmetric(self):
        result = compute_expected_move(spot=100.0, iv=0.40, dte=5)
        mid = (result["upper"] + result["lower"]) / 2
        self.assertAlmostEqual(mid, 100.0, delta=0.02)

    def test_one_sigma_equals_spot_times_move(self):
        result = compute_expected_move(spot=200.0, iv=0.30, dte=10)
        self.assertAlmostEqual(result["one_sigma"],
                               round(200.0 * result["move_pct"], 2), places=1)

    def test_zero_dte_returns_zero_move(self):
        result = compute_expected_move(spot=100.0, iv=0.40, dte=0)
        self.assertEqual(result["move_pct"], 0.0)
        self.assertEqual(result["upper"], 100.0)
        self.assertEqual(result["lower"], 100.0)

    def test_zero_iv_returns_zero_move(self):
        result = compute_expected_move(spot=100.0, iv=0.0, dte=5)
        self.assertEqual(result["move_pct"], 0.0)

    def test_higher_iv_larger_move(self):
        lo = compute_expected_move(100.0, 0.20, 5)
        hi = compute_expected_move(100.0, 0.60, 5)
        self.assertGreater(hi["move_pct"], lo["move_pct"])

    def test_more_days_larger_move(self):
        near = compute_expected_move(100.0, 0.40, 1)
        far  = compute_expected_move(100.0, 0.40, 20)
        self.assertGreater(far["move_pct"], near["move_pct"])


# ---------------------------------------------------------------------------
# estimate_iv_crush
# ---------------------------------------------------------------------------

class TestEstimateIvCrush(unittest.TestCase):

    def test_severe_crush_high_iv_hv_ratio(self):
        """When IV is 2.5x realized vol, crush risk should be > 0.8."""
        result = estimate_iv_crush(pre_iv=0.75, hist_vol=0.30, dte=1)
        self.assertGreater(result["crush_risk"], 0.80)

    def test_mild_crush_low_iv_hv_ratio(self):
        """When IV ≈ realized vol, crush risk should be low."""
        result = estimate_iv_crush(pre_iv=0.28, hist_vol=0.27, dte=1)
        self.assertLess(result["crush_risk"], 0.45)

    def test_crush_pct_formula(self):
        """crush_pct = (pre_iv - hist_vol) / pre_iv when pre_iv > hist_vol."""
        result = estimate_iv_crush(pre_iv=0.60, hist_vol=0.20, dte=1)
        expected = (0.60 - 0.20) / 0.60
        self.assertAlmostEqual(result["crush_pct"], round(expected, 4), places=4)

    def test_crush_pct_zero_when_iv_below_hv(self):
        """No negative crush pct: if HV > IV, crush_pct = 0."""
        result = estimate_iv_crush(pre_iv=0.20, hist_vol=0.35, dte=1)
        self.assertEqual(result["crush_pct"], 0.0)

    def test_iv_hv_ratio_stored(self):
        result = estimate_iv_crush(pre_iv=0.50, hist_vol=0.25, dte=1)
        self.assertAlmostEqual(result["iv_hv_ratio"], 2.0, places=2)

    def test_zero_hist_vol_returns_neutral(self):
        result = estimate_iv_crush(pre_iv=0.40, hist_vol=0.0, dte=1)
        self.assertEqual(result["crush_risk"], 0.5)
        self.assertIsNone(result["iv_hv_ratio"])

    def test_crush_risk_increases_with_iv_hv_ratio(self):
        lo = estimate_iv_crush(pre_iv=0.30, hist_vol=0.25, dte=1)
        hi = estimate_iv_crush(pre_iv=0.80, hist_vol=0.25, dte=1)
        self.assertGreater(hi["crush_risk"], lo["crush_risk"])


# ---------------------------------------------------------------------------
# analyze — full EarningsReading
# ---------------------------------------------------------------------------

class TestAnalyze(unittest.TestCase):

    def _reading(self, returns, iv=0.40, hist_vol=0.25, dte=1, spot=100.0):
        return analyze("TEST", spot, iv, dte, returns, hist_vol=hist_vol)

    def test_returns_earnings_reading(self):
        r = self._reading(_BIG_MOVES)
        self.assertIsInstance(r, EarningsReading)
        self.assertTrue(r.ok)
        self.assertIsNone(r.error)

    def test_expected_move_pct_matches_formula(self):
        r = self._reading(_BIG_MOVES, iv=0.40, dte=1, spot=100.0)
        expected = round(0.40 * math.sqrt(1 / 252), 4)
        self.assertAlmostEqual(r.expected_move_pct, expected, places=4)

    def test_beat_rate_all_big_moves(self):
        """All _BIG_MOVES exceed the 1-day 40%-IV expected move (~2.5%)."""
        r = self._reading(_BIG_MOVES, iv=0.40, dte=1)
        self.assertAlmostEqual(r.historical_beat_rate, 1.0, places=2)

    def test_beat_rate_small_moves(self):
        """All _SMALL_MOVES are < 1-day 40%-IV expected move (~2.5%)."""
        r = self._reading(_SMALL_MOVES, iv=0.40, dte=1)
        self.assertAlmostEqual(r.historical_beat_rate, 0.0, places=2)

    def test_buy_straddle_signal_big_moves_low_crush(self):
        """Large historical moves + IV not too elevated → BUY_STRADDLE."""
        r = analyze("BIGMOVER", 100.0, iv=0.40, dte=1,
                    historical_returns=_BIG_MOVES, hist_vol=0.32)
        self.assertEqual(r.trade_signal, "BUY_STRADDLE")
        self.assertGreaterEqual(r.earnings_trade_score, 65.0)

    def test_sell_premium_signal_small_moves_high_crush(self):
        """Small historical moves + severely elevated IV → SELL_PREMIUM."""
        r = analyze("CRUSHER", 100.0, iv=0.80, dte=1,
                    historical_returns=_SMALL_MOVES, hist_vol=0.20)
        self.assertEqual(r.trade_signal, "SELL_PREMIUM")
        self.assertLessEqual(r.earnings_trade_score, 35.0)

    def test_directional_long_signal(self):
        """100% upward moves with moderately elevated IV (crush_risk ~0.6, score ~71)
        sits above the BUY_STRADDLE crush_risk threshold and below SELL_PREMIUM,
        so the directional check fires instead."""
        up_moves = [0.04, 0.05, 0.03, 0.04, 0.06, 0.04, 0.03, 0.05, 0.04, 0.04]
        # iv/hv = 0.43/0.25 = 1.72 → crush_risk ≈ 0.61 (blocks BUY_STRADDLE)
        r = analyze("UPSTOCK", 100.0, iv=0.43, dte=1,
                    historical_returns=up_moves, hist_vol=0.25)
        self.assertEqual(r.trade_signal, "DIRECTIONAL_LONG")

    def test_score_bounds(self):
        r = self._reading(_BIG_MOVES)
        self.assertGreaterEqual(r.earnings_trade_score, 0.0)
        self.assertLessEqual(r.earnings_trade_score, 100.0)

    def test_n_history_correct(self):
        r = self._reading(_BIG_MOVES)
        self.assertEqual(r.n_history, len(_BIG_MOVES))

    def test_no_history_still_returns_reading(self):
        r = analyze("EMPTY", 100.0, iv=0.40, dte=1,
                    historical_returns=[], hist_vol=0.25)
        self.assertTrue(r.ok)
        self.assertEqual(r.n_history, 0)
        self.assertIsNone(r.historical_beat_rate)

    def test_features_populated(self):
        r = self._reading(_BIG_MOVES)
        self.assertIn("crush_risk", r.features)
        self.assertIn("iv_hv_ratio", r.features)
        self.assertIn("dte", r.features)

    def test_magnitude_ratio_gt_one_for_big_movers(self):
        r = self._reading(_BIG_MOVES, iv=0.40, dte=1)
        self.assertIsNotNone(r.magnitude_ratio)
        self.assertGreater(r.magnitude_ratio, 1.0)

    def test_iv_crush_risk_in_unit_interval(self):
        r = self._reading(_BIG_MOVES)
        self.assertGreaterEqual(r.iv_crush_risk, 0.0)
        self.assertLessEqual(r.iv_crush_risk, 1.0)

    def test_upper_lower_bracket_spot(self):
        r = analyze("X", 150.0, iv=0.30, dte=5, historical_returns=_BIG_MOVES,
                    hist_vol=0.25)
        self.assertGreater(r.expected_move_upper, 150.0)
        self.assertLess(r.expected_move_lower, 150.0)


# ---------------------------------------------------------------------------
# simulate_post_earnings
# ---------------------------------------------------------------------------

class TestSimulatePostEarnings(unittest.TestCase):

    def test_deterministic_with_seed(self):
        r1 = simulate_post_earnings(_BIG_MOVES, n_sims=500, seed=99)
        r2 = simulate_post_earnings(_BIG_MOVES, n_sims=500, seed=99)
        self.assertEqual(r1["mean"], r2["mean"])
        self.assertEqual(r1["p50"], r2["p50"])

    def test_different_seeds_may_differ(self):
        r1 = simulate_post_earnings(_BIG_MOVES, n_sims=2000, seed=1)
        r2 = simulate_post_earnings(_BIG_MOVES, n_sims=2000, seed=2)
        # With enough simulations two different seeds will almost always differ
        self.assertFalse(r1["mean"] == r2["mean"] and r1["std"] == r2["std"])

    def test_metadata_stored(self):
        r = simulate_post_earnings(_BIG_MOVES, n_sims=100, seed=42)
        self.assertEqual(r["n_sims"], 100)
        self.assertEqual(r["n_history"], len(_BIG_MOVES))
        self.assertEqual(r["seed"], 42)

    def test_percentile_ordering(self):
        r = simulate_post_earnings(_BIG_MOVES, n_sims=2000, seed=42)
        self.assertLessEqual(r["p5"], r["p25"])
        self.assertLessEqual(r["p25"], r["p50"])
        self.assertLessEqual(r["p50"], r["p75"])
        self.assertLessEqual(r["p75"], r["p95"])

    def test_prob_up_big_movers(self):
        """_BIG_MOVES are split roughly 50/50 up/down."""
        r = simulate_post_earnings(_BIG_MOVES, n_sims=5000, seed=42)
        self.assertGreater(r["prob_up"], 0.3)
        self.assertLess(r["prob_up"], 0.7)

    def test_prob_gap_up_all_positive(self):
        all_pos = [0.08, 0.10, 0.07, 0.09, 0.06]
        r = simulate_post_earnings(all_pos, n_sims=1000, seed=42)
        self.assertAlmostEqual(r["prob_up"], 1.0, places=2)
        self.assertAlmostEqual(r["prob_gap_up_5pct"], 1.0, places=2)
        self.assertAlmostEqual(r["prob_gap_down_5pct"], 0.0, places=2)

    def test_insufficient_data_returns_error(self):
        r = simulate_post_earnings([], n_sims=100, seed=42)
        self.assertIn("error", r)

    def test_single_element_returns_error(self):
        r = simulate_post_earnings([0.05], n_sims=100, seed=42)
        self.assertIn("error", r)

    def test_p50_close_to_median_of_input(self):
        import statistics
        r = simulate_post_earnings(_BIG_MOVES, n_sims=10000, seed=42)
        input_median = statistics.median(_BIG_MOVES)
        # Bootstrap median should be within 3% of input median
        self.assertAlmostEqual(r["p50"], input_median, delta=0.03)


if __name__ == "__main__":
    unittest.main()
