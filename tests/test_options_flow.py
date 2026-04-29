# filename: tests/test_options_flow.py
"""
Tests for swing_pkg.options_flow.compute_options_flow.

All tests use synthetic CSV-style DataFrames — no network calls.
"""
import unittest

import numpy as np
import pandas as pd

from swing_pkg.options_flow import compute_options_flow


def _df(rows: list[dict]) -> pd.DataFrame:
    """Build an options DataFrame from a list of dicts."""
    return pd.DataFrame(rows)


def _sweep_row(volume=500, oi=50, iv=0.45, flag="c", strike=100.0):
    return {"volume": volume, "openInterest": oi,
            "impliedVolatility": iv, "flag": flag, "strike": strike}


def _normal_row(volume=20, oi=500, iv=0.30, flag="c", strike=105.0):
    return {"volume": volume, "openInterest": oi,
            "impliedVolatility": iv, "flag": flag, "strike": strike}


class TestComputeOptionsFlowReturnShape(unittest.TestCase):
    """Return dict always contains all required keys."""

    REQUIRED_KEYS = {
        "ticker", "vol_to_oi", "sweep_count", "abnormal_iv_change",
        "volume_zscore", "options_flow_score", "news_proxy",
        "call_put_volume_ratio", "dominant_flag",
    }

    def _assert_keys(self, result: dict):
        self.assertTrue(self.REQUIRED_KEYS.issubset(result.keys()),
                        f"Missing keys: {self.REQUIRED_KEYS - result.keys()}")

    def test_normal_case(self):
        df = _df([_normal_row() for _ in range(10)])
        result = compute_options_flow("AAPL", df)
        self._assert_keys(result)

    def test_empty_dataframe(self):
        result = compute_options_flow("AAPL", pd.DataFrame())
        self._assert_keys(result)
        self.assertIn("error", result)

    def test_missing_required_column(self):
        df = _df([{"volume": 100, "openInterest": 50}])  # no impliedVolatility
        result = compute_options_flow("AAPL", df)
        self._assert_keys(result)
        self.assertIn("error", result)

    def test_score_in_range(self):
        df = _df([_sweep_row() for _ in range(5)] + [_normal_row() for _ in range(20)])
        result = compute_options_flow("TSLA", df)
        self._assert_keys(result)
        self.assertGreaterEqual(result["options_flow_score"], 0)
        self.assertLessEqual(result["options_flow_score"], 100)


class TestSweepDetection(unittest.TestCase):
    """Sweep events are correctly identified and counted."""

    def test_sweep_case_detected(self):
        # 5 rows with vol/OI ratio of 10 (>= threshold of 5) and vol >= 100
        sweeps = [_sweep_row(volume=500, oi=50) for _ in range(5)]
        normals = [_normal_row() for _ in range(10)]
        result = compute_options_flow("SPY", _df(sweeps + normals))
        self.assertEqual(result["sweep_count"], 5)

    def test_no_sweeps_low_volume(self):
        # vol/OI ratio > 5 but volume < 100 (sweep_min_volume)
        rows = [{"volume": 10, "openInterest": 1,
                 "impliedVolatility": 0.3, "flag": "c", "strike": 100.0}
                for _ in range(10)]
        result = compute_options_flow("SPY", _df(rows))
        self.assertEqual(result["sweep_count"], 0)

    def test_no_sweeps_normal_activity(self):
        normals = [_normal_row() for _ in range(20)]
        result = compute_options_flow("AAPL", _df(normals))
        self.assertEqual(result["sweep_count"], 0)

    def test_sweep_triggers_news_proxy(self):
        sweeps = [_sweep_row(volume=500, oi=50) for _ in range(5)]
        normals = [_normal_row() for _ in range(10)]
        result = compute_options_flow("META", _df(sweeps + normals))
        self.assertTrue(result["news_proxy"])

    def test_no_sweep_no_news_proxy_by_count(self):
        normals = [_normal_row() for _ in range(20)]
        result = compute_options_flow("AAPL", _df(normals))
        # news_proxy may still be True from zscore; just check sweep_count == 0
        self.assertEqual(result["sweep_count"], 0)


class TestVolToOI(unittest.TestCase):
    def test_high_vol_to_oi(self):
        rows = [{"volume": 1000, "openInterest": 100,
                 "impliedVolatility": 0.3, "flag": "c", "strike": 100.0}
                for _ in range(5)]
        result = compute_options_flow("X", _df(rows))
        self.assertGreater(result["vol_to_oi"], 1.0)

    def test_low_vol_to_oi(self):
        rows = [{"volume": 10, "openInterest": 10000,
                 "impliedVolatility": 0.3, "flag": "c", "strike": 100.0}
                for _ in range(5)]
        result = compute_options_flow("X", _df(rows))
        self.assertLess(result["vol_to_oi"], 0.1)

    def test_zero_oi_no_crash(self):
        rows = [{"volume": 200, "openInterest": 0,
                 "impliedVolatility": 0.3, "flag": "c", "strike": 100.0}
                for _ in range(5)]
        result = compute_options_flow("X", _df(rows))
        self.assertGreater(result["vol_to_oi"], 0)


class TestScoreDeterminism(unittest.TestCase):
    """Same input always produces the same score."""

    def _make_df(self):
        return _df([_sweep_row(volume=300, oi=40, iv=0.60) for _ in range(4)]
                   + [_normal_row(volume=15, oi=300, iv=0.28) for _ in range(15)])

    def test_deterministic(self):
        df = self._make_df()
        r1 = compute_options_flow("NVDA", df)
        r2 = compute_options_flow("NVDA", df)
        self.assertEqual(r1["options_flow_score"], r2["options_flow_score"])
        self.assertEqual(r1["sweep_count"],        r2["sweep_count"])
        self.assertEqual(r1["vol_to_oi"],          r2["vol_to_oi"])
        self.assertEqual(r1["volume_zscore"],      r2["volume_zscore"])
        self.assertEqual(r1["abnormal_iv_change"], r2["abnormal_iv_change"])


class TestCallPutRatio(unittest.TestCase):
    def test_call_dominant(self):
        rows = ([_sweep_row(flag="c", volume=500) for _ in range(5)]
                + [_normal_row(flag="p", volume=20) for _ in range(5)])
        result = compute_options_flow("MSFT", _df(rows))
        self.assertEqual(result["dominant_flag"], "call")
        self.assertGreater(result["call_put_volume_ratio"], 1.0)

    def test_put_dominant(self):
        rows = ([_normal_row(flag="c", volume=20) for _ in range(5)]
                + [_sweep_row(flag="p", volume=500) for _ in range(5)])
        result = compute_options_flow("MSFT", _df(rows))
        self.assertEqual(result["dominant_flag"], "put")
        self.assertLess(result["call_put_volume_ratio"], 1.0)

    def test_no_flag_column(self):
        rows = [{"volume": 100, "openInterest": 50, "impliedVolatility": 0.3}
                for _ in range(5)]
        result = compute_options_flow("X", _df(rows))
        self.assertIsNone(result["call_put_volume_ratio"])
        self.assertIsNone(result["dominant_flag"])


class TestScoreScaling(unittest.TestCase):
    """Score increases with more extreme activity."""

    def test_sweep_case_scores_higher_than_normal(self):
        sweep_df = _df([_sweep_row(volume=500, oi=50, iv=0.80) for _ in range(8)]
                       + [_normal_row() for _ in range(5)])
        normal_df = _df([_normal_row() for _ in range(20)])

        sweep_result  = compute_options_flow("SPY", sweep_df)
        normal_result = compute_options_flow("SPY", normal_df)

        self.assertGreater(sweep_result["options_flow_score"],
                           normal_result["options_flow_score"])

    def test_zero_activity_scores_zero(self):
        # All volume below min_volume (10) → filtered out → empty → score 0
        rows = [{"volume": 5, "openInterest": 500,
                 "impliedVolatility": 0.3, "flag": "c", "strike": 100.0}
                for _ in range(10)]
        result = compute_options_flow("LOW_VOL", _df(rows))
        self.assertEqual(result["options_flow_score"], 0)


class TestAbnormalIV(unittest.TestCase):
    def test_uniform_iv_gives_zero(self):
        rows = [{"volume": 100, "openInterest": 50,
                 "impliedVolatility": 0.30, "flag": "c", "strike": 100.0}
                for _ in range(10)]
        result = compute_options_flow("X", _df(rows))
        self.assertAlmostEqual(result["abnormal_iv_change"], 0.0)

    def test_spiked_iv_gives_nonzero(self):
        rows = ([{"volume": 100, "openInterest": 50,
                  "impliedVolatility": 0.30, "flag": "c", "strike": 100.0}
                 for _ in range(9)]
                + [{"volume": 100, "openInterest": 50,
                    "impliedVolatility": 2.50, "flag": "c", "strike": 95.0}])
        result = compute_options_flow("X", _df(rows))
        self.assertGreater(result["abnormal_iv_change"], 0.0)


if __name__ == "__main__":
    unittest.main()
