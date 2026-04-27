"""
tests/test_consistency.py — Verify consistency check identifies (or doesn't) mismatches.
"""
import pytest
from diagnostics.consistency_test import compare_results

def test_compare_results_no_diff():
    res1 = {
        "AAPL": {
            "conviction": {"raw": 80.0, "smoothed": 78.5, "alpha_used": 0.2},
            "component_vector": {"technical": 75.0, "fundamental": 85.0, "risk_penalty": 5.0},
            "fundamental_audit": {"sub_scores": {"growth": 0.8}}
        }
    }
    res2 = {
        "AAPL": {
            "conviction": {"raw": 80.0, "smoothed": 78.5, "alpha_used": 0.2},
            "component_vector": {"technical": 75.0, "fundamental": 85.0, "risk_penalty": 5.0},
            "fundamental_audit": {"sub_scores": {"growth": 0.8}}
        }
    }
    diffs = compare_results(res1, res2)
    assert not diffs

def test_compare_results_with_diff():
    res1 = {
        "AAPL": {
            "conviction": {"raw": 80.0, "smoothed": 78.5},
            "component_vector": {"technical": 75.0}
        }
    }
    res2 = {
        "AAPL": {
            "conviction": {"raw": 81.0, "smoothed": 78.5},
            "component_vector": {"technical": 74.0}
        }
    }
    diffs = compare_results(res1, res2)
    assert "AAPL" in diffs
    assert len(diffs["AAPL"]) == 2
    paths = [d["path"] for d in diffs["AAPL"]]
    assert "conviction.raw" in paths
    assert "component_vector.technical" in paths
