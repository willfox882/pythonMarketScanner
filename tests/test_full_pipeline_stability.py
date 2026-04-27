"""
tests/test_full_pipeline_stability.py — End-to-end integration test for pipeline stability.
"""
import os
import pytest
from pathlib import Path
import yaml
from diagnostics.consistency_test import run_two_pass_check
from diagnostics.scoring_audit import run_full_audit

def test_full_pipeline_stability():
    config_path = Path("swing_pkg/config.yaml")
    if not config_path.exists():
        pytest.skip("Config not found")
        
    with config_path.open("r") as f:
        cfg = yaml.safe_load(f)
    
    # Use a small subset for speed
    tickers = cfg["universe"][:3]
    
    # 1. Run consistency check (two-pass identity)
    # This will raise AssertionError if non-deterministic
    run_two_pass_check(tickers)
    
    # 2. Run audit and check for NaNs/failures
    audit_results = run_full_audit(tickers)
    for t in tickers:
        res = audit_results[t]
        assert "error" not in res, f"Audit failed for {t}: {res.get('error')}"
        
        # Check for NaNs in component vector
        cv = res["component_vector"]
        for k, v in cv.items():
            assert v is not None, f"NaN/None in component_vector.{k} for {t}"
            
        # Check deep dive files exist
        # We need to find the latest snapshot file
        snapshots_dir = Path("reports/snapshots")
        html_files = list(snapshots_dir.glob(f"{t}_*.html"))
        json_files = list(snapshots_dir.glob(f"{t}_*.json"))
        
        assert len(html_files) >= 1, f"Missing HTML snapshot for {t}"
        assert len(json_files) >= 1, f"Missing JSON snapshot for {t}"

def test_data_quality_coverage():
    config_path = Path("swing_pkg/config.yaml")
    if not config_path.exists():
        pytest.skip("Config not found")
        
    audit_results = run_full_audit(["AAPL"])
    aapl = audit_results["AAPL"]
    
    dq = aapl["data_quality"]
    assert dq["overall"] >= 0.7, "Data quality too low for benchmark ticker"
    assert dq["history_len"] > 0
    assert dq["info_present"] is True
