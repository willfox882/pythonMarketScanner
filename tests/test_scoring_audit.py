"""
tests/test_scoring_audit.py — Verify scoring audit captures all required diagnostic fields.
"""
import pytest
from pathlib import Path
from diagnostics.scoring_audit import ScoringAudit

def test_audit_ticker_structure():
    config_path = Path("swing_pkg/config.yaml")
    if not config_path.exists():
        pytest.skip("Config not found")
        
    audit_engine = ScoringAudit(config_path)
    # Mock some data or use real cache
    res = audit_engine.audit_ticker("AAPL", all_metrics={})
    
    assert "ticker" in res
    assert "conviction" in res
    assert "component_vector" in res
    assert "technical_audit" in res
    assert "fundamental_audit" in res
    assert "risk_audit" in res
    assert "factor_audit" in res
    assert "regime_audit" in res
    
    # Check specific fields
    assert "raw" in res["conviction"]
    assert "smoothed" in res["conviction"]
    assert "alpha_used" in res["conviction"]
    
    assert "technical" in res["component_vector"]
    assert "fundamental" in res["component_vector"]
    assert "risk_penalty" in res["component_vector"]
