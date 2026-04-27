"""
tests/test_risk_determinism.py — Verify deterministic risk penalty calculation and feature handling.
"""
import math
import numpy as np
from swing_pkg.risk_engine import RiskModel

def test_risk_model_nan_robustness():
    model = RiskModel(cap=25.0)
    
    # Test with NaNs and Infs
    p1 = model.compute_penalty(beta=np.nan, leverage=np.inf, vol=None)
    p2 = model.compute_penalty(beta=np.nan, leverage=np.inf, vol=None)
    
    assert p1 == p2
    assert 0 <= p1 <= 25.0
    assert not math.isnan(p1)

def test_risk_model_determinism():
    model = RiskModel(cap=25.0)
    
    params = {
        "beta": 1.5,
        "leverage": 2.0,
        "order_size": 100000,
        "adv": 500000,
        "vol": 0.4,
        "gap": 0.02,
        "days_to_earnings": 10
    }
    
    p1 = model.compute_penalty(**params)
    p2 = model.compute_penalty(**params)
    
    assert p1 == p2
    assert p1 > 0
