"""
tests/test_data_determinism.py — Verify deterministic behavior of data provider chain.
"""
from swing_pkg.data_providers import _canonicalize_numerics, validate_fields

def test_canonicalize_numerics_ordering():
    d = {"z": "1.0", "a": 2, "m": "3.5"}
    out = _canonicalize_numerics(d)
    # Dictionary iteration in Python 3.7+ is insertion order.
    # _canonicalize_numerics sorts keys.
    keys = list(out.keys())
    assert keys == ["a", "m", "z"]
    assert out["z"] == 1.0
    assert out["m"] == 3.5

def test_validate_fields_determinism():
    responses = [
        {"pe": 20, "growth": 0.5},
        {"pe": 21, "growth": None}
    ]
    # Check that output is consistent regardless of input order of required_fields
    q1, m1 = validate_fields(responses, ["pe", "growth"])
    q2, m2 = validate_fields(responses, ["growth", "pe"])
    
    assert q1 == q2
    assert m1 == m2
    assert m1 == [] # growth is present in one provider, so not missing globally
    
    # growth quality = 1 - 1/2 = 0.5
    # pe quality = 1 - 0/2 = 1.0
    # overall = min(0.5, 1.0) = 0.5
    assert q1 == 0.5
