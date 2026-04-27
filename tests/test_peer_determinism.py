"""
tests/test_peer_determinism.py — Verify deterministic peer group construction and ranking.
"""
from swing_pkg.fundamental_engine import FundamentalEngine

def test_peer_group_determinism():
    engine = FundamentalEngine({"min_peer_group_size": 2}, {"sector_value": 1.0})
    
    all_metrics = {
        "AAPL": {"sector": "Tech", "pe": 20, "rev_growth": 0.1, "profit_margin": 0.2},
        "MSFT": {"sector": "Tech", "pe": 25, "rev_growth": 0.15, "profit_margin": 0.25},
        "GOOG": {"sector": "Tech", "pe": 15, "rev_growth": 0.05, "profit_margin": 0.15},
    }
    
    # Run twice and compare
    peers1 = engine.build_peer_stats(all_metrics)
    peers2 = engine.build_peer_stats(all_metrics)
    
    assert peers1 == peers2
    assert peers1["Tech"]["pe"] == [15, 20, 25] # Sorted

def test_dynamic_peer_group_determinism():
    engine = FundamentalEngine({"min_peer_group_size": 2}, {"sector_value": 1.0})
    
    all_metrics = {
        "AAPL": {"sector": "Tech", "industry": "Software", "market_cap": 2e12, "pe": 20},
        "MSFT": {"sector": "Tech", "industry": "Software", "market_cap": 2.1e12, "pe": 25},
        "GOOG": {"sector": "Tech", "industry": "Software", "market_cap": 1.5e12, "pe": 15},
    }
    
    res1 = engine.build_dynamic_peer_group("AAPL", all_metrics["AAPL"], all_metrics)
    res2 = engine.build_dynamic_peer_group("AAPL", all_metrics["AAPL"], all_metrics)
    
    assert res1 == res2
    assert res1["pe"] == [15, 25] # Sorted, excludes AAPL
