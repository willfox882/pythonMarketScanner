"""
tests/test_smoothing_init.py — Verify deterministic smoothing initialization from history.
"""
import pytest
import sqlite3
from pathlib import Path
from swing_pkg.history_store import HistoryStore

def test_init_smoothed_determinism(tmp_path):
    db_path = tmp_path / "test_history.db"
    hs = HistoryStore(db_path)
    
    # Setup some peer history
    hs.append_conviction_snapshot("MSFT", "2026-04-01", 80.0, 80.0)
    hs.append_conviction_snapshot("GOOG", "2026-04-01", 70.0, 70.0)
    
    # Initialize a new ticker
    val1, method1 = hs.init_smoothed("AAPL", 75.0, peer_group=["MSFT", "GOOG"])
    val2, method2 = hs.init_smoothed("AAPL", 75.0, peer_group=["GOOG", "MSFT"])
    
    assert val1 == val2
    assert method1 == method2
    assert method1 == "peer_median_warmup"
    assert val1 == 75.0 # median of [70, 80]
    
    hs.close()

def test_init_smoothed_fallback_determinism(tmp_path):
    db_path = tmp_path / "test_history_fallback.db"
    hs = HistoryStore(db_path)
    
    # No history
    val1, method1 = hs.init_smoothed("AAPL", 75.0, global_median=50.0)
    val2, method2 = hs.init_smoothed("AAPL", 75.0, global_median=50.0)
    
    assert val1 == val2
    assert method1 == "global_median_fallback"
    # 75 * 0.6 + 50 * 0.4 = 45 + 20 = 65
    assert val1 == 65.0
    
    hs.close()
