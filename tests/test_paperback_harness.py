from datetime import date
from paperback.harness import run_scenario_dict as run_scenario

def test_run_scenario():
    res = run_scenario("Test", ["AAPL", "MSFT"], date(2026, 1, 1), date(2026, 1, 31), seed=42)
    assert res["scenario"] == "Test"
    assert res["total_pnl"] != 0
    assert len(res["trades"]) == 2
    assert res["start"] == "2026-01-01"
    
    # Determinism check
    res2 = run_scenario("Test", ["AAPL", "MSFT"], date(2026, 1, 1), date(2026, 1, 31), seed=42)
    assert res["total_pnl"] == res2["total_pnl"]
