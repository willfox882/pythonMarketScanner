from backtest.execution_model import simulate_fill_dict as simulate_fill

def test_simulate_fill():
    res1 = simulate_fill(1000, 1000000, 0.02)
    assert "slippage_bps" in res1
    assert "realized_cost" in res1
    assert "fill_pct" in res1
    assert res1["fill_pct"] == 1.0
    
    res2 = simulate_fill(500000, 1000000, 0.02)
    assert res2["fill_pct"] < 1.0
    assert res2["slippage_bps"] > res1["slippage_bps"]
