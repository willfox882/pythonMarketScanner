from reports.attribution import attribute_pnl

def test_attribute_pnl():
    trades = [
        {"ticker": "AAPL", "pnl": 100.0},
        {"ticker": "MSFT", "pnl": -50.0}
    ]
    factors = {"momentum": 0.5, "value": 0.5}
    
    attr = attribute_pnl(trades, factors)
    
    # Check that total PnL is conserved
    total_attr = sum(attr.values())
    assert abs(total_attr - 50.0) < 0.01
    assert "unexplained" in attr
