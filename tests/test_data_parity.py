from swing_pkg.data_parity import compute_field_quality

def test_compute_field_quality():
    assert compute_field_quality({}) == 0.0
    
    data1 = {"price": 100.0, "volume": 1000}
    assert compute_field_quality(data1) == 1.0
    
    data2 = {"price": 100.0, "volume": None}
    assert compute_field_quality(data2) == 0.5
    
    data3 = {
        "price": {"value": 100.0, "is_stale": True},
        "volume": {"value": 1000, "is_imputed": True}
    }
    # 0.5 + 0.8 = 1.3 / 2 = 0.65
    assert abs(compute_field_quality(data3) - 0.65) < 0.01
