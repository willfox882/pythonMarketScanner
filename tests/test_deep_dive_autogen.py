import os
from swing_pkg.deep_dive_autogen import generate_for_top

def test_generate_for_top(tmp_path):
    tickers = ["AAPL", "MSFT"]
    context = {
        "AAPL": {"smoothed_conviction": 90.0, "technical_score": 85.0, "fundamental_score": 95.0},
        "MSFT": {"smoothed_conviction": 80.0, "technical_score": 75.0, "fundamental_score": 85.0}
    }
    
    paths = generate_for_top(tickers, context, str(tmp_path))
    assert len(paths) == 2
    for path in paths:
        assert os.path.exists(path)
        assert path.endswith(".html")
