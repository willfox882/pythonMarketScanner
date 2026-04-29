import os
from datetime import datetime, timezone
from reports.deep_dive import generate_memo

def test_generate_memo_buy(tmp_path):
    context = {
        "smoothed_conviction": 85.0,
        "technical_score": 80.0,
        "fundamental_score": 90.0,
        "risk_penalty": 0.0,
        "run_id": "test1234",
        "output_dir": str(tmp_path)
    }
    result = generate_memo("AAPL", context)
    assert result["verdict"] == "Buy"
    assert "html_path" in result
    assert os.path.exists(result["html_path"])
    assert result["json"]["ticker"] == "AAPL"

def test_generate_memo_sell(tmp_path):
    context = {
        "smoothed_conviction": 20.0,
        "technical_score": 10.0,
        "fundamental_score": 30.0,
        "risk_penalty": 5.0,
        "run_id": "test5678",
        "output_dir": str(tmp_path)
    }
    result = generate_memo("TSLA", context)
    assert result["verdict"] == "Sell"
