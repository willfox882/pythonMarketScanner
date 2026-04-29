import os
from swing_scanner import run_once
from datetime import datetime

def test_swing_scanner_integration(tmp_path):
    out_dir = str(tmp_path / "reports")
    os.makedirs(out_dir, exist_ok=True)
    
    run_once(use_fixtures=True, out_dir=out_dir)
    
    date_str = datetime.now().strftime("%Y%m%d")
    email_file = f"outbox/daily_brief_{date_str}.html"
    
    assert os.path.exists(email_file)
    with open(email_file, "r") as f:
        content = f.read()
        assert "OptionsFlowScore" in content
        assert "EarningsScore" in content
        assert "InsiderScore" in content
        assert "SqueezeScore" in content
        assert "SpeculativeScore" in content
        assert "MacroRegime" in content
        assert "DeepDive" in content
