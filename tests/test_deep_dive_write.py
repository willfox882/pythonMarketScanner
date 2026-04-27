"""
tests/test_deep_dive_write.py — Verify HTML/JSON snapshot persistence and pathing.
"""
import pytest
from pathlib import Path
from reports.deep_dive import generate_deep_dive

def test_deep_dive_always_writes(tmp_path):
    output_dir = tmp_path / "snapshots"
    ticker = "AAPL"
    run_id = "test_run"
    ctx = {
        "run_id": run_id,
        "output_dir": str(output_dir)
    }
    
    res = generate_deep_dive(ticker, ctx)

    # Deterministic filename: {ticker}_{run_id} (no date suffix)
    base = f"{ticker}_{run_id}"

    assert (output_dir / f"{base}.json").exists()
    assert (output_dir / f"{base}.html").exists()
    assert "_saved_json" in res
    assert "_saved_html" in res

def test_deep_dive_error_logging(tmp_path):
    # Force an error by providing an invalid output path (e.g., a file where a dir should be)
    invalid_dir = tmp_path / "a_file.txt"
    invalid_dir.write_text("not a dir")
    
    ctx = {
        "output_dir": str(invalid_dir)
    }
    
    # We expect an error and it should be logged
    with pytest.raises(Exception):
        generate_deep_dive("AAPL", ctx)
    
    log_file = Path.cwd() / "logs" / "report_errors.log"
    assert log_file.exists()
    assert "AAPL" in log_file.read_text()
