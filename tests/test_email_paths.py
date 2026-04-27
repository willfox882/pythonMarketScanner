"""
tests/test_email_paths.py — Verify email template handles file paths and missing files correctly.
"""
import os
import logging
from pathlib import Path
from email_templates.report_email import generate_report_email

def test_email_paths_missing_file(caplog):
    report_meta = {
        "ticker": "AAPL",
        "html_path": "non_existent_file.html"
    }
    
    with caplog.at_level(logging.WARNING):
        res = generate_report_email(report_meta)
    
    assert "report missing" in caplog.text
    assert "non_existent_file.html" in res["html_body"]

def test_email_paths_saved_html():
    report_meta = {
        "ticker": "MSFT",
        "_saved_html": "existing_file.html"
    }
    # Create the dummy file
    Path("existing_file.html").write_text("dummy")
    
    try:
        res = generate_report_email(report_meta)
        assert os.path.abspath("existing_file.html") in res["html_body"]
    finally:
        if os.path.exists("existing_file.html"):
            os.remove("existing_file.html")
