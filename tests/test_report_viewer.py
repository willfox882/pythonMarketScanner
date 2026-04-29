import os
from ui_extensions.report_viewer import open_report

def test_open_report(tmp_path):
    report_file = tmp_path / "report.html"
    report_file.write_text("<html></html>")
    
    # Existing file
    assert open_report(str(report_file)) == True
    
    # Non-existing file
    assert open_report(str(tmp_path / "nonexistent.html")) == False
