from email_templates.report_email import render_daily_email

def test_render_daily_email():
    results = [
        {
            "ticker": "AAPL",
            "price": 150.0,
            "scores": {
                "options_flow": 0.8,
                "earnings": 0.5,
                "insider": 0.2,
                "squeeze": 0.1,
                "speculative": 0.9
            },
            "macro_regime": 0.5,
            "deep_dive_path": "/path/to/report.html"
        }
    ]
    html = render_daily_email(results, {"date": "2026-04-29"})
    
    assert "AAPL" in html
    assert "file:///path/to/report.html" in html
    assert "OptionsFlowScore" in html
    assert "DeepDive" in html
    assert "150.0" in html
