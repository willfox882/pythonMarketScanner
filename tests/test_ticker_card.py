from dashboard.ticker_card import render_ticker_card_dict

def test_render_ticker_card():
    data = {
        "ticker": "AAPL",
        "price": 150.123,
        "scores": {"speculative": 0.85},
        "deep_dive_path": "/path/to/report.html"
    }
    
    card = render_ticker_card_dict(data)
    assert card["title"] == "AAPL Card"
    assert "150.12" in card["subtitle"]
    assert card["speculative_score"] == 0.85
    assert card["deep_dive_link"] == "/path/to/report.html"
    assert "AAPL has a speculative score" in card["summary"]
