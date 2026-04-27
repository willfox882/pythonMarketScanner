"""
tests/test_dashboard_deep_dive_card.py

Assert that dashboard/ticker_card.py renders the "Open Deep Dive Report" button
when has_deep_dive=True, and omits it otherwise.
"""
from __future__ import annotations

import pytest
from pathlib import Path
from dashboard.ticker_card import render_ticker_card, open_deep_dive


# ── helpers ───────────────────────────────────────────────────────────────

def _base_row(ticker: str = "AAPL") -> dict:
    return {
        "ticker": ticker,
        "final_score": 82.0,
        "classification": "High Conviction Bullish",
        "tech_score": 75.0,
        "fund_score": 78.0,
        "risk_penalty": 4.0,
        "contributors": ["tech:rsi_14", "fund:growth"],
        "has_deep_dive": False,
        "deep_dive_path": "",
    }


# ── tests ─────────────────────────────────────────────────────────────────


def test_deep_dive_button_rendered_when_flag_set(tmp_path):
    """render_ticker_card() must include 'Open Deep Dive Report' when has_deep_dive=True."""
    report_file = tmp_path / "AAPL_run01.html"
    report_file.write_text("<html/>")

    row = _base_row("AAPL")
    row["has_deep_dive"] = True
    row["deep_dive_path"] = str(report_file)

    html = render_ticker_card(row)

    assert "Open Deep Dive Report" in html, \
        "Missing 'Open Deep Dive Report' button when has_deep_dive=True"


def test_deep_dive_button_has_file_uri(tmp_path):
    """The deep dive button must link to a file:// URI."""
    report_file = tmp_path / "MSFT_run02.html"
    report_file.write_text("<html/>")

    row = _base_row("MSFT")
    row["has_deep_dive"] = True
    row["deep_dive_path"] = str(report_file)

    html = render_ticker_card(row)

    assert "file://" in html, "Deep dive button missing file:// URI"


def test_no_deep_dive_button_when_flag_false():
    """render_ticker_card() must NOT include the button when has_deep_dive=False."""
    row = _base_row("GOOG")
    row["has_deep_dive"] = False
    row["deep_dive_path"] = ""

    html = render_ticker_card(row)

    assert "Open Deep Dive Report" not in html, \
        "Deep dive button rendered when has_deep_dive=False"


def test_no_deep_dive_button_when_path_missing():
    """render_ticker_card() must NOT include the button when path is empty."""
    row = _base_row("TSLA")
    row["has_deep_dive"] = True
    row["deep_dive_path"] = ""  # path missing even though flag set

    html = render_ticker_card(row)

    assert "Open Deep Dive Report" not in html, \
        "Deep dive button rendered when deep_dive_path is empty"


def test_ticker_and_score_always_rendered():
    """Ticker name and conviction score must always appear in the card."""
    row = _base_row("NVDA")
    html = render_ticker_card(row)

    assert "NVDA" in html
    assert "82" in html


def test_open_deep_dive_returns_false_for_missing_file(tmp_path):
    """open_deep_dive() must return False if the report file does not exist."""
    missing = str(tmp_path / "nonexistent.html")
    result = open_deep_dive(missing)
    assert result is False, "Expected False for missing report file"
