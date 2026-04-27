"""
tests/test_email_buttons.py

Assert that:
  1. The daily brief (report_builder) renders "Expand Report" <a> button for each
     top-10 ticker that has a deep dive, and does NOT include <details> tags.
  2. email_templates/report_email.py renders an "Expand Report" button when
     a saved_html path is present, and does NOT embed the report inline.
"""
from __future__ import annotations

import pytest
from swing_pkg.report_builder import ReportBuilder, ReportContext


# ── helpers ──────────────────────────────────────────────────────────────


def _make_row(ticker: str, score: float = 80.0) -> dict:
    return {
        "ticker": ticker,
        "final_score": score,
        "raw_conviction": score,
        "smoothed_conviction": score,
        "tech_score": 70.0,
        "fund_score": 72.0,
        "risk_penalty": 5.0,
        "classification": "High Conviction Bullish",
        "tech_features": {"rsi_14": 55.0, "vol_ratio": 1.1,
                          "ema_short": 150.0, "ema_long": 145.0, "ema_trend": 140.0},
        "fund_features": {"sector": "Technology", "sub_scores": {}, "sloan": 0.02},
        "risk_features": {"beta": 1.1},
        "risk_flags": [],
        "contributors": ["tech:rsi_14", "fund:growth"],
        "value_opportunity_score": 2.0,
        "pullback_quality": "healthy_pullback",
        "reduced_confidence": False,
        "deep_dive_path": "",
        "has_deep_dive": False,
    }


def _make_dd(ticker: str, html_path: str) -> dict:
    """Minimal deep_dive dict as produced by generate_deep_dive()."""
    return {
        "ticker": ticker,
        "_saved_path": html_path,
        "_saved_html": html_path,
        "html": "<html><body><h1>Report</h1></body></html>",
        "sections": {
            "technical": {"price": 150.0, "ema20": 148.0, "ema50": 145.0,
                          "ema200": 140.0, "rsi": 55.0},
            "execution": {"suggested_adv_pct": 0.5,
                          "expected_spread_pct": 0.0001,
                          "expected_slippage_pct": 0.0002},
            "checklist": {"items": ["Check RSI", "Confirm trend"]},
            "catalysts": {"news_proxy_active": False},
        },
    }


def _build_ctx(rows, deep_dive_map=None, tmp_path=None):
    return ReportContext(
        scan_date="Thursday, April 24 2026",
        regime="BULLISH",
        regime_color="#00c853",
        scoring_version="3.3.1",
        run_id="testrun01",
        rows=rows,
        deep_dive_map=deep_dive_map or {},
    )


# ── tests ─────────────────────────────────────────────────────────────────


def test_expand_report_button_present(tmp_path):
    """Email HTML must contain 'Expand Report' for each top-10 ticker with a deep dive."""
    rows = [_make_row("AAPL"), _make_row("MSFT")]
    fake_path = str(tmp_path / "AAPL_run01.html")
    (tmp_path / "AAPL_run01.html").write_text("<html/>")

    dd_map = {"AAPL": _make_dd("AAPL", fake_path)}

    cfg = {
        "detail_top_n": 10,
        "output_dir": str(tmp_path),
        "title": "Daily Equity Brief",
    }
    builder = ReportBuilder(cfg, scoring_version="3.3.1")
    ctx = _build_ctx(rows, dd_map)
    html = builder.build_html(ctx)

    assert "Expand Report" in html, "Missing 'Expand Report' button in email HTML"
    assert f"file://{fake_path}" in html, "Expand Report button missing file:// URI"


def test_no_details_tag_in_email(tmp_path):
    """Email HTML must NOT contain <details> tags (Gemini regression)."""
    rows = [_make_row("AAPL")]
    fake_path = str(tmp_path / "AAPL_run01.html")
    (tmp_path / "AAPL_run01.html").write_text("<html/>")

    dd_map = {"AAPL": _make_dd("AAPL", fake_path)}

    cfg = {
        "detail_top_n": 10,
        "output_dir": str(tmp_path),
        "title": "Daily Equity Brief",
    }
    builder = ReportBuilder(cfg, scoring_version="3.3.1")
    ctx = _build_ctx(rows, dd_map)
    html = builder.build_html(ctx)

    assert "<details" not in html.lower(), \
        "<details> tag found in email — embedded report must be removed"


def test_report_not_embedded_inline(tmp_path):
    """The full HTML report body must NOT be embedded inline in the email."""
    rows = [_make_row("GOOG")]
    fake_path = str(tmp_path / "GOOG_run01.html")
    sentinel = "SENTINEL_REPORT_BODY_CONTENT_XYZ"
    (tmp_path / "GOOG_run01.html").write_text(f"<html><body>{sentinel}</body></html>")

    dd = _make_dd("GOOG", fake_path)
    dd["html"] = f"<html><body>{sentinel}</body></html>"
    dd_map = {"GOOG": dd}

    cfg = {
        "detail_top_n": 10,
        "output_dir": str(tmp_path),
        "title": "Daily Equity Brief",
    }
    builder = ReportBuilder(cfg, scoring_version="3.3.1")
    ctx = _build_ctx(rows, dd_map)
    html = builder.build_html(ctx)

    assert sentinel not in html, \
        "Full report body content found embedded inline in the email"


def test_no_deep_dive_no_button(tmp_path):
    """Tickers without has_deep_dive must not render an Expand Report button."""
    rows = [_make_row("XYZ")]  # has_deep_dive=False, deep_dive_path=""

    cfg = {
        "detail_top_n": 10,
        "output_dir": str(tmp_path),
        "title": "Daily Equity Brief",
    }
    builder = ReportBuilder(cfg, scoring_version="3.3.1")
    ctx = _build_ctx(rows, {})
    html = builder.build_html(ctx)

    assert "Expand Report" not in html, \
        "Expand Report button rendered for ticker without deep dive"


def test_report_email_template_expand_button(tmp_path):
    """email_templates/report_email.py must render 'Expand Report' button."""
    from email_templates.report_email import generate_report_email

    html_file = tmp_path / "TSLA_run99.html"
    html_file.write_text("<html/>")

    meta = {
        "ticker": "TSLA",
        "report_id": "run99",
        "scoring_version": "3.3.1",
        "_saved_html": str(html_file),
    }
    result = generate_report_email(meta)

    assert "Expand Report" in result["html_body"], \
        "Missing 'Expand Report' button in report_email html_body"
    assert "Expand Report" in result["text_body"], \
        "Missing 'Expand Report' in report_email text_body"
