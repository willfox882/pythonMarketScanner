"""
dashboard/ticker_card.py — Render a ticker summary card with an optional deep dive button.

Usage:
    from dashboard.ticker_card import render_ticker_card
    html = render_ticker_card(ticker_data)

ticker_data keys (all optional except 'ticker'):
    ticker, final_score, classification, tech_score, fund_score,
    risk_penalty, contributors, deep_dive_path, has_deep_dive
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def render_ticker_card(ticker_data: Dict[str, Any]) -> str:
    """
    Return an HTML string for a single ticker summary card.

    When ticker_data["has_deep_dive"] is True, renders an "Open Deep Dive Report"
    button that links to ticker_data["deep_dive_path"] via a file:// URI.

    Args:
        ticker_data: Dict with scoring results for one ticker.

    Returns:
        HTML string for the card.
    """
    ticker      = str(ticker_data.get("ticker", "UNKNOWN"))
    score       = float(ticker_data.get("final_score", 0.0))
    cls_label   = str(ticker_data.get("classification", "—"))
    tech_s      = ticker_data.get("tech_score")
    fund_s      = ticker_data.get("fund_score")
    risk_p      = ticker_data.get("risk_penalty")
    contributors = list(ticker_data.get("contributors", []))
    has_dd      = bool(ticker_data.get("has_deep_dive", False))
    dd_path     = str(ticker_data.get("deep_dive_path", ""))

    score_str  = f"{score:.0f}"
    tech_str   = f"{float(tech_s):.0f}" if tech_s is not None else "—"
    fund_str   = f"{float(fund_s):.0f}" if fund_s is not None else "—"
    risk_str   = f"−{float(risk_p):.0f}" if risk_p is not None else "—"
    contribs   = ", ".join(contributors[:3]) if contributors else "—"

    deep_dive_btn = ""
    if has_dd and dd_path:
        # Validate the file exists before building the URI
        p = Path(dd_path)
        file_uri = p.resolve().as_uri() if p.exists() else f"file://{dd_path}"
        deep_dive_btn = (
            f'<div style="margin-top:10px;">'
            f'<a href="{file_uri}" '
            f'style="display:inline-block;padding:5px 16px;background:#1565c0;'
            f'color:#fff;border-radius:4px;text-decoration:none;'
            f'font-size:12px;font-weight:bold;" '
            f'onclick="if(window.open_report){{window.open_report(\'{dd_path}\');return false;}}">'
            f'Open Deep Dive Report</a>'
            f'</div>'
        )

    return f"""
<div style="background:#fff;border:1px solid #e0e6ed;border-radius:8px;
     padding:14px 18px;margin-bottom:12px;">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;">
    <div>
      <span style="font-size:18px;font-weight:800;color:#263238;">{ticker}</span>
      <span style="font-size:11px;color:#607d8b;margin-left:8px;">{cls_label}</span>
    </div>
    <div style="text-align:right;">
      <div style="font-size:11px;color:#78909c;">CONVICTION</div>
      <div style="font-size:22px;font-weight:800;color:#1565c0;">
        {score_str}<span style="font-size:12px;color:#78909c;">/100</span>
      </div>
    </div>
  </div>
  <div style="margin-top:8px;font-size:12px;color:#455a64;">
    Tech {tech_str} · Fund {fund_str} · Risk {risk_str}
    · Drivers: {contribs}
  </div>
  {deep_dive_btn}
</div>"""


def open_deep_dive(path: str) -> bool:
    """
    Open the deep dive HTML report for a ticker.

    Delegates to ui_extensions.report_viewer.open_report().

    Args:
        path: Absolute or relative path to the HTML report file.

    Returns:
        True if opened successfully, False otherwise.
    """
    from ui_extensions.report_viewer import open_report
    return open_report(path)

def render_ticker_card_dict(ticker_data: dict) -> dict:
    ticker = ticker_data.get("ticker", "UNKNOWN")
    price = ticker_data.get("price", 0.0)
    scores = ticker_data.get("scores", {})
    spec_score = scores.get("speculative", 0.0)
    return {
        "title": f"{ticker} Card",
        "subtitle": f"Price: ${price:.2f}",
        "speculative_score": round(spec_score, 2),
        "deep_dive_link": ticker_data.get("deep_dive_path", ""),
        "summary": f"{ticker} has a speculative score of {spec_score:.2f}."
    }
