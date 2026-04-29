"""
email_templates/report_email.py — Deterministic email body generator.

Usage:
    from email_templates.report_email import generate_report_email
    body = generate_report_email(report_meta)

Input: manifest dict from ui_extensions.report_request_api.request_deep_dive().
Output: {"subject": str, "html_body": str, "text_body": str}
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from reports.formatters import conviction_color, conviction_label


_CSS = """
<style>
body{font-family:Arial,sans-serif;background:#f5f5f5;color:#222;padding:0;margin:0}
.container{max-width:600px;margin:20px auto;background:#fff;border-radius:6px;
           padding:24px;box-shadow:0 2px 6px rgba(0,0,0,.12)}
.header{border-bottom:2px solid #eee;padding-bottom:12px;margin-bottom:20px}
.ticker{font-size:2em;font-weight:bold;color:#1a1a2e}
.label-chip{display:inline-block;padding:2px 12px;border-radius:4px;
            font-weight:bold;font-size:1.1em;margin-left:10px}
table{border-collapse:collapse;width:100%;margin-top:12px}
td{padding:6px 10px;border-bottom:1px solid #eee}
td:first-child{font-weight:600;color:#555;width:40%}
.cta{display:inline-block;margin-top:20px;padding:10px 22px;
     background:#1a1a2e;color:#fff;border-radius:4px;
     text-decoration:none;font-weight:bold}
.footer{margin-top:30px;padding-top:12px;border-top:1px solid #eee;
        font-size:0.75em;color:#999}
</style>
"""


def _conviction_chip(score: float) -> str:
    label = conviction_label(score)
    color = conviction_color(score)
    return (
        f'<span class="label-chip" style="background:{color};color:#000">'
        f'{label}</span>'
    )


def generate_report_email(
    report_meta:    Dict[str, Any],
    deep_dive_data: Optional[Dict[str, Any]] = None,
    base_url:       str = "",
) -> Dict[str, str]:
    """
    Generate a deterministic HTML + plain-text email body for a deep dive report.

    Args:
        report_meta:    Manifest dict from request_deep_dive()
                        (must have ticker, report_id, scoring_version).
        deep_dive_data: Optional full deep dive dict (adds conviction data to email).
        base_url:       Optional base URL prefix for the report link.

    Returns:
        {"subject": str, "html_body": str, "text_body": str}
    """
    import os
    import logging
    elog = logging.getLogger("email_templates.report_email")

    ticker        = str(report_meta.get("ticker",          "UNKNOWN"))
    report_id     = str(report_meta.get("report_id",        "unknown"))
    sv            = str(report_meta.get("scoring_version", "3.1.0"))
    generated_at  = str(report_meta.get("generated_at",    datetime.now(timezone.utc).isoformat()))

    score    = 50.0
    regime   = "UNKNOWN"
    tech_s   = None
    fund_s   = None
    risk_p   = None

    if deep_dive_data and "sections" in deep_dive_data:
        secs   = deep_dive_data["sections"]
        es     = secs.get("executive_summary", {})
        score  = float(es.get("smoothed_conviction", 50.0))
        regime = str(es.get("regime", "UNKNOWN"))
        td     = secs.get("top_drivers", {})
        tech_s = td.get("technical_score")
        fund_s = td.get("fundamental_score")
        risk_p = td.get("risk_penalty")

    label = conviction_label(score)
    chip  = _conviction_chip(score)

    # Build the view link
    # Prefer _saved_html if present from deep_dive.generate()
    html_path = report_meta.get("_saved_html") or report_meta.get("html_path", "")
    
    if html_path:
        # Normalize to absolute path
        html_path = os.path.abspath(html_path)
        if not os.path.exists(html_path):
            elog.warning(f"email_generator: ticker={ticker} report missing at {html_path}")
            # Still include the link but maybe it will be broken
    
    link = f"{base_url}/{report_id}.html" if base_url else html_path

    # Key metrics table rows
    rows = [("Conviction Score", f"{score:.1f} / 100"),
            ("Label",            label),
            ("Regime",           regime),
            ("Scoring Version",  sv)]
    if tech_s is not None: rows.append(("Technical Score",   f"{float(tech_s):.2f}"))
    if fund_s is not None: rows.append(("Fundamental Score", f"{float(fund_s):.2f}"))
    if risk_p is not None: rows.append(("Risk Penalty",      f"{float(risk_p):.2f} pts"))

    td_html = "\n".join(
        f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows
    )
    link_html = (f'<a class="cta" href="{link}">Expand Report</a>'
                 if link else "")

    html_body = f"""<!DOCTYPE html><html><head>{_CSS}</head><body>
<div class="container">
  <div class="header">
    <span class="ticker">{ticker}</span> {chip}
    <div style="color:#888;font-size:0.85em;margin-top:4px">
      Generated {generated_at[:19]} UTC
    </div>
  </div>
  <h3 style="margin:0 0 8px 0">Deep Dive Summary</h3>
  <table>{td_html}</table>
  {link_html}
  <div class="footer">
    report_id: {report_id} | scoring_version: {sv}<br/>
    FOR RESEARCH ONLY — NOT INVESTMENT ADVICE
  </div>
</div>
</body></html>"""

    # Plain text fallback
    text_rows = "\n".join(f"  {k}: {v}" for k, v in rows)
    text_body = (
        f"Deep Dive: {ticker} — {label}\n"
        f"Generated: {generated_at[:19]} UTC\n\n"
        f"{text_rows}\n\n"
        f"Report ID: {report_id}\n"
        f"Scoring Version: {sv}\n"
        + (f"Expand Report: {link}\n" if link else "")
        + "\nFOR RESEARCH ONLY — NOT INVESTMENT ADVICE"
    )

    subject = f"[EquityScanner] {ticker} Deep Dive — {label} ({score:.1f}/100)"

    return {"subject": subject, "html_body": html_body, "text_body": text_body}

def render_daily_email(results: list, template_vars: dict) -> str:
    html = f"<html><body><h1>Daily Swing Scanner Brief</h1><p>Date: {template_vars.get('date', 'Today')}</p>"
    html += "<table border='1'><tr>"
    
    columns = ["Ticker", "Price", "OptionsFlowScore", "EarningsScore", "InsiderScore", "SqueezeScore", "SpeculativeScore", "MacroRegime", "DeepDive"]
    for col in columns:
        html += f"<th>{col}</th>"
    html += "</tr>"
    
    for row in results:
        html += "<tr>"
        html += f"<td>{row.get('ticker', '')}</td>"
        html += f"<td>{row.get('price', '')}</td>"
        
        scores = row.get("scores", {})
        html += f"<td>{scores.get('options_flow', '')}</td>"
        html += f"<td>{scores.get('earnings', '')}</td>"
        html += f"<td>{scores.get('insider', '')}</td>"
        html += f"<td>{scores.get('squeeze', '')}</td>"
        html += f"<td>{scores.get('speculative', '')}</td>"
        
        html += f"<td>{row.get('macro_regime', '')}</td>"
        
        deep_dive = row.get("deep_dive_path")
        if deep_dive:
            html += f"<td><a href='file://{deep_dive}'>View</a></td>"
        else:
            html += "<td>-</td>"
            
        html += "</tr>"
        
    html += "</table></body></html>"
    return html
