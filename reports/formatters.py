"""
reports/formatters.py — Deterministic HTML helpers, chart builders, and narrative snippets.

All functions are pure (no I/O, no randomness).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


# ── Conviction label ──────────────────────────────────────────────────

def conviction_label(score: float) -> str:
    """
    Map a conviction score (0–100) to a human-readable label.

    Thresholds match classification.py:
      >= 75 → Strong Buy
      >= 60 → Buy
      >= 45 → Watch
      >= 30 → Sell
      <  30 → Avoid
    """
    if score >= 75:
        return "Strong Buy"
    if score >= 60:
        return "Buy"
    if score >= 45:
        return "Watch"
    if score >= 30:
        return "Sell"
    return "Avoid"


def conviction_color(score: float) -> str:
    """CSS colour matching conviction label."""
    label = conviction_label(score)
    return {
        "Strong Buy": "#00e676",
        "Buy":        "#69f0ae",
        "Watch":      "#ffd740",
        "Sell":       "#ff6d00",
        "Avoid":      "#ff1744",
    }.get(label, "#ffffff")


# ── HTML primitives ───────────────────────────────────────────────────

def html_section(title: str, body: str, level: int = 2) -> str:
    """Wrap body in a titled section div."""
    tag = f"h{level}"
    return (
        f'<div class="section">'
        f'<{tag} class="section-title">{title}</{tag}>'
        f'{body}'
        f'</div>'
    )


def html_kv_table(rows: List[Tuple[str, Any]], title: str = "") -> str:
    """Render a two-column key-value HTML table."""
    hdr = f"<p><strong>{title}</strong></p>" if title else ""
    cells = "".join(
        f"<tr><td class='kv-key'>{k}</td><td class='kv-val'>{v}</td></tr>"
        for k, v in rows
    )
    return f"{hdr}<table class='kv-table'>{cells}</table>"


def html_bar(value: float, max_val: float = 100.0, width_px: int = 200,
             color: str = "#69f0ae") -> str:
    """Inline SVG horizontal bar chart (deterministic, no external deps)."""
    pct  = max(0.0, min(1.0, value / max(max_val, 1e-9)))
    fill = int(pct * width_px)
    return (
        f'<svg width="{width_px}" height="14" style="vertical-align:middle">'
        f'<rect x="0" y="2" width="{width_px}" height="10" fill="#333"/>'
        f'<rect x="0" y="2" width="{fill}" height="10" fill="{color}"/>'
        f'</svg> {value:.1f}'
    )


def html_mini_sparkline(values: List[float], width: int = 120, height: int = 30,
                        color: str = "#69f0ae") -> str:
    """Inline SVG sparkline from a list of values."""
    if len(values) < 2:
        return ""
    lo, hi = min(values), max(values)
    span   = (hi - lo) or 1.0
    n      = len(values)
    pts    = " ".join(
        f"{int((i / (n - 1)) * width)},{int(height - ((v - lo) / span) * height)}"
        for i, v in enumerate(values)
    )
    return (
        f'<svg width="{width}" height="{height}" style="vertical-align:middle">'
        f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.5"/>'
        f'</svg>'
    )


# ── Narrative snippets (deterministic rule-based text) ────────────────

def narrative_executive_summary(data: Dict[str, Any]) -> str:
    """Generate executive summary narrative from conviction data."""
    score  = float(data.get("smoothed_conviction", 50.0))
    label  = conviction_label(score)
    regime = str(data.get("regime", "UNKNOWN"))
    alpha  = float(data.get("alpha_used", 0.35))
    lines  = [f"Conviction score {score:.1f} → <strong>{label}</strong>.",
              f"Regime: {regime}. Smoothing alpha: {alpha:.3f}."]
    if score >= 75:
        lines.append("Model has high confidence; monitor for catalyst confirmation.")
    elif score >= 60:
        lines.append("Constructive setup; size per execution guidelines.")
    elif score >= 45:
        lines.append("Mixed signals; reduce size or wait for better entry.")
    else:
        lines.append("Unfavourable risk/reward; avoid new positions.")
    return " ".join(lines)


def narrative_technical(data: Dict[str, Any]) -> str:
    """Generate technical-analysis narrative."""
    rsi    = data.get("rsi", None)
    ema20  = data.get("ema20")
    ema50  = data.get("ema50")
    ema200 = data.get("ema200")
    price  = data.get("price")
    parts  = []
    if rsi is not None:
        if rsi < 35:
            parts.append(f"RSI {rsi:.0f} is oversold — potential mean-reversion.")
        elif rsi > 65:
            parts.append(f"RSI {rsi:.0f} is overbought — risk of short-term reversal.")
        else:
            parts.append(f"RSI {rsi:.0f} is neutral.")
    if all(x is not None for x in (price, ema20, ema50, ema200)):
        if price > ema20 > ema50 > ema200:
            parts.append("Price above all major EMAs — strong uptrend.")
        elif price < ema20 < ema50 < ema200:
            parts.append("Price below all major EMAs — downtrend intact.")
        elif price > ema200:
            parts.append("Price above 200-EMA long-term support.")
    return " ".join(parts) if parts else "Insufficient data for technical narrative."


def narrative_risk(data: Dict[str, Any]) -> str:
    """Generate risk-profile narrative."""
    penalty = float(data.get("risk_penalty", 0.0))
    flags   = data.get("risk_flags", [])
    if penalty < 5:
        txt = "Risk profile is clean."
    elif penalty < 15:
        txt = f"Moderate risk penalty ({penalty:.1f} pts)."
    else:
        txt = f"Elevated risk penalty ({penalty:.1f} pts) — reduce size."
    if flags:
        txt += f" Active flags: {', '.join(flags[:3])}."
    return txt


def narrative_execution(data: Dict[str, Any]) -> str:
    """Generate execution-considerations narrative."""
    adv_pct  = float(data.get("suggested_adv_pct", 0.5))
    spread   = float(data.get("expected_spread_pct", 0.05))
    slippage = float(data.get("expected_slippage_pct", 0.05))
    total    = spread + slippage
    return (
        f"Suggested order size: {adv_pct:.2f}% of ADV. "
        f"Estimated round-trip cost: {total*2*100:.2f} bps "
        f"(spread {spread*100:.2f} + slippage {slippage*100:.2f} bps one-way)."
    )


def narrative_checklist(data: Dict[str, Any]) -> List[str]:
    """Return a deterministic actionable checklist based on conviction data."""
    score  = float(data.get("smoothed_conviction", 50.0))
    regime = str(data.get("regime", "UNKNOWN"))
    label  = conviction_label(score)
    items  = []

    items.append(f"Conviction label: {label}")
    items.append(f"Regime: {regime}")

    if score >= 60:
        items.append("✓ Enter/add at current price per execution guidelines")
        items.append("✓ Set stop-loss at prior support")
        items.append("✓ Set profit target at resistance or 1.5× risk")
    elif score >= 45:
        items.append("◦ Wait for conviction > 60 before adding")
        items.append("◦ Reduce position if held; do not add")
    else:
        items.append("✗ Exit or avoid position")
        items.append("✗ Re-evaluate after next scoring run")

    if regime in ("BEARISH",):
        items.append("⚠ Bearish regime — reduce overall exposure")

    return items


# ── Full HTML report builder ──────────────────────────────────────────

_CSS = """
<style>
body{background:#1a1a2e;color:#e0e0e0;font-family:monospace,sans-serif;padding:24px}
h1{color:#e0e0e0;border-bottom:2px solid #333;padding-bottom:8px}
h2.section-title{color:#69f0ae;margin-top:24px;margin-bottom:4px}
.section{border-left:3px solid #333;padding-left:12px;margin-bottom:20px}
.kv-table{border-collapse:collapse;width:100%;margin-top:8px}
.kv-key{color:#90caf9;padding:4px 12px 4px 0;white-space:nowrap}
.kv-val{padding:4px 0;word-break:break-all}
.label-chip{display:inline-block;padding:2px 10px;border-radius:4px;
            font-weight:bold;font-size:1.1em}
ul.checklist{list-style:none;padding-left:0}
ul.checklist li{padding:2px 0}
.footer{margin-top:40px;border-top:1px solid #333;padding-top:8px;
        color:#555;font-size:0.8em}
</style>
"""


def build_html_report(sections: Dict[str, str], ticker: str,
                      run_id: str, scoring_version: str) -> str:
    """
    Assemble a full HTML deep-dive report from pre-rendered section strings.

    Args:
        sections:        {section_name: html_string}
        ticker:          Ticker symbol.
        run_id:          Unique run identifier.
        scoring_version: SCORING_VERSION string.

    Returns:
        Complete HTML document string.
    """
    body = "\n".join(sections.values())
    footer = (
        f'<div class="footer">run_id: {run_id} | '
        f'scoring_version: {scoring_version} | '
        f'FOR RESEARCH ONLY — NOT INVESTMENT ADVICE</div>'
    )
    return (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>Deep Dive — {ticker}</title>{_CSS}</head>"
        f"<body><h1>Deep Dive: {ticker}</h1>{body}{footer}</body></html>"
    )
