"""Deterministic narrative templates and HTML report builder."""
from __future__ import annotations
import csv
import logging
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)


BUCKET_COLORS = {
    "High Conviction Bullish": "#00e676",
    "Bullish Setup": "#66bb6a",
    "Neutral Watchlist": "#ffc107",
    "Bearish Setup": "#ff7043",
    "High Risk / Avoid": "#ef5350",
}

REGIME_COLORS = {
    "BULLISH": "#00c853",
    "CAUTION": "#ff9800",
    "BEARISH": "#d50000",
    "UNKNOWN": "#888888",
}


# ───────────── narrative templates ─────────────

def _classify_valuation(fund_sub: dict) -> str:
    v = fund_sub.get("sector_value", 0.5)
    if v >= 0.66: return "cheap"
    if v <= 0.33: return "expensive"
    return "fair"


def _classify_growth(fund_sub: dict) -> str:
    g = fund_sub.get("growth", 0.5)
    if g >= 0.66: return "strong growth"
    if g <= 0.33: return "weak growth"
    return "modest growth"


def _classify_margins(fund_sub: dict) -> str:
    m = fund_sub.get("margin", 0.5)
    if m >= 0.66: return "high-quality"
    if m <= 0.33: return "thin"
    return "average"


def build_narrative(row: dict) -> dict:
    t = row["ticker"]
    cls = row["classification"]
    score = row["final_score"]
    tech = row["tech_features"]
    fund_sub = row["fund_features"].get("sub_scores", {})
    flags = row["risk_flags"]
    beta = row["risk_features"].get("beta")
    beta_txt = f"beta {beta:.2f}" if beta is not None else "beta n/a"

    lead = (f"Our model flags <b>{t}</b> as a <b>{cls}</b> "
            f"with a conviction score of <b>{score:.0f}</b>.")

    rsi = tech.get("rsi_14")
    vol_ratio = tech.get("vol_ratio", 0)
    ema_s = tech.get("ema_short")
    ema_s_txt = f"${ema_s:.2f}" if ema_s else "n/a"
    rsi_txt = f"{rsi:.1f}" if rsi is not None else "n/a"
    tech_line = (f"RSI {rsi_txt}, 20-EMA {ema_s_txt}, "
                 f"volume {vol_ratio:.1f}× 20d avg, {beta_txt} vs SPY.")

    val = _classify_valuation(fund_sub)
    grw = _classify_growth(fund_sub)
    mrg = _classify_margins(fund_sub)
    sector = row["fund_features"].get("sector") or "unclassified sector"
    fund_line = (f"Within {sector}, valuation appears {val} vs peers, "
                 f"with {grw} and {mrg} margins.")

    accrual_note = ""
    if row["fund_features"].get("sloan") is not None and row["fund_features"]["sloan"] > 0.10:
        accrual_note = " • Flagged: high accruals (Sloan)"
    if flags:
        risk_line = "Key risks: " + ", ".join(flags[:3]) + accrual_note + "."
    else:
        risk_line = "No material risk flags detected" + accrual_note + "."

    return {"lead": lead, "technical": tech_line, "fundamental": fund_line, "risk": risk_line}


# ───────────── HTML builder ─────────────

@dataclass
class ReportContext:
    scan_date: str
    regime: str
    regime_color: str
    scoring_version: str
    run_id: str
    rows: list
    stats: dict = field(default_factory=dict)
    data_quality: dict = field(default_factory=dict)
    title: str = "Daily Equity Brief"
    deep_dive_map: dict = field(default_factory=dict)  # ticker → generate_deep_dive() result


class ReportBuilder:
    """Builds an institutional-style HTML email report and optional CSV."""

    def __init__(self, cfg: dict, scoring_version: str):
        self.cfg = cfg
        self.scoring_version = scoring_version
        self.detail_top_n = int(cfg.get("detail_top_n", 10))
        self.output_dir = Path(cfg.get("output_dir", "reports"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── sections ──
    def _header(self, ctx: ReportContext) -> str:
        return f"""
        <div style="border-bottom:2px solid #0d47a1;padding:18px 0;margin-bottom:22px;">
          <div style="color:#0d47a1;font-size:24px;font-weight:800;letter-spacing:1px;">
            {ctx.title.upper()}
          </div>
          <div style="color:#546e7a;font-size:12px;margin-top:4px;">
            {ctx.scan_date} · scoring v{ctx.scoring_version} · run {ctx.run_id}
          </div>
        </div>
        """

    def _market_block(self, ctx: ReportContext) -> str:
        strong = sum(1 for r in ctx.rows if r["final_score"] >= 75)
        return f"""
        <div style="background:#f5f7fa;border:1px solid #e0e6ed;border-radius:8px;
             padding:14px 18px;margin-bottom:20px;
             display:flex;justify-content:space-between;align-items:center;">
          <div>
            <div style="color:#78909c;font-size:11px;text-transform:uppercase;letter-spacing:1px;">
              Market Regime (SPY 50-EMA)
            </div>
            <div style="color:{ctx.regime_color};font-size:22px;font-weight:800;margin-top:4px;">
              ● {ctx.regime}
            </div>
          </div>
          <div style="text-align:right;">
            <div style="color:#78909c;font-size:11px;">Universe</div>
            <div style="color:#263238;font-size:20px;font-weight:700;">
              {len(ctx.rows)} tickers · <span style="color:#00c853">{strong} strong</span>
            </div>
          </div>
        </div>
        """

    def _deep_dive_inline(self, dd: dict) -> str:
        """Render a compact deep dive summary for embedding in an email card."""
        secs = dd.get("sections", {})
        tech = secs.get("technical", {})
        exec_ = secs.get("execution", {})
        ckl  = secs.get("checklist", {})
        cat  = secs.get("catalysts", {})
        file_path = dd.get("_saved_path", "")

        # EMA trend line
        price = tech.get("price")
        e20   = tech.get("ema20")
        e50   = tech.get("ema50")
        e200  = tech.get("ema200")
        if all(x is not None for x in (price, e20, e50, e200)):
            if price > e20 > e50 > e200:
                ema_txt = "📈 Price above EMA 20/50/200 (uptrend)"
            elif price < e20 < e50 < e200:
                ema_txt = "📉 Price below EMA 20/50/200 (downtrend)"
            elif price > e200:
                ema_txt = "➡ Above 200-EMA (long-term support)"
            else:
                ema_txt = "⚠ Below 200-EMA"
        else:
            ema_txt = "EMA data unavailable"

        rsi = tech.get("rsi")
        rsi_txt = f"RSI {rsi:.0f}" if rsi is not None else "RSI n/a"
        if rsi is not None:
            if rsi < 35:   rsi_txt += " (oversold)"
            elif rsi > 65: rsi_txt += " (overbought)"
            else:          rsi_txt += " (neutral)"

        adv_pct   = exec_.get("suggested_adv_pct", 0.5)
        spread_bp = exec_.get("expected_spread_pct", 0.0) * 1e4
        slip_bp   = exec_.get("expected_slippage_pct", 0.0) * 1e4
        rt_cost   = (spread_bp + slip_bp) * 2
        exec_txt  = f"{adv_pct:.2f}% ADV · ~{rt_cost:.1f} bps round-trip"

        checklist_items = ckl.get("items", [])[:3]
        chk_html = "  ".join(f"<span>{item}</span>" for item in checklist_items) if checklist_items else ""

        news_flag = cat.get("news_proxy_active", False)
        news_txt  = " ⚠ Catalyst/news proxy active" if news_flag else ""

        expand_btn = ""
        if file_path:
            expand_btn = (
                f'<a href="file://{file_path}" '
                f'style="display:inline-block;margin-top:8px;padding:5px 14px;'
                f'background:#1565c0;color:#fff;border-radius:4px;'
                f'text-decoration:none;font-size:11px;font-weight:bold;">'
                f'Expand Report</a>'
            )

        return f"""
        <div style="margin-top:10px;padding:8px 12px;background:#e8f4fd;
             border-left:3px solid #1976d2;border-radius:4px;font-size:12px;">
          <div style="font-weight:800;color:#1565c0;margin-bottom:5px;">
            📊 DEEP DIVE{news_txt}
          </div>
          <table style="width:100%;font-size:11px;color:#37474f;">
            <tr>
              <td style="padding:1px 8px 1px 0;width:55%;">{ema_txt}</td>
              <td style="padding:1px 0;">{rsi_txt}</td>
            </tr>
            <tr>
              <td style="padding:1px 8px 1px 0;">⚡ Execution: {exec_txt}</td>
              <td style="padding:1px 0;"></td>
            </tr>
          </table>
          {f'<div style="margin-top:5px;color:#455a64;font-size:11px;">{chk_html}</div>' if chk_html else ""}
          {expand_btn}
        </div>"""

    def _detail_card(self, row: dict, deep_dive_data: Optional[dict] = None) -> str:
        narr = build_narrative(row)
        color = BUCKET_COLORS.get(row["classification"], "#607d8b")
        dd_html = self._deep_dive_inline(deep_dive_data) if deep_dive_data else ""
        return f"""
        <div style="background:#ffffff;border-left:4px solid {color};
             border:1px solid #e0e6ed;border-radius:8px;
             padding:14px 18px;margin-bottom:14px;">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;">
            <div>
              <span style="font-size:18px;font-weight:800;color:#263238;">{row['ticker']}</span>
              <span style="background:{color}22;color:{color};font-size:11px;font-weight:700;
                 padding:3px 8px;border-radius:12px;margin-left:8px;
                 border:1px solid {color}55;">{row['classification'].upper()}</span>
            </div>
            <div style="text-align:right;">
              <div style="font-size:11px;color:#78909c;">CONVICTION</div>
              <div style="font-size:22px;font-weight:800;color:{color};">
                {row['final_score']:.0f}<span style="font-size:12px;color:#78909c;">/100</span>
              </div>
            </div>
          </div>
          <div style="margin-top:10px;color:#37474f;font-size:13px;line-height:1.55;">
            {narr['lead']}<br>
            <span style="color:#455a64;"><b>Technical:</b> {narr['technical']}</span><br>
            <span style="color:#455a64;"><b>Fundamental:</b> {narr['fundamental']}</span><br>
            <span style="color:#b71c1c;"><b>Risks:</b> {narr['risk']}</span>
          </div>
          {dd_html}
          <div style="margin-top:8px;padding-top:8px;border-top:1px solid #eceff1;
               color:#78909c;font-size:11px;">
            Tech {row['tech_score']:.0f} · Fund {row['fund_score']:.0f} · Risk −{row['risk_penalty']:.0f}
            · Drivers: {', '.join(row['contributors']) if row['contributors'] else 'n/a'}
          </div>
        </div>
        """

    def _compact_table(self, rows: list) -> str:
        if not rows:
            return ""
        body = "".join(
            f"<tr>"
            f"<td style='padding:6px 10px;font-weight:700;'>{r['ticker']}</td>"
            f"<td style='padding:6px 10px;color:{BUCKET_COLORS.get(r['classification'],'#607d8b')};'>{r['classification']}</td>"
            f"<td style='padding:6px 10px;text-align:right;'>{r['final_score']:.0f}</td>"
            f"<td style='padding:6px 10px;text-align:right;'>{r['tech_score']:.0f}</td>"
            f"<td style='padding:6px 10px;text-align:right;'>{r['fund_score']:.0f}</td>"
            f"<td style='padding:6px 10px;text-align:right;color:#b71c1c;'>−{r['risk_penalty']:.0f}</td>"
            f"</tr>"
            for r in rows
        )
        return f"""
        <div style="margin-top:22px;">
          <div style="font-size:13px;font-weight:700;color:#263238;
               text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;">
            Full Coverage
          </div>
          <table style="width:100%;border-collapse:collapse;font-size:12px;
                 background:#fafbfc;border:1px solid #e0e6ed;border-radius:6px;">
            <thead>
              <tr style="background:#eceff1;color:#37474f;">
                <th style="padding:6px 10px;text-align:left;">Ticker</th>
                <th style="padding:6px 10px;text-align:left;">Classification</th>
                <th style="padding:6px 10px;text-align:right;">Final</th>
                <th style="padding:6px 10px;text-align:right;">Tech</th>
                <th style="padding:6px 10px;text-align:right;">Fund</th>
                <th style="padding:6px 10px;text-align:right;">Risk</th>
              </tr>
            </thead>
            <tbody>{body}</tbody>
          </table>
        </div>
        """

    def _risk_radar(self, rows: list) -> str:
        risky = [r for r in rows if r["risk_flags"]]
        risky.sort(key=lambda r: -r["risk_penalty"])
        if not risky:
            return ""
        items = "".join(
            f"<li style='margin:4px 0;color:#455a64;'>"
            f"<b>{r['ticker']}</b> — {', '.join(r['risk_flags'][:3])}</li>"
            for r in risky[:10]
        )
        return f"""
        <div style="margin-top:22px;background:#fff3e0;border:1px solid #ffe0b2;
             border-radius:8px;padding:12px 16px;">
          <div style="color:#e65100;font-weight:800;font-size:13px;letter-spacing:1px;
               text-transform:uppercase;margin-bottom:6px;">⚠ Risk Radar</div>
          <ul style="margin:0;padding-left:18px;font-size:12px;">{items}</ul>
        </div>
        """

    def _footer(self, ctx: ReportContext) -> str:
        dq = ctx.data_quality
        return f"""
        <div style="margin-top:28px;padding-top:14px;border-top:1px solid #eceff1;
             color:#78909c;font-size:11px;line-height:1.6;">
          Deterministic research engine — no LLM or paid services.<br>
          Coverage {dq.get('coverage', 0)}/{dq.get('universe', 0)} · reduced confidence {dq.get('reduced', 0)}
          · cache hits {dq.get('cache_hits', 0)}, misses {dq.get('cache_misses', 0)} · runtime {ctx.stats.get('runtime_s', 0):.1f}s.<br>
          Scoring v{ctx.scoring_version}. Not financial advice.
        </div>
        """

    # ── main ──
    def build_html(self, ctx: ReportContext) -> str:
        ranked = sorted(ctx.rows, key=lambda r: -r["final_score"])
        top = ranked[: self.detail_top_n]
        rest = ranked[self.detail_top_n:]

        def group(cls_name):
            return [r for r in top if r["classification"] == cls_name]

        sections_html = ""
        for name in ["High Conviction Bullish", "Bullish Setup",
                     "Neutral Watchlist", "Bearish Setup", "High Risk / Avoid"]:
            bucket = group(name)
            if not bucket:
                continue
            color = BUCKET_COLORS[name]
            cards = "".join(
                self._detail_card(r, ctx.deep_dive_map.get(r["ticker"]))
                for r in bucket
            )
            sections_html += f"""
            <div style="margin-top:22px;">
              <div style="color:{color};font-size:13px;font-weight:800;letter-spacing:1px;
                   text-transform:uppercase;margin-bottom:8px;border-bottom:1px solid {color}33;
                   padding-bottom:4px;">{name} ({len(bucket)})</div>
              {cards}
            </div>
            """

        html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"></head>
<body style="margin:0;padding:0;background:#eceff1;
       font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Arial,sans-serif;color:#263238;">
<div style="max-width:720px;margin:0 auto;padding:22px 18px;background:#ffffff;">
  {self._header(ctx)}
  {self._market_block(ctx)}
  {sections_html}
  {self._risk_radar(ranked)}
  {self._compact_table(rest)}
  {self._footer(ctx)}
</div></body></html>"""
        return html

    # ── csv ──
    def write_csv(self, ctx: ReportContext, path: Path) -> None:
        fieldnames = ["ticker", "classification", "final_score", "tech_score",
                      "fund_score", "risk_penalty", "sector", "beta",
                      "rsi_14", "ann_vol", "risk_flags", "contributors"]
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in sorted(ctx.rows, key=lambda r: -r["final_score"]):
                w.writerow({
                    "ticker": r["ticker"],
                    "classification": r["classification"],
                    "final_score": f"{r['final_score']:.2f}",
                    "tech_score": f"{r['tech_score']:.2f}",
                    "fund_score": f"{r['fund_score']:.2f}",
                    "risk_penalty": f"{r['risk_penalty']:.2f}",
                    "sector": r["fund_features"].get("sector", ""),
                    "beta": r["risk_features"].get("beta", ""),
                    "rsi_14": r["tech_features"].get("rsi_14", ""),
                    "ann_vol": r["tech_features"].get("ann_vol", ""),
                    "risk_flags": "; ".join(r["risk_flags"]),
                    "contributors": "; ".join(r["contributors"]),
                })

    def write_html_atomic(self, ctx: ReportContext, html: str) -> Path:
        final_path = self.output_dir / f"report_{ctx.scan_date.replace(' ', '_').replace(',', '')}.html"
        fd, tmp = tempfile.mkstemp(prefix="report_", suffix=".html", dir=str(self.output_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(html)
            os.replace(tmp, final_path)
        except Exception:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
        return final_path
