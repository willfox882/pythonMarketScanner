"""
reports/deep_dive.py — Deterministic deep dive report generator.

Public API:
    generate_deep_dive(ticker, context) -> Dict

The returned dict contains all section dicts plus an "html" key with the
rendered HTML document.  Both are also written to reports/snapshots/ if
`output_dir` is provided in `context`.

Context dict keys (all optional; defaults used when missing):
    ticker, smoothed_conviction, raw_conviction, alpha_used,
    technical_score, fundamental_score, risk_penalty,
    value_opportunity_score, top_contributors, pullback_quality,
    regime, regime_score, data_quality, history_df (pd.DataFrame),
    price, rsi, ema20, ema50, ema200, macd_hist, volume_zscore,
    breakout_distance, peer_tickers, peer_scores, risk_flags,
    run_id, scoring_version, output_dir.
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from reports.formatters import (
    build_html_report,
    conviction_color,
    conviction_label,
    html_bar,
    html_kv_table,
    html_mini_sparkline,
    html_section,
    narrative_checklist,
    narrative_execution,
    narrative_executive_summary,
    narrative_risk,
    narrative_technical,
)
from swing_pkg.versioning import SCORING_VERSION

# Execution model constants (same defaults as backtest/execution_model.py)
_BASE_SPREAD  = 0.0001
_K            = 0.1
_IMPACT_COEFF = 0.5
_DEFAULT_ADV  = 1_000_000.0
_DEFAULT_VOL  = 0.25


# ── Internal helpers ──────────────────────────────────────────────────

def _safe_get(ctx: Dict, key: str, default: Any = None) -> Any:
    val = ctx.get(key, default)
    return default if val is None else val


def _compute_execution_estimates(adv: float, volatility: float) -> Dict[str, float]:
    """Compute expected spread and slippage given ADV and volatility."""
    safe_adv  = max(adv, 1.0)
    order_pct = 0.005   # 0.5% of ADV as reference order
    order_sz  = safe_adv * order_pct
    spread    = _BASE_SPREAD + _K / math.sqrt(safe_adv)
    slippage  = _IMPACT_COEFF * (order_sz / safe_adv) ** 0.6 * volatility
    return {
        "expected_spread_pct":   round(spread / 2, 8),
        "expected_slippage_pct": round(slippage,   8),
        "suggested_adv_pct":     round(order_pct * 100, 2),  # as percentage
        "reference_adv":         round(adv, 0),
    }


def _price_history_metrics(history_df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Extract technical metrics from a price history DataFrame."""
    if history_df is None or history_df.empty:
        return {}

    close = history_df["Close"].dropna() if "Close" in history_df.columns else pd.Series(dtype=float)
    if close.empty:
        return {}

    metrics: Dict[str, Any] = {"price": round(float(close.iloc[-1]), 4)}

    # EMAs
    for window, key in ((20, "ema20"), (50, "ema50"), (200, "ema200")):
        if len(close) >= window:
            metrics[key] = round(float(close.ewm(span=window, adjust=False).mean().iloc[-1]), 4)

    # RSI (14-period)
    if len(close) >= 15:
        delta  = close.diff()
        gain   = delta.clip(lower=0.0).rolling(14).mean()
        loss   = (-delta.clip(upper=0.0)).rolling(14).mean()
        rs     = gain / loss.replace(0.0, 1e-9)
        rsi    = 100.0 - 100.0 / (1.0 + rs)
        metrics["rsi"] = round(float(rsi.iloc[-1]), 2)

    # MACD histogram (12/26/9)
    if len(close) >= 35:
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd  = ema12 - ema26
        sig   = macd.ewm(span=9,  adjust=False).mean()
        metrics["macd_hist"] = round(float((macd - sig).iloc[-1]), 4)

    # Volume zscore (if Volume column present)
    if "Volume" in history_df.columns:
        vol = history_df["Volume"].dropna()
        if len(vol) >= 20:
            mu  = float(vol.rolling(20).mean().iloc[-1])
            std = float(vol.rolling(20).std().iloc[-1])
            if std > 0:
                metrics["volume_zscore"] = round((float(vol.iloc[-1]) - mu) / std, 3)

    # Breakout distance: % above 20-day high
    if len(close) >= 20:
        high20 = float(close.rolling(20).max().iloc[-1])
        metrics["breakout_distance_pct"] = round(
            (float(close.iloc[-1]) / high20 - 1.0) * 100, 2
        )

    # Sparkline (last 20 closes)
    spark_vals = list(close.tail(20).values)
    metrics["_sparkline_values"] = [round(float(v), 4) for v in spark_vals]

    return metrics


# ── Section builders ──────────────────────────────────────────────────

def _build_executive_summary(ctx: Dict, tech_metrics: Dict) -> Dict[str, Any]:
    score   = float(_safe_get(ctx, "smoothed_conviction", 50.0))
    raw     = float(_safe_get(ctx, "raw_conviction",      score))
    alpha   = float(_safe_get(ctx, "alpha_used",          0.35))
    regime  = str(_safe_get(ctx, "regime", "UNKNOWN"))
    label   = conviction_label(score)
    color   = conviction_color(score)
    return {
        "label":               label,
        "color":               color,
        "smoothed_conviction": score,
        "raw_conviction":      raw,
        "alpha_used":          alpha,
        "regime":              regime,
        "narrative":           narrative_executive_summary(dict(**ctx, **tech_metrics)),
    }


def _build_top_drivers(ctx: Dict) -> Dict[str, Any]:
    tech_s  = float(_safe_get(ctx, "technical_score",         50.0))
    fund_s  = float(_safe_get(ctx, "fundamental_score",       50.0))
    risk_p  = float(_safe_get(ctx, "risk_penalty",             0.0))
    vo_s    = float(_safe_get(ctx, "value_opportunity_score",  0.0))
    contribs = list(_safe_get(ctx, "top_contributors",        []))

    total  = tech_s + fund_s + max(vo_s, 0.0)
    total  = max(total, 1.0)
    return {
        "technical_score":         round(tech_s, 2),
        "fundamental_score":       round(fund_s, 2),
        "risk_penalty":            round(risk_p, 2),
        "value_opportunity_score": round(vo_s,   2),
        "technical_pct":           round(tech_s  / total * 100, 1),
        "fundamental_pct":         round(fund_s  / total * 100, 1),
        "vo_pct":                  round(vo_s    / total * 100, 1),
        "top_contributors":        contribs[:3],
    }


def _build_data_quality(ctx: Dict) -> Dict[str, Any]:
    quality = float(_safe_get(ctx, "data_quality", 1.0))
    return {
        "overall_quality":  round(quality, 4),
        "quality_label":    "Good" if quality >= 0.9 else ("Fair" if quality >= 0.8 else "Poor"),
        "passes_threshold": quality >= 0.8,
        "timestamp":        datetime.now(timezone.utc).isoformat(),
    }


def _build_fundamental(ctx: Dict) -> Dict[str, Any]:
    peer_tickers = list(_safe_get(ctx, "peer_tickers", []))
    peer_scores  = dict(_safe_get(ctx, "peer_scores",  {}))
    fund_s       = float(_safe_get(ctx, "fundamental_score", 50.0))
    info         = dict(_safe_get(ctx, "info", {}))

    pe   = info.get("trailingPE") or info.get("pe")
    peg  = info.get("pegRatio")  or info.get("peg")
    rev_growth = info.get("revenueGrowth")
    margins    = info.get("profitMargins")

    rows = [("Fundamental Score", round(fund_s, 2)),
            ("Peer Group Size",   len(peer_tickers))]
    if pe       is not None: rows.append(("P/E (trailing)", round(float(pe),  2)))
    if peg      is not None: rows.append(("PEG Ratio",      round(float(peg), 3)))
    if rev_growth is not None:
        rows.append(("Revenue Growth (1Y)", f"{float(rev_growth)*100:.1f}%"))
    if margins  is not None:
        rows.append(("Profit Margin",       f"{float(margins)*100:.1f}%"))

    peer_rank = None
    if peer_scores:
        sorted_scores = sorted(peer_scores.values(), reverse=True)
        rank = next((i + 1 for i, s in enumerate(sorted_scores)
                     if s <= fund_s), len(sorted_scores) + 1)
        peer_rank = f"{rank}/{len(sorted_scores)+1}"

    return {
        "fundamental_score": round(fund_s, 2),
        "peer_tickers":      peer_tickers,
        "peer_rank":         peer_rank,
        "metrics_rows":      rows,
    }


def _build_technical(ctx: Dict, tech_metrics: Dict) -> Dict[str, Any]:
    merged = dict(**tech_metrics)
    merged.update({k: ctx[k] for k in ("rsi", "ema20", "ema50", "ema200",
                                        "macd_hist", "volume_zscore", "breakout_distance_pct")
                   if k in ctx})
    return {
        "technical_score":       float(_safe_get(ctx, "technical_score", 50.0)),
        "price":                 merged.get("price"),
        "ema20":                 merged.get("ema20"),
        "ema50":                 merged.get("ema50"),
        "ema200":                merged.get("ema200"),
        "rsi":                   merged.get("rsi"),
        "macd_hist":             merged.get("macd_hist"),
        "volume_zscore":         merged.get("volume_zscore"),
        "breakout_distance_pct": merged.get("breakout_distance_pct"),
        "sparkline_values":      merged.get("_sparkline_values", []),
        "narrative":             narrative_technical(merged),
    }


def _build_risk_profile(ctx: Dict) -> Dict[str, Any]:
    return {
        "risk_penalty":  float(_safe_get(ctx, "risk_penalty",  0.0)),
        "risk_flags":    list(_safe_get(ctx, "risk_flags",     [])),
        "pullback_quality": str(_safe_get(ctx, "pullback_quality", "")),
        "regime_score":  float(_safe_get(ctx, "regime_score",  0.0)),
        "narrative":     narrative_risk(ctx),
    }


def _build_execution(ctx: Dict) -> Dict[str, Any]:
    info    = dict(_safe_get(ctx, "info", {}))
    adv     = float(info.get("averageVolume", _DEFAULT_ADV) or _DEFAULT_ADV)
    vol     = float(_safe_get(ctx, "volatility", _DEFAULT_VOL))
    est     = _compute_execution_estimates(adv, vol)
    est["narrative"] = narrative_execution(est)
    return est


def _build_catalysts(ctx: Dict) -> Dict[str, Any]:
    """News / catalyst proxy using abnormal option volume heuristic."""
    volume_zscore   = _safe_get(ctx, "volume_zscore", 0.0) or 0.0
    news_proxy_flag = float(volume_zscore) > 3.0
    regime_score    = float(_safe_get(ctx, "regime_score", 0.0))
    sector_move     = abs(regime_score) > 0.5   # strong regime signal as sector proxy
    return {
        "volume_zscore":       round(float(volume_zscore), 3),
        "abnormal_volume":     news_proxy_flag,
        "sector_move_proxy":   sector_move,
        "news_proxy_active":   news_proxy_flag or sector_move,
        "note": (
            "Abnormal option-volume heuristic or sector-move proxy detected."
            if (news_proxy_flag or sector_move)
            else "No abnormal catalyst proxy detected."
        ),
    }


def _build_checklist(ctx: Dict) -> Dict[str, Any]:
    items = narrative_checklist(ctx)
    return {"items": items, "n_items": len(items)}


def _build_appendix(ctx: Dict, ticker: str, run_id: str, sv: str) -> Dict[str, Any]:
    return {
        "ticker":          ticker,
        "run_id":          run_id,
        "scoring_version": sv,
        "report_date":     date.today().isoformat(),
        "peer_tickers":    list(_safe_get(ctx, "peer_tickers", [])),
        "raw_exposures": {
            "technical_score":   _safe_get(ctx, "technical_score", None),
            "fundamental_score": _safe_get(ctx, "fundamental_score", None),
            "risk_penalty":      _safe_get(ctx, "risk_penalty", None),
            "vo_score":          _safe_get(ctx, "value_opportunity_score", None),
            "alpha_used":        _safe_get(ctx, "alpha_used", None),
        },
    }


# ── HTML renderers ────────────────────────────────────────────────────

def _html_executive_summary(sec: Dict) -> str:
    color = sec["color"]
    label = sec["label"]
    score = sec["smoothed_conviction"]
    chip  = (f'<span class="label-chip" style="background:{color};color:#000">'
             f'{label}</span>')
    rows  = [("Conviction", f"{score:.1f} / 100"),
             ("Raw Conviction", f"{sec['raw_conviction']:.1f}"),
             ("Smoothing Alpha", f"{sec['alpha_used']:.4f}"),
             ("Regime", sec["regime"])]
    table = html_kv_table(rows)
    bar   = html_bar(score, 100.0, color=color)
    return html_section("Executive Summary",
                        f"{chip}<br/>{bar}<br/>{table}<p>{sec['narrative']}</p>")


def _html_top_drivers(sec: Dict) -> str:
    rows = [
        ("Technical Score",    f"{sec['technical_score']:.2f} ({sec['technical_pct']:.0f}%)"),
        ("Fundamental Score",  f"{sec['fundamental_score']:.2f} ({sec['fundamental_pct']:.0f}%)"),
        ("Risk Penalty (−)",   f"{sec['risk_penalty']:.2f}"),
        ("Value Opportunity",  f"{sec['value_opportunity_score']:.2f} ({sec['vo_pct']:.0f}%)"),
        ("Top Contributors",   ", ".join(sec["top_contributors"]) or "—"),
    ]
    bars = (
        html_bar(sec["technical_pct"],   100, color="#69f0ae")
        + " Tech<br/>"
        + html_bar(sec["fundamental_pct"], 100, color="#90caf9")
        + " Fund"
    )
    return html_section("Top 3 Drivers", html_kv_table(rows) + "<br/>" + bars)


def _html_data_quality(sec: Dict) -> str:
    q     = sec["overall_quality"]
    color = "#00e676" if sec["passes_threshold"] else "#ff1744"
    rows  = [("Overall Quality", f"{q:.0%}"),
             ("Status",          sec["quality_label"]),
             ("Passes Threshold (≥80%)", "✓" if sec["passes_threshold"] else "✗")]
    bar   = html_bar(q * 100, 100.0, color=color)
    return html_section("Data Quality Snapshot",
                        html_kv_table(rows) + "<br/>" + bar)


def _html_fundamental(sec: Dict) -> str:
    extra = f"<p>Peer rank: {sec['peer_rank']}</p>" if sec.get("peer_rank") else ""
    tickers_str = ", ".join(sec["peer_tickers"]) if sec["peer_tickers"] else "None"
    extra += f"<p>Peer group: {tickers_str}</p>"
    return html_section("Fundamental Analysis",
                        html_kv_table(sec["metrics_rows"]) + extra)


def _html_technical(sec: Dict) -> str:
    rows = []
    for k, label in (("price", "Price"), ("ema20", "EMA 20"), ("ema50", "EMA 50"),
                      ("ema200", "EMA 200"), ("rsi", "RSI"), ("macd_hist", "MACD Hist"),
                      ("volume_zscore", "Volume Z-score"),
                      ("breakout_distance_pct", "Breakout Distance %")):
        v = sec.get(k)
        if v is not None:
            rows.append((label, f"{v:.2f}"))
    spark = ""
    if sec.get("sparkline_values"):
        spark = "<br/>" + html_mini_sparkline(sec["sparkline_values"])
    return html_section("Technical Analysis",
                        html_kv_table(rows) + spark + f"<p>{sec['narrative']}</p>")


def _html_risk(sec: Dict) -> str:
    rows = [("Risk Penalty", f"{sec['risk_penalty']:.2f} pts"),
            ("Flags", ", ".join(sec["risk_flags"]) or "None"),
            ("Pullback Quality", sec["pullback_quality"] or "—"),
            ("Regime Score", f"{sec['regime_score']:.4f}")]
    return html_section("Risk Profile",
                        html_kv_table(rows) + f"<p>{sec['narrative']}</p>")


def _html_execution(sec: Dict) -> str:
    rows = [("Suggested Order Size",   f"{sec['suggested_adv_pct']:.2f}% of ADV"),
            ("Expected Spread (one-way)",    f"{sec['expected_spread_pct']*1e4:.2f} bps"),
            ("Expected Slippage (one-way)",  f"{sec['expected_slippage_pct']*1e4:.2f} bps")]
    return html_section("Execution Considerations",
                        html_kv_table(rows) + f"<p>{sec['narrative']}</p>")


def _html_catalysts(sec: Dict) -> str:
    rows = [("Volume Z-score",     f"{sec['volume_zscore']:.2f}"),
            ("Abnormal Volume",    "⚠ Yes" if sec["abnormal_volume"] else "No"),
            ("Sector Move Proxy",  "⚠ Yes" if sec["sector_move_proxy"] else "No"),
            ("News Proxy Active",  "⚠ Yes" if sec["news_proxy_active"] else "No")]
    return html_section("Catalysts & News Proxy",
                        html_kv_table(rows) + f"<p>{sec['note']}</p>")


def _html_checklist(sec: Dict) -> str:
    items_html = "\n".join(f"<li>{item}</li>" for item in sec["items"])
    return html_section("Actionable Checklist",
                        f'<ul class="checklist">{items_html}</ul>')


def _html_appendix(sec: Dict) -> str:
    rows = [(k, str(v)) for k, v in sec["raw_exposures"].items() if v is not None]
    rows += [("Scoring Version", sec["scoring_version"]),
             ("Report Date",     sec["report_date"]),
             ("Run ID",          sec["run_id"])]
    peer_str = ", ".join(sec["peer_tickers"]) if sec["peer_tickers"] else "—"
    return html_section("Appendix",
                        html_kv_table(rows) + f"<p>Peer list: {peer_str}</p>",
                        level=3)


# ── Public API ────────────────────────────────────────────────────────

def generate_memo(ticker: str, context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Produce a deterministic HTML memo and return summary metadata.
    
    Sections: Thesis, Fundamentals, Technicals, Risk Scenarios, 
              Execution Plan, Checklist.
    Verdict: Buy/Hold/Sell/Watch based on numeric thresholds.
    """
    # Reuse the full report generation logic
    report = generate_deep_dive(ticker, context)
    
    score = float(_safe_get(context, "smoothed_conviction", 50.0))
    if score >= 70:
        verdict = "Buy"
    elif score >= 50:
        verdict = "Watch"
    elif score >= 30:
        verdict = "Hold"
    else:
        verdict = "Sell"
    
    context_summary = {
        "ticker": ticker,
        "score": round(score, 2),
        "verdict": verdict,
        "technical_score": round(float(_safe_get(context, "technical_score", 50.0)), 2),
        "fundamental_score": round(float(_safe_get(context, "fundamental_score", 50.0)), 2),
        "risk_penalty": round(float(_safe_get(context, "risk_penalty", 0.0)), 2),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }
    
    return {
        "html_path": report.get("_saved_html"),
        "json": context_summary,
        "verdict": verdict
    }


def generate_deep_dive(
    ticker:  str,
    context: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Generate a deterministic deep dive report for a ticker.

    All sections are computed from the provided context dict without any
    LLM calls or external API requests.  The same inputs always produce
    the same outputs.

    Args:
        ticker:  Ticker symbol.
        context: Dict with pre-computed engine outputs (see module docstring).

    Returns:
        Report dict with keys: ticker, run_id, scoring_version, sections
        (executive_summary, top_drivers, data_quality, fundamental,
        technical, risk_profile, execution, catalysts, checklist,
        appendix), html (full HTML string), generated_at.
    """
    run_id  = str(_safe_get(context, "run_id",          "unknown"))
    sv      = str(_safe_get(context, "scoring_version", SCORING_VERSION))
    history_df = _safe_get(context, "history_df", None)

    tech_metrics = _price_history_metrics(history_df)

    sections = {
        "executive_summary": _build_executive_summary(context, tech_metrics),
        "top_drivers":       _build_top_drivers(context),
        "data_quality":      _build_data_quality(context),
        "fundamental":       _build_fundamental(context),
        "technical":         _build_technical(context, tech_metrics),
        "risk_profile":      _build_risk_profile(context),
        "execution":         _build_execution(context),
        "catalysts":         _build_catalysts(context),
        "checklist":         _build_checklist(context),
        "appendix":          _build_appendix(context, ticker, run_id, sv),
    }

    # Render HTML
    html_sections: Dict[str, str] = {
        "executive_summary": _html_executive_summary(sections["executive_summary"]),
        "top_drivers":       _html_top_drivers(sections["top_drivers"]),
        "data_quality":      _html_data_quality(sections["data_quality"]),
        "fundamental":       _html_fundamental(sections["fundamental"]),
        "technical":         _html_technical(sections["technical"]),
        "risk_profile":      _html_risk(sections["risk_profile"]),
        "execution":         _html_execution(sections["execution"]),
        "catalysts":         _html_catalysts(sections["catalysts"]),
        "checklist":         _html_checklist(sections["checklist"]),
        "appendix":          _html_appendix(sections["appendix"]),
    }
    html_str = build_html_report(html_sections, ticker, run_id, sv)

    result: Dict[str, Any] = {
        "ticker":          ticker,
        "run_id":          run_id,
        "scoring_version": sv,
        "generated_at":    datetime.now(timezone.utc).isoformat(),
        "sections":        sections,
        "html":            html_str,
    }

    # Write to snapshots dir
    # Default to current dir's reports/snapshots if not provided
    output_dir = _safe_get(context, "output_dir", None)
    if not output_dir:
        output_dir = str(Path.cwd() / "reports" / "snapshots")
    
    try:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        
        # Deterministic pattern: {ticker}_{run_id}.html (no date — run_id is unique)
        base_name = f"{ticker}_{run_id}"
        
        json_path = out / f"{base_name}.json"
        html_path = out / f"{base_name}.html"
        
        json_path.write_text(
            json.dumps({k: v for k, v in result.items() if k != "html"},
                       indent=2, default=str),
            encoding="utf-8"
        )
        html_path.write_text(html_str, encoding="utf-8")
        
        result["_saved_json"] = str(json_path)
        result["_saved_html"] = str(html_path)
        
    except Exception as e:
        # Surface failure to logs/report_errors.log
        log_dir = Path.cwd() / "logs"
        log_dir.mkdir(exist_ok=True)
        with (log_dir / "report_errors.log").open("a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat()} | {ticker} | {e}\n")
        raise

    return result
