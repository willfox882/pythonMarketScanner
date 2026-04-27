"""
tests/test_deep_dive.py — Tests for reports.deep_dive and reports.formatters.

All tests are deterministic and require no network access.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reports.deep_dive import generate_deep_dive, _build_executive_summary, _price_history_metrics
from reports.formatters import (
    build_html_report,
    conviction_label,
    conviction_color,
    html_bar,
    html_kv_table,
    html_mini_sparkline,
    narrative_checklist,
    narrative_technical,
)

# ── Helpers ───────────────────────────────────────────────────────────

_SECTION_KEYS = [
    "executive_summary", "top_drivers", "data_quality", "fundamental",
    "technical", "risk_profile", "execution", "catalysts", "checklist", "appendix",
]


def _make_context(ticker: str = "AAPL", score: float = 72.5, **overrides) -> dict:
    ctx = {
        "ticker":                  ticker,
        "smoothed_conviction":     score,
        "raw_conviction":          68.0,
        "alpha_used":              0.35,
        "technical_score":         65.0,
        "fundamental_score":       70.0,
        "risk_penalty":            5.0,
        "value_opportunity_score": 0.0,
        "top_contributors":        ["tech:rsi", "fund:pe_percentile", "tech:ema_trend"],
        "pullback_quality":        "healthy_pullback",
        "regime":                  "BULLISH",
        "regime_score":            0.45,
        "data_quality":            0.92,
        "peer_tickers":            ["MSFT", "GOOG"],
        "peer_scores":             {"MSFT": 65.0, "GOOG": 60.0},
        "risk_flags":              ["high_beta"],
        "run_id":                  "20260101_120000",
        "scoring_version":         "3.1.0",
        "info":                    {"trailingPE": 28.5, "pegRatio": 1.8,
                                    "averageVolume": 80_000_000},
    }
    ctx.update(overrides)
    return ctx


def _make_history_df(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    prices = 150.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.010, n)))
    volume = rng.integers(50_000_000, 150_000_000, n).astype(float)
    idx    = pd.bdate_range("2026-01-05", periods=n)
    return pd.DataFrame({"Close": prices, "Volume": volume}, index=idx)


# ── TestConvictionLabel ───────────────────────────────────────────────

class TestConvictionLabel:
    @pytest.mark.parametrize("score,expected", [
        (80.0, "Strong Buy"),
        (75.0, "Strong Buy"),
        (65.0, "Buy"),
        (60.0, "Buy"),
        (50.0, "Watch"),
        (45.0, "Watch"),
        (35.0, "Sell"),
        (30.0, "Sell"),
        (20.0, "Avoid"),
    ])
    def test_label(self, score, expected):
        assert conviction_label(score) == expected

    def test_conviction_color_returns_string(self):
        assert isinstance(conviction_color(72.0), str)
        assert conviction_color(80.0).startswith("#")


# ── TestHTMLHelpers ───────────────────────────────────────────────────

class TestHTMLHelpers:
    def test_html_bar_contains_svg(self):
        bar = html_bar(60.0)
        assert "<svg" in bar and "rect" in bar

    def test_html_bar_zero(self):
        bar = html_bar(0.0)
        assert "<svg" in bar

    def test_html_bar_max(self):
        bar = html_bar(100.0)
        assert "<svg" in bar

    def test_html_kv_table_contains_keys(self):
        table = html_kv_table([("Key", "Value"), ("Score", 72.5)])
        assert "Key" in table and "Value" in table

    def test_html_sparkline_two_values(self):
        spark = html_mini_sparkline([1.0, 2.0, 1.5])
        assert "<svg" in spark and "polyline" in spark

    def test_html_sparkline_empty_returns_empty(self):
        assert html_mini_sparkline([]) == ""
        assert html_mini_sparkline([1.0]) == ""

    def test_build_html_report_structure(self):
        sections = {"s1": "<p>hello</p>"}
        html = build_html_report(sections, "AAPL", "run_001", "3.1.0")
        assert "<!DOCTYPE html>" in html
        assert "AAPL" in html
        assert "3.1.0" in html


# ── TestNarratives ────────────────────────────────────────────────────

class TestNarratives:
    def test_narrative_technical_with_rsi(self):
        text = narrative_technical({"rsi": 30.0, "price": 100.0})
        assert "oversold" in text.lower() or "rsi" in text.lower()

    def test_narrative_technical_no_data(self):
        text = narrative_technical({})
        assert isinstance(text, str) and len(text) > 0

    def test_narrative_checklist_strong_buy(self):
        items = narrative_checklist({"smoothed_conviction": 80.0, "regime": "BULLISH"})
        assert isinstance(items, list)
        assert len(items) >= 3

    def test_narrative_checklist_avoid(self):
        items = narrative_checklist({"smoothed_conviction": 20.0, "regime": "BEARISH"})
        assert any("avoid" in i.lower() or "exit" in i.lower() for i in items)


# ── TestPriceHistoryMetrics ───────────────────────────────────────────

class TestPriceHistoryMetrics:
    def test_returns_empty_on_none(self):
        assert _price_history_metrics(None) == {}

    def test_returns_empty_on_empty_df(self):
        assert _price_history_metrics(pd.DataFrame()) == {}

    def test_computes_ema20(self):
        df = _make_history_df(60)
        m  = _price_history_metrics(df)
        assert "ema20" in m
        assert isinstance(m["ema20"], float)

    def test_computes_rsi(self):
        df = _make_history_df(60)
        m  = _price_history_metrics(df)
        assert "rsi" in m
        assert 0.0 <= m["rsi"] <= 100.0

    def test_computes_macd(self):
        df = _make_history_df(60)
        m  = _price_history_metrics(df)
        assert "macd_hist" in m

    def test_computes_volume_zscore(self):
        df = _make_history_df(60)
        m  = _price_history_metrics(df)
        assert "volume_zscore" in m

    def test_computes_sparkline(self):
        df = _make_history_df(60)
        m  = _price_history_metrics(df)
        assert "_sparkline_values" in m
        assert len(m["_sparkline_values"]) == 20

    def test_no_nan_in_metrics(self):
        df = _make_history_df(60)
        m  = _price_history_metrics(df)
        for k, v in m.items():
            if isinstance(v, float):
                assert not np.isnan(v), f"NaN in metric {k}"


# ── TestGenerateDeepDive ──────────────────────────────────────────────

class TestGenerateDeepDive:
    def _report(self, ticker: str = "AAPL", **ctx_overrides):
        ctx = _make_context(ticker, **ctx_overrides)
        ctx["history_df"] = _make_history_df(60)
        return generate_deep_dive(ticker, ctx)

    def test_returns_dict(self):
        assert isinstance(self._report(), dict)

    def test_all_section_keys_present(self):
        rep = self._report()
        assert "sections" in rep
        for k in _SECTION_KEYS:
            assert k in rep["sections"], f"Missing section: {k}"

    def test_html_present(self):
        rep = self._report()
        assert "html" in rep
        assert "<!DOCTYPE html>" in rep["html"]

    def test_html_contains_ticker(self):
        rep = self._report("MSFT")
        assert "MSFT" in rep["html"]

    def test_deterministic(self):
        ctx = _make_context("AAPL")
        ctx["history_df"] = _make_history_df(60)
        r1 = generate_deep_dive("AAPL", dict(ctx))
        r2 = generate_deep_dive("AAPL", dict(ctx))
        assert r1["sections"]["executive_summary"] == r2["sections"]["executive_summary"]
        assert r1["sections"]["top_drivers"]       == r2["sections"]["top_drivers"]

    def test_executive_summary_has_label(self):
        rep = self._report()
        label = rep["sections"]["executive_summary"]["label"]
        assert label in ("Strong Buy", "Buy", "Watch", "Sell", "Avoid")

    def test_data_quality_threshold(self):
        rep_good = self._report(data_quality=0.95)
        rep_bad  = self._report(data_quality=0.70)
        assert rep_good["sections"]["data_quality"]["passes_threshold"] is True
        assert rep_bad["sections"]["data_quality"]["passes_threshold"] is False

    def test_checklist_is_list(self):
        rep = self._report()
        assert isinstance(rep["sections"]["checklist"]["items"], list)

    def test_appendix_has_scoring_version(self):
        rep = self._report()
        sv  = rep["sections"]["appendix"]["scoring_version"]
        assert sv.startswith("3.")

    def test_writes_files(self, tmp_path):
        ctx = _make_context("AAPL")
        ctx["output_dir"] = str(tmp_path)
        generate_deep_dive("AAPL", ctx)
        json_files = list(tmp_path.glob("*.json"))
        html_files = list(tmp_path.glob("*.html"))
        assert len(json_files) == 1
        assert len(html_files) == 1

    def test_strong_buy_narrative(self):
        rep = self._report(score=80.0)
        narr = rep["sections"]["executive_summary"]["narrative"]
        assert "Strong Buy" in narr

    def test_avoid_narrative(self):
        rep = self._report(score=20.0)
        narr = rep["sections"]["executive_summary"]["narrative"]
        assert "Avoid" in narr

    def test_top_drivers_percentages_sum_to_100(self):
        sec = self._report()["sections"]["top_drivers"]
        total = sec["technical_pct"] + sec["fundamental_pct"] + sec["vo_pct"]
        assert abs(total - 100.0) < 0.5   # rounding tolerance

    def test_execution_spread_positive(self):
        sec = self._report()["sections"]["execution"]
        assert sec["expected_spread_pct"] > 0
        assert sec["expected_slippage_pct"] >= 0

    def test_risk_flags_passed_through(self):
        rep = self._report(risk_flags=["high_beta", "near_earnings"])
        flags = rep["sections"]["risk_profile"]["risk_flags"]
        assert "high_beta" in flags

    def test_no_exception_on_minimal_context(self):
        rep = generate_deep_dive("TSLA", {"ticker": "TSLA"})
        assert "sections" in rep

    def test_peer_tickers_in_appendix(self):
        rep = self._report(peer_tickers=["GOOG", "META"])
        peers = rep["sections"]["appendix"]["peer_tickers"]
        assert "GOOG" in peers and "META" in peers
