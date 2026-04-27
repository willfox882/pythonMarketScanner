"""
tests/test_integration_reports.py — End-to-end integration: harness + deep dives.

Runs three scenarios on cached/synthetic data, generates 5 deep dives,
asserts deterministic outputs and metadata writes.

No network access required; all data is synthetic (fixed seeds).
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from paperback.harness    import run_scenario
from paperback.reporter   import generate_report
from reports.deep_dive    import generate_deep_dive
from reports.attribution  import build_attribution_summary
from swing_pkg.versioning import (
    SCORING_VERSION,
    make_inputs_hash,
    make_run_id,
    record_model_metadata,
)
from ui_extensions.report_request_api import request_deep_dive

# ── Test constants ────────────────────────────────────────────────────
_TICKERS  = ["AAPL", "MSFT", "NVDA", "TSLA", "GOOG"]
_START    = date(2026, 1, 5)
_END      = date(2026, 3, 31)
_SEED     = 42
_SCENARIOS = ["normal", "high_vol", "earnings_gap"]


def _make_context(ticker: str, i: int = 0) -> dict:
    """Create a minimal deep dive context for ticker at index i."""
    rng = np.random.default_rng(hash(ticker) % (2**31) + i)
    return {
        "ticker":                  ticker,
        "smoothed_conviction":     float(rng.uniform(40, 85)),
        "raw_conviction":          float(rng.uniform(38, 80)),
        "alpha_used":              float(rng.uniform(0.1, 0.6)),
        "technical_score":         float(rng.uniform(40, 80)),
        "fundamental_score":       float(rng.uniform(40, 80)),
        "risk_penalty":            float(rng.uniform(0, 15)),
        "value_opportunity_score": float(rng.uniform(0, 5)),
        "top_contributors":        ["tech:rsi", "fund:pe_percentile"],
        "regime":                  rng.choice(["BULLISH", "CAUTION", "BEARISH"]),
        "regime_score":            float(rng.uniform(-0.5, 0.5)),
        "data_quality":            float(rng.uniform(0.80, 0.99)),
        "peer_tickers":            [t for t in _TICKERS if t != ticker][:3],
        "peer_scores":             {t: float(rng.uniform(40, 80))
                                    for t in _TICKERS if t != ticker},
        "risk_flags":              [],
        "run_id":                  f"integration_{ticker}_{i}",
        "scoring_version":         SCORING_VERSION,
    }


def _make_history_df(n: int = 60) -> pd.DataFrame:
    rng    = np.random.default_rng(42)
    prices = 150.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.010, n)))
    volume = rng.integers(50_000_000, 150_000_000, n).astype(float)
    idx    = pd.bdate_range("2026-01-05", periods=n)
    return pd.DataFrame({"Close": prices, "Volume": volume}, index=idx)


# ── Scenario tests ────────────────────────────────────────────────────

class TestIntegrationHarness:
    """Run all three scenarios and verify determinism + acceptance gates."""

    @pytest.mark.parametrize("scenario", _SCENARIOS)
    def test_scenario_deterministic(self, scenario):
        r1 = run_scenario(scenario, _TICKERS, _START, _END, seed=_SEED)
        r2 = run_scenario(scenario, _TICKERS, _START, _END, seed=_SEED)
        assert r1.total_pnl   == r2.total_pnl,   f"{scenario}: P&L not reproducible"
        assert r1.equity_curve == r2.equity_curve, f"{scenario}: equity curve differs"

    @pytest.mark.parametrize("scenario", _SCENARIOS)
    def test_scenario_no_nans(self, scenario):
        r = run_scenario(scenario, _TICKERS, _START, _END, seed=_SEED)
        assert all(not np.isnan(v) for v in r.equity_curve.values())

    @pytest.mark.parametrize("scenario", _SCENARIOS)
    def test_scenario_ic_acceptance(self, scenario):
        r = run_scenario(scenario, _TICKERS, _START, _END, seed=_SEED)
        assert -0.5 <= r.ic <= 0.5, f"{scenario}: IC {r.ic} out of [-0.5, 0.5]"

    @pytest.mark.parametrize("scenario", _SCENARIOS)
    def test_scenario_report_written(self, tmp_path, scenario):
        r   = run_scenario(scenario, _TICKERS, _START, _END, seed=_SEED)
        rep = generate_report(r, output_dir=str(tmp_path))
        files = list(tmp_path.glob("paperback_*.json"))
        assert len(files) >= 1
        assert rep["reconciliation"]["is_reconciled"] is True


# ── Deep dive tests ───────────────────────────────────────────────────

class TestIntegrationDeepDives:
    """Generate 5 deep dives and assert determinism + metadata writes."""

    def test_five_deep_dives_deterministic(self, tmp_path):
        for i, ticker in enumerate(_TICKERS):
            ctx          = _make_context(ticker, i)
            ctx["history_df"]   = _make_history_df()
            ctx["output_dir"]   = str(tmp_path)
            r1 = generate_deep_dive(ticker, dict(ctx))
            r2 = generate_deep_dive(ticker, dict(ctx))
            assert r1["sections"]["executive_summary"] == r2["sections"]["executive_summary"], \
                f"{ticker}: executive_summary not deterministic"
            assert r1["sections"]["top_drivers"] == r2["sections"]["top_drivers"], \
                f"{ticker}: top_drivers not deterministic"

    def test_five_deep_dives_all_sections_present(self, tmp_path):
        expected = [
            "executive_summary", "top_drivers", "data_quality", "fundamental",
            "technical", "risk_profile", "execution", "catalysts", "checklist", "appendix",
        ]
        for i, ticker in enumerate(_TICKERS):
            ctx = _make_context(ticker, i)
            ctx["history_df"] = _make_history_df()
            r   = generate_deep_dive(ticker, ctx)
            for sec in expected:
                assert sec in r["sections"], f"{ticker}: missing section {sec}"

    def test_five_deep_dives_html_present(self, tmp_path):
        for i, ticker in enumerate(_TICKERS):
            ctx = _make_context(ticker, i)
            ctx["history_df"] = _make_history_df()
            r   = generate_deep_dive(ticker, ctx)
            assert "html" in r
            assert "<!DOCTYPE html>" in r["html"]

    def test_five_deep_dives_write_snapshots(self, tmp_path):
        for i, ticker in enumerate(_TICKERS):
            ctx = _make_context(ticker, i)
            ctx["output_dir"] = str(tmp_path)
            generate_deep_dive(ticker, ctx)
        json_files = list(tmp_path.glob("*.json"))
        html_files = list(tmp_path.glob("*.html"))
        assert len(json_files) == 5
        assert len(html_files) == 5


# ── Metadata writes ───────────────────────────────────────────────────

class TestIntegrationMetadata:
    """Assert that record_model_metadata writes correctly for each deep dive."""

    def test_metadata_written_for_five_dives(self, tmp_path):
        for i, ticker in enumerate(_TICKERS):
            run_id  = f"integration_{ticker}_{i}"
            cfg     = {"technical": 0.55, "fundamental": 0.35}
            ihash   = make_inputs_hash([ticker], str(_START), str(_END))
            record_model_metadata(
                run_id=run_id,
                scoring_version=SCORING_VERSION,
                git_commit="integration_test",
                config_snapshot=cfg,
                inputs_hash=ihash,
                reports_dir=str(tmp_path),
            )
        audit_files = list(tmp_path.glob("model_audit_*.json"))
        assert len(audit_files) == 5

    def test_metadata_contains_inputs_hash(self, tmp_path):
        ihash = make_inputs_hash(["AAPL"], "2026-01-05", "2026-03-31")
        rec   = record_model_metadata(
            run_id="integration_hash_test",
            scoring_version=SCORING_VERSION,
            git_commit=None,
            config_snapshot={},
            inputs_hash=ihash,
            reports_dir=str(tmp_path),
        )
        assert rec["inputs_hash"] == ihash
        data = json.loads((tmp_path / "model_audit_integration_hash_test.json").read_text())
        assert data["inputs_hash"] == ihash

    def test_metadata_reproducible(self, tmp_path):
        cfg   = {"k": "v"}
        ihash = make_inputs_hash(["AAPL", "MSFT"], "2026-01-05", "2026-03-31")
        h1    = make_inputs_hash(["AAPL", "MSFT"], "2026-01-05", "2026-03-31")
        assert ihash == h1   # same inputs → same hash

    def test_make_inputs_hash_order_independent(self):
        h1 = make_inputs_hash(["AAPL", "MSFT"], "2026-01-05", "2026-03-31")
        h2 = make_inputs_hash(["MSFT", "AAPL"], "2026-01-05", "2026-03-31")
        assert h1 == h2   # sorted internally


# ── Attribution integration ───────────────────────────────────────────

class TestIntegrationAttribution:
    """Verify attribution determinism across 5 tickers."""

    def test_attribution_deterministic(self):
        for ticker in _TICKERS:
            rng  = np.random.default_rng(hash(ticker) % (2**31))
            tech = float(rng.uniform(40, 80))
            fund = float(rng.uniform(40, 80))
            risk = float(rng.uniform(0, 15))
            s1   = build_attribution_summary(ticker, tech, fund, risk, 60.0, 0.35)
            s2   = build_attribution_summary(ticker, tech, fund, risk, 60.0, 0.35)
            assert s1 == s2, f"{ticker}: attribution not deterministic"

    def test_attribution_no_nan(self):
        for ticker in _TICKERS:
            rng  = np.random.default_rng(hash(ticker) % (2**31))
            s    = build_attribution_summary(
                ticker, float(rng.uniform(40,80)), float(rng.uniform(40,80)),
                float(rng.uniform(0,15)), 60.0, 0.35,
                peer_scores={"PEER1": 55.0, "PEER2": 65.0},
            )
            raw  = s["factor_attribution"]["raw_conviction"]
            sm   = s["smoothing_attribution"]["smoothed"]
            assert not np.isnan(raw), f"{ticker}: NaN in raw_conviction"
            assert not np.isnan(sm),  f"{ticker}: NaN in smoothed"


# ── Snapshot API integration ──────────────────────────────────────────

class TestIntegrationSnapshotAPI:
    """request_deep_dive must write files and return correct metadata."""

    def test_request_writes_snapshot(self, tmp_path):
        ctx = _make_context("AAPL", 0)
        meta = request_deep_dive("AAPL", ctx, snapshots_dir=str(tmp_path),
                                 run_id="integ_snap_001")
        assert Path(meta["json_path"]).exists()
        assert Path(meta["html_path"]).exists()

    def test_five_requests_produce_five_snapshots(self, tmp_path):
        for i, ticker in enumerate(_TICKERS):
            ctx = _make_context(ticker, i)
            request_deep_dive(ticker, ctx, snapshots_dir=str(tmp_path),
                              run_id=f"integ_{ticker}_{i}")
        html_files = list(tmp_path.glob("*.html"))
        assert len(html_files) == 5
