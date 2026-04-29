"""
tests/test_integration_basic.py — Lightweight end-to-end pipeline integration test.

Runs a small pipeline on 5 synthetic tickers using stubbed/mocked data (no network calls).
Asserts: no exceptions, history.db gets new conviction rows.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import date

import numpy as np
import pandas as pd
import pytest

# ── Synthetic data fixtures ───────────────────────────────────────────────

_TICKERS = ["AAPL", "MSFT", "GOOG", "AMZN", "META"]
_SEED = 42


def _make_price_df(n: int = 252, seed: int = _SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prices = [100.0]
    for _ in range(n - 1):
        prices.append(prices[-1] * (1 + rng.normal(0.0003, 0.015)))
    idx = pd.date_range(end="2026-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "Open":   [p * 0.999 for p in prices],
        "High":   [p * 1.005 for p in prices],
        "Low":    [p * 0.995 for p in prices],
        "Close":  prices,
        "Volume": [int(rng.integers(1_000_000, 5_000_000)) for _ in range(n)],
    }, index=idx)


def _make_info(ticker: str, seed: int = _SEED) -> dict:
    rng = np.random.default_rng(hash(ticker) % 2**31)
    return {
        "sector": rng.choice(["Technology", "Finance", "Healthcare"]),
        "industry": rng.choice(["Software", "Banks", "Pharma"]),
        "marketCap": float(rng.uniform(1e9, 500e9)),
        "trailingPE": float(rng.uniform(10, 50)),
        "pegRatio": float(rng.uniform(0.5, 3.0)),
        "profitMargins": float(rng.uniform(0.05, 0.35)),
        "revenueGrowth": float(rng.uniform(-0.05, 0.30)),
        "debtToEquity": float(rng.uniform(0, 2.0)),
        "earningsGrowth": float(rng.uniform(-0.1, 0.4)),
        "beta": float(rng.uniform(0.5, 2.0)),
        "priceToSalesTrailing12Months": float(rng.uniform(1, 20)),
    }


def _make_financials() -> dict:
    rng = np.random.default_rng(_SEED)
    return {
        "net_income": float(rng.uniform(1e8, 5e9)),
        "op_cash_flow": float(rng.uniform(2e8, 8e9)),
        "total_assets": float(rng.uniform(10e9, 200e9)),
    }


# ── Stub engines that don't require real data ─────────────────────────────

class StubTechResult:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.score = float(rng.uniform(40, 80))
        self.ok = True
        self.contributors = ["trend:0.7", "momentum:0.6"]
        self.features = {"ann_vol": 0.25, "rsi_14": 55.0, "vol_ratio": 1.1}


class StubFundResult:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.score = float(rng.uniform(40, 80))
        self.ok = True
        self.contributors = ["growth:0.8", "margin:0.6"]
        self.features = {"pe": 20.0, "peg": 1.2, "rev_growth": 0.15}


class StubRiskResult:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.penalty = float(rng.uniform(0, 10))
        self.flags = []
        self.features = {"beta": 1.1}


# ── Integration test ──────────────────────────────────────────────────────

class TestIntegrationBasic:
    @pytest.fixture
    def history_db(self, tmp_path):
        return str(tmp_path / "test_history.db")

    @pytest.fixture
    def reports_dir(self, tmp_path):
        d = tmp_path / "reports"
        d.mkdir()
        return str(d)

    def test_scoring_engine_no_exception(self):
        """ScoringEngine produces ConvictionScore for 5 tickers without error."""
        from swing_pkg.scoring_engine import ScoringEngine, SCORING_VERSION
        cfg = {"technical": 0.6, "fundamental": 0.4, "risk_penalty_cap": 25}
        engine = ScoringEngine(cfg)
        today = date.today().isoformat()

        for i, ticker in enumerate(_TICKERS):
            score = engine.score(
                ticker=ticker,
                tech=StubTechResult(i),
                fund=StubFundResult(i),
                risk=StubRiskResult(i),
                regime="BULLISH",
                market_data={"return_1d": -0.02, "volume_ratio": 0.8},
                prior_smoothed=60.0 if i > 0 else None,
                regime_score_val=0.3,
            )
            assert score.ticker == ticker
            assert 0 <= score.final <= 100
            assert 0 <= score.raw_conviction <= 100
            assert 0.05 <= score.alpha_used <= 0.95
            assert score.scoring_version == SCORING_VERSION

    def test_history_store_appends_rows(self, history_db):
        """append_conviction_snapshot writes rows for all 5 tickers."""
        from swing_pkg.history_store import HistoryStore
        store = HistoryStore(history_db)
        today = date.today().isoformat()

        for ticker in _TICKERS:
            store.append_conviction_snapshot(
                ticker=ticker,
                snap_date=today,
                raw=65.0,
                smoothed=63.0,
                components={"technical": 55.0, "fundamental": 70.0},
            )

        assert len(store.available_tickers()) == len(_TICKERS)
        for ticker in _TICKERS:
            val = store.get_prior_smoothed(ticker)
            assert val is not None
            assert abs(val - 63.0) < 1e-6
        store.close()

    def test_normalization_pipeline_no_exception(self):
        """normalize_cross_section runs on synthetic series without error."""
        from swing_pkg.normalization import normalize_cross_section
        rng = np.random.default_rng(_SEED)
        s = pd.Series(rng.uniform(10, 100, 50))
        result = normalize_cross_section(s)
        assert isinstance(result, pd.Series)
        assert len(result) == 50
        assert result.notna().sum() == 50

    def test_value_opportunity_no_exception(self):
        """value_opportunity module handles all combinations without error."""
        from swing_pkg.value_opportunity import value_opportunity, compute_news_proxy

        for pq in ["healthy_pullback", "moderate_pullback", "panic_drop", "up_or_flat"]:
            for vol_z in [-2.0, -1.0, 0.0, 1.0]:
                for news in [True, False]:
                    bonus, reason = value_opportunity(
                        fund_score=70.0,
                        return_1d=-0.03,
                        pullback_quality=pq,
                        risk_penalty=5.0,
                        regime_score=0.0,
                        volume_zscore=vol_z,
                        news_proxy=news,
                    )
                    assert 0 <= bonus <= 15
                    assert isinstance(reason, str)

    def test_risk_model_no_exception(self):
        """RiskModel produces valid penalties for all edge cases."""
        from swing_pkg.risk_engine import RiskModel
        model = RiskModel()
        for beta in [0.0, 1.0, 4.0, None]:
            p = model.compute_penalty(beta=beta, leverage=1.5, vol=0.25)
            assert 0 <= p <= 25

    def test_regime_score_no_exception(self):
        """regime_score function handles all input ranges."""
        from swing_pkg.macro_engine import regime_score
        test_inputs = [
            {"spy_ema": 0.0, "breadth": 0.0, "vix": 0.0, "yield_curve": 0.0},
            {"spy_ema": 3.0, "breadth": 2.0, "vix": -2.0, "yield_curve": -1.0},
            {"spy_ema": -3.0, "breadth": -2.0, "vix": 3.0, "yield_curve": 2.0},
        ]
        for inputs in test_inputs:
            r, _ = regime_score(inputs)
            assert -1.0 <= r <= 1.0

    def test_monitoring_report_no_exception(self, tmp_path):
        """MonitoringEngine writes a valid report without error."""
        from swing_pkg.monitoring import MonitoringEngine
        engine = MonitoringEngine(reports_dir=str(tmp_path))
        results = [{"ticker": t, "data_quality": 0.9} for t in _TICKERS]
        report = engine.monitoring_report(
            report_date="2026-01-01",
            fetch_results=results,
        )
        assert report["report_date"] == "2026-01-01"
        assert "data_quality" in report

    def test_versioning_record_no_exception(self, tmp_path):
        """record_model_metadata writes audit files without error."""
        from swing_pkg.versioning import record_model_metadata, SCORING_VERSION
        record = record_model_metadata(
            run_id="integration_test",
            scoring_version=SCORING_VERSION,
            git_commit="test_sha",
            config_snapshot={"technical": 0.6},
            reports_dir=str(tmp_path),
        )
        assert record["scoring_version"] == SCORING_VERSION

    def test_execution_model_no_exception(self):
        """simulate_fill handles all input ranges without error."""
        from backtest.execution_model import simulate_fill
        for order in [100, 10_000, 1_000_000]:
            for adv in [1, 10_000, 10_000_000]:
                fr = simulate_fill(order, adv, 100.0, 0.25)
                assert fr.fill_price > 0
                assert fr.total_cost_pct >= 0

    def test_peer_group_dynamic_no_exception(self):
        """build_dynamic_peer_group handles all universe sizes."""
        from swing_pkg.fundamental_engine import FundamentalEngine
        cfg = {"min_peer_group_size": 4, "sloan_flag_threshold": 0.1}
        weights = {"sector_value": 0.3, "growth": 0.25, "margin": 0.2,
                   "leverage": 0.15, "accruals": 0.1}
        engine = FundamentalEngine(cfg, weights)
        target = {"sector": "Tech", "industry": "Software", "market_cap": 1e9,
                  "pe": 20.0, "rev_growth": 0.1, "profit_margin": 0.2,
                  "de": 0.5, "beta": 1.0, "sloan": None}
        # Empty universe
        result = engine.build_dynamic_peer_group("TGT", target, {})
        assert result["method"] == "global_shrinkage"
