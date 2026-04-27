"""Tests for swing_pkg.monitoring: data quality, IC rolling, conviction drift."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from swing_pkg.monitoring import (
    MonitoringEngine,
    conviction_drift_alert,
    data_quality_metrics,
    factor_ic_rolling,
    _DATA_QUALITY_MIN,
    _CONVICTION_DRIFT_MAX,
)


class TestDataQualityMetrics:
    def test_all_high_quality(self):
        results = [{"ticker": "AAPL", "data_quality": 1.0},
                   {"ticker": "MSFT", "data_quality": 0.9}]
        m = data_quality_metrics(results)
        assert m["pass_rate"] == 1.0
        assert m["alert"] is False
        assert len(m["failing_tickers"]) == 0

    def test_some_failing(self):
        results = [
            {"ticker": "AAPL", "data_quality": 1.0},
            {"ticker": "LOW", "data_quality": 0.5},
        ]
        m = data_quality_metrics(results)
        assert "LOW" in m["failing_tickers"]
        assert m["pass_rate"] == 0.5

    def test_alert_when_below_95_pass_rate(self):
        results = [{"ticker": f"T{i}", "data_quality": 0.7} for i in range(10)]
        m = data_quality_metrics(results)
        assert m["alert"] is True

    def test_empty_results(self):
        m = data_quality_metrics([])
        assert m["pass_rate"] == 0.0
        assert m["alert"] is True

    def test_per_ticker_populated(self):
        results = [{"ticker": "AAPL", "data_quality": 0.95}]
        m = data_quality_metrics(results)
        assert m["per_ticker"]["AAPL"] == 0.95

    def test_defaults_to_1_when_no_quality_key(self):
        results = [{"ticker": "AAPL"}]  # no data_quality key
        m = data_quality_metrics(results)
        assert m["per_ticker"]["AAPL"] == 1.0


class TestFactorICRolling:
    def _make_series(self, n=60, seed=42):
        rng = np.random.default_rng(seed)
        idx = pd.date_range(end="2026-01-01", periods=n, freq="B")
        conv = pd.Series(rng.uniform(40, 80, n), index=idx)
        # Forward returns positively correlated with conviction for non-zero IC
        fwd = pd.Series(rng.uniform(-0.05, 0.05, n) + (conv - 60) * 0.002, index=idx)
        return conv, fwd

    def test_returns_dict(self):
        conv, fwd = self._make_series()
        result = factor_ic_rolling(conv, fwd)
        assert "ic_30d_median" in result
        assert "ic_90d_median" in result

    def test_empty_series(self):
        result = factor_ic_rolling(pd.Series(dtype=float), pd.Series(dtype=float))
        assert result["ic_30d_median"] == 0.0
        assert result["alert_30d"] is True

    def test_ic_in_valid_range(self):
        conv, fwd = self._make_series()
        result = factor_ic_rolling(conv, fwd)
        assert -1.0 <= result["ic_30d_median"] <= 1.0


class TestConvictionDriftAlert:
    def _make_history(self, n_days=30, drift_per_day=0.5):
        dates = pd.date_range(end="2026-01-01", periods=n_days, freq="B")
        tickers = ["AAPL", "MSFT", "GOOG"]
        rows = []
        conv = 60.0
        for d in dates:
            conv += drift_per_day
            for t in tickers:
                rows.append({"snap_date": str(d.date()), "ticker": t,
                              "smoothed_conviction": conv + (hash(t) % 5)})
        return pd.DataFrame(rows)

    def test_low_drift_no_alert(self):
        df = self._make_history(drift_per_day=0.2)
        result = conviction_drift_alert(df)
        assert result["recent_median_change"] < _CONVICTION_DRIFT_MAX
        assert result["alert"] is False

    def test_high_drift_alert(self):
        df = self._make_history(drift_per_day=10.0)
        result = conviction_drift_alert(df)
        assert result["alert"] is True

    def test_empty_df(self):
        result = conviction_drift_alert(pd.DataFrame())
        assert result["recent_median_change"] == 0.0

    def test_returns_series(self):
        df = self._make_history()
        result = conviction_drift_alert(df)
        assert isinstance(result["daily_changes"], pd.Series)


class TestMonitoringEngine:
    def test_writes_json_file(self, tmp_path):
        engine = MonitoringEngine(reports_dir=str(tmp_path))
        report = engine.monitoring_report(
            report_date="2026-01-01",
            fetch_results=[{"ticker": "AAPL", "data_quality": 0.95}],
        )
        out = tmp_path / "monitoring_2026-01-01.json"
        assert out.exists()
        data = json.loads(out.read_text())
        assert data["report_date"] == "2026-01-01"

    def test_report_contains_data_quality(self, tmp_path):
        engine = MonitoringEngine(reports_dir=str(tmp_path))
        report = engine.monitoring_report(
            report_date="2026-01-02",
            fetch_results=[{"ticker": "T1", "data_quality": 0.9},
                           {"ticker": "T2", "data_quality": 0.7}],
        )
        assert "data_quality" in report

    def test_report_any_alert_when_failing(self, tmp_path):
        engine = MonitoringEngine(reports_dir=str(tmp_path))
        results = [{"ticker": f"T{i}", "data_quality": 0.5} for i in range(20)]
        report = engine.monitoring_report(report_date="2026-01-03", fetch_results=results)
        assert report["any_alert"] is True

    def test_conviction_drift_included(self, tmp_path):
        engine = MonitoringEngine(reports_dir=str(tmp_path))
        dates = pd.date_range("2026-01-01", periods=30, freq="B")
        df = pd.DataFrame({
            "snap_date": [str(d.date()) for d in dates],
            "smoothed_conviction": list(range(30, 60)),
        })
        report = engine.monitoring_report(report_date="2026-01-04", history_df=df)
        assert "conviction_drift" in report
