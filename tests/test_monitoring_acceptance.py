"""
tests/test_monitoring_acceptance.py — Tests for swing_pkg.monitoring_acceptance
and swing_pkg.monitoring_reports.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from swing_pkg.monitoring_acceptance import (
    check_conviction_drift,
    check_data_quality,
    check_factor_ic,
    check_smoothing_sanity,
    run_acceptance_checks,
    _DATA_QUALITY_MIN,
    _DATA_QUALITY_PASS_RATE,
    _IC_30D_MIN,
    _IC_90D_MIN,
    _CONVICTION_DRIFT_MAX,
)


# ── Helpers ───────────────────────────────────────────────────────────

def _good_fetch(n: int = 20) -> list:
    return [{"ticker": f"T{i}", "data_quality": 0.95} for i in range(n)]


def _bad_fetch(n: int = 20) -> list:
    return [{"ticker": f"T{i}", "data_quality": 0.50} for i in range(n)]


def _history_df(n_days: int = 30, drift: float = 0.2) -> pd.DataFrame:
    dates = [str(d.date()) for d in pd.bdate_range("2026-01-05", periods=n_days)]
    tickers = ["AAPL", "MSFT"]
    rows = []
    conv = 60.0
    for d in dates:
        conv += drift
        for t in tickers:
            rows.append({"snap_date": d, "ticker": t, "smoothed_conviction": conv})
    return pd.DataFrame(rows)


def _alpha_records_ok() -> list:
    """Records that pass both smoothing sanity rules."""
    return [
        {"ticker": "AAPL", "ret1d": 0.06, "alpha": 0.70},  # high ret → high alpha ✓
        {"ticker": "MSFT", "ret1d": 0.001, "alpha": 0.15}, # low ret → low alpha ✓
        {"ticker": "NVDA", "ret1d": 0.03, "alpha": 0.40},  # neutral
    ]


def _alpha_records_fail() -> list:
    """Records with smoothing sanity violations."""
    return [
        {"ticker": "AAPL", "ret1d": 0.07, "alpha": 0.20},  # high ret but low alpha ✗
        {"ticker": "MSFT", "ret1d": 0.001, "alpha": 0.60}, # low ret but high alpha ✗
    ]


# ── TestCheckDataQuality ──────────────────────────────────────────────

class TestCheckDataQuality:
    def test_all_good_passes(self):
        r = check_data_quality(_good_fetch())
        assert r["pass"] is True

    def test_all_bad_fails(self):
        r = check_data_quality(_bad_fetch())
        assert r["pass"] is False

    def test_empty_fails(self):
        r = check_data_quality([])
        assert r["pass"] is False

    def test_pass_rate_correct(self):
        results = (
            [{"ticker": f"G{i}", "data_quality": 0.9} for i in range(19)]
            + [{"ticker": "BAD", "data_quality": 0.5}]
        )
        r = check_data_quality(results)
        assert abs(r["pass_rate"] - 0.95) < 0.01

    def test_failing_tickers_listed(self):
        results = [{"ticker": "GOOD", "data_quality": 0.9},
                   {"ticker": "BAD",  "data_quality": 0.5}]
        r = check_data_quality(results)
        assert "BAD" in r["failing_tickers"]

    def test_alert_msg_present(self):
        r = check_data_quality(_bad_fetch())
        assert "ALERT" in r["alert_msg"]

    def test_configurable_threshold(self):
        results = [{"ticker": "T", "data_quality": 0.75}]
        r_strict = check_data_quality(results, cfg={"data_quality_min": 0.80})
        r_loose  = check_data_quality(results, cfg={"data_quality_min": 0.70,
                                                     "data_quality_pass_rate": 1.0})
        assert r_strict["pass"] is False
        assert r_loose["pass"]  is True


# ── TestCheckFactorIC ─────────────────────────────────────────────────

class TestCheckFactorIC:
    def test_good_ic_passes(self):
        r = check_factor_ic(0.05, 0.03)
        assert r["pass"] is True

    def test_bad_30d_fails(self):
        r = check_factor_ic(0.01, 0.03)
        assert r["pass"] is False
        assert r["pass_30d"] is False

    def test_bad_90d_fails(self):
        r = check_factor_ic(0.05, 0.005)
        assert r["pass"] is False
        assert r["pass_90d"] is False

    def test_both_bad_fails(self):
        r = check_factor_ic(0.01, 0.005)
        assert r["pass"] is False

    def test_alert_msg_on_fail(self):
        r = check_factor_ic(0.0, 0.0)
        assert "ALERT" in r["alert_msg"]

    def test_configurable_thresholds(self):
        r = check_factor_ic(0.015, 0.015, cfg={"ic_30d_min": 0.01, "ic_90d_min": 0.01})
        assert r["pass"] is True


# ── TestCheckConvictionDrift ──────────────────────────────────────────

class TestCheckConvictionDrift:
    def test_low_drift_passes(self):
        df = _history_df(drift=0.1)
        r  = check_conviction_drift(df)
        assert r["pass"] is True

    def test_high_drift_fails(self):
        df = _history_df(drift=15.0)
        r  = check_conviction_drift(df)
        assert r["pass"] is False
        assert "ALERT" in r["alert_msg"]

    def test_empty_df_passes_vacuously(self):
        r = check_conviction_drift(pd.DataFrame())
        assert r["pass"] is True

    def test_none_passes_vacuously(self):
        r = check_conviction_drift(None)
        assert r["pass"] is True

    def test_drift_value_correct_direction(self):
        df_low  = _history_df(drift=0.1)
        df_high = _history_df(drift=20.0)
        r_low   = check_conviction_drift(df_low)
        r_high  = check_conviction_drift(df_high)
        assert r_low["recent_median_change"] < r_high["recent_median_change"]

    def test_configurable_threshold(self):
        df = _history_df(drift=5.0)
        r_tight = check_conviction_drift(df, cfg={"conviction_drift_max": 3.0})
        r_loose = check_conviction_drift(df, cfg={"conviction_drift_max": 100.0})
        assert r_tight["pass"] is False
        assert r_loose["pass"] is True


# ── TestCheckSmoothingSanity ──────────────────────────────────────────

class TestCheckSmoothingSanity:
    def test_all_ok_passes(self):
        r = check_smoothing_sanity(_alpha_records_ok())
        assert r["pass"] is True
        assert r["violations"] == []

    def test_violations_detected(self):
        r = check_smoothing_sanity(_alpha_records_fail())
        assert r["pass"] is False
        assert len(r["violations"]) == 2

    def test_empty_passes(self):
        r = check_smoothing_sanity([])
        assert r["pass"] is True

    def test_violation_has_required_keys(self):
        r = check_smoothing_sanity(_alpha_records_fail())
        for v in r["violations"]:
            assert "ticker" in v and "rule" in v and "alpha" in v

    def test_high_ret_low_alpha_caught(self):
        recs = [{"ticker": "X", "ret1d": 0.10, "alpha": 0.30}]
        r    = check_smoothing_sanity(recs)
        assert not r["pass"]
        assert r["violations"][0]["rule"] == "high_ret_low_alpha"

    def test_low_ret_high_alpha_caught(self):
        recs = [{"ticker": "X", "ret1d": 0.001, "alpha": 0.50}]
        r    = check_smoothing_sanity(recs)
        assert not r["pass"]
        assert r["violations"][0]["rule"] == "low_ret_high_alpha"


# ── TestRunAcceptanceChecks ───────────────────────────────────────────

class TestRunAcceptanceChecks:
    def test_all_pass(self):
        r = run_acceptance_checks(
            fetch_results=_good_fetch(),
            ic_30d_median=0.05,
            ic_90d_median=0.03,
            history_df=_history_df(drift=0.1),
            alpha_records=_alpha_records_ok(),
        )
        assert r["all_pass"] is True
        assert r["n_alerts"] == 0

    def test_data_quality_fail_propagates(self):
        r = run_acceptance_checks(
            fetch_results=_bad_fetch(),
            ic_30d_median=0.05,
            ic_90d_median=0.03,
        )
        assert r["all_pass"] is False
        assert r["n_alerts"] >= 1

    def test_ic_fail_propagates(self):
        r = run_acceptance_checks(
            ic_30d_median=0.0,
            ic_90d_median=0.0,
        )
        assert r["all_pass"] is False

    def test_drift_fail_propagates(self):
        r = run_acceptance_checks(
            ic_30d_median=0.05,
            ic_90d_median=0.03,
            history_df=_history_df(drift=20.0),
        )
        assert r["all_pass"] is False

    def test_smoothing_fail_propagates(self):
        r = run_acceptance_checks(
            ic_30d_median=0.05,
            ic_90d_median=0.03,
            alpha_records=_alpha_records_fail(),
        )
        assert r["all_pass"] is False

    def test_alerts_list_nonempty_on_fail(self):
        r = run_acceptance_checks(ic_30d_median=0.0, ic_90d_median=0.0)
        assert len(r["alerts"]) > 0

    def test_checks_dict_has_factor_ic(self):
        r = run_acceptance_checks(ic_30d_median=0.05, ic_90d_median=0.03)
        assert "factor_ic" in r["checks"]


# ── TestMonitoringReportWriter ────────────────────────────────────────

class TestMonitoringReportWriter:
    def test_writes_file(self, tmp_path):
        from swing_pkg.monitoring_reports import MonitoringReportWriter
        writer = MonitoringReportWriter(reports_dir=str(tmp_path))
        writer.write_daily_report(date_str="2026-04-24",
                                  fetch_results=_good_fetch(5))
        files = list(tmp_path.glob("monitoring_*.json"))
        assert len(files) >= 1

    def test_report_has_required_keys(self, tmp_path):
        from swing_pkg.monitoring_reports import MonitoringReportWriter
        writer = MonitoringReportWriter(reports_dir=str(tmp_path))
        report = writer.write_daily_report(date_str="2026-04-24")
        for k in ("report_date", "acceptance", "all_pass", "alerts"):
            assert k in report

    def test_good_data_passes(self, tmp_path):
        from swing_pkg.monitoring_reports import MonitoringReportWriter
        writer = MonitoringReportWriter(reports_dir=str(tmp_path))
        report = writer.write_daily_report(
            date_str="2026-04-24",
            fetch_results=_good_fetch(),
            ic_30d_median=0.05,
            ic_90d_median=0.03,
            history_df=_history_df(drift=0.1),
            alpha_records=_alpha_records_ok(),
        )
        assert report["acceptance"]["all_pass"] is True
