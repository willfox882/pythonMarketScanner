"""
tests/test_report_api.py — Tests for ui_extensions.report_request_api.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ui_extensions.report_request_api import (
    list_snapshots,
    request_deep_dive,
    _make_report_id,
)


def _ctx(score: float = 65.0) -> dict:
    return {
        "smoothed_conviction": score,
        "raw_conviction":      60.0,
        "technical_score":     62.0,
        "fundamental_score":   68.0,
        "risk_penalty":        4.0,
        "regime":              "BULLISH",
        "data_quality":        0.90,
    }


class TestMakeReportId:
    def test_format(self):
        rid = _make_report_id("AAPL", "20260101_120000")
        assert "AAPL" in rid and "20260101" in rid

    def test_deterministic(self):
        assert _make_report_id("MSFT", "run_001") == _make_report_id("MSFT", "run_001")


class TestRequestDeepDive:
    def test_returns_report_id(self, tmp_path):
        meta = request_deep_dive("AAPL", _ctx(), snapshots_dir=str(tmp_path),
                                 run_id="20260101_120000")
        assert "report_id" in meta
        assert meta["ticker"] == "AAPL"

    def test_writes_json_file(self, tmp_path):
        request_deep_dive("MSFT", _ctx(), snapshots_dir=str(tmp_path),
                          run_id="20260101_120001")
        json_files = list(tmp_path.glob("MSFT_*.json"))
        assert any("manifest" not in f.name for f in json_files)

    def test_writes_html_file(self, tmp_path):
        request_deep_dive("NVDA", _ctx(), snapshots_dir=str(tmp_path),
                          run_id="20260101_120002")
        html_files = list(tmp_path.glob("*.html"))
        assert len(html_files) >= 1

    def test_writes_manifest(self, tmp_path):
        request_deep_dive("TSLA", _ctx(), snapshots_dir=str(tmp_path),
                          run_id="20260101_120003")
        manifests = list(tmp_path.glob("*_manifest.json"))
        assert len(manifests) == 1
        data = json.loads(manifests[0].read_text())
        assert data["ticker"] == "TSLA"
        assert "report_id" in data

    def test_deterministic_report_id(self, tmp_path):
        m1 = request_deep_dive("AAPL", _ctx(), snapshots_dir=str(tmp_path),
                               run_id="fixed_run_001")
        m2 = request_deep_dive("AAPL", _ctx(), snapshots_dir=str(tmp_path / "b"),
                               run_id="fixed_run_001")
        assert m1["report_id"] == m2["report_id"]

    def test_auto_creates_snapshots_dir(self, tmp_path):
        nested = tmp_path / "sub" / "deep"
        request_deep_dive("GM", _ctx(), snapshots_dir=str(nested),
                          run_id="auto_dir_001")
        assert nested.exists()

    def test_meta_has_paths(self, tmp_path):
        meta = request_deep_dive("GS", _ctx(), snapshots_dir=str(tmp_path),
                                 run_id="paths_001")
        assert "json_path" in meta
        assert "html_path" in meta

    def test_generated_at_in_meta(self, tmp_path):
        meta = request_deep_dive("JPM", _ctx(), snapshots_dir=str(tmp_path),
                                 run_id="ts_001")
        assert "generated_at" in meta


class TestListSnapshots:
    def test_empty_dir_returns_empty(self, tmp_path):
        assert list_snapshots(str(tmp_path)) == []

    def test_missing_dir_returns_empty(self, tmp_path):
        assert list_snapshots(str(tmp_path / "nonexistent")) == []

    def test_lists_after_request(self, tmp_path):
        request_deep_dive("AMZN", _ctx(), snapshots_dir=str(tmp_path),
                          run_id="list_001")
        snaps = list_snapshots(str(tmp_path))
        assert len(snaps) >= 1
        assert snaps[0]["ticker"] == "AMZN"
