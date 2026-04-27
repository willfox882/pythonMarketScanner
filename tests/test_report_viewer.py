"""
tests/test_report_viewer.py — Tests for ui_extensions.report_viewer.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ui_extensions.report_viewer import load_report_json, open_report


class TestLoadReportJson:
    def test_returns_dict(self, tmp_path):
        data = {"ticker": "AAPL", "run_id": "001", "sections": {}}
        f = tmp_path / "AAPL_001.json"
        f.write_text(json.dumps(data))
        loaded = load_report_json(str(f))
        assert loaded == data

    def test_returns_none_for_missing_file(self, tmp_path):
        result = load_report_json(str(tmp_path / "nonexistent.json"))
        assert result is None

    def test_returns_none_for_invalid_json(self, tmp_path):
        f = tmp_path / "bad.json"
        f.write_text("{invalid json")
        result = load_report_json(str(f))
        assert result is None

    def test_preserves_all_keys(self, tmp_path):
        data = {"a": 1, "b": [1, 2, 3], "c": {"nested": True}}
        f = tmp_path / "test.json"
        f.write_text(json.dumps(data))
        assert load_report_json(str(f)) == data


class TestOpenReport:
    def test_returns_false_for_missing_file(self, tmp_path):
        result = open_report(str(tmp_path / "nonexistent.html"))
        assert result is False

    def test_returns_true_for_existing_file(self, tmp_path, monkeypatch):
        html_file = tmp_path / "report.html"
        html_file.write_text("<!DOCTYPE html><html><body>Test</body></html>")
        # Monkeypatch webbrowser.open to avoid actually opening a browser
        monkeypatch.setattr("webbrowser.open", lambda url: None)
        result = open_report(str(html_file), prefer_browser=True)
        assert result is True
