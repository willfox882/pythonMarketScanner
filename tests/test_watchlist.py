"""
tests/test_watchlist.py — Tests for ui_extensions.watchlist.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ui_extensions.watchlist import (
    auto_promote_to_watchlist,
    load_watchlist,
    remove_from_watchlist,
    save_watchlist,
)


def _scores(**overrides):
    base = {"AAPL": 75.0, "MSFT": 80.0, "NVDA": 60.0, "TSLA": 45.0}
    base.update(overrides)
    return base


class TestLoadWatchlist:
    def test_returns_empty_for_missing_file(self, tmp_path):
        wl = load_watchlist(str(tmp_path / "nonexistent.json"))
        assert wl["tickers"] == []

    def test_loads_existing_file(self, tmp_path):
        data = {"tickers": [{"ticker": "AAPL", "conviction": 80.0}],
                "threshold": 70.0, "updated_at": ""}
        f = tmp_path / "watchlist.json"
        f.write_text(json.dumps(data))
        wl = load_watchlist(str(f))
        assert len(wl["tickers"]) == 1

    def test_returns_empty_on_invalid_json(self, tmp_path):
        f = tmp_path / "bad.json"
        f.write_text("{invalid")
        wl = load_watchlist(str(f))
        assert wl["tickers"] == []


class TestAutoPromote:
    def test_promotes_above_threshold(self, tmp_path):
        wl_path = str(tmp_path / "watchlist.json")
        result  = auto_promote_to_watchlist(_scores(), threshold=70.0,
                                            watchlist_path=wl_path)
        assert "AAPL" in result["promoted"]
        assert "MSFT" in result["promoted"]

    def test_does_not_promote_below_threshold(self, tmp_path):
        wl_path = str(tmp_path / "watchlist.json")
        result  = auto_promote_to_watchlist(_scores(), threshold=70.0,
                                            watchlist_path=wl_path)
        assert "NVDA" in result["below_threshold"]
        assert "TSLA" in result["below_threshold"]

    def test_saves_to_disk(self, tmp_path):
        wl_path = str(tmp_path / "watchlist.json")
        auto_promote_to_watchlist(_scores(), threshold=70.0, watchlist_path=wl_path)
        assert Path(wl_path).exists()
        wl = load_watchlist(wl_path)
        assert len(wl["tickers"]) == 2   # AAPL + MSFT

    def test_no_duplicate_promotions(self, tmp_path):
        wl_path = str(tmp_path / "watchlist.json")
        auto_promote_to_watchlist(_scores(), threshold=70.0, watchlist_path=wl_path)
        result2 = auto_promote_to_watchlist(_scores(), threshold=70.0,
                                            watchlist_path=wl_path)
        assert "AAPL" in result2["already_on_list"]
        wl = load_watchlist(wl_path)
        assert len(wl["tickers"]) == 2   # still 2, no duplicates

    def test_no_persist_when_false(self, tmp_path):
        wl_path = str(tmp_path / "watchlist.json")
        auto_promote_to_watchlist(_scores(), threshold=70.0,
                                  watchlist_path=wl_path, persist=False)
        assert not Path(wl_path).exists()

    def test_watchlist_size_in_result(self, tmp_path):
        wl_path = str(tmp_path / "watchlist.json")
        result  = auto_promote_to_watchlist(_scores(), threshold=70.0,
                                            watchlist_path=wl_path)
        assert result["watchlist_size"] == len(result["promoted"])

    def test_deterministic(self, tmp_path):
        wl1 = str(tmp_path / "wl1.json")
        wl2 = str(tmp_path / "wl2.json")
        r1  = auto_promote_to_watchlist(_scores(), threshold=70.0, watchlist_path=wl1)
        r2  = auto_promote_to_watchlist(_scores(), threshold=70.0, watchlist_path=wl2)
        assert r1["promoted"] == r2["promoted"]


class TestRemoveFromWatchlist:
    def test_removes_ticker(self, tmp_path):
        wl_path = str(tmp_path / "watchlist.json")
        auto_promote_to_watchlist({"AAPL": 80.0}, threshold=70.0, watchlist_path=wl_path)
        removed = remove_from_watchlist("AAPL", watchlist_path=wl_path)
        assert removed is True
        wl = load_watchlist(wl_path)
        assert all(e["ticker"] != "AAPL" for e in wl["tickers"])

    def test_returns_false_for_missing_ticker(self, tmp_path):
        wl_path = str(tmp_path / "watchlist.json")
        removed = remove_from_watchlist("FAKEHOLDER", watchlist_path=wl_path)
        assert removed is False
