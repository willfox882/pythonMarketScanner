"""Tests for swing_pkg.history_store: append, init_smoothed, migration."""
from __future__ import annotations

import pytest
import pandas as pd

from swing_pkg.history_store import HistoryStore


@pytest.fixture
def store(tmp_path):
    db = tmp_path / "test_history.db"
    s = HistoryStore(str(db))
    yield s
    s.close()


class TestAppendConvictionSnapshot:
    def test_always_writes_row(self, store):
        store.append_conviction_snapshot("AAPL", "2026-01-01", raw=72.0, smoothed=70.0)
        df = store.conviction_history("AAPL")
        assert len(df) == 1
        assert abs(df.iloc[0]["raw_conviction"] - 72.0) < 1e-6

    def test_overwrites_same_date(self, store):
        store.append_conviction_snapshot("AAPL", "2026-01-01", raw=60.0, smoothed=58.0)
        store.append_conviction_snapshot("AAPL", "2026-01-01", raw=65.0, smoothed=63.0)
        df = store.conviction_history("AAPL")
        assert len(df) == 1
        assert abs(df.iloc[0]["raw_conviction"] - 65.0) < 1e-6

    def test_writes_components(self, store):
        components = {"technical": 55.0, "fundamental": 70.0}
        store.append_conviction_snapshot("MSFT", "2026-01-02", raw=62.0, smoothed=61.0,
                                         components=components)
        df = store.conviction_history("MSFT")
        assert len(df) == 1

    def test_writes_init_method(self, store):
        store.append_conviction_snapshot("GOOG", "2026-01-03", raw=50.0, smoothed=50.0,
                                         init_method="peer_median_warmup")
        # stored without error
        assert store.get_prior_smoothed("GOOG") is not None

    def test_ticker_case_insensitive(self, store):
        store.append_conviction_snapshot("aapl", "2026-01-01", raw=70.0, smoothed=68.0)
        assert store.get_prior_smoothed("AAPL") is not None

    def test_multiple_tickers_multiple_dates(self, store):
        for t in ["AAPL", "MSFT", "GOOG"]:
            for d in ["2026-01-01", "2026-01-02"]:
                store.append_conviction_snapshot(t, d, raw=60.0, smoothed=58.0)
        assert len(store.available_tickers()) == 3
        df = store.conviction_history("MSFT")
        assert len(df) == 2


class TestInitSmoothed:
    def test_returns_prior_if_exists(self, store):
        store.append_conviction_snapshot("AAPL", "2026-01-01", raw=72.0, smoothed=70.0)
        val, method = store.init_smoothed("AAPL", raw=80.0)
        assert abs(val - 70.0) < 1e-6
        assert method == "existing"

    def test_peer_median_warmup(self, store):
        # Insert peer data
        for t in ["PEER1", "PEER2", "PEER3"]:
            for i, d in enumerate(["2026-01-01", "2026-01-02"]):
                store.append_conviction_snapshot(t, d, raw=60.0 + i, smoothed=60.0 + i)
        val, method = store.init_smoothed("NEWT", raw=55.0, peer_group=["PEER1", "PEER2", "PEER3"])
        assert method == "peer_median_warmup"
        assert 55.0 <= val <= 70.0  # should be near 60.5

    def test_global_median_fallback_no_peers(self, store):
        val, method = store.init_smoothed("NEW", raw=80.0, peer_group=[], global_median=50.0)
        assert method == "global_median_fallback"
        expected = 80.0 * 0.6 + 50.0 * 0.4
        assert abs(val - expected) < 0.01

    def test_global_median_fallback_single_peer(self, store):
        store.append_conviction_snapshot("SOLO", "2026-01-01", raw=55.0, smoothed=55.0)
        val, method = store.init_smoothed("NEWTK", raw=70.0, peer_group=["SOLO"], global_median=50.0)
        # 1 peer is < 2, falls back to global median blend
        assert method == "global_median_fallback"

    def test_default_global_median(self, store):
        val, method = store.init_smoothed("NEW2", raw=100.0)
        assert method == "global_median_fallback"
        # raw=100, global_median=50 default
        expected = 100.0 * 0.6 + 50.0 * 0.4
        assert abs(val - expected) < 0.01


class TestMigration:
    def test_migrate_backfills_null_smoothed(self, store):
        # Insert a row with raw but no smoothed via direct SQL
        store._conn.execute(
            "INSERT INTO snapshots (snap_date, ticker, conviction, raw_conviction, smoothed_conviction) "
            "VALUES ('2026-01-01', 'TEST', NULL, 65.0, NULL)"
        )
        store._conn.commit()
        updated = store.migrate_missing_prior_smoothed()
        assert updated >= 1
        val = store.get_prior_smoothed("TEST")
        assert val is not None
        assert abs(val - 65.0) < 1e-6

    def test_migrate_skips_when_smoothed_already_set(self, store):
        store.append_conviction_snapshot("FULL", "2026-01-01", raw=70.0, smoothed=68.0)
        updated = store.migrate_missing_prior_smoothed()
        assert updated == 0  # nothing to backfill

    def test_migrate_returns_zero_on_empty_db(self, store):
        updated = store.migrate_missing_prior_smoothed()
        assert updated == 0


class TestExistingInterface:
    """Ensure original API still works unchanged."""

    def test_snapshot_and_conviction_history(self, store):
        rows = [{
            "ok": True, "ticker": "AAPL",
            "raw_conviction": 72.0, "smoothed_conviction": 70.0,
            "technical": 65.0, "fundamental": 68.0, "risk_penalty": 5.0,
            "label": "STRONG_BUY",
            "tech_metrics": {"rsi_14": 60.0, "adx": 30.0, "ann_vol": 0.25},
            "fund_metrics": {"pe": 18.0, "rev_growth": 0.12, "profit_margin": 0.22},
            "risk_metrics": {"beta": 1.1},
        }]
        written = store.snapshot(rows)
        assert written == 1
        df = store.conviction_history("AAPL")
        assert not df.empty

    def test_get_prior_smoothed_returns_none_for_unknown(self, store):
        val = store.get_prior_smoothed("UNKNOWN")
        assert val is None
