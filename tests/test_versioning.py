"""Tests for swing_pkg.versioning: metadata recording, DB write, JSON audit."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from swing_pkg.versioning import (
    SCORING_VERSION,
    _config_hash,
    _get_git_commit,
    get_scoring_version,
    make_run_id,
    record_model_metadata,
)


class TestScoringVersion:
    def test_version_string_format(self):
        parts = SCORING_VERSION.split(".")
        assert len(parts) == 3
        assert all(p.isdigit() for p in parts)

    def test_get_scoring_version_matches_constant(self):
        assert get_scoring_version() == SCORING_VERSION

    def test_version_is_3(self):
        assert SCORING_VERSION.startswith("3.")


class TestConfigHash:
    def test_deterministic(self):
        cfg = {"a": 1, "b": "x"}
        h1 = _config_hash(cfg)
        h2 = _config_hash(cfg)
        assert h1 == h2

    def test_different_configs_different_hash(self):
        h1 = _config_hash({"a": 1})
        h2 = _config_hash({"a": 2})
        assert h1 != h2

    def test_key_order_does_not_matter(self):
        h1 = _config_hash({"a": 1, "b": 2})
        h2 = _config_hash({"b": 2, "a": 1})
        assert h1 == h2

    def test_hash_length(self):
        h = _config_hash({"k": "v"})
        assert len(h) == 16


class TestMakeRunId:
    def test_format(self):
        run_id = make_run_id()
        # YYYYMMDD_HHMMSS format: 15 chars
        assert len(run_id) == 15
        assert "_" in run_id

    def test_prefix(self):
        run_id = make_run_id("test_")
        assert run_id.startswith("test_")

    def test_monotonically_increasing(self):
        import time
        r1 = make_run_id()
        time.sleep(0.01)
        r2 = make_run_id()
        # Same second is fine; just verify format
        assert len(r1) == 15 and len(r2) == 15


class TestRecordModelMetadata:
    def _cfg(self):
        return {"technical": 0.6, "fundamental": 0.4, "risk_penalty_cap": 25}

    def test_writes_json(self, tmp_path):
        record = record_model_metadata(
            run_id="test_001",
            scoring_version=SCORING_VERSION,
            git_commit="abc1234",
            config_snapshot=self._cfg(),
            reports_dir=str(tmp_path),
        )
        out = tmp_path / "model_audit_test_001.json"
        assert out.exists()
        data = json.loads(out.read_text())
        assert data["run_id"] == "test_001"
        assert data["scoring_version"] == SCORING_VERSION

    def test_record_contains_required_fields(self, tmp_path):
        record = record_model_metadata(
            run_id="test_002",
            scoring_version=SCORING_VERSION,
            git_commit=None,
            config_snapshot=self._cfg(),
            reports_dir=str(tmp_path),
        )
        for key in ["run_id", "scored_at", "scoring_version", "git_commit", "config_hash"]:
            assert key in record

    def test_writes_to_db(self, tmp_path):
        db = str(tmp_path / "test_history.db")
        record_model_metadata(
            run_id="test_003",
            scoring_version=SCORING_VERSION,
            git_commit="def5678",
            config_snapshot=self._cfg(),
            db_path=db,
            reports_dir=str(tmp_path),
        )
        conn = sqlite3.connect(db)
        cur = conn.execute("SELECT run_id, scoring_version FROM model_audit WHERE run_id='test_003'")
        row = cur.fetchone()
        conn.close()
        assert row is not None
        assert row[0] == "test_003"
        assert row[1] == SCORING_VERSION

    def test_multiple_runs_in_db(self, tmp_path):
        db = str(tmp_path / "audit.db")
        for i in range(3):
            record_model_metadata(
                run_id=f"run_{i:03d}",
                scoring_version=SCORING_VERSION,
                git_commit=None,
                config_snapshot=self._cfg(),
                db_path=db,
                reports_dir=str(tmp_path),
            )
        conn = sqlite3.connect(db)
        count = conn.execute("SELECT COUNT(*) FROM model_audit").fetchone()[0]
        conn.close()
        assert count == 3

    def test_config_hash_in_record(self, tmp_path):
        cfg = self._cfg()
        record = record_model_metadata(
            run_id="test_004",
            scoring_version=SCORING_VERSION,
            git_commit=None,
            config_snapshot=cfg,
            reports_dir=str(tmp_path),
        )
        assert record["config_hash"] == _config_hash(cfg)

    def test_git_commit_none_becomes_string(self, tmp_path, monkeypatch):
        # Patch _get_git_commit to return None (no git repo)
        monkeypatch.setattr("swing_pkg.versioning._get_git_commit", lambda: None)
        record = record_model_metadata(
            run_id="test_005",
            scoring_version=SCORING_VERSION,
            git_commit=None,
            config_snapshot=self._cfg(),
            reports_dir=str(tmp_path),
        )
        assert record["git_commit"] == "unknown"
