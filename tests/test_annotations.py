"""
tests/test_annotations.py — Tests for ui_extensions.annotations.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ui_extensions.annotations import (
    delete_annotation,
    list_annotated_reports,
    load_annotations,
    save_annotation,
)


class TestLoadAnnotations:
    def test_returns_empty_list_for_missing(self, tmp_path):
        result = load_annotations("AAPL_001", str(tmp_path))
        assert result == []

    def test_loads_saved_annotations(self, tmp_path):
        save_annotation("AAPL_001", "test note", str(tmp_path))
        loaded = load_annotations("AAPL_001", str(tmp_path))
        assert len(loaded) == 1
        assert loaded[0]["note"] == "test note"


class TestSaveAnnotation:
    def test_returns_annotation_dict(self, tmp_path):
        ann = save_annotation("MSFT_002", "interesting setup", str(tmp_path))
        assert "id" in ann
        assert "note" in ann
        assert ann["note"] == "interesting setup"

    def test_creates_file(self, tmp_path):
        save_annotation("NVDA_003", "gpu play", str(tmp_path))
        f = tmp_path / "NVDA_003.json"
        assert f.exists()

    def test_incremental_ids(self, tmp_path):
        a1 = save_annotation("TSLA_004", "note 1", str(tmp_path))
        a2 = save_annotation("TSLA_004", "note 2", str(tmp_path))
        assert a2["id"] == a1["id"] + 1

    def test_multiple_notes_appended(self, tmp_path):
        for i in range(3):
            save_annotation("AAPL_005", f"note {i}", str(tmp_path))
        loaded = load_annotations("AAPL_005", str(tmp_path))
        assert len(loaded) == 3

    def test_report_id_preserved(self, tmp_path):
        ann = save_annotation("JPM_006", "bank play", str(tmp_path))
        assert ann["report_id"] == "JPM_006"

    def test_author_field(self, tmp_path):
        ann = save_annotation("GS_007", "analyst note", str(tmp_path), author="analyst")
        assert ann["author"] == "analyst"

    def test_strips_whitespace_from_note(self, tmp_path):
        ann = save_annotation("V_008", "  payment play  ", str(tmp_path))
        assert ann["note"] == "payment play"

    def test_created_at_present(self, tmp_path):
        ann = save_annotation("MA_009", "note", str(tmp_path))
        assert "created_at" in ann
        assert ann["created_at"].endswith("Z") or "T" in ann["created_at"]


class TestDeleteAnnotation:
    def test_deletes_by_id(self, tmp_path):
        a = save_annotation("AMZN_010", "to delete", str(tmp_path))
        deleted = delete_annotation("AMZN_010", a["id"], str(tmp_path))
        assert deleted is True
        remaining = load_annotations("AMZN_010", str(tmp_path))
        assert all(r["id"] != a["id"] for r in remaining)

    def test_returns_false_if_not_found(self, tmp_path):
        save_annotation("META_011", "keep", str(tmp_path))
        result = delete_annotation("META_011", 999, str(tmp_path))
        assert result is False

    def test_other_annotations_preserved(self, tmp_path):
        a1 = save_annotation("NFLX_012", "keep this", str(tmp_path))
        a2 = save_annotation("NFLX_012", "delete this", str(tmp_path))
        delete_annotation("NFLX_012", a2["id"], str(tmp_path))
        remaining = load_annotations("NFLX_012", str(tmp_path))
        assert len(remaining) == 1
        assert remaining[0]["id"] == a1["id"]


class TestListAnnotatedReports:
    def test_returns_empty_for_missing_dir(self, tmp_path):
        result = list_annotated_reports(str(tmp_path / "nonexistent"))
        assert result == []

    def test_lists_report_ids(self, tmp_path):
        save_annotation("AAPL_A", "note", str(tmp_path))
        save_annotation("MSFT_B", "note", str(tmp_path))
        ids = list_annotated_reports(str(tmp_path))
        assert "AAPL_A" in ids
        assert "MSFT_B" in ids

    def test_returns_sorted(self, tmp_path):
        save_annotation("ZZZ_Z", "note", str(tmp_path))
        save_annotation("AAA_A", "note", str(tmp_path))
        ids = list_annotated_reports(str(tmp_path))
        assert ids == sorted(ids)
