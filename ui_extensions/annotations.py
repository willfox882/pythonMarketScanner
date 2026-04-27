"""
ui_extensions/annotations.py — Save and load user notes linked to a report_id.

Notes are persisted as individual JSON files in `annotations_dir/`.
Each file is named `{report_id}.json` and contains a list of annotations.

Usage:
    from ui_extensions.annotations import save_annotation, load_annotations
    ann = save_annotation("AAPL_20260101_120000", "Earnings beat catalyst")
    notes = load_annotations("AAPL_20260101_120000")
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

_DEFAULT_DIR = "reports/annotations"


def _annotation_path(report_id: str, annotations_dir: str) -> Path:
    return Path(annotations_dir) / f"{report_id}.json"


def load_annotations(
    report_id:       str,
    annotations_dir: str = _DEFAULT_DIR,
) -> List[Dict[str, Any]]:
    """
    Load all annotations for a report_id.

    Args:
        report_id:       Unique report identifier.
        annotations_dir: Directory containing annotation JSON files.

    Returns:
        List of annotation dicts, or [] if none exist.
    """
    p = _annotation_path(report_id, annotations_dir)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception as e:
        log.warning("Failed to load annotations for %s: %s", report_id, e)
        return []


def save_annotation(
    report_id:       str,
    note:            str,
    annotations_dir: str = _DEFAULT_DIR,
    author:          str = "user",
) -> Dict[str, Any]:
    """
    Save a user annotation linked to a report_id.

    Args:
        report_id:       Unique report identifier.
        note:            Annotation text.
        annotations_dir: Directory to store annotation files.
        author:          Author label (default "user").

    Returns:
        The newly created annotation dict.
    """
    Path(annotations_dir).mkdir(parents=True, exist_ok=True)
    existing = load_annotations(report_id, annotations_dir)
    ann: Dict[str, Any] = {
        "id":         len(existing) + 1,
        "report_id":  report_id,
        "note":       str(note).strip(),
        "author":     author,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    existing.append(ann)
    p = _annotation_path(report_id, annotations_dir)
    p.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return ann


def delete_annotation(
    report_id:       str,
    annotation_id:   int,
    annotations_dir: str = _DEFAULT_DIR,
) -> bool:
    """
    Delete a specific annotation by its sequential ID.

    Args:
        report_id:       Report identifier.
        annotation_id:   The `id` field of the annotation to delete.
        annotations_dir: Directory containing annotation files.

    Returns:
        True if deleted, False if not found.
    """
    existing = load_annotations(report_id, annotations_dir)
    filtered = [a for a in existing if a.get("id") != annotation_id]
    if len(filtered) == len(existing):
        return False
    p = _annotation_path(report_id, annotations_dir)
    p.write_text(json.dumps(filtered, indent=2), encoding="utf-8")
    return True


def list_annotated_reports(annotations_dir: str = _DEFAULT_DIR) -> List[str]:
    """
    List all report_ids that have annotations.

    Returns:
        Sorted list of report_id strings.
    """
    d = Path(annotations_dir)
    if not d.exists():
        return []
    return sorted(p.stem for p in d.glob("*.json"))
