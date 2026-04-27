"""
swing_pkg/versioning.py — Scoring model versioning and audit trail.

Provides:
  - SCORING_VERSION constant (single source of truth)
  - record_model_metadata(run_id, scoring_version, git_commit, config_snapshot)
    → writes to history.db (if available) and reports/
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

SCORING_VERSION = "3.1.0"

# Table DDL for model audit records
_AUDIT_DDL = """
CREATE TABLE IF NOT EXISTS model_audit (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL,
    scored_at       TEXT NOT NULL,
    scoring_version TEXT NOT NULL,
    git_commit      TEXT,
    config_hash     TEXT,
    config_snapshot TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_run ON model_audit(run_id);
"""


def _get_git_commit() -> Optional[str]:
    """Return current git HEAD short hash, or None if not in a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def _config_hash(config_snapshot: Dict[str, Any]) -> str:
    """Deterministic hash of config dict (sha256 of sorted JSON)."""
    import hashlib
    canonical = json.dumps(config_snapshot, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def record_model_metadata(
    run_id: str,
    scoring_version: str,
    git_commit: Optional[str],
    config_snapshot: Dict[str, Any],
    db_path: Optional[str] = None,
    reports_dir: str = "reports",
    inputs_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Record a model run's metadata for audit and reproducibility.

    Writes to:
      - history.db (model_audit table) if db_path is provided
      - reports/model_audit_{run_id}.json always

    Args:
        run_id:           Unique run identifier (e.g., "20260101_143022").
        scoring_version:  Version string (use SCORING_VERSION constant).
        git_commit:       Git HEAD short SHA (use _get_git_commit() or pass None).
        config_snapshot:  Dict snapshot of the active config.yaml values.
        db_path:          Path to history.db. If None, skips DB write.
        reports_dir:      Directory for JSON audit files.
        inputs_hash:      SHA-256 hash of input data (tickers, date range, etc.).

    Returns:
        The metadata record dict.
    """
    if git_commit is None:
        git_commit = _get_git_commit() or "unknown"

    scored_at = datetime.now(timezone.utc).isoformat()
    cfg_hash = _config_hash(config_snapshot)

    record: Dict[str, Any] = {
        "run_id": run_id,
        "scored_at": scored_at,
        "scoring_version": scoring_version,
        "git_commit": git_commit,
        "config_hash": cfg_hash,
        "config_snapshot": config_snapshot,
        "inputs_hash": inputs_hash,
    }

    # Write to SQLite
    if db_path:
        _write_to_db(record, db_path)

    # Write JSON audit file
    Path(reports_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(reports_dir) / f"model_audit_{run_id}.json"
    try:
        out_path.write_text(json.dumps(record, indent=2, default=str))
        log.info("model_audit written: %s", out_path)
    except Exception as e:
        log.error("model_audit write failed: %s", e)

    return record


def _write_to_db(record: Dict[str, Any], db_path: str) -> None:
    try:
        import sqlite3
        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.executescript(_AUDIT_DDL)
        conn.commit()
        conn.execute(
            """INSERT INTO model_audit
               (run_id, scored_at, scoring_version, git_commit, config_hash, config_snapshot)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                record["run_id"],
                record["scored_at"],
                record["scoring_version"],
                record["git_commit"],
                record["config_hash"],
                json.dumps(record["config_snapshot"], default=str),
            ),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        log.error("model_audit db write failed: %s", e)


def get_scoring_version() -> str:
    """Return the current SCORING_VERSION."""
    return SCORING_VERSION


def make_run_id(prefix: str = "") -> str:
    """Generate a deterministic-format run_id from current UTC timestamp."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}{ts}" if prefix else ts


def make_inputs_hash(tickers: list, start: str, end: str, extra: Optional[Dict[str, Any]] = None) -> str:
    """
    Compute a deterministic SHA-256 hash of run inputs for reproducibility.

    Args:
        tickers: Sorted list of ticker symbols.
        start:   Start date string.
        end:     End date string.
        extra:   Additional key-value pairs to include in the hash.

    Returns:
        16-character hex hash.
    """
    import hashlib
    payload: Dict[str, Any] = {"tickers": sorted(tickers), "start": start, "end": end}
    if extra:
        payload.update(extra)
    canonical = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]
