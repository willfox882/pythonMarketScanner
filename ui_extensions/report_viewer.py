"""
ui_extensions/report_viewer.py — Desktop viewer for saved deep dive HTML reports.

Opens a saved HTML report in the system default browser.  When PyQt6 is
available and a QApplication is already running it will attempt to open
a lightweight QDialog with a QTextBrowser fallback view.

Usage:
    from ui_extensions.report_viewer import open_report
    open_report("reports/snapshots/AAPL_20260101_120000.html")
"""
from __future__ import annotations

import json
import logging
import webbrowser
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)


def open_report(
    html_path: str,
    prefer_browser: bool = True,
) -> bool:
    """
    Open a saved deep dive HTML report.

    Tries (in order):
      1. System default browser (always available)
      2. PyQt6 QDialog with QTextBrowser (if PyQt6 + QApplication available)

    Args:
        html_path:      Absolute or relative path to the HTML file.
        prefer_browser: If True, always uses the system browser.

    Returns:
        True if opened successfully, False otherwise.
    """
    path = Path(html_path)
    if not path.exists():
        log.error("Report file not found: %s", html_path)
        return False

    if prefer_browser or not _try_qt_viewer(path):
        url = path.resolve().as_uri()
        webbrowser.open(url)
        log.info("Opened report in browser: %s", url)
    return True


def _try_qt_viewer(path: Path) -> bool:
    """Attempt to open in a PyQt6 QDialog. Returns True if successful."""
    try:
        from PyQt6.QtWidgets import (
            QApplication, QDialog, QTextBrowser, QVBoxLayout,
        )
        import sys
        app = QApplication.instance()
        if app is None:
            return False   # no running event loop; fallback to browser

        html_text = path.read_text(encoding="utf-8")
        dialog    = QDialog()
        dialog.setWindowTitle(f"Deep Dive — {path.stem}")
        layout    = QVBoxLayout(dialog)
        browser   = QTextBrowser()
        browser.setHtml(html_text)
        layout.addWidget(browser)
        dialog.resize(900, 700)
        dialog.exec()
        return True
    except ImportError:
        return False
    except Exception as e:
        log.debug("Qt viewer failed: %s", e)
        return False


def load_report_json(json_path: str) -> Optional[Dict[str, Any]]:
    """
    Load a saved deep dive JSON report from disk.

    Args:
        json_path: Path to the .json report file.

    Returns:
        Parsed dict or None if the file does not exist / is invalid.
    """
    p = Path(json_path)
    if not p.exists():
        log.warning("JSON report not found: %s", json_path)
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        log.error("Failed to load JSON report: %s", e)
        return None


def add_annotation_to_viewer(
    report_id: str,
    note: str,
    annotations_dir: str = "reports/annotations",
) -> Dict[str, Any]:
    """
    Convenience bridge: save an annotation from the viewer.

    Delegates to ui_extensions.annotations.save_annotation.
    """
    from ui_extensions.annotations import save_annotation
    return save_annotation(report_id, note, annotations_dir)
