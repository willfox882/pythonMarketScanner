"""
================================================================================
  DAILY EQUITY RESEARCH ENGINE — Entry Point
  Preserved filename so existing scheduled tasks keep working.

  Run:    python swing_scanner.py
  Config: swing_pkg/config.yaml
  Secrets (preferred): SMTP_USERNAME, SMTP_PASSWORD env vars
================================================================================
"""
from __future__ import annotations
import sys
from pathlib import Path

# Ensure the package directory is importable when invoked as a script
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from swing_pkg.main import run  # noqa: E402


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
