"""
ui_extensions/report_request_api.py — CLI/HTTP endpoint to request a deep dive.

Usage (CLI):
    python -m ui_extensions.report_request_api --ticker AAPL --run-id 20260101_120000

Usage (import):
    from ui_extensions.report_request_api import request_deep_dive
    result = request_deep_dive("AAPL", context, snapshots_dir="reports/snapshots")
    print(result["report_id"])

Saves HTML + JSON to reports/snapshots/{report_id}/ and returns report_id.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

_SNAPSHOTS_DIR = "reports/snapshots"


def _make_report_id(ticker: str, run_id: str) -> str:
    """Deterministic report ID: ticker_runid."""
    return f"{ticker}_{run_id}"


def request_deep_dive(
    ticker:        str,
    context:       Dict[str, Any],
    snapshots_dir: str = _SNAPSHOTS_DIR,
    run_id:        Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate a deep dive report and save snapshots.

    Writes to:
      - {snapshots_dir}/{report_id}.json
      - {snapshots_dir}/{report_id}.html

    Args:
        ticker:        Ticker symbol.
        context:       Context dict passed to generate_deep_dive().
        snapshots_dir: Directory for HTML + JSON snapshots.
        run_id:        Optional run_id override. Defaults to timestamp.

    Returns:
        {"report_id": str, "json_path": str, "html_path": str, "ticker": str}
    """
    from reports.deep_dive import generate_deep_dive
    from swing_pkg.versioning import SCORING_VERSION

    if run_id is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    report_id = _make_report_id(ticker, run_id)

    # Inject output_dir so deep_dive saves the files
    ctx = dict(context)
    out = Path(snapshots_dir)
    out.mkdir(parents=True, exist_ok=True)
    ctx["output_dir"]       = str(out)
    ctx["run_id"]           = run_id
    ctx["scoring_version"]  = ctx.get("scoring_version", SCORING_VERSION)

    report = generate_deep_dive(ticker, ctx)

    json_path = str(out / f"{ticker}_{run_id}.json")
    html_path = str(out / f"{ticker}_{run_id}.html")

    meta: Dict[str, Any] = {
        "report_id":       report_id,
        "ticker":          ticker,
        "run_id":          run_id,
        "scoring_version": ctx["scoring_version"],
        "json_path":       json_path,
        "html_path":       html_path,
        "generated_at":    report.get("generated_at", ""),
    }

    # Write a manifest
    (out / f"{report_id}_manifest.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    log.info("deep_dive report saved: %s", report_id)
    return meta


def list_snapshots(snapshots_dir: str = _SNAPSHOTS_DIR) -> list[Dict[str, Any]]:
    """
    List all available snapshot manifests in the snapshots directory.

    Returns:
        List of manifest dicts, sorted newest-first.
    """
    out = Path(snapshots_dir)
    if not out.exists():
        return []
    manifests = sorted(out.glob("*_manifest.json"), reverse=True)
    results   = []
    for p in manifests:
        try:
            results.append(json.loads(p.read_text()))
        except Exception:
            pass
    return results


# ── CLI entry-point ───────────────────────────────────────────────────

def _cli():
    import argparse
    parser = argparse.ArgumentParser(description="Request a deep dive report.")
    parser.add_argument("--ticker",   required=True,  help="Ticker symbol")
    parser.add_argument("--run-id",   default=None,   help="Run ID override")
    parser.add_argument("--out-dir",  default=_SNAPSHOTS_DIR)
    parser.add_argument("--score",    type=float, default=60.0, help="Conviction score")
    args = parser.parse_args()

    ctx = {"smoothed_conviction": args.score}
    result = request_deep_dive(args.ticker, ctx,
                               snapshots_dir=args.out_dir,
                               run_id=args.run_id)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    _cli()
