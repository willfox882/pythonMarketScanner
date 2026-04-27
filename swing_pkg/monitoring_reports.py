"""
swing_pkg/monitoring_reports.py — Writes daily monitoring_{date}.json.

Aggregates output from monitoring.MonitoringEngine and
monitoring_acceptance.run_acceptance_checks into a single report file.

Usage:
    from swing_pkg.monitoring_reports import MonitoringReportWriter
    writer = MonitoringReportWriter(reports_dir="reports")
    report = writer.write_daily_report(date_str="2026-04-24", ...)
"""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

log = logging.getLogger(__name__)


class MonitoringReportWriter:
    """
    Aggregates monitoring and acceptance check results into a daily JSON report.

    Extends the existing MonitoringEngine by adding acceptance check results
    and a consolidated alerts section.
    """

    def __init__(self, reports_dir: str = "reports") -> None:
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def write_daily_report(
        self,
        date_str:        Optional[str] = None,
        fetch_results:   Optional[List[Dict[str, Any]]] = None,
        history_df:      Optional[pd.DataFrame] = None,
        conviction_series: Optional[pd.Series]  = None,
        forward_return_series: Optional[pd.Series] = None,
        alpha_records:   Optional[List[Dict[str, Any]]] = None,
        ic_30d_median:   float = 0.0,
        ic_90d_median:   float = 0.0,
        cfg:             Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Build and persist monitoring_{date}.json.

        Sections:
          - monitoring:   from MonitoringEngine (data quality + drift)
          - acceptance:   from run_acceptance_checks
          - alerts:       consolidated alert list
          - generated_at: UTC timestamp

        Args:
            date_str:              ISO date (defaults to today).
            fetch_results:         Ticker fetch results for data quality check.
            history_df:            Conviction history DataFrame.
            conviction_series:     Conviction scores for IC calculation.
            forward_return_series: Forward returns for IC calculation.
            alpha_records:         Alpha sanity check records.
            ic_30d_median:         Pre-computed 30d IC (avoids re-running IC).
            ic_90d_median:         Pre-computed 90d IC.
            cfg:                   Optional threshold overrides.

        Returns:
            The written report dict.
        """
        date_str = date_str or date.today().isoformat()

        # --- Existing MonitoringEngine report ---
        from swing_pkg.monitoring import MonitoringEngine
        engine = MonitoringEngine(reports_dir=str(self.reports_dir))
        monitoring = engine.monitoring_report(
            report_date=date_str,
            fetch_results=fetch_results,
            history_df=history_df,
            conviction_series=conviction_series,
            forward_return_series=forward_return_series,
        )

        # Use IC medians from MonitoringEngine if not explicitly supplied
        if ic_30d_median == 0.0 and "factor_ic" in monitoring:
            ic_30d_median = monitoring["factor_ic"].get("ic_30d_median", 0.0)
        if ic_90d_median == 0.0 and "factor_ic" in monitoring:
            ic_90d_median = monitoring["factor_ic"].get("ic_90d_median", 0.0)

        # --- Acceptance checks ---
        from swing_pkg.monitoring_acceptance import run_acceptance_checks
        acceptance = run_acceptance_checks(
            fetch_results=fetch_results,
            ic_30d_median=ic_30d_median,
            ic_90d_median=ic_90d_median,
            history_df=history_df,
            alpha_records=alpha_records,
            cfg=cfg or {},
        )

        # --- Consolidated alerts ---
        alerts: List[str] = []
        if monitoring.get("any_alert"):
            alerts.append("MonitoringEngine: one or more alerts fired.")
        alerts.extend(acceptance.get("alerts", []))

        report: Dict[str, Any] = {
            "report_date":    date_str,
            "generated_at":   datetime.now(timezone.utc).isoformat(),
            "monitoring":     {k: v for k, v in monitoring.items()
                               if k not in ("report_date",)},
            "acceptance":     acceptance,
            "alerts":         alerts,
            "n_alerts":       len(alerts),
            "all_pass":       not alerts,
        }

        out_path = self.reports_dir / f"monitoring_{date_str}.json"
        try:
            out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
            log.info("monitoring_reports written: %s", out_path)
        except Exception as e:
            log.error("monitoring_reports write failed: %s", e)

        return report
