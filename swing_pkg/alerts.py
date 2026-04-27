# filename: swing_pkg/alerts.py
"""
Alert / event engine — evaluates rules against scored universe results.

Rules defined in config.yaml under `alerts:` key OR passed programmatically.
All evaluation is deterministic; no external calls beyond what universe provides.

evaluate(results, rules) -> list[AlertEvent]
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

log = logging.getLogger(__name__)

_DEFAULT_RULES = [
    {"type": "conviction_above", "threshold": 75,  "label": "High Conviction Bullish"},
    {"type": "conviction_below", "threshold": 25,  "label": "High Risk / Avoid"},
    {"type": "risk_flag",        "flag": "earnings_soon",    "label": "Earnings Soon"},
    {"type": "risk_flag",        "flag": "high_volatility",  "label": "High Volatility"},
    {"type": "gap_above",        "threshold": 5.0, "label": "Large Gap"},
    {"type": "iv_rank_above",    "threshold": 70,  "label": "Elevated IV"},
]


@dataclass
class AlertEvent:
    ticker:    str
    rule_type: str
    label:     str
    value:     Any
    threshold: Any
    ts:        str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))

    def to_dict(self) -> dict:
        return {
            "ticker":    self.ticker,
            "rule_type": self.rule_type,
            "label":     self.label,
            "value":     self.value,
            "threshold": self.threshold,
            "ts":        self.ts,
        }


def evaluate(results: list[dict], rules: list[dict] | None = None) -> list[AlertEvent]:
    rules = rules or _DEFAULT_RULES
    events: list[AlertEvent] = []

    for r in results:
        if not r.get("ok"):
            continue
        ticker = r["ticker"]
        conv   = r.get("conviction", 50)
        flags  = set(r.get("risk_flags", []))
        tm     = r.get("tech_metrics", {})
        rm     = r.get("risk_metrics", {})

        for rule in rules:
            rtype = rule["type"]
            thresh = rule.get("threshold")
            lbl    = rule.get("label", rtype)

            if rtype == "conviction_above" and conv >= thresh:
                events.append(AlertEvent(ticker, rtype, lbl, round(conv, 1), thresh))

            elif rtype == "conviction_below" and conv <= thresh:
                events.append(AlertEvent(ticker, rtype, lbl, round(conv, 1), thresh))

            elif rtype == "risk_flag":
                flag = rule.get("flag", "")
                # match flag substring
                matched = next((f for f in flags if flag in f.lower()), None)
                if matched:
                    events.append(AlertEvent(ticker, rtype, lbl, matched, flag))

            elif rtype == "gap_above":
                gap = rm.get("max_recent_gap_pct")
                if gap and abs(gap) >= thresh:
                    events.append(AlertEvent(ticker, rtype, lbl, round(abs(gap), 2), thresh))

            elif rtype == "iv_rank_above":
                # iv_rank not in standard results — skip unless present
                iv_rank = r.get("iv_rank")
                if iv_rank and iv_rank >= thresh:
                    events.append(AlertEvent(ticker, rtype, lbl, iv_rank, thresh))

            elif rtype == "rsi_above":
                rsi = tm.get("rsi_14")
                if rsi and rsi >= thresh:
                    events.append(AlertEvent(ticker, rtype, lbl, round(rsi, 1), thresh))

            elif rtype == "rsi_below":
                rsi = tm.get("rsi_14")
                if rsi and rsi <= thresh:
                    events.append(AlertEvent(ticker, rtype, lbl, round(rsi, 1), thresh))

            elif rtype == "vol_spike":
                vol_ratio = tm.get("vol_ratio")
                if vol_ratio and vol_ratio >= thresh:
                    events.append(AlertEvent(ticker, rtype, lbl, round(vol_ratio, 2), thresh))

    events.sort(key=lambda e: e.ts, reverse=True)
    return events


def default_rules() -> list[dict]:
    return list(_DEFAULT_RULES)
