"""
performance_attribution.py — Deterministic attribution engine.
Inputs: trade journal (SQLite), historical snapshots, conviction scores,
        classifications, risk flags.
Outputs: P/L by signal type, conviction bucket, sector/theme,
         technical/fundamental/risk contributions, entry/exit quality.
"""
from __future__ import annotations
import sqlite3
from dataclasses import dataclass, field
from typing import Optional
import statistics


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class TradeRecord:
    trade_id: int
    ticker: str
    entry_date: str
    exit_date: Optional[str]
    entry_price: float
    exit_price: Optional[float]
    shares: float
    direction: str          # 'long' | 'short'
    signal_type: str        # 'technical' | 'fundamental' | 'risk' | 'mixed'
    conviction_at_entry: float
    technical_score: float
    fundamental_score: float
    risk_penalty: float
    classification: str
    sector: str
    theme: str
    notes: str


@dataclass
class AttributionResult:
    by_signal_type: dict[str, dict]     = field(default_factory=dict)
    by_conviction_bucket: dict[str, dict] = field(default_factory=dict)
    by_sector: dict[str, dict]          = field(default_factory=dict)
    by_theme: dict[str, dict]           = field(default_factory=dict)
    by_contribution_type: dict[str, dict] = field(default_factory=dict)
    entry_quality: dict                 = field(default_factory=dict)
    exit_quality: dict                  = field(default_factory=dict)
    summary: dict                       = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pnl(r: TradeRecord) -> Optional[float]:
    if r.exit_price is None:
        return None
    diff = r.exit_price - r.entry_price
    if r.direction == 'short':
        diff = -diff
    return diff * r.shares


def _pnl_pct(r: TradeRecord) -> Optional[float]:
    if r.exit_price is None or r.entry_price == 0:
        return None
    diff = (r.exit_price - r.entry_price) / r.entry_price
    if r.direction == 'short':
        diff = -diff
    return diff * 100.0


def _conviction_bucket(score: float) -> str:
    if score >= 80:
        return "High (80-100)"
    if score >= 60:
        return "Medium (60-79)"
    if score >= 40:
        return "Low (40-59)"
    return "Weak (<40)"


def _dominant_signal(tech: float, fund: float, risk: float) -> str:
    if risk > 20:
        return 'risk'
    if tech >= fund:
        return 'technical'
    return 'fundamental'


def _aggregate(records: list[TradeRecord], key_fn) -> dict[str, dict]:
    groups: dict[str, list] = {}
    for r in records:
        k = key_fn(r)
        groups.setdefault(k, []).append(r)
    result = {}
    for k, recs in groups.items():
        pnls = [p for p in (_pnl(r) for r in recs) if p is not None]
        pcts = [p for p in (_pnl_pct(r) for r in recs) if p is not None]
        wins = [p for p in pnls if p > 0]
        result[k] = {
            'trade_count': len(recs),
            'closed_count': len(pnls),
            'total_pnl': round(sum(pnls), 2),
            'avg_pnl': round(statistics.mean(pnls), 2) if pnls else 0.0,
            'avg_pnl_pct': round(statistics.mean(pcts), 2) if pcts else 0.0,
            'win_rate': round(len(wins) / len(pnls) * 100, 1) if pnls else 0.0,
            'avg_win': round(statistics.mean([p for p in pnls if p > 0]), 2) if wins else 0.0,
            'avg_loss': round(statistics.mean([p for p in pnls if p <= 0]), 2) if [p for p in pnls if p <= 0] else 0.0,
        }
    return result


# ---------------------------------------------------------------------------
# Entry / Exit quality
# ---------------------------------------------------------------------------

def _entry_quality(records: list[TradeRecord]) -> dict:
    """
    Entry quality: fraction of trades entered at conviction >= threshold
    and how that correlates with positive P/L.
    """
    closed = [r for r in records if _pnl(r) is not None]
    if not closed:
        return {}
    high_conv = [r for r in closed if r.conviction_at_entry >= 70]
    low_conv  = [r for r in closed if r.conviction_at_entry < 70]
    def wr(rs):
        ps = [_pnl(r) for r in rs]
        wins = [p for p in ps if p and p > 0]
        return round(len(wins) / len(ps) * 100, 1) if ps else 0.0
    return {
        'high_conviction_wr': wr(high_conv),
        'low_conviction_wr': wr(low_conv),
        'high_conviction_count': len(high_conv),
        'low_conviction_count': len(low_conv),
        'avg_conviction_at_entry': round(
            statistics.mean([r.conviction_at_entry for r in closed]), 1
        ) if closed else 0.0,
    }


def _exit_quality(records: list[TradeRecord]) -> dict:
    """
    Exit quality: average P/L pct for closed trades segmented by
    whether the exit was early (no notes marker) or normal.
    """
    closed = [r for r in records if _pnl_pct(r) is not None]
    early  = [r for r in closed if 'early' in (r.notes or '').lower()]
    normal = [r for r in closed if 'early' not in (r.notes or '').lower()]
    def avg_pct(rs):
        vals = [_pnl_pct(r) for r in rs]
        return round(statistics.mean(vals), 2) if vals else 0.0
    return {
        'early_exit_count': len(early),
        'early_exit_avg_pct': avg_pct(early),
        'normal_exit_count': len(normal),
        'normal_exit_avg_pct': avg_pct(normal),
    }


# ---------------------------------------------------------------------------
# Contribution decomposition
# ---------------------------------------------------------------------------

def _contribution_attribution(records: list[TradeRecord]) -> dict[str, dict]:
    """
    Assign each closed trade's P/L to tech / fund / risk buckets
    proportionally by score contribution.
    """
    tech_pnl = fund_pnl = risk_pnl = 0.0
    for r in records:
        p = _pnl(r)
        if p is None:
            continue
        total = r.technical_score + r.fundamental_score + r.risk_penalty
        if total == 0:
            continue
        tech_pnl += p * (r.technical_score / total)
        fund_pnl += p * (r.fundamental_score / total)
        risk_pnl += p * (r.risk_penalty / total)
    return {
        'technical': {'total_pnl': round(tech_pnl, 2)},
        'fundamental': {'total_pnl': round(fund_pnl, 2)},
        'risk': {'total_pnl': round(risk_pnl, 2)},
    }


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class PerformanceAttributionEngine:
    """
    Load trades from journal.db (or accept a list of TradeRecord),
    compute full attribution breakdown.
    """

    def __init__(self, journal_db: str = "journal.db"):
        self.journal_db = journal_db

    # ------------------------------------------------------------------
    # DB loading
    # ------------------------------------------------------------------

    def _load_from_db(self) -> list[TradeRecord]:
        try:
            conn = sqlite3.connect(self.journal_db)
            conn.row_factory = sqlite3.Row
            cur = conn.execute("""
                SELECT * FROM trades
                WHERE entry_price IS NOT NULL
            """)
            rows = cur.fetchall()
            conn.close()
        except Exception:
            return []
        records = []
        for row in rows:
            d = dict(row)
            records.append(TradeRecord(
                trade_id=d.get('id', 0),
                ticker=d.get('ticker', ''),
                entry_date=d.get('entry_date', ''),
                exit_date=d.get('exit_date'),
                entry_price=float(d.get('entry_price', 0)),
                exit_price=float(d.get('exit_price')) if d.get('exit_price') else None,
                shares=float(d.get('shares', 0) or d.get('quantity', 0)),
                direction=d.get('direction', 'long'),
                signal_type=d.get('signal_type', '') or _dominant_signal(
                    float(d.get('technical_score', 0) or 0),
                    float(d.get('fundamental_score', 0) or 0),
                    float(d.get('risk_penalty', 0) or 0),
                ),
                conviction_at_entry=float(d.get('conviction_at_entry', 0) or d.get('conviction', 0) or 0),
                technical_score=float(d.get('technical_score', 0) or 0),
                fundamental_score=float(d.get('fundamental_score', 0) or 0),
                risk_penalty=float(d.get('risk_penalty', 0) or 0),
                classification=d.get('classification', ''),
                sector=d.get('sector', 'Unknown'),
                theme=d.get('theme', 'Unknown'),
                notes=d.get('notes', '') or '',
            ))
        return records

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(
        self,
        records: Optional[list[TradeRecord]] = None,
    ) -> AttributionResult:
        if records is None:
            records = self._load_from_db()
        if not records:
            return AttributionResult()

        # Ensure signal_type populated
        for r in records:
            if not r.signal_type:
                r.signal_type = _dominant_signal(
                    r.technical_score, r.fundamental_score, r.risk_penalty
                )

        result = AttributionResult(
            by_signal_type=_aggregate(records, lambda r: r.signal_type or 'unknown'),
            by_conviction_bucket=_aggregate(records, lambda r: _conviction_bucket(r.conviction_at_entry)),
            by_sector=_aggregate(records, lambda r: r.sector or 'Unknown'),
            by_theme=_aggregate(records, lambda r: r.theme or 'Unknown'),
            by_contribution_type=_contribution_attribution(records),
            entry_quality=_entry_quality(records),
            exit_quality=_exit_quality(records),
        )

        # Summary
        all_pnls = [p for p in (_pnl(r) for r in records) if p is not None]
        result.summary = {
            'total_trades': len(records),
            'closed_trades': len(all_pnls),
            'total_pnl': round(sum(all_pnls), 2) if all_pnls else 0.0,
            'win_rate': round(
                len([p for p in all_pnls if p > 0]) / len(all_pnls) * 100, 1
            ) if all_pnls else 0.0,
            'profit_factor': _profit_factor(all_pnls),
        }
        return result

    def compute_for_dashboard(self, records=None) -> dict:
        """Compact dict for dashboard panel consumption."""
        r = self.compute(records)
        return {
            'summary': r.summary,
            'by_signal_type': r.by_signal_type,
            'by_conviction_bucket': r.by_conviction_bucket,
            'by_sector': r.by_sector,
            'by_theme': r.by_theme,
            'contributions': r.by_contribution_type,
            'entry_quality': r.entry_quality,
            'exit_quality': r.exit_quality,
        }


def _profit_factor(pnls: list[float]) -> float:
    gross_win  = sum(p for p in pnls if p > 0)
    gross_loss = abs(sum(p for p in pnls if p < 0))
    if gross_loss == 0:
        return float('inf') if gross_win > 0 else 0.0
    return round(gross_win / gross_loss, 2)
