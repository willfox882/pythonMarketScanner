# filename: swing_pkg/history_store.py
"""
Daily snapshot store — SQLite.
Captures per-ticker conviction + key metrics after each run.

Public API:
  HistoryStore(db_path)
    .snapshot(rows: list[dict])                 — save one day's scored universe
    .append_conviction_snapshot(ticker, date, raw, smoothed, components) — always writes
    .init_smoothed(ticker, raw, peer_group, global_median) — warmup initialization
    .migrate_missing_prior_smoothed()           — backfill null smoothed values
    .conviction_history(ticker)                 — pd.DataFrame with date/raw/smoothed
    .metric_history(ticker, metric)             — pd.Series date-indexed
    .latest_snapshot()                          — most recent full scan as DataFrame
    .available_tickers()                        — list[str]
    .get_prior_smoothed(ticker)                 — float | None
"""
from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS snapshots (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    snap_date             TEXT    NOT NULL,
    ticker                TEXT    NOT NULL,
    conviction            REAL,
    raw_conviction        REAL,
    smoothed_conviction   REAL,
    value_opportunity_score REAL,
    pullback_quality      TEXT,
    technical             REAL,
    fundamental           REAL,
    risk_penalty          REAL,
    label                 TEXT,
    rsi_14        REAL,
    adx           REAL,
    ann_vol       REAL,
    macd_hist     REAL,
    bb_position   REAL,
    vol_ratio     REAL,
    pe            REAL,
    rev_growth    REAL,
    profit_margin REAL,
    beta          REAL,
    init_method   TEXT,
    components    TEXT,
    UNIQUE(snap_date, ticker)
);
CREATE INDEX IF NOT EXISTS idx_snap_ticker ON snapshots(ticker);
CREATE INDEX IF NOT EXISTS idx_snap_date   ON snapshots(snap_date);
"""

_MIGRATION_COLS = [
    ("raw_conviction",          "REAL"),
    ("smoothed_conviction",     "REAL"),
    ("value_opportunity_score", "REAL"),
    ("pullback_quality",        "TEXT"),
    ("init_method",             "TEXT"),
    ("components",              "TEXT"),
]

# Warmup parameter: use last N raw scores from peers for median
_WARMUP_N = 20


class HistoryStore:
    def __init__(self, db_path: str | Path) -> None:
        import sqlite3
        self.path = Path(db_path)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.executescript(_DDL)
        self._conn.commit()
        self._migrate()

    def _migrate(self) -> None:
        for col, typ in _MIGRATION_COLS:
            try:
                self._conn.execute(f"ALTER TABLE snapshots ADD COLUMN {col} {typ}")
                self._conn.commit()
            except Exception:
                pass  # column already exists

    # ── write ─────────────────────────────────────────────────

    def snapshot(self, rows: list[dict], snap_date: Optional[str] = None) -> int:
        """Upsert one day's results. Returns rows written."""
        if not rows:
            return 0
        today = snap_date or date.today().isoformat()
        written = 0
        for r in rows:
            if not r.get("ok"):
                continue
            tm = r.get("tech_metrics", {})
            fm = r.get("fund_metrics", {})
            rm = r.get("risk_metrics", {})
            raw  = r.get("raw_conviction") or r.get("conviction")
            smth = r.get("smoothed_conviction") or raw
            try:
                self._conn.execute(
                    """INSERT OR REPLACE INTO snapshots
                       (snap_date,ticker,conviction,raw_conviction,smoothed_conviction,
                        value_opportunity_score,pullback_quality,
                        technical,fundamental,risk_penalty,label,
                        rsi_14,adx,ann_vol,macd_hist,bb_position,vol_ratio,
                        pe,rev_growth,profit_margin,beta)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        today, r["ticker"],
                        smth,
                        raw, smth,
                        r.get("value_opportunity_score"),
                        r.get("pullback_quality"),
                        r.get("technical"), r.get("fundamental"),
                        r.get("risk_penalty"), r.get("label"),
                        tm.get("rsi_14"), tm.get("adx"), tm.get("ann_vol"),
                        tm.get("macd_hist"), tm.get("bb_position"), tm.get("vol_ratio"),
                        fm.get("pe"), fm.get("rev_growth"), fm.get("profit_margin"),
                        rm.get("beta"),
                    ),
                )
                written += 1
            except Exception as e:
                log.warning("snapshot insert %s: %s", r.get("ticker"), e)
        self._conn.commit()
        log.info("history_store: %d rows snapshotted for %s", written, today)
        return written

    def append_conviction_snapshot(
        self,
        ticker: str,
        snap_date: str,
        raw: float,
        smoothed: float,
        components: Optional[Dict[str, Any]] = None,
        init_method: Optional[str] = None,
    ) -> None:
        """Always write a conviction snapshot row (INSERT OR REPLACE).

        Guarantees a row is persisted even if ticker had no prior history.
        """
        ticker = ticker.upper()
        components_json = json.dumps(components or {})
        try:
            self._conn.execute(
                """INSERT OR REPLACE INTO snapshots
                   (snap_date, ticker, conviction, raw_conviction, smoothed_conviction,
                    init_method, components)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (snap_date, ticker, smoothed, raw, smoothed, init_method, components_json),
            )
            self._conn.commit()
        except Exception as e:
            log.error("append_conviction_snapshot %s %s: %s", ticker, snap_date, e)
            raise

    def init_smoothed(
        self,
        ticker: str,
        raw: float,
        peer_group: Optional[List[str]] = None,
        global_median: float = 50.0,
    ) -> tuple[float, str]:
        """Initialize smoothed conviction for a ticker with no prior history.

        Priority:
          1. If prior smoothed exists in DB → return it unchanged.
          2. Compute warmup = median of last N=20 raw_scores of peer_group tickers.
          3. Fallback: smoothed = raw * 0.6 + global_median * 0.4.

        Returns:
            (smoothed_value, init_method_str)
        """
        ticker = ticker.upper()
        prior = self.get_prior_smoothed(ticker)
        if prior is not None:
            return prior, "existing"

        # Try peer-group warmup
        if peer_group:
            peer_raws = self._get_recent_raws(peer_group, n=_WARMUP_N)
            if len(peer_raws) >= 2:
                warmup = float(np.median(peer_raws))
                return round(warmup, 2), "peer_median_warmup"

        # Fallback: blend raw with global median
        smoothed = raw * 0.6 + global_median * 0.4
        return round(smoothed, 2), "global_median_fallback"

    def _get_recent_raws(self, tickers: List[str], n: int) -> List[float]:
        """Return up to n most recent raw_conviction values across a list of tickers.
        
        Uses snap_date DESC, ticker ASC for deterministic ordering.
        """
        if not tickers:
            return []
        placeholders = ",".join("?" for _ in tickers)
        upper_tickers = [t.upper() for t in sorted(tickers)]
        try:
            cur = self._conn.execute(
                f"""SELECT raw_conviction FROM snapshots
                    WHERE ticker IN ({placeholders})
                      AND raw_conviction IS NOT NULL
                    ORDER BY snap_date DESC, ticker ASC
                    LIMIT ?""",
                upper_tickers + [n],
            )
            return [float(row[0]) for row in cur.fetchall()]
        except Exception as e:
            log.warning("_get_recent_raws error: %s", e)
            return []

    def migrate_missing_prior_smoothed(self) -> int:
        """Backfill null smoothed_conviction with raw_conviction for rows that have it.

        Returns number of rows updated.
        """
        try:
            cur = self._conn.execute(
                """UPDATE snapshots
                   SET smoothed_conviction = raw_conviction,
                       conviction = raw_conviction
                   WHERE smoothed_conviction IS NULL
                     AND raw_conviction IS NOT NULL"""
            )
            self._conn.commit()
            n = cur.rowcount
            if n:
                log.info("migrate_missing_prior_smoothed: backfilled %d rows", n)
            return n
        except Exception as e:
            log.error("migrate_missing_prior_smoothed: %s", e)
            return 0

    # ── read ──────────────────────────────────────────────────

    def conviction_history(self, ticker: str) -> pd.DataFrame:
        df = pd.read_sql(
            """SELECT snap_date,
                      COALESCE(smoothed_conviction, conviction) AS conviction,
                      raw_conviction,
                      smoothed_conviction,
                      technical, fundamental, risk_penalty, label
               FROM snapshots WHERE ticker=? ORDER BY snap_date""",
            self._conn, params=(ticker.upper(),),
        )
        if not df.empty:
            df["snap_date"] = pd.to_datetime(df["snap_date"])
        return df

    def get_prior_smoothed(self, ticker: str) -> Optional[float]:
        """Return most recent smoothed_conviction, fallback to conviction."""
        cur = self._conn.execute(
            """SELECT smoothed_conviction, conviction FROM snapshots
               WHERE ticker=? ORDER BY snap_date DESC LIMIT 1""",
            (ticker.upper(),),
        )
        row = cur.fetchone()
        if row is None:
            return None
        val = row[0] if row[0] is not None else row[1]
        return float(val) if val is not None else None

    def metric_history(self, ticker: str, metric: str) -> pd.Series:
        safe = metric.replace("'", "").replace(";", "")
        df = pd.read_sql(
            f"SELECT snap_date, [{safe}] FROM snapshots WHERE ticker=? AND [{safe}] IS NOT NULL ORDER BY snap_date",
            self._conn, params=(ticker.upper(),),
        )
        if df.empty:
            return pd.Series(dtype=float, name=metric)
        df["snap_date"] = pd.to_datetime(df["snap_date"])
        return df.set_index("snap_date")[safe].rename(metric)

    def latest_snapshot(self) -> pd.DataFrame:
        return pd.read_sql(
            "SELECT * FROM snapshots WHERE snap_date = (SELECT MAX(snap_date) FROM snapshots) "
            "ORDER BY conviction DESC",
            self._conn,
        )

    def available_tickers(self) -> list[str]:
        cur = self._conn.execute(
            "SELECT DISTINCT ticker FROM snapshots ORDER BY ticker")
        return [r[0] for r in cur.fetchall()]

    def snap_dates(self) -> list[str]:
        cur = self._conn.execute(
            "SELECT DISTINCT snap_date FROM snapshots ORDER BY snap_date DESC LIMIT 90")
        return [r[0] for r in cur.fetchall()]

    def close(self) -> None:
        self._conn.close()
